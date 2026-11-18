"""扫描阶段的子进程执行：超时、进程树清理与返回码。

把"怎么跑一个阶段"从扫描状态机里独立出来。所有子进程都在自己的会话里启动，超时后只终止
本次启动的那棵进程树，不牵连别人的进程。

依赖方向：只依赖标准库。
"""
from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path


class StageTimeout(RuntimeError):
    """某个阶段超出预算，它的进程树已被终止。

    调用方应把该阶段记为超时失败，不要重试同一进程；重试由扫描状态机按自己的策略决定。
    """


def list_descendants(pid: int) -> list[int]:
    """通过 ``/proc`` 取出某个进程的直接与间接子进程。

    输入:
      · pid: 根进程号。
    输出:
      · 返回后代进程号列表，顺序为遍历顺序；进程已退出时返回空列表。
    失败行为:
      · 读取 ``/proc`` 失败时跳过该项，不抛异常。
    """
    found: list[int] = []
    stack = [pid]
    while stack:
        current = stack.pop()
        try:
            kids = Path(f"/proc/{current}/task/{current}/children").read_text().split()
        except OSError:
            continue
        for kid in kids:
            try:
                number = int(kid)
            except ValueError:
                continue
            found.append(number)
            stack.append(number)
    return found


def terminate_tree(proc: subprocess.Popen, grace_s: float = 5.0) -> None:
    """终止本次扫描启动的那棵进程树。

    内层 ``timeout`` 可能把 worker 放进另一个进程组，所以只按组杀不够：还会从 ``/proc``
    枚举后代逐个发信号。先 SIGTERM 等待，再 SIGKILL 收尾。

    输入:
      · proc: 由本模块启动的进程。
      · grace_s: 每轮等待的宽限秒数。
    输出:
      · 无返回值。
    失败行为:
      · 对已退出进程发信号会被忽略；不抛异常。
    """
    pids = [proc.pid] + list_descendants(proc.pid)
    try:
        pgid = os.getpgid(proc.pid)
        if pgid == os.getpgid(0):
            pgid = None
    except OSError:
        pgid = None

    def signal_all(sig: int) -> None:
        """向已知进程与进程组发送信号。

        输入:
          · sig: 信号编号。
        输出:
          · 无返回值。
        失败行为:
          · 单个进程或进程组不存在时忽略。
        """
        for pid in pids:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        if pgid is not None:
            try:
                os.killpg(pgid, sig)
            except OSError:
                pass

    signal_all(signal.SIGTERM)
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass
    for pid in list_descendants(proc.pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    signal_all(signal.SIGKILL)
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass


def run_command(cmd, log_path, timeout_s: float, cwd=None) -> int:
    """在自己的会话里同步跑一个阶段，超时则终止整棵进程树。

    输入:
      · cmd: 命令序列。
      · log_path: 追加写入的日志文件路径。
      · timeout_s: 该阶段的超时秒数。
      · cwd: 工作目录，通常是工程根；None 表示继承当前进程目录。
    输出:
      · 返回进程退出码。
    失败行为:
      · 超时时终止进程树并抛 ``StageTimeout``；启动失败时抛 OSError。
    """
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(f"\n$ {' '.join(str(part) for part in cmd)}\n")
        handle.flush()
        proc = subprocess.Popen(
            [str(part) for part in cmd],
            cwd=str(cwd) if cwd is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            handle.write(f"[TIMEOUT after {timeout_s}s; terminating the process tree]\n")
            terminate_tree(proc)
            raise StageTimeout(
                f"stage exceeded {timeout_s}s: {' '.join(map(str, cmd))}"
            ) from None
