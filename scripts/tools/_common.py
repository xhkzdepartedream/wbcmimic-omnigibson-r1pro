"""启动器的共享底座：运行目录预留、隔离的子进程调度与环境变量覆盖。

解决的具体问题：父进程在 detach 之前先把 ``outputs/runs/<name>`` 原子建好，如果
子进程只是重新跑一遍入口，它会发现目录已存在而中止。但一个**新的**外部调用用同样
的名字，仍然必须被拒绝；任何来路不明的既有目录也绝不能被接管。

做法：父进程用 ``mkdir(exist_ok=False)`` 原子创建目录，并写入一个随机 token 到
``run_reservation.json``，再通过 ``WBOG_RUN_RESERVATION`` 把 token 传给 detach 出来的
子进程。只有 token 完全匹配时，子进程才被允许使用这个目录；任何其它调用都会看到
目录已存在，不碰它就非零退出。

``WBOG_RUNS_ROOT`` 与 ``WBOG_WORKER_MODULE`` 只供测试隔离临时运行根目录、换成轻量
worker 用，生产路径从不设置它们。``ENV_WORKER_MODULE`` 指向的 worker 模块名在迁移
后是 ``scripts.pipeline.*``，由各启动器自己传入当前路径。
"""
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

RESERVATION_FILE = "run_reservation.json"
ENV_TOKEN = "WBOG_RUN_RESERVATION"
ENV_RUNS_ROOT = "WBOG_RUNS_ROOT"
ENV_WORKER_MODULE = "WBOG_WORKER_MODULE"
WORKER_TIMEOUT_S = 1800

# detach 出来的子进程和 worker 需要与原来一致的无头与线程设置。
CHILD_ENV_OVERRIDES = {
    "OMNIGIBSON_HEADLESS": "True",
    "OMNI_KIT_ACCEPT_EULA": "YES",
    "PYTHONUNBUFFERED": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "4",
}


#: 加密卷的文件系统类型。命中即说明工程代码与产物只在挂载期内可见。
ENCRYPTED_FILESYSTEMS = ("fuse.gocryptfs", "fuse.gocryptfs-rs")

#: 挂载表位置。测试通过替换该常量注入假挂载信息，不触碰真实系统。
MOUNTINFO_PATH = "/proc/self/mountinfo"


def find_encrypted_mount(path=None, mountinfo=None):
    """找出覆盖给定路径的加密挂载点。

    输入:
      · path: 待检查路径；None 时用运行根（产物真正落盘的位置）。
      · mountinfo: 挂载表文本；None 时读 ``MOUNTINFO_PATH``。
    输出:
      · 命中时返回挂载点字符串，未命中返回 None。最长前缀优先，避免被上层挂载误判。
    失败行为:
      · 挂载表不可读时按未加密处理（返回 None），不因检测失败阻止普通目录的 detach。
    """
    base = path if path is not None else runs_root()
    target = Path(base).expanduser().resolve()
    if mountinfo is None:
        try:
            mountinfo = Path(MOUNTINFO_PATH).read_text(encoding="utf-8")
        except OSError:
            return None
    best = None
    for line in mountinfo.splitlines():
        fields = line.split()
        if len(fields) < 5 or "-" not in fields:
            continue
        separator = fields.index("-")
        if len(fields) <= separator + 1:
            continue
        filesystem = fields[separator + 1]
        if filesystem not in ENCRYPTED_FILESYSTEMS:
            continue
        mount_point = Path(fields[4].replace("\\040", " "))
        if target == mount_point or mount_point in target.parents:
            if best is None or len(str(mount_point)) > len(str(best)):
                best = mount_point
    return str(best) if best is not None else None


def ensure_detach_allowed(path=None, mountinfo=None):
    """在创建运行目录之前拒绝加密挂载下的 detach。

    输入:
      · path: 待检查路径；None 时用运行根，因为产物写在它下面。
      · mountinfo: 挂载表文本，供测试注入。
    输出:
      · 无返回值；允许 detach 时静默返回。
    失败行为:
      · 工程位于 gocryptfs 挂载内时抛 ``SystemExit``，消息说明改用前台调用。
    """
    mount_point = find_encrypted_mount(path, mountinfo)
    if mount_point is not None:
        raise SystemExit(
            f"拒绝 --detach：运行目录位于加密挂载 {mount_point} 内，脱离会话后产物与代码会消失。"
            "请改用前台调用（由外层后台作业保持整个 ssh → vault-run → worker 存活）。"
        )


def project_root():
    from wbog.config.project_paths import PROJECT

    return PROJECT


def runs_root():
    override = os.environ.get(ENV_RUNS_ROOT)
    if override:
        return Path(override).expanduser().resolve()
    from wbog.config.project_paths import RUNS

    return RUNS


def reserve(name):
    """原子预留 ``<runs_root>/<name>``，返回 ``(路径, token)``。

    名字已被别人占用、带着 token 却没有对应的预留记录、或 token 对不上时，
    抛 ``SystemExit``（非零），不创建也不改写任何目录。
    """
    out = runs_root() / name
    marker = out / RESERVATION_FILE
    inherited = os.environ.get(ENV_TOKEN)

    if inherited:
        try:
            recorded = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise SystemExit(f"Reservation token supplied but {marker} is missing or invalid")
        if recorded.get("token") != inherited or recorded.get("name") != name:
            raise SystemExit(f"Reservation token does not match {out}; refusing to reuse it")
        return out, inherited

    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"Run already exists; refusing to reuse or overwrite: {out}")
    token = secrets.token_hex(16)
    marker.write_text(json.dumps({"token": token, "name": name}), encoding="utf-8")
    return out, token


def worker_spec(default_module):
    return os.environ.get(ENV_WORKER_MODULE) or default_module


def _worker_argv(spec):
    if spec.endswith(".py"):
        return [sys.executable, "-u", str(Path(spec).resolve())]
    return [sys.executable, "-u", "-m", spec]


def launch_child(module, argv, log_path, token):
    """在新会话里把同一个启动器再起一遍，即 ``--detach`` 走的那条路。"""
    env = os.environ.copy()
    env[ENV_TOKEN] = token
    with open(log_path, "x", encoding="utf-8") as f:
        return subprocess.Popen(
            [sys.executable, "-m", module, *argv],
            cwd=str(project_root()), env=env, start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
        )


def run_worker(spec, argv, out, token):
    """在 ``WORKER_TIMEOUT_S`` 内跑 worker，记下 PID，返回它的退出码。"""
    env = os.environ.copy()
    env.update(CHILD_ENV_OVERRIDES)
    env[ENV_TOKEN] = token
    log_path = out / "launch.log"
    with open(log_path, "x", encoding="utf-8") as f:
        proc = subprocess.Popen(
            ["timeout", str(WORKER_TIMEOUT_S), *_worker_argv(spec), *argv],
            cwd=str(project_root()), env=env,
            stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
        )
        (out / "launch.pid").write_text(f"{proc.pid}\n", encoding="utf-8")
        return proc.wait()


def run_export_video(out, token):
    """为一次通过的回放导出 MP4，超时上限 180 秒。"""
    env = os.environ.copy()
    env.update(CHILD_ENV_OVERRIDES)
    env[ENV_TOKEN] = token
    with open(out / "launch.log", "a", encoding="utf-8") as f:
        video = subprocess.run(
            ["timeout", "180", sys.executable, "-m", "scripts.tools.export_video", str(out)],
            cwd=str(project_root()), env=env,
            stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
        )
    return video.returncode
