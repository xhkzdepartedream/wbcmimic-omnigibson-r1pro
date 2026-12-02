"""OmniGibson 会话生命周期：创建、步进、快照读写与关闭。

本模块把 ``simulation_base.py::Sim`` 中与环境创建、关闭、步进、快照有关的职责独立出来，
不读取任何任务角色，也不构建控制器表或动作映射。创建会话所需的完整环境配置由调用方
（配置层）提供，本模块原样交给 ``og.Environment``；所有 OmniGibson / torch 依赖只在函数
内部导入，保证离线测试与 ``--help`` 不会加载仿真后端。
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator


@dataclass
class SimulationSession:
    """一次 OmniGibson 会话持有的重量级句柄。

    ``og`` 是 omnigibson 模块，``env`` 是 ``og.Environment`` 实例，``robot`` 是环境中第一
    个机器人，``torch`` 是惰性导入的 torch 模块，``config`` 是创建环境时传入的配置。
    本类只是句柄容器，不在构造时创建任何资源，资源由 ``create_omnigibson_session`` 建立。
    """

    og: Any
    env: Any
    robot: Any
    torch: Any
    config: dict


def create_omnigibson_session(config: dict) -> SimulationSession:
    """按给定配置创建一个只含已声明机器人与环境的 OmniGibson 会话。

    输入: config: 直接传给 ``og.Environment`` 的完整环境配置字典。
    输出: 返回持有 og/env/robot/torch 的 ``SimulationSession``。
    失败行为: OmniGibson 导入失败或 ``Environment`` 构造失败时异常原样抛出，不吞掉错误。
    """
    import omnigibson as og
    from omnigibson.macros import gm

    gm.USE_GPU_DYNAMICS = False
    torch = __import__("torch")
    env = og.Environment(configs=config)
    robot = env.scene.robots[0]
    return SimulationSession(og=og, env=env, robot=robot, torch=torch, config=config)


def step_environment_action(session: SimulationSession, action: Any, n_steps: int = 1) -> None:
    """把一个动作送入环境并推进若干个控制周期。

    输入:
      · session: 已创建的会话。
      · action: 形如机器人 action_dim 的一维数组或张量，按 float32 送入环境。
      · n_steps: 重复步数，必须为正整数。
    输出: 返回 ``(terminated, truncated)`` 两个布尔值；任一步为真即提前结束。
    失败行为: n_steps 小于 1、动作维度不符或环境.step 抛错时异常原样抛出。
    """
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    tensor = session.torch.tensor(
        __import__("numpy").asarray(action, dtype="float32") if not hasattr(action, "dtype") else action,
        dtype=session.torch.float32,
    )
    terminated = truncated = False
    for _ in range(n_steps):
        result = session.env.step(tensor)
        if len(result) >= 5:
            terminated = bool(__import__("numpy").asarray(result[2]).any())
            truncated = bool(__import__("numpy").asarray(result[3]).any())
        elif len(result) >= 4:
            terminated = bool(__import__("numpy").asarray(result[2]).any())
    return terminated, truncated


def capture_simulation_snapshot(session: SimulationSession, serialized: bool = True) -> Any:
    """导出当前仿真的完整快照，供之后精确恢复。

    输入:
      · session: 已创建的会话。
      · serialized: 是否导出为可存档的一维序列化数组，与旧 ``dump_state(serialized=True)`` 一致。
    输出: 返回 OG 后端的状态对象（serialized 时为一维张量）。
    失败行为: 后端不支持快照导出时异常原样抛出，不返回空状态冒充成功。
    """
    return session.og.sim.dump_state(serialized=serialized)


def restore_simulation_snapshot(session: SimulationSession, state: Any, serialized: bool = True) -> None:
    """把一个快照状态写回当前仿真。

    输入:
      · session: 已创建的会话。
      · state: ``capture_simulation_snapshot`` 得到的状态或等价的一维数组。
      · serialized: 与导出时一致，必须为 True 才按序列化数组加载。
    失败行为: state 维度与后端不匹配或加载失败时异常原样抛出。
    """
    tensor = state
    if not hasattr(state, "dtype") or not hasattr(state, "to"):
        tensor = session.torch.tensor(
            __import__("numpy").asarray(state, dtype="float32"), dtype=session.torch.float32
        )
    session.og.sim.load_state(tensor, serialized=serialized)


def flush_render_pipeline(og: Any, *, passes: int = 2) -> int:
    """恢复仿真状态后冲刷一次渲染管线，让摄像头不再拿到上一条轨迹的残帧。

    输入:
      · og: 已启动的 OmniGibson 模块（``og.sim`` 提供 ``render``）。
      · passes: 冲刷次数，0 或负数时不做任何事。
    输出: 实际调用 ``render`` 的次数；后端没有渲染接口时返回 0。
    失败行为: ``render`` 自身抛错时异常原样抛出，不静默跳过。
    """
    count = max(0, int(passes))
    if count == 0:
        return 0
    render = getattr(getattr(og, "sim", None), "render", None)
    if not callable(render):
        return 0
    for _ in range(count):
        render()
    return count


def _call_shutdown_without_zero_exit(og: Any) -> None:
    """异常退出时关闭仿真，并阻止 shutdown 把失败吞成零退出。

    算法与依据:
      · 远端 OmniGibson 无 Isaac app 时直接 ``exit(0)``；另有后端可能用
        ``os._exit(0)``。前者用 ``SystemExit`` 捕获，后者在调用期间临时替换
        ``os._exit``，把零码改写成 ``SystemExit(1)`` 后仍正常恢复原函数。
      · 仅用于异常分支；正常退出必须直接调用 ``og.shutdown()``，保留既有
        ``exit(0)`` 的零退出语义。
    输入: og: 提供 ``shutdown()`` 的对象。
    输出: shutdown 未触发零退出时返回。
    失败行为: shutdown 抛错时异常原样抛出；静默零退出改为 ``SystemExit(1)``。
    """
    original_os_exit = os._exit

    def guarded_os_exit(code: int) -> None:
        """拦截关闭期间的零码硬退出，非零码仍按原语义退出。"""
        if code in (None, 0):
            raise SystemExit(1)
        original_os_exit(code)

    os._exit = guarded_os_exit
    try:
        og.shutdown()
    except SystemExit as exc:
        if exc.code in (None, 0):
            raise SystemExit(1) from exc
        raise
    finally:
        os._exit = original_os_exit


@contextmanager
def safe_simulation_shutdown(og: Any) -> Iterator[None]:
    """把 ``og.shutdown()`` 包成异常安全的通用关闭上下文。

    算法与依据:
      · 远端 OmniGibson 的 ``shutdown()`` 在无 Isaac app 时会直接 ``exit(0)``，
        在 ``finally`` 中裸调会把 ``try`` 块的 traceback 与真实退出码一起吞掉；
        因此先记录 ``sys.exc_info()``，若当前上下文正在传播异常，就把完整
        traceback 刷到 stderr，并在关闭返回后以非零码强制退出。
      · 正常退出直接调用 ``og.shutdown()``，允许后端原有的 ``exit(0)`` 正常结束；
        只有上下文内正在传播异常时才拦截零退出，避免把 traceback 吞成成功。
      · 异常分支下 ``os._exit(0)`` 在调用期间被改写为 ``SystemExit(1)``，避免绕过 finally。
    输入: og: omnigibson 模块或提供 ``shutdown()`` 的等价对象。
    输出: 上下文管理器；退出时按正常/异常路径分别处理。
    失败行为: 正常路径下 shutdown 的零退出按原语义结束；异常路径下无论 shutdown
      自身是否抛错，都保证 traceback 已刷出且进程以非零码退出。
    """
    import sys
    import traceback

    try:
        yield
    except BaseException:
        traceback.print_exception(*sys.exc_info(), file=sys.stderr)
        sys.stderr.flush()
        try:
            _call_shutdown_without_zero_exit(og)
        except BaseException as shutdown_exc:  # noqa: BLE001 - 关闭失败也必须留下记录
            print(f"safe_simulation_shutdown: shutdown failed: {shutdown_exc!r}",
                  file=sys.stderr)
            sys.stderr.flush()
        os._exit(1)
    else:
        og.shutdown()


def close_simulation_session(session: SimulationSession) -> None:
    """关闭会话持有的 OmniGibson 仿真并释放后端资源。

    输入: session: 已创建的会话。
    失败行为: ``og.shutdown`` 抛错时异常原样抛出，不吞掉错误；
      正常 ``exit(0)`` 保留后端原有零退出语义。
    """
    session.og.shutdown()
