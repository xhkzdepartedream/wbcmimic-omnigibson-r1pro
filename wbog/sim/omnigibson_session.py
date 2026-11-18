"""OmniGibson 会话生命周期：创建、步进、快照读写与关闭。

本模块把 ``simulation_base.py::Sim`` 中与环境创建、关闭、步进、快照有关的职责独立出来，
不读取任何任务角色，也不构建控制器表或动作映射。创建会话所需的完整环境配置由调用方
（配置层）提供，本模块原样交给 ``og.Environment``；所有 OmniGibson / torch 依赖只在函数
内部导入，保证离线测试与 ``--help`` 不会加载仿真后端。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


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

    输入:
      · config: 直接传给 ``og.Environment`` 的完整环境配置字典。
    输出:
      · 返回持有 og/env/robot/torch 的 ``SimulationSession``。
    失败行为:
      · OmniGibson 导入失败或 ``Environment`` 构造失败时异常原样抛出，不吞掉错误。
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
    输出:
      · 返回 ``(terminated, truncated)`` 两个布尔值；任一步为真即提前结束。
    失败行为:
      · n_steps 小于 1、动作维度不符或环境.step 抛错时异常原样抛出。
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
    输出:
      · 返回 OG 后端的状态对象（serialized 时为一维张量）。
    失败行为:
      · 后端不支持快照导出时异常原样抛出，不返回空状态冒充成功。
    """
    return session.og.sim.dump_state(serialized=serialized)


def restore_simulation_snapshot(session: SimulationSession, state: Any, serialized: bool = True) -> None:
    """把一个快照状态写回当前仿真。

    输入:
      · session: 已创建的会话。
      · state: ``capture_simulation_snapshot`` 得到的状态或等价的一维数组。
      · serialized: 与导出时一致，必须为 True 才按序列化数组加载。
    输出:
      · 无返回值，直接恢复会话所属仿真的状态。
    失败行为:
      · state 维度与后端不匹配或加载失败时异常原样抛出。
    """
    tensor = state
    if not hasattr(state, "dtype") or not hasattr(state, "to"):
        tensor = session.torch.tensor(
            __import__("numpy").asarray(state, dtype="float32"), dtype=session.torch.float32
        )
    session.og.sim.load_state(tensor, serialized=serialized)


def close_simulation_session(session: SimulationSession) -> None:
    """关闭会话持有的 OmniGibson 仿真并释放后端资源。

    输入:
      · session: 已创建的会话。
    输出:
      · 无返回值；关闭后不应再使用该会话的句柄。
    失败行为:
      · ``og.shutdown`` 抛错时异常原样抛出，不吞掉错误。
    """
    session.og.shutdown()
