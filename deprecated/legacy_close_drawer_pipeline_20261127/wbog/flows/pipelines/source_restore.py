"""源示范初态恢复：在已创建会话上恢复 TRO 状态与机器人，返回同一会话的有效接口。

工厂只建会话，本步骤负责恢复。TRO 路径由配置层按场景、活动与实例号解析后显式传入，
本模块不拼平台路径，也不读 ``env.task``。
"""
from __future__ import annotations

from typing import Any, Callable

from wbog.data.config.seed_manifest import resolve_tro_state_path
from wbog.flows.pipelines.runtime_factory import PipelineRuntime, ProductionRuntime


def restore_source_demonstration_initial_state(
    runtime: PipelineRuntime, seed: Any, source_state: Any, *,
    behavior_root: str | None = None,
    scene_access_factory: Callable[..., Any] | None = None,
    runtime_factory: Callable[..., Any] | None = None,
) -> PipelineRuntime:
    """在已创建会话上恢复源场景，返回持同一会话的新运行时。

    输入:
      · runtime: 工厂创建的运行时，``session`` 必须持有 ``env``。
      · seed: 种子清单，提供 ``instance_id``。
      · source_state: 61 维源状态，用于写受控关节与夹爪指关节。
      · behavior_root: BEHAVIOR 数据根；None 时从平台路径配置读取。
      · scene_access_factory / runtime_factory: 可选的注入实现，离线测试使用。
    输出: 返回 ``scene``／``robot`` 都指向恢复后对象的 ``ProductionRuntime``，会话不变。
    失败行为: TRO 文件缺失、恢复失败或会话缺 ``env`` 时异常原样抛出，不返回半恢复对象。
    """
    from wbog.runtime.sim.behavior_scene_restore import restore_behavior_source_scene

    session = getattr(runtime, "session", None)
    env = getattr(session, "env", None)
    if env is None:
        raise ValueError("源场景恢复需要工厂创建的会话，而不是空的 scene／robot")
    if behavior_root is None:
        from wbog.data.config.seed_manifest import load_platform_paths
        behavior_root = str(load_platform_paths()["behavior_root"])
    if hasattr(seed, "tro_state_path"):
        tro_path = seed.tro_state_path(behavior_root)
    else:  # lightweight fake seeds in offline tests
        tro_path = resolve_tro_state_path(behavior_root, getattr(seed, "instance_id", 188))
    scene, robot, _tro = restore_behavior_source_scene(
        env, source_state, str(tro_path),
        instance_id=getattr(seed, "instance_id", 188),
        scene_access_factory=scene_access_factory,
        runtime_factory=runtime_factory,
    )
    # 恢复步骤新建了机器人运行时；把工厂已解析的 yaml 段带过去，底盘限位才不会退回求解器上限。
    if getattr(robot, "robot_spec", None) is None:
        robot.robot_spec = getattr(getattr(runtime, "robot", None), "robot_spec", None)
    return ProductionRuntime(scene=scene, robot=robot, session=session)
