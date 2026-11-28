"""运行时工厂协议与生产实现：把配置转换成一次运行持有的场景／机器人／会话。

工厂只创建会话与接口，不接收源状态或 TRO 路径，也不返回 ``scene``／``robot`` 为空的成功
对象。源场景恢复是独立步骤，见 ``wbog.flows.pipelines.source_restore``。本模块不含 ``argparse``，
不读取任务角色，也不执行业务步骤。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence

from wbog.core.contracts.scene_entities import AssetDescription


class PipelineRuntime(Protocol):
    """一次流程运行持有的场景、机器人与会话句柄。

    属性:
      · scene: 实现 ``SceneAccess`` 的场景接口。
      · robot: 提供 ``read`` / ``act`` / ``relative_eef`` 的机器人运行时。
      · session: 会话句柄，流程结束时交给 ``close_simulation_session``。
    """

    scene: Any
    robot: Any
    session: Any


RuntimeFactory = Callable[..., PipelineRuntime]


@dataclass(frozen=True)
class ProductionRuntime:
    """生产运行时的三元组容器。

    输入:
      · scene: 已创建的场景接口。
      · robot: 已创建的机器人运行时。
      · session: 已创建的 OG 会话。
    输出: 返回持有三个句柄的不可变容器。
    失败行为: 本类型不做 I/O，正常构造不抛异常。
    """

    scene: Any
    robot: Any
    session: Any


def merge_external_assets(environment_config: Mapping[str, Any],
                          asset_descriptions: Sequence[AssetDescription]) -> dict[str, Any]:
    """把外部资产描述并入环境配置，返回新字典。

    输入:
      · environment_config: 配置层给出的完整环境配置，不就地修改。
      · asset_descriptions: 任务角色声明的资产描述序列。
    输出: 返回合并后的新配置；``external_asset`` 条目按原生对象配置追加到 ``objects``。
    失败行为:
      · 外部资产缺 ``native_object_config`` 时抛 ``ValueError``；原配置含同名对象时保留原条目。
    """
    merged = dict(environment_config)
    objects = list(merged.get("objects") or [])
    existing = {
        entry.get("name") for entry in objects
        if isinstance(entry, Mapping) and entry.get("name")
    }
    for description in asset_descriptions or ():
        if getattr(description, "source", None) != "external_asset":
            continue
        selector = getattr(description, "selector", None)
        native = getattr(description, "native_object_config", None)
        if not selector:
            raise ValueError("外部资产描述缺少 selector")
        if not isinstance(native, Mapping):
            raise ValueError(f"外部资产 {selector} 缺少完整原生对象配置")
        if selector in existing:
            continue
        entry = dict(native)
        entry.setdefault("name", selector)
        objects.append(entry)
        existing.add(selector)
    if objects:
        merged["objects"] = objects
    return merged


def create_production_runtime(*, environment_config: Mapping[str, Any],
                              asset_descriptions: Sequence[AssetDescription] = ()):
    """创建生产运行时：只建会话与接口，不恢复源场景。

    输入:
      · environment_config: 配置层给出的完整环境配置。
      · asset_descriptions: 任务角色声明的资产描述；外部资产在创建环境前并入配置。
    输出: 返回 ``scene``／``robot``／``session`` 三者都有效的 ``ProductionRuntime``。
    失败行为: 会话或接口构造失败时先关闭已创建的会话再抛出，不返回半成品。
    """
    from wbog.runtime.sim.omnigibson_scene_access import OmniGibsonSceneAccess
    from wbog.runtime.sim.omnigibson_session import close_simulation_session, create_omnigibson_session
    from wbog.runtime.sim.r1pro_robot_runtime import R1ProRobotRuntime

    config = merge_external_assets(environment_config, asset_descriptions)
    session = create_omnigibson_session(config)
    try:
        scene = OmniGibsonSceneAccess(env=session.env, og=session.og, torch=session.torch)
        robots_spec = (config.get("robots") or [{}])
        robot = R1ProRobotRuntime(
            session.og, session.env, session.robot, session.torch,
            robot_spec=robots_spec[0] if robots_spec else None,
        )
    except BaseException:
        close_simulation_session(session)
        raise
    return ProductionRuntime(scene=scene, robot=robot, session=session)


def close_pipeline_runtime(runtime) -> None:
    """关闭一次运行持有的会话，兼容测试假会话的 ``close`` 方法。

    输入: runtime: 带 ``session`` 属性的运行对象；``session`` 可为会话或替身。
    失败行为: 关闭过程抛出的异常向上传播。
    """
    from wbog.runtime.sim.omnigibson_session import close_simulation_session

    session = getattr(runtime, "session", runtime)
    close = getattr(session, "close", None)
    if callable(close):
        close()
    else:
        close_simulation_session(session)
