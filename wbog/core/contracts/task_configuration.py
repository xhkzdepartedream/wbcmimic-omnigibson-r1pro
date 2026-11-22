"""任务配置的公共视图与通用参数。

本模块声明"一个已校验的任务配置必须提供什么"：标识、角色资产描述、帧选择、初始化策略、任务专有参数、判据参数与回放参数。``config/task_manifest.py`` 负责从 YAML 构造满足本视图的 ``TaskManifest``；契约层不导入配置加载器，任务实现也不通过 ``getattr`` 猜字段，更不自行重读 YAML。

依赖方向：只依赖标准库与 ``contracts/scene_entities.py``。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol

from wbog.core.contracts.scene_entities import AssetDescription


@dataclass(frozen=True)
class FrameBindingSpec:
    """尚未绑定的帧选择。

    属性:
      · role: 角色名，必须能在 ``TaskManifestView.roles`` 中找到。
      · link_name: 该角色上的 link 名；None 表示对象根坐标系。

    配置里的 ``frame: root`` 与 ``frame: link`` 在加载时归一化为本类型；绑定后的实际坐标系由``TaskBindings.frames`` 表示，两者不是同一个东西。
    """

    role: str
    link_name: str | None = None


@dataclass(frozen=True)
class InitializationStrategySpec:
    """任务采用的初始化策略及其默认参数。

    属性:
      · strategy_id: 策略名，须在已实现策略表中。
      · parameters: 默认参数，包含稳定步数、关系策略与容差等；本类型不执行任何修改。

    每次运行可以用 ``InitializationRequest`` 覆盖其中的请求参数，共享 manifest 本身不被改写。
    """

    strategy_id: str
    parameters: Mapping[str, object] = field(default_factory=dict)


class TaskManifestView(Protocol):
    """已校验任务配置的公共视图。

    由 ``config/task_manifest.py::load_task_manifest`` 构造。接口层只依赖本视图，因此任务注册器与通用流程都不需要知道 YAML 结构。

    通用字段与任务专有字段分开放：活动手、推进关节、关闭谓词等只出现在 ``task_parameters``，通用 manifest 不强制每个任务都有这些概念。
    """

    task_id: str
    task_type: str
    artifact_layout_id: str
    roles: Mapping[str, AssetDescription]
    frames: Mapping[str, FrameBindingSpec]
    initialization: InitializationStrategySpec
    task_parameters: Mapping[str, object]
    acceptance_config: Mapping[str, object]
    replay_config: Mapping[str, object]
