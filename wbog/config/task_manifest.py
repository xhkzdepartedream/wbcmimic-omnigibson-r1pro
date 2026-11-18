"""任务清单加载与校验（仅公共结构，不判定具体策略是否受支持）。

本模块从 YAML 构造满足 ``contracts.task_configuration.TaskManifestView`` 的
``TaskManifest``。它保证 yaml 里的 ``roles``（含 ``source`` / ``selector`` /
``native_object_config``）、``frames``（含 ``frame: root|link`` 归一化）、
``task_parameters``、``initialization``、``acceptance_config``、``replay_config``
原样带出，不丢字段、不改名、不填默认值冒充。

校验只覆盖公共结构：缺字段、角色引用不存在的帧、未支持来源，以及
``initialization.strategy_id`` 为非空字符串、``initialization.parameters`` 为映射。
本加载器不查询全局策略白名单，也不判断某个策略是否被当前实现支持——假任务可以带
自己的策略名。具体策略与其参数是否受支持，由 ``tasks/task_registry.py`` 装配阶段
（``load_task_components`` 之后的纯配置校验）负责；未实现的策略必须在任何场景修改
之前抛 ``UnsupportedInitializationStrategy``。``native_object_config`` 保持
``Mapping[str, object] | None`` 完整透传，本模块不复制 OmniGibson schema。
加载器不创建环境、不导入具体任务或仿真依赖。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from wbog.contracts.scene_entities import ASSET_SOURCES, AssetDescription
from wbog.contracts.task_configuration import (
    FrameBindingSpec,
    InitializationStrategySpec,
)

#: 九字段视图里除装配对象外的纯量/映射字段。
_SCALAR_FIELDS = ("task_id", "task_type", "artifact_layout_id")
_MAPPING_FIELDS = ("task_parameters", "acceptance_config", "replay_config")


class TaskManifestError(ValueError):
    """任务清单缺字段、引用无效、来源不支持或初始化结构非法时抛出。

    本错误只表示公共结构不合法；策略名是否受具体任务支持不在本模块判定。
    """


@dataclass(frozen=True)
class TaskManifest:
    """已校验的任务配置视图，满足 ``TaskManifestView`` 九字段。

    属性:
      · task_id: 任务标识。
      · task_type: 任务类型标识。
      · artifact_layout_id: 存档布局标识。
      · roles: 角色名到资产描述的映射。
      · frames: 帧名到帧选择的映射。
      · initialization: 初始化策略与默认参数。
      · task_parameters: 任务专有参数。
      · acceptance_config: 判据参数。
      · replay_config: 回放参数。

    所有映射字段都是 yaml 内容的逐字段拷贝，不改名、不填默认。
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


def _require_mapping(value: object, field_name: str) -> dict[str, Any]:
    """要求字段为映射并返回普通字典。

    输入:
      · value: 待校验字段值。
      · field_name: 字段名，用于错误信息。
    输出:
      · 返回字段值的字典拷贝。
    失败行为:
      · value 不是映射时抛 ``TaskManifestError``。
    """
    if not isinstance(value, Mapping):
        raise TaskManifestError(f"字段 {field_name} 必须是映射")
    return dict(value)


def _require_scalar(data: Mapping[str, Any], field_name: str) -> str:
    """要求字段存在且为非空字符串。

    输入:
      · data: 任务清单顶层映射。
      · field_name: 字段名。
    输出:
      · 返回字段字符串值。
    失败行为:
      · 字段缺失或不是非空字符串时抛 ``TaskManifestError``。
    """
    if field_name not in data or not isinstance(data[field_name], str) or not data[field_name]:
        raise TaskManifestError(f"缺少必需字段: {field_name}")
    return str(data[field_name])


def _parse_roles(raw_roles: Mapping[str, Any]) -> dict[str, AssetDescription]:
    """把 yaml 的 roles 映射装配成 ``AssetDescription`` 映射。

    ``behavior_scope`` 角色在 yaml 里可写 ``scope_key``，加载时归一化为契约的
    ``selector``；其余来源写 ``selector``。``native_object_config`` 完整透传。

    输入:
      · raw_roles: yaml 中 roles 字段的映射。
    输出:
      · 返回角色名到 ``AssetDescription`` 的字典，``native_object_config`` 保持
        ``Mapping[str, object] | None`` 完整透传。
    失败行为:
      · 角色缺 ``source``、缺 ``selector``/``scope_key``、``source`` 未支持或
        ``native_object_config`` 不是映射/None 时抛 ``TaskManifestError``。
    """
    roles: dict[str, AssetDescription] = {}
    for role_name, raw in raw_roles.items():
        if not isinstance(role_name, str) or not isinstance(raw, Mapping):
            raise TaskManifestError(f"角色定义必须是映射: {role_name}")
        if "source" not in raw:
            raise TaskManifestError(f"角色 {role_name} 缺少 source")
        source = raw["source"]
        if source not in ASSET_SOURCES:
            raise TaskManifestError(f"未支持来源: {source}")
        if "selector" in raw:
            selector = raw["selector"]
        elif "scope_key" in raw:
            selector = raw["scope_key"]
        else:
            raise TaskManifestError(f"角色 {role_name} 缺少 selector 或 scope_key")
        if not isinstance(selector, str) or not selector:
            raise TaskManifestError(f"角色 {role_name} 的选择键必须是非空字符串")
        native = raw.get("native_object_config")
        if native is not None and not isinstance(native, Mapping):
            raise TaskManifestError(f"角色 {role_name} 的 native_object_config 必须是映射")
        roles[role_name] = AssetDescription(
            source=str(source),
            selector=selector,
            native_object_config=None if native is None else dict(native),
        )
    return roles


def _parse_frames(
    raw_frames: Mapping[str, Any], role_names: set[str]
) -> dict[str, FrameBindingSpec]:
    """把 yaml 的 frames 映射装配成 ``FrameBindingSpec`` 并校验角色引用。

    输入:
      · raw_frames: yaml 中 frames 字段的映射。
      · role_names: 已解析角色名集合。
    输出:
      · 返回帧名到 ``FrameBindingSpec`` 的字典；``frame: root|link`` 归一化到
        ``link_name=None`` 或具体 link 名。
    失败行为:
      · 帧条目缺 ``role``、``role`` 未定义、``frame`` 取值非法或 link 名缺失时抛
        ``TaskManifestError``。
    """
    frames: dict[str, FrameBindingSpec] = {}
    for frame_name, raw in raw_frames.items():
        if not isinstance(frame_name, str) or not isinstance(raw, Mapping):
            raise TaskManifestError(f"帧定义必须是映射: {frame_name}")
        if "role" not in raw:
            raise TaskManifestError(f"帧 {frame_name} 缺少 role")
        role = raw["role"]
        if role not in role_names:
            raise TaskManifestError(f"帧 {frame_name} 引用了不存在的角色: {role}")
        frame_kind = raw.get("frame", "root")
        if frame_kind == "root":
            link_name = None
        elif frame_kind == "link":
            link_name = raw.get("link_name", raw.get("link"))
            if not isinstance(link_name, str) or not link_name:
                raise TaskManifestError(f"帧 {frame_name} 的 link 帧缺少 link_name")
        else:
            raise TaskManifestError(f"帧 {frame_name} 的 frame 取值非法: {frame_kind}")
        frames[frame_name] = FrameBindingSpec(role=str(role), link_name=link_name)
    return frames


def _parse_initialization(raw: Any) -> InitializationStrategySpec:
    """把 yaml 的 initialization 装配成 ``InitializationStrategySpec``（只校验结构）。

    通用加载器只要求 ``strategy_id`` 是非空字符串、``parameters`` 是映射；不查询全局
    白名单，也不判断策略是否受当前实现支持，假任务可携带自有策略名。具体策略与参数
    是否受支持由任务装配阶段负责，未实现策略须在改场景前抛
    ``UnsupportedInitializationStrategy``。

    输入:
      · raw: yaml 中 initialization 字段的值。
    输出:
      · 返回初始化策略与默认参数；默认参数映射完整透传。
    失败行为:
      · 字段不是映射、缺非空字符串 ``strategy_id`` 或 parameters 不是映射时抛
        ``TaskManifestError``。
    """
    if not isinstance(raw, Mapping):
        raise TaskManifestError("缺少必需字段: initialization")
    strategy_id = raw.get("strategy_id")
    if not isinstance(strategy_id, str) or not strategy_id:
        raise TaskManifestError("initialization.strategy_id 必须是非空字符串")
    parameters = raw.get("parameters", {})
    if not isinstance(parameters, Mapping):
        raise TaskManifestError("initialization.parameters 必须是映射")
    return InitializationStrategySpec(
        strategy_id=strategy_id, parameters=dict(parameters)
    )


def load_task_manifest(path: str | Path) -> TaskManifest:
    """从 YAML 构造并校验任务清单。

    输入:
      · path: 任务清单 YAML 文件路径。
    输出:
      · 返回满足 ``TaskManifestView`` 九字段的 ``TaskManifest``。
    失败行为:
      · 文件缺失/YAML 非法、缺字段、角色引用不存在的帧、未支持来源或初始化结构
        非法时抛 ``TaskManifestError``；策略是否受支持不在此判定。
    """
    yaml_path = Path(path).expanduser().resolve()
    if not yaml_path.is_file():
        raise TaskManifestError(f"任务清单不存在: {yaml_path}")
    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise TaskManifestError(f"任务清单 YAML 非法: {exc}") from exc
    if not isinstance(data, Mapping):
        raise TaskManifestError("任务清单顶层必须是映射")
    scalars = {name: _require_scalar(data, name) for name in _SCALAR_FIELDS}
    raw_roles = _require_mapping(data.get("roles"), "roles")
    raw_frames = _require_mapping(data.get("frames"), "frames")
    roles = _parse_roles(raw_roles)
    frames = _parse_frames(raw_frames, set(roles))
    initialization = _parse_initialization(data.get("initialization"))
    mappings = {
        name: dict(_require_mapping(data.get(name), name)) for name in _MAPPING_FIELDS
    }
    return TaskManifest(
        task_id=scalars["task_id"],
        task_type=scalars["task_type"],
        artifact_layout_id=scalars["artifact_layout_id"],
        roles=roles,
        frames=frames,
        initialization=initialization,
        task_parameters=mappings["task_parameters"],
        acceptance_config=mappings["acceptance_config"],
        replay_config=mappings["replay_config"],
    )
