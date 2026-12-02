"""L3 遥操作录制到 OmniGibson 环境的通用装配。

本模块只读录制文件里自带的环境声明（``attrs["scene_file"]`` 的内嵌 scene 序列化字典、
``attrs["config"]`` 的 scene/robots/objects/task 字段），把它们改写成可直接交给
``og.Environment`` 的配置。模块不关心具体任务实体名、控制器或动作语义，也不写入任何
约定好的场景路径：旧绝对路径只作为诊断信息回传，装配时一律用内嵌 scene 覆盖。

链路位置：``wbog.runtime.sim``（仿真运行时层），只依赖标准库与同目录的会话工具，
不导入 ``omnigibson``（场景整理全在本地做），也不反向导入 ``wbog.flows`` / ``scripts`` /
任何 ``wbog.tasks`` 模块。
"""
from __future__ import annotations

import copy
import importlib.util
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

SCENE_ATTR = "scene_file"
CONFIG_ATTR = "config"

# 整理内嵌 scene 前必须存在的顶层键。
_REQUIRED_SCENE_KEYS: tuple[str, ...] = ("metadata", "init_info", "objects_info", "state")


@dataclass(frozen=True)
class L3RecordingScene:
    """一段 L3 录制自带的环境声明与形状信息（只读快照）。

    属性:
      · recording_path: 录制 HDF5 绝对路径。
      · demo: 读取的演示组名（通常 ``demo_0``）。
      · frames / action_dim / state_dim: 动作与状态的逐帧形状。
      · state_size_values: 录制里出现过的全部 ``state_size`` 取值（升序去重）。
      · scene_model: 内嵌 scene 声明的场景模型名。
      · legacy_scene_file: 配置里记录的旧场景 JSON 绝对路径（仅诊断用，可能已不存在）。
      · robot_models: 配置声明的机器人 model 名元组。
      · scene_object_names / config_objects: 内嵌 scene 的物体名与配置自带物体名。
      · scene / config: 内嵌 scene 序列化字典与录制配置的深拷贝。
    """

    recording_path: str
    demo: str
    frames: int
    action_dim: int
    state_dim: int
    state_size_values: tuple[int, ...]
    scene_model: str
    legacy_scene_file: str | None
    robot_models: tuple[str, ...]
    scene_object_names: tuple[str, ...]
    config_objects: tuple[str, ...]
    scene: Mapping[str, Any]
    config: Mapping[str, Any]

    def summary(self) -> dict[str, Any]:
        """返回可 JSON 序列化的概要（不含 scene/config 全文）。

        输出: 含路径、形状、state_size 取值、场景模型与物体计数的字典。
        """
        return {
            "recording_path": self.recording_path,
            "demo": self.demo,
            "frames": self.frames,
            "action_dim": self.action_dim,
            "state_dim": self.state_dim,
            "state_size_values": list(self.state_size_values),
            "scene_model": self.scene_model,
            "legacy_scene_file": self.legacy_scene_file,
            "robot_models": list(self.robot_models),
            "scene_objects": len(self.scene_object_names),
            "config_objects": list(self.config_objects),
        }


def read_l3_recording_scene(recording_path: str, demo: str = "demo_0") -> L3RecordingScene:
    """从录制 HDF5 读出内嵌 scene 声明、录制配置与逐帧形状。

    算法与依据:
      · ``attrs["scene_file"]`` 是 InteractiveTraversableScene 的序列化字典，含 ``init_info``/``objects_info``/``state``；
      · ``attrs["config"]`` 是录制时的 env 配置，其中 ``scene.scene_file`` 往往指向录制机的旧绝对路径，不可直接复用。
    输入: recording_path: 录制 HDF5 路径；demo: 演示组名。
    输出: ``L3RecordingScene``，其中 ``scene``/``config`` 为深拷贝，后续改写不会污染原对象。
    失败行为: 文件或属性缺失、scene 属性不是映射、动作/状态不是二维数组时抛 ``ValueError``。
    """
    import h5py

    with h5py.File(recording_path, "r") as handle:
        # 录制结构为根组 ``data``：属性在 ``data.attrs``，演示组为 ``data/<demo>``。
        data_group = handle["data"] if "data" in handle else handle
        if demo not in data_group:
            raise ValueError(f"录制中缺少演示组 {demo!r}：{recording_path}")
        group = data_group[demo]
        for name in ("action", "state"):
            if name not in group:
                raise ValueError(f"演示组 {demo!r} 缺少数据集 {name!r}")
        action = group["action"]
        state = group["state"]
        if action.ndim != 2 or state.ndim != 2:
            raise ValueError(f"action/state 需为二维数组，收到 {action.shape} / {state.shape}")
        if SCENE_ATTR not in data_group.attrs:
            raise ValueError(f"录制缺少 attrs[{SCENE_ATTR!r}]，无法重建场景")
        if CONFIG_ATTR not in data_group.attrs:
            raise ValueError(f"录制缺少 attrs[{CONFIG_ATTR!r}]")
        scene = data_group.attrs[SCENE_ATTR]
        config = data_group.attrs[CONFIG_ATTR]
        state_size = (list(group["state_size"][:]) if "state_size" in group
                      else [int(state.shape[1])] * int(state.shape[0]))
        frames, action_dim, state_dim = int(action.shape[0]), int(action.shape[1]), int(state.shape[1])

    if isinstance(scene, (str, bytes)):
        scene = json.loads(scene)
    if isinstance(config, (str, bytes)):
        config = json.loads(config)
    if not isinstance(scene, Mapping) or not isinstance(config, Mapping):
        raise ValueError("内嵌 scene 与 config 必须是映射（序列化字典或其 JSON 文本）")
    init_info = scene.get("init_info", {})
    args = init_info.get("args", {}) if isinstance(init_info, Mapping) else {}
    objects_info = scene.get("objects_info", {})
    object_inits = objects_info.get("init_info", {}) if isinstance(objects_info, Mapping) else {}
    scene_cfg = config.get("scene", {}) if isinstance(config.get("scene"), Mapping) else {}
    robots = config.get("robots") or []
    robot_models = tuple(str(item.get("model") or item.get("type") or "")
                         for item in robots if isinstance(item, Mapping))
    raw_objects = config.get("objects") or {}
    if isinstance(raw_objects, Mapping):  # 真实录制里是 {物体名: 参数} 映射
        config_objects = tuple(sorted(str(name) for name in raw_objects))
    else:  # 某些导出写成 [{name, type, ...}, ...]
        config_objects = tuple(str(item.get("name", "")) for item in raw_objects
                               if isinstance(item, Mapping))
        config_objects = tuple(name for name in config_objects if name)
    legacy = scene_cfg.get("scene_file")
    return L3RecordingScene(
        recording_path=recording_path,
        demo=demo,
        frames=frames,
        action_dim=action_dim,
        state_dim=state_dim,
        state_size_values=tuple(sorted({int(value) for value in state_size})),
        scene_model=str(args.get("scene_model") or scene_cfg.get("scene_model") or ""),
        legacy_scene_file=(str(legacy) if isinstance(legacy, str) else None),
        robot_models=tuple(name for name in robot_models if name),
        scene_object_names=tuple(sorted(object_inits)) if isinstance(object_inits, Mapping) else (),
        config_objects=config_objects,
        scene=copy.deepcopy(scene),
        config=copy.deepcopy(config),
    )


_ROBOT_CLASS_MODULE_PREFIX = "omnigibson.robots"
_ROBOT_CLASS_NAME = "Robot"
DATASET_OBJECT_CLASS_MODULE = "omnigibson.objects.dataset_object"
DATASET_OBJECT_CLASS_NAME = "DatasetObject"


def _module_importable(module: str) -> bool:
    """判断模块是否能在当前解释器里被导入（不真的执行导入）。

    输入: module: 形如 ``mmb_sim.scenes.dishwasher`` 的点分模块名。
    输出: 可导入为 True；父包缺失或名字非法为 False。
    失败行为: 不抛异常，导入探测本身的异常一律视为不可导入。
    """
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def missing_object_classes(scene: Mapping[str, Any]) -> dict[str, str]:
    """列出内嵌 scene 里 class_module 在本机无法导入的物体。

    输入: 内嵌 scene 序列化字典。
    输出: ``{物体名: class_module}``，按物体名校验；全部可导入时为空字典。
    失败行为: 不抛异常；缺 ``objects_info`` 时返回空字典。
    """
    entries = (scene.get("objects_info") or {}).get("init_info") or {}
    missing: dict[str, str] = {}
    for name, entry in entries.items():
        module = str(entry.get("class_module") or "")
        if module and not _module_importable(module):
            missing[name] = module
    return missing


def _is_robot_entry(entry: Mapping[str, Any]) -> bool:
    """判断序列化 scene 里的物体条目是不是机器人。

    输入: ``objects_info.init_info`` 的单条物体声明。
    输出: 是否属于机器人（``class_module`` 落在 ``omnigibson.robots`` 下，或 ``class_name`` 为 ``Robot``）。
    失败行为: 不抛异常；缺键按非机器人处理。
    """
    class_module = str(entry.get("class_module") or "")
    class_name = str(entry.get("class_name") or "")
    return class_module.startswith(_ROBOT_CLASS_MODULE_PREFIX) or class_name == _ROBOT_CLASS_NAME


def _sanitize_scene_file(
    scene: Mapping[str, Any],
    *,
    include_robots: bool,
    substitute_missing_classes: bool = False,
) -> dict[str, Any]:
    """把录制自带的序列化 scene 整理成可安全重建的版本。

    算法与依据:
      · 语义等价于 ``omnigibson.utils.data_utils.merge_scene_files(scene, scene)`` 的单场景版本：
        保留 ``metadata``/``objects_info``，清空 ``init_info.args`` 的房间过滤参数，``state.pos/ori`` 归零；
      · 不复用 ``merge_scene_files`` 是因为它对「两侧同一物体」调用
        ``sanity_check_object_compatibility``，强制要求 ``args`` 里含 ``category``/``model``/``in_rooms``，
        而真实录制中 ``task_plate``、``r1pro`` 等条目缺这些键，自合并必然 ``KeyError``；
      · 机器人条目按 ``class_module``/``class_name`` 识别，并把 ``class_name`` 归一成 ``Robot``（OG 的约定）。
      · ``substitute_missing_classes=True`` 时，把本机无法导入的 ``class_module`` 换成
        ``omnigibson.objects.dataset_object.DatasetObject``（资产同名同 hash 时关节结构不变），
        默认关闭，保持「照录制原样重建」的语义。
    输入: 内嵌 scene 序列化字典；``include_robots`` 是否保留机器人；
      ``substitute_missing_classes`` 是否替换本机缺失的物体类。
    输出: 新的场景字典（入参不被修改）。
    失败行为: 缺 ``objects_info.init_info`` 时抛 ``ValueError``。
    """
    clean = copy.deepcopy(dict(scene))
    init_info = dict(clean.get("init_info") or {})
    args = dict(init_info.get("args") or {})
    args["load_room_types"] = None
    args["load_room_instances"] = None
    args["include_robots"] = bool(include_robots)
    init_info["args"] = args
    clean["init_info"] = init_info

    if substitute_missing_classes and not _module_importable(DATASET_OBJECT_CLASS_MODULE):
        raise ValueError(
            f"请求替换缺失的物体类，但回退目标 {DATASET_OBJECT_CLASS_MODULE} 在本机也不可导入"
        )
    objects_info = dict(clean.get("objects_info") or {})
    entries = dict(objects_info.get("init_info") or {})
    if not entries:
        raise ValueError("内嵌 scene 缺少 objects_info.init_info，无法重建环境")
    state = dict(clean.get("state") or {})
    registry = dict(state.get("registry") or {})
    object_registry = dict(registry.get("object_registry") or {})

    kept_entries: dict[str, Any] = {}
    kept_registry: dict[str, Any] = {}
    for name, entry in entries.items():
        is_robot = _is_robot_entry(entry)
        if is_robot and not include_robots:
            continue
        item = dict(entry)
        if is_robot:
            item["class_name"] = _ROBOT_CLASS_NAME
        elif substitute_missing_classes and not _module_importable(str(item.get("class_module") or "")):
            item["class_module"] = DATASET_OBJECT_CLASS_MODULE
            item["class_name"] = DATASET_OBJECT_CLASS_NAME
        kept_entries[name] = item
        if name in object_registry:
            kept_registry[name] = object_registry[name]

    clean["objects_info"] = {**objects_info, "init_info": kept_entries}
    clean["state"] = {
        "pos": [0.0, 0.0, 0.0],
        "ori": [0.0, 0.0, 0.0, 1.0],
        "registry": {
            "system_registry": dict(registry.get("system_registry") or {}),
            "object_registry": kept_registry,
        },
    }
    return clean


def build_l3_environment_config(
    recording: L3RecordingScene,
    *,
    keep_scene_robots: bool = True,
    camera_specs: Sequence[Mapping[str, Any]] | None = None,
    object_names: Sequence[str] | None = None,
    substitute_missing_classes: bool = False,
) -> dict[str, Any]:
    """把录制声明改写成可直接交给 ``og.Environment`` 的配置字典。

    算法与依据:
      · 内嵌 scene 经 ``_sanitize_scene_file`` 整理：保留全部物体，把 ``init_info.args`` 里的
        房间过滤参数清成 ``None``、``state.pos/ori`` 归零，机器人 ``class_name`` 归一成 ``Robot``；
      · ``keep_scene_robots=True`` 时把 scene 里的机器人一并载入（录制状态的维度按含机器人计），
        ``False`` 时改由 ``config["robots"]`` 创建机器人；
      · ``config["objects"]`` 置空，避免与内嵌 scene 已声明的同名物体重复创建；
      · 旧 ``scene.scene_file`` 绝对路径不再使用，只保留在 ``L3RecordingScene.legacy_scene_file`` 里供诊断。
    输入:
      · recording: ``read_l3_recording_scene`` 的结果。
      · keep_scene_robots: 是否使用内嵌 scene 自带的机器人。
      · camera_specs: 可选相机列表；``None`` 表示保持配置原样，空序列表示关闭相机
        （同时清空 ``env.external_sensors``）。
      · object_names: 可选，只保留这些物体名（用于轻量探针），``None`` 表示全部保留。
      · substitute_missing_classes: 是否把本机缺失的物体类换成 ``DatasetObject``（默认关）。
    输出: 新的环境配置字典（原 ``recording.config`` 不被修改），含 ``scene.scene_file`` 序列化字典。
    失败行为: 内嵌 scene 缺 ``metadata``/``init_info``/``objects_info``/``state`` 之一、
      物体筛选名不存在时抛 ``ValueError``。
    """
    missing_keys = [key for key in _REQUIRED_SCENE_KEYS if key not in recording.scene]
    if missing_keys:
        raise ValueError(f"内嵌 scene 缺少 {missing_keys}，无法重建环境")
    merged = _sanitize_scene_file(
        recording.scene,
        include_robots=keep_scene_robots,
        substitute_missing_classes=substitute_missing_classes,
    )
    if object_names is not None:
        known = set(merged.get("objects_info", {}).get("init_info", {}))
        missing = sorted(set(object_names) - known)
        if missing:
            raise ValueError(f"内嵌 scene 中不存在这些物体：{missing}")
        merged["objects_info"]["init_info"] = {
            name: info for name, info in merged["objects_info"]["init_info"].items()
            if name in set(object_names)
        }
        registry = merged.get("state", {}).get("registry", {}).get("object_registry", {})
        if isinstance(registry, dict):
            merged["state"]["registry"]["object_registry"] = {
                name: info for name, info in registry.items() if name in set(object_names)
            }
    config = copy.deepcopy(dict(recording.config))
    scene_cfg = dict(config.get("scene") or {})
    scene_cfg["scene_file"] = merged
    scene_cfg["scene_model"] = recording.scene_model
    config["scene"] = scene_cfg
    config["objects"] = []
    if not keep_scene_robots:
        config["robots"] = [dict(item) for item in config.get("robots") or []]
    if camera_specs is not None:
        config["camera_specs"] = [dict(item) for item in camera_specs]
        if not camera_specs:
            # 空序列即「完全关相机」：同时清掉配置里声明过的外部传感器，避免仍去建 RTX 传感器。
            env_cfg = dict(config.get("env") or {})
            env_cfg["external_sensors"] = []
            config["env"] = env_cfg
    return config


def create_l3_session(
    recording: L3RecordingScene,
    *,
    keep_scene_robots: bool = True,
    camera_specs: Sequence[Mapping[str, Any]] | None = None,
    object_names: Sequence[str] | None = None,
    substitute_missing_classes: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """按录制声明创建 OmniGibson 会话，并回传实际使用的配置。

    输入: 同 ``build_l3_environment_config``。
    输出: ``(SimulationSession, config)``；会话由调用方负责用 ``close_simulation_session`` 关闭。
    失败行为: 环境创建失败时异常原样抛出，不做降级重试。
    """
    from .omnigibson_session import create_omnigibson_session

    config = build_l3_environment_config(
        recording,
        keep_scene_robots=keep_scene_robots,
        camera_specs=camera_specs,
        object_names=object_names,
        substitute_missing_classes=substitute_missing_classes,
    )
    return create_omnigibson_session(config), config


__all__ = [
    "CONFIG_ATTR",
    "DATASET_OBJECT_CLASS_MODULE",
    "missing_object_classes",
    "L3RecordingScene",
    "SCENE_ATTR",
    "build_l3_environment_config",
    "create_l3_session",
    "read_l3_recording_scene",
]
