"""批量运行清单的加载与校验（一次冷启动跑多组口径）。

清单只描述“同一场景、同一 episode 下要多跑的几组参数”，不描述具体任务：
``groups`` 每组用 ``out`` 指定产物目录，其余键按需覆盖 ``defaults`` 中的同名键。
键分两类：``EXECUTION_OVERRIDE_KEYS`` 是跨任务通用的执行开关，``TASK_OVERRIDE_KEYS`` 是
任务自定义的候选与筛选键；调用方还能用 ``load_batch_manifest(..., extra_keys=(...))``
追加自己支持的键。相机与环境级参数属于环境构建期，不在清单内。
本模块只做结构校验，不读 HDF5、不创建环境、不导入仿真依赖。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

#: 任务自定义的覆盖键（候选选择与筛选口径，与通用执行开关分开维护）。
TASK_OVERRIDE_KEYS = ("candidates_json", "tags", "all", "skip_baseline")

#: 跨任务通用的执行覆盖键（执行策略与安全栈开关，与命令行同名转下划线）。
EXECUTION_OVERRIDE_KEYS = (
    "qp_config",
    "save_all_frames",
    "avoid_base_obstacles",
    "decouple_idle_arm",
    "avoid_arm_obstacles",
    "lift_clearance_z",
    "arm_obstacle_radius_scale",
    "gate_wait_steps",
    "safe_stack",
)

#: 组内允许出现的键；``defaults`` 只能用其中除 ``out`` 外的键。
GROUP_KEYS = ("out",) + EXECUTION_OVERRIDE_KEYS + TASK_OVERRIDE_KEYS
_BOOL_KEYS = ("all", "save_all_frames", "skip_baseline", "avoid_base_obstacles",
              "decouple_idle_arm", "avoid_arm_obstacles", "safe_stack")
_PATH_KEYS = ("qp_config", "candidates_json")
_FLOAT_KEYS = ("lift_clearance_z", "arm_obstacle_radius_scale")
_INT_KEYS = ("gate_wait_steps",)


class BatchManifestError(ValueError):
    """清单缺字段、键名未知或取值类型非法时抛出。"""


def normalize_tags(value: Any) -> str | None:
    """把清单里的 ``tags`` 折叠成任务侧可用的逗号串。

    背景: 清单是持久的机器可读格式，``tags`` 写成列表最自然；而任务命令行只接受逗号串，
    ``_load_candidates`` 原先直接 ``tags.split(",")``，遇到列表就在规划阶段崩掉。
    输入: value: ``None``、字符串、或字符串序列。
    输出: 逗号串；``None``/空序列/全空项时返回 ``None``。
    失败行为: 非字符串元素按 ``str()`` 处理，不抛异常。
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value
    items = [str(item).strip() for item in value if str(item).strip()]
    return ",".join(items) or None


@dataclass(frozen=True)
class BatchGroup:
    """一条批量运行条目：名称、产物目录与显式给出的覆盖项。"""

    name: str
    settings: Mapping[str, Any]

    @property
    def out(self) -> str:
        """返回该组的产物目录字符串。"""
        return str(self.settings["out"])

    def resolved(self, defaults: Mapping[str, Any]) -> dict[str, Any]:
        """把清单级默认值与本组显式设置合并成有效参数。

        输入: defaults: 清单 ``defaults`` 键值对。
        输出: 返回新字典；本组显式给出的键覆盖默认值，未出现的键沿用默认值。
        失败行为: 本方法不做校验，正常路径不抛异常。
        """
        merged = dict(defaults)
        merged.update(self.settings)
        return merged


@dataclass(frozen=True)
class BatchManifest:
    """一次批量运行的完整清单：全局默认值加有序组列表。"""

    groups: tuple[BatchGroup, ...]
    defaults: Mapping[str, Any]
    source: str

    def resolved(self, group: BatchGroup) -> dict[str, Any]:
        """返回指定组的有效参数（默认值加组覆盖）。"""
        return group.resolved(self.defaults)


def _require_bool(key: str, value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise BatchManifestError(f"{where}.{key} 必须是布尔值，实际为 {type(value).__name__}")
    return value


def _normalize(settings: Mapping[str, Any], where: str, *, allow_out: bool,
               allowed: frozenset[str] | set[str] = frozenset(GROUP_KEYS)) -> dict[str, Any]:
    unknown = sorted(set(settings) - set(allowed))
    if unknown:
        raise BatchManifestError(f"{where} 出现未支持的键: {', '.join(unknown)}")
    if not allow_out and "out" in settings:
        raise BatchManifestError(f"{where} 不允许设置 out（out 必须每组单独给出）")
    normalized: dict[str, Any] = {}
    for key, value in settings.items():
        if key in _BOOL_KEYS:
            normalized[key] = _require_bool(key, value, where)
        elif key == "tags":
            if not isinstance(value, (list, tuple)) or not value:
                raise BatchManifestError(f"{where}.tags 必须是非空字符串列表")
            # 命令行 ``--tags`` 是逗号串，清单里写成列表更可读，这里统一成命令行口径。
            normalized[key] = ",".join(str(item) for item in value)
        elif key in _PATH_KEYS or key == "out":
            if not isinstance(value, str) or not value.strip():
                raise BatchManifestError(f"{where}.{key} 必须是非空字符串")
            normalized[key] = value
        elif key in _FLOAT_KEYS:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise BatchManifestError(f"{where}.{key} 必须是数值，实际为 {type(value).__name__}")
            normalized[key] = float(value)
        elif key in _INT_KEYS:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise BatchManifestError(f"{where}.{key} 必须是非负整数")
            normalized[key] = int(value)
        else:
            # 调用方通过 extra_keys 追加的键没有类型约定，原样透传由任务层校验。
            normalized[key] = value
    if normalized.get("all") and normalized.get("tags"):
        raise BatchManifestError(f"{where} 不能同时给 all 与 tags")
    return normalized


def load_batch_manifest(path: str | Path, *,
                        extra_keys: Sequence[str] = ()) -> BatchManifest:
    """读取并校验 YAML 批量清单。

    输入: path: 清单文件路径（``.yaml``/``.yml``）；extra_keys: 任务层额外支持的覆盖键，
        追加在 ``GROUP_KEYS`` 之后原样透传（类型由任务层自行校验）。
    输出: 返回 ``BatchManifest``；``groups`` 顺序与文件一致。
    失败行为: 文件缺失、根节点非映射、``groups`` 为空、组名或 ``out`` 重复、
        出现未知键或类型非法时抛 ``BatchManifestError``。
    """
    import yaml

    allowed = frozenset(GROUP_KEYS) | frozenset(str(key) for key in extra_keys)
    location = Path(path)
    if not location.is_file():
        raise BatchManifestError(f"批量清单不存在: {location}")
    with open(location, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, Mapping):
        raise BatchManifestError(f"批量清单根节点必须是映射: {location}")
    unknown = sorted(set(raw) - {"defaults", "groups"})
    if unknown:
        raise BatchManifestError(f"批量清单出现未支持的顶层键: {', '.join(unknown)}")
    defaults_raw = raw.get("defaults") or {}
    if not isinstance(defaults_raw, Mapping):
        raise BatchManifestError("批量清单 defaults 必须是映射")
    defaults = _normalize(defaults_raw, "defaults", allow_out=False, allowed=allowed)
    groups_raw = raw.get("groups")
    if not isinstance(groups_raw, (list, tuple)) or not groups_raw:
        raise BatchManifestError("批量清单 groups 必须是非空列表")
    groups: list[BatchGroup] = []
    names: set[str] = set()
    outs: set[str] = set()
    for index, item in enumerate(groups_raw):
        where = f"groups[{index}]"
        if not isinstance(item, Mapping):
            raise BatchManifestError(f"{where} 必须是映射")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise BatchManifestError(f"{where}.name 必须是非空字符串")
        if name in names:
            raise BatchManifestError(f"{where}.name 重复: {name}")
        payload = {key: value for key, value in item.items() if key != "name"}
        if "out" not in payload:
            raise BatchManifestError(f"{where} 缺少 out")
        settings = _normalize(payload, f"{where}({name})", allow_out=True, allowed=allowed)
        if settings["out"] in outs:
            raise BatchManifestError(f"{where}.out 重复: {settings['out']}")
        names.add(name)
        outs.add(settings["out"])
        groups.append(BatchGroup(name=name, settings=settings))
    return BatchManifest(groups=tuple(groups), defaults=defaults, source=str(location))
