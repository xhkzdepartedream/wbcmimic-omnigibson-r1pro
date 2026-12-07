"""速度 QP 的 YAML 配置加载器：统一预设、白名单覆盖与冻结自由度解析。

链路位置：本模块位于 `wbog.data.config` 数据配置层，只依赖 `yaml` 与 `wbog.core.control.qp_config`，不导入求解器后端或仿真引擎。
配置优先级：`WholeBodyQpConfig` 默认值 < 预设（YAML `preset` 或显式 `qp_preset`） < YAML 覆盖字段 < 显式 CLI 覆盖字段；任何未知键在加载阶段立即报错。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from wbog.core.control.qp_config import (
    QP_OVERRIDE_ALIASES,
    WholeBodyQpConfig,
    apply_qp_overrides,
    normalize_qp_override_keys,
    resolve_qp_preset,
)

_META_KEYS = frozenset({"preset", "overrides", "frozen", "description"})
_QP_FIELD_NAMES = frozenset(item.name for item in fields(WholeBodyQpConfig))
#: 顶层允许直接书写的键：正式字段名与兼容别名（如 `base_yaw_multiplier`）。
_ALLOWED_TOP_KEYS = _QP_FIELD_NAMES | frozenset(QP_OVERRIDE_ALIASES)


@dataclass(frozen=True)
class QpConfigBundle:
    """一次速度 QP 配置解析后的完整快照（含生效配置、冻结列与显式差异）。

    属性:
      · config: 最终生效的 `WholeBodyQpConfig`。
      · preset: 生效预设名（未用预设时为 `None`）。
      · frozen: 冻结为零速度的列索引元组（升序去重，范围 0..20）。
      · overrides: 相对基础预设/默认叠加的覆盖键值映射（用于产物留档与复现）。
      · source_path: 加载来源 YAML 的绝对路径，未用 YAML 时为 `None`。
    """

    config: WholeBodyQpConfig
    preset: str | None = None
    frozen: tuple[int, ...] = ()
    overrides: Mapping[str, Any] = None  # type: ignore[assignment]
    source_path: str | None = None

    def __post_init__(self) -> None:
        """确保 `overrides` 始终为普通字典，便于 JSON 序列化。"""
        if self.overrides is None:
            object.__setattr__(self, "overrides", {})


def _parse_frozen_columns(raw: Any) -> tuple[int, ...]:
    """校验并归一化 `frozen` 关节列索引列表。

    输入: raw: YAML 或调用方传入的序列（允许 `None`）。
    输出: 升序去重的整数元组，元素均满足 `0 <= col < 21`。
    失败行为: 非序列、含布尔/非整数或越界列号时抛 `ValueError`。
    """
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"frozen must be a sequence of column indices, got {type(raw).__name__}")
    cols: set[int] = set()
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"frozen entries must be integers in 0..20, got {item!r}")
        if not 0 <= item < 21:
            raise ValueError(f"frozen column index out of range 0..20: {item}")
        cols.add(item)
    return tuple(sorted(cols))


def _extract_yaml_fields(data: Mapping[str, Any]) -> tuple[str | None, dict[str, Any], tuple[int, ...]]:
    """从已解析的 YAML 字典拆分出 `(preset, overrides, frozen)`。

    算法与依据:
      · 支持显式 `overrides:` 子块，也支持把合法 `WholeBodyQpConfig` 字段（含 `base_yaw_multiplier` 等兼容别名）直接写在顶层，两种写法并存时禁止同键重复。
      · 顶层出现既非元字段（`preset`/`overrides`/`frozen`/`description`）也非合法 QP 字段/别名的键时立即报错。
      · 合并后的覆盖映射统一经 `normalize_qp_override_keys` 把别名规整为正式字段名，下游只见正式名。
    输入: data: `yaml.safe_load` 得到的映射。
    输出: `(preset, overrides, frozen)` 三元组，`overrides` 键名为正式字段名。
    失败行为: 结构非映射、重复定义同一字段、含未知键或同一字段同时以别名与正式名给出时抛 `ValueError`。
    """
    if not isinstance(data, Mapping) or not data:
        raise ValueError("QP YAML config must be a non-empty mapping")
    preset_raw = data.get("preset")
    if preset_raw is not None and (not isinstance(preset_raw, str) or not preset_raw.strip()):
        raise ValueError(f"preset must be a non-empty string or null, got {preset_raw!r}")
    preset = None if preset_raw is None else preset_raw.strip()
    frozen = _parse_frozen_columns(data.get("frozen"))

    overrides_block = data.get("overrides")
    if overrides_block is None:
        overrides: dict[str, Any] = {}
    elif isinstance(overrides_block, Mapping):
        overrides = dict(overrides_block)
    else:
        raise ValueError(f"overrides must be a mapping, got {type(overrides_block).__name__}")

    top_overrides: dict[str, Any] = {}
    unknown_keys: list[str] = []
    for key, value in data.items():
        if key in _META_KEYS:
            continue
        if key in _ALLOWED_TOP_KEYS:
            if key in overrides:
                raise ValueError(f"Duplicate QP field defined both at top-level and in overrides: {key!r}")
            top_overrides[key] = value
        else:
            unknown_keys.append(str(key))
    if unknown_keys:
        raise ValueError(f"Unknown keys in QP YAML config: {sorted(unknown_keys)}")
    merged_overrides = {**top_overrides, **overrides}
    normalized = normalize_qp_override_keys(merged_overrides)
    return preset, normalized, frozen


def load_qp_config_yaml(path: str | Path) -> QpConfigBundle:
    """从 YAML 文件加载并校验速度 QP 配置包。

    输入: path: YAML 文件路径。
    输出: 校验通过的 `QpConfigBundle`。
    失败行为: 文件不存在、YAML 解析失败、或字段校验不通过时抛 `FileNotFoundError` / `ValueError`。
    """
    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"QP config YAML not found: {yaml_path}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    preset, overrides, frozen = _extract_yaml_fields(raw)
    base = resolve_qp_preset(preset) if preset else WholeBodyQpConfig()
    config = apply_qp_overrides(base, overrides)
    return QpConfigBundle(
        config=config,
        preset=preset,
        frozen=frozen,
        overrides=overrides,
        source_path=str(yaml_path.resolve()),
    )


def resolve_qp_config_bundle(
    *,
    qp_config_path: str | Path | None = None,
    qp_preset: str | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
    frozen: Sequence[int] | None = None,
) -> QpConfigBundle:
    """按固定优先级合并预设、YAML 与显式 CLI 覆盖，返回最终配置包。

    优先级（由低到高）：
      1. `WholeBodyQpConfig()` 默认值；
      2. 预设（若显式传入 `qp_preset` 则优先，否则取 YAML 的 `preset`）；
      3. `--qp-config` YAML 中的覆盖项与 `frozen`；
      4. `cli_overrides` 与显式 `frozen`（显式覆盖同名字段，`solver` 子映射做浅合并）。
    输入: 均为可选关键字参数。
    输出: 校验通过的 `QpConfigBundle`。
    失败行为: 预设名非法、YAML 无效或任意覆盖字段非法时抛 `ValueError` / `FileNotFoundError`。
    """
    yaml_preset: str | None = None
    yaml_overrides: dict[str, Any] = {}
    yaml_frozen: tuple[int, ...] = ()
    source_path: str | None = None
    if qp_config_path is not None:
        loaded = load_qp_config_yaml(qp_config_path)
        yaml_preset = loaded.preset
        yaml_overrides = dict(loaded.overrides)
        yaml_frozen = loaded.frozen
        source_path = loaded.source_path

    effective_preset = qp_preset if qp_preset is not None else yaml_preset
    base = resolve_qp_preset(effective_preset) if effective_preset else WholeBodyQpConfig()
    merged = dict(yaml_overrides)
    if cli_overrides:
        for key, value in cli_overrides.items():
            if value is None:
                continue
            if key == "solver" and isinstance(value, Mapping) and isinstance(merged.get("solver"), Mapping):
                merged["solver"] = {**dict(merged["solver"]), **dict(value)}
            else:
                merged[key] = value
    config = apply_qp_overrides(base, merged)
    effective_frozen = yaml_frozen if frozen is None else _parse_frozen_columns(frozen)
    return QpConfigBundle(
        config=config,
        preset=effective_preset,
        frozen=effective_frozen,
        overrides=merged,
        source_path=source_path,
    )


def qp_bundle_snapshot(bundle: QpConfigBundle) -> dict[str, Any]:
    """把配置包序列化为可写入 run 目录的 JSON 快照字典。

    输入: bundle: `QpConfigBundle`。
    输出: 含完整 `asdict(bundle.config)`、以及 `preset`/`frozen`/`overrides`/`source_path` 的字典。
    """
    snapshot = asdict(bundle.config)
    snapshot.update({
        "preset": bundle.preset,
        "frozen": list(bundle.frozen),
        "overrides": dict(bundle.overrides),
        "source_path": bundle.source_path,
    })
    return snapshot


def build_qp_bundle(
    control_dt: float = 1.0 / 30.0,
    *,
    qp_config_path: str | None = None,
    qp_preset: str | None = None,
    qp_overrides: Mapping[str, Any] | None = None,
    frozen: Sequence[int] | None = None,
    cap_base_linear: float | None = None,
    base_weight: float | None = None,
    base_weight_cap: float | None = None,
    waist_weight: float | None = None,
    manipulability_weight: float | None = None,
    qp_backend: str | None = None,
    track_left: bool = True,
    track_right: bool = True,
    lock_base: bool = False,
) -> QpConfigBundle:
    """按固定优先级构造速度 QP 配置包（含生效配置、冻结列与显式差异快照）。

    优先级（由低到高）:
      1. ``WholeBodyQpConfig()`` 默认值；
      2. 预设（显式 ``qp_preset`` 优先于 YAML 的 ``preset``）；
      3. ``--qp-config`` YAML 中的覆盖字段与 ``frozen``；
      4. 显式 CLI/函数参数覆盖（未给预设且未给 YAML 时，沿用旧 PnP 历史回落值 0.35 / 0.01 / 1000 / 1.0 / osqp）。
    输入: control_dt 为控制周期；其余均为可选覆盖项。
    输出: 校验通过的 ``QpConfigBundle``。
    失败行为: YAML 非法、预设未知或任一字段值非法时抛 ``ValueError`` / ``FileNotFoundError``。
    """
    legacy = qp_preset is None and qp_config_path is None and not qp_overrides
    cli_map: dict[str, Any] = dict(qp_overrides or {})
    resolved_cli = {
        "cap_base_linear": 0.35 if (legacy and cap_base_linear is None) else cap_base_linear,
        "y_weight": 0.01 if (legacy and base_weight is None) else base_weight,
        "base_weight_cap": 1000.0 if (legacy and base_weight_cap is None) else base_weight_cap,
        "manipulability_weight": (1.0 if (legacy and manipulability_weight is None)
                                  else manipulability_weight),
        "waist_weight": waist_weight,
    }
    for key, value in resolved_cli.items():
        if value is not None:
            cli_map[key] = value
    cli_map.update({
        "dt": float(control_dt),
        "track_left": bool(track_left),
        "track_right": bool(track_right),
        "lock_base": bool(lock_base),
    })
    backend = "osqp" if (legacy and qp_backend is None) else qp_backend
    if backend is not None:
        solver_override = dict(cli_map.get("solver") or {})
        solver_override["backend"] = str(backend)
        cli_map["solver"] = solver_override

    bundle = resolve_qp_config_bundle(
        qp_config_path=qp_config_path,
        qp_preset=qp_preset,
        cli_overrides=cli_map,
        frozen=frozen,
    )
    # 若使用预设（且 YAML/CLI 都未显式改过 cap_base_linear），沿用 PnP 历史 0.35 m/s。
    if (not legacy
            and cap_base_linear is None
            and "cap_base_linear" not in bundle.overrides
            and bundle.config.cap_base_linear == WholeBodyQpConfig().cap_base_linear):
        updated_cfg = replace(bundle.config, cap_base_linear=0.35)
        bundle = QpConfigBundle(
            config=updated_cfg,
            preset=bundle.preset,
            frozen=bundle.frozen,
            overrides={**dict(bundle.overrides), "cap_base_linear": 0.35},
            source_path=bundle.source_path,
        )
    return bundle
