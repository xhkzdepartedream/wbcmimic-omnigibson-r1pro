"""标准 VLA HDF5 导出：渲染预算红线、物理相机绑定、帧清洗与断点续跑。

本模块把「阶段二离线分视角重渲染 → 标准数据集落盘」这段纯逻辑收口到这里，供任务无关的
导出入口（``scripts/tools/rerender_export_dataset.py``）调用。它不导入 ``omnigibson``，也不创建
渲染会话：预算校验、相机绑定、帧清洗、HDF5 写入与质检都是可离线单测的纯函数。

依赖方向：只依赖标准库、``numpy`` 与 ``h5py``（惰性导入）。三视角相机规格属于
``wbog.evaluation`` 的知识，本模块**按函数内惰性导入**取用，与
``wbog/runtime/sim/camera_specs.py`` 的既有做法一致，避免 ``data`` 层在导入期反向依赖评估层。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DATASET_FORMAT = "wbog.vla_hdf5.v1"
"""导出 HDF5 的根组格式标识（写入 ``data.attrs["format"]``）。"""

DEFAULT_HD_WIDTH = 320
DEFAULT_HD_HEIGHT = 180
"""D3 实测下「高分辨率」判据的宽高（同时达到才按高分辨率计）。"""

MAX_SINGLE_PASS_PRODUCTS_WITH_LARGE_SCENE = 3
"""单遍最多允许挂载的 ``RenderProduct`` 路数（场景物体数超过 150 时）。"""

LARGE_SCENE_OBJECT_COUNT = 150
"""超过该物体数即视为「大场景」，单遍不得同时挂 >= 3 路渲染产品。"""


class RenderBudgetError(ValueError):
    """渲染预算超出 D3 实测硬件边界时抛出（绝不静默降级）。"""


def _h5py() -> Any:
    """惰性导入 ``h5py``（本模块导入期不加载 HDF5 依赖）。"""
    import h5py

    return h5py


def validate_render_budget(
    *,
    scene_object_count: int,
    views: Sequence[str],
    modalities: Sequence[str],
    width: int,
    height: int,
) -> dict[str, Any]:
    """按 D3 实测边界校验一次渲染遍的预算，超限直接抛 ``RenderBudgetError``。

    算法与依据:
      · 每个「视角 × 模态」都要各挂一路 ``RenderProduct``，所以单遍产品数 = 视角数 × 模态数；
      · D3 实测：同一遍同时启用双模态（如 ``rgb`` + ``depth_linear``）且分辨率达到 320×180
        时 RTX 描述符耗尽，必须拆遍——本函数因此把它当硬边界，不做降分辨率或降模态的静默降级；
      · D3 实测：场景物体数超过 150 且单遍同时挂 >= 3 路 ``RenderProduct`` 时同样越界。
    输入:
      · scene_object_count: 当前会话里的场景物体数（``len(env.scene.objects)``）。
      · views: 请求的视角名序列；modalities: 请求的模态名序列。
      · width/height: 单帧像素尺寸（宽、高）。
    输出: 通过时返回 ``{"ok": True, ...}`` 的预算摘要（视角、模态、产品数、判据开关）。
    失败行为: 视角或模态为空、尺寸非正时抛 ``ValueError``；超出硬边界时抛 ``RenderBudgetError``。
    """
    view_names = [str(item).strip() for item in views if str(item).strip()]
    modality_names = [str(item).strip() for item in modalities if str(item).strip()]
    if not view_names:
        raise ValueError("至少需要一个渲染视角")
    if not modality_names:
        raise ValueError("至少需要一种渲染模态")
    pixel_width = int(width)
    pixel_height = int(height)
    if pixel_width <= 0 or pixel_height <= 0:
        raise ValueError(f"渲染尺寸必须为正，收到 {pixel_width}x{pixel_height}")
    objects = int(scene_object_count)
    product_count = len(view_names) * len(modality_names)
    high_resolution = (pixel_width >= DEFAULT_HD_WIDTH and pixel_height >= DEFAULT_HD_HEIGHT)
    multi_modality = len(modality_names) > 1
    violations: list[str] = []
    if high_resolution and multi_modality:
        violations.append(
            f"单遍双模态 {modality_names} 且分辨率 {pixel_width}x{pixel_height} "
            f">= {DEFAULT_HD_WIDTH}x{DEFAULT_HD_HEIGHT}：RTX 描述符不足，必须按模态拆遍")
    if (objects > LARGE_SCENE_OBJECT_COUNT
            and product_count >= MAX_SINGLE_PASS_PRODUCTS_WITH_LARGE_SCENE):
        violations.append(
            f"场景物体 {objects} > {LARGE_SCENE_OBJECT_COUNT} 且单遍 {product_count} 路 "
            f"RenderProduct >= {MAX_SINGLE_PASS_PRODUCTS_WITH_LARGE_SCENE}：必须降低并发的遍数")
    if violations:
        raise RenderBudgetError("；".join(violations))
    return {
        "ok": True,
        "views": view_names,
        "modalities": modality_names,
        "width": pixel_width,
        "height": pixel_height,
        "product_count": product_count,
        "scene_object_count": objects,
        "high_resolution": bool(high_resolution),
        "multi_modality": bool(multi_modality),
        "limits": {
            "hd_width": DEFAULT_HD_WIDTH,
            "hd_height": DEFAULT_HD_HEIGHT,
            "large_scene_object_count": LARGE_SCENE_OBJECT_COUNT,
            "max_products_with_large_scene": MAX_SINGLE_PASS_PRODUCTS_WITH_LARGE_SCENE,
        },
    }


def _sensor_tags(name: str, entry: Any) -> list[str]:
    """收集一个传感器条目所有可用于匹配的标识（键名、prim_path、父链接、显式 sensor_key）。"""
    tags = [str(name)]
    prim_path = getattr(entry, "prim_path", None)
    if isinstance(entry, Mapping):
        prim_path = entry.get("prim_path") or prim_path
        for key in ("parent_link", "sensor_key", "name"):
            value = entry.get(key)
            if value:
                tags.append(str(value))
    if prim_path:
        tags.append(str(prim_path))
        parts = str(prim_path).rstrip("/").split("/")
        if len(parts) >= 2:
            tags.append(str(parts[-2]))
    return [item for item in tags if item]


def resolve_triview_sensor_bindings(
    sensors: Mapping[str, Any],
    requested_views: Sequence[str],
    *,
    specs: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, tuple[str, Any]]:
    """按三视角规格把视角名绑定到真实物理相机，绝不按顺序或分辨率猜测。

    算法与依据:
      · 规格来自 ``wbog.evaluation.visibility.R1PRO_TRIVIEW_SPECS``：每个视角声明
        ``sensor_key``（``r1pro:<link>:Camera:0``）与 ``parent_link``；
      · LeRobot 数据集里三路相机是**同 shape 同 dtype**，按顺序或按分辨率匹配会静默错配，
        因此匹配只认标识：键名/prim_path 里出现 ``sensor_key``，或父链接等于 ``parent_link``；
      · 同一视角命中多个传感器时不猜，直接抛 ``KeyError`` 报「歧义」。
    输入:
      · sensors: 传感器名到传感器对象（或 ``sensors.json`` 风格的字典条目）的映射。
      · requested_views: 需要绑定的视角名序列。
      · specs: 可选规格表覆盖（默认惰性取 ``R1PRO_TRIVIEW_SPECS``，便于离线单测）。
    输出: ``{视角名: (匹配到的传感器键名, 传感器对象)}``，按 ``requested_views`` 顺序。
    失败行为: 视角名不在规格表、或该视角命中 0 个/多个传感器时抛 ``KeyError``。
    """
    table = specs
    if table is None:
        from wbog.evaluation.visibility import R1PRO_TRIVIEW_SPECS

        table = R1PRO_TRIVIEW_SPECS
    tag_index = {str(name): _sensor_tags(str(name), entry) for name, entry in sensors.items()}
    bindings: dict[str, tuple[str, Any]] = {}
    for view in (str(item).strip() for item in requested_views):
        if not view:
            continue
        spec = table.get(view)
        if spec is None:
            raise KeyError(f"视角 {view!r} 不在三视角规格表中（可选: {sorted(table)}）")
        sensor_key = str(spec.get("sensor_key") or "")
        parent_link = str(spec.get("parent_link") or "")
        hits: list[str] = []
        for name, tags in tag_index.items():
            if sensor_key and any(sensor_key in tag or tag == sensor_key for tag in tags):
                hits.append(name)
                continue
            if parent_link and any(tag == parent_link for tag in tags):
                hits.append(name)
        if not hits:
            raise KeyError(
                f"视角 {view!r} 找不到物理相机（期望 sensor_key={sensor_key!r} 或 "
                f"parent_link={parent_link!r}；已见传感器: {sorted(sensors)}）")
        if len(hits) > 1:
            raise KeyError(
                f"视角 {view!r} 命中多个传感器 {sorted(hits)}，拒绝猜测绑定")
        matched = hits[0]
        bindings[view] = (matched, sensors[matched])
    return bindings


def sanitize_rgb_frame(
    raw_frame: Any,
    *,
    expected_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """把一帧原始观测清洗成 ``(H, W, 3) uint8`` 的标准 RGB 图。

    算法与依据:
      · 观测可能带批次维 ``(1, H, W, 3)``、可能是 torch 张量、可能是 ``(H, W, 4)`` 的 RGBA；
      · Alpha 通道一律剥离（导出数据集只存 RGB，不做透明度混合）；
      · 浮点帧按值域判定：最大值 <= 1.001 视为 ``[0, 1]`` 归一化float，乘 255 后转 uint8；
      · 指定 ``expected_hw=(H, W)`` 时做硬校验，防止宽高写反时把竖屏帧静默落进 HDF5。
    输入: raw_frame: ``np.ndarray``/torch 张量，形状 ``(H, W, C)`` 或 ``(1, H, W, C)``；
        expected_hw: 可选的期望 ``(height, width)``。
    输出: 连续内存的 ``(H, W, 3) uint8`` 数组（新副本）。
    失败行为: 维度不在 2..4、通道数不在 1/3/4、尺寸非正或与 ``expected_hw`` 不符时抛 ``ValueError``。
    """
    array = raw_frame.detach().cpu().numpy() if hasattr(raw_frame, "detach") else np.asarray(raw_frame)
    while array.ndim > 3:
        array = array[0]
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    if array.ndim != 3:
        raise ValueError(f"帧维度必须是 2 或 3（去掉批次维后），收到 {array.shape}")
    height, width, channels = array.shape
    if height <= 0 or width <= 0:
        raise ValueError(f"帧尺寸必须为正，收到 {array.shape}")
    if expected_hw is not None:
        exp_h, exp_w = int(expected_hw[0]), int(expected_hw[1])
        if (height, width) != (exp_h, exp_w):
            raise ValueError(
                f"帧尺寸不符：期望 (H, W)={(exp_h, exp_w)}，实得 {(height, width)}")
    if channels == 4:
        array = array[..., :3]
    elif channels not in (1, 3):
        raise ValueError(f"帧通道数必须是 1/3/4，收到 {channels}")
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)
    if array.dtype != np.uint8:
        values = np.nan_to_num(array.astype(np.float64, copy=False))
        if np.issubdtype(array.dtype, np.floating) and float(values.max(initial=0.0)) <= 1.001:
            values = values * 255.0
        array = np.clip(values, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(array)


def discover_completed_tags(hdf5_path: str | Path) -> set[str]:
    """扫描已有导出文件，返回所有「已完整写出」的 ``source_tag``（断点续跑用）。

    算法与依据:
      · 每条 demo 组在全部数据集写完后才置 ``attrs["complete"] = True``，因此半途中断的组
        不会是 ``True``，自然不会被当成已完成而跳过；
      · 文件不存在时返回空集（首跑语义），不抛错——导出端据此把「没有文件」与「空文件」同等看待。
    输入: hdf5_path: 导出 HDF5 路径（可以尚不存在）。
    输出: 已完成 demo 的 ``source_tag`` 集合。
    失败行为: 文件存在但不是合法 HDF5 时，``h5py`` 的异常原样抛出。
    """
    path = Path(hdf5_path)
    if not path.exists():
        return set()
    h5py = _h5py()
    tags: set[str] = set()
    with h5py.File(path, "r") as handle:
        data = handle.get("data")
        if data is None:
            return tags
        for name in data:
            if not str(name).startswith("demo_"):
                continue
            attrs = data[name].attrs
            if not bool(attrs.get("complete", False)):
                continue
            tag = attrs.get("source_tag")
            if tag is not None:
                tags.add(str(tag))
    return tags


def _as_frame_stack(obs_rgb_by_view: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """把各视角的帧序列规整成 ``(T, H, W, 3) uint8``，并校验帧数一致。"""
    stacks: dict[str, np.ndarray] = {}
    for view, frames in obs_rgb_by_view.items():
        cleaned = [sanitize_rgb_frame(item) for item in frames]
        if not cleaned:
            raise ValueError(f"视角 {view!r} 没有任何帧")
        shapes = {item.shape for item in cleaned}
        if len(shapes) > 1:
            raise ValueError(f"视角 {view!r} 的帧尺寸不一致: {sorted(shapes)}")
        stacks[str(view)] = np.stack(cleaned, axis=0)
    return stacks


def write_vla_demo_hdf5(
    hdf5_path: str | Path,
    *,
    source_tag: str,
    actions: Any,
    q21: Any,
    states: Any,
    state_sizes: Any,
    obs_rgb_by_view: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
    sensors_meta: Mapping[str, Any] | None = None,
) -> str:
    """以 append 模式写一条 demo，全部数据集落完后才置 ``complete=True``。

    算法与依据:
      · 目录布局固定为 ``data/demo_<idx>/{action,state,state_size,obs/{q21,rgb_<view>}}``，
        与 LeRobot 风格一致，下游按 ``data/demo_*`` 枚举即可；
      · 序列化状态是变长向量，按本轨最大长度右侧补零成 ``(T, S)``，真实长度另存 ``state_size``；
      · 先写数据集、后写完成标记：半途中断只会留下 ``complete`` 缺失/False 的组，
        ``discover_completed_tags`` 因此不会把它当成已导出；
      · 根组 ``data`` 的 ``n_episodes`` 每次重算，``format`` 固定成本模块的格式标识。
    输入:
      · hdf5_path: 导出文件路径（不存在则新建）。
      · source_tag: 本轨标签（断点续跑的去重键）。
      · actions/q21/states/state_sizes: 逐帧数组，帧数必须一致。
      · obs_rgb_by_view: 视角名到帧序列的映射（每帧可为 RGBA/浮点，由本模块清洗）。
      · metadata/sensors_meta: 可选的 JSON 可序列化附加信息（写入 demo 组属性）。
    输出: 写出的文件路径（字符串）。
    失败行为: 帧数不一致、视角帧为空、尺寸不一致或标签重复时抛 ``ValueError``。
    """
    tag = str(source_tag)
    if not tag:
        raise ValueError("source_tag 不能为空")
    action_array = np.asarray(actions, dtype=np.float32)
    if action_array.ndim == 1:
        action_array = action_array.reshape(-1, 1)
    q21_array = np.asarray(q21, dtype=np.float64)
    if q21_array.ndim == 1:
        q21_array = q21_array.reshape(-1, 1)
    state_array = np.asarray(states, dtype=np.float32)
    if state_array.ndim == 1:
        state_array = state_array.reshape(1, -1)
    size_array = np.asarray(state_sizes, dtype=np.int64).reshape(-1)
    frames = int(action_array.shape[0])
    for label, count in (("q21", int(q21_array.shape[0])), ("state", int(state_array.shape[0])),
                         ("state_size", int(size_array.size))):
        if count != frames:
            raise ValueError(f"{label} 帧数 {count} 与 action 帧数 {frames} 不一致")
    if frames <= 0:
        raise ValueError("空轨不能写 demo")
    stacks = _as_frame_stack(obs_rgb_by_view)
    for view, stack in stacks.items():
        if int(stack.shape[0]) != frames:
            raise ValueError(f"视角 {view!r} 帧数 {stack.shape[0]} 与 action 帧数 {frames} 不一致")

    path = Path(hdf5_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h5py = _h5py()
    with h5py.File(path, "a") as handle:
        data = handle.get("data")
        if data is None:
            data = handle.create_group("data")
        existing = [name for name in data if str(name).startswith("demo_")]
        for name in existing:
            if str(data[name].attrs.get("source_tag", "")) == tag and bool(
                    data[name].attrs.get("complete", False)):
                raise ValueError(f"标签 {tag!r} 已在 {path} 中完整导出（{name}）")
        demo = data.create_group(f"demo_{len(existing)}")
        demo.attrs["source_tag"] = tag
        demo.attrs["complete"] = False
        demo.attrs["frames"] = frames
        demo.attrs["views"] = json.dumps(sorted(stacks), ensure_ascii=False)
        if metadata is not None:
            demo.attrs["metadata"] = json.dumps(dict(metadata), ensure_ascii=False)
        if sensors_meta is not None:
            demo.attrs["sensors_meta"] = json.dumps(dict(sensors_meta), ensure_ascii=False)
        demo.create_dataset("action", data=action_array.astype(np.float32))
        demo.create_dataset("state", data=state_array.astype(np.float32))
        demo.create_dataset("state_size", data=size_array.astype(np.int64))
        obs = demo.create_group("obs")
        obs.create_dataset("q21", data=q21_array.astype(np.float64))
        for view, stack in sorted(stacks.items()):
            obs.create_dataset(f"rgb_{view}", data=stack.astype(np.uint8),
                              compression="gzip", compression_opts=4)
        handle.flush()
        demo.attrs["complete"] = True
        data.attrs["format"] = DATASET_FORMAT
        data.attrs["n_episodes"] = len([n for n in data if str(n).startswith("demo_")])
    return str(path)


def inspect_vla_hdf5(hdf5_path: str | Path) -> dict[str, Any]:
    """离线质检导出文件：完成标记、帧数对齐与各视角像素统计。

    输入: hdf5_path: 导出 HDF5 路径。
    输出: 含 ``format``/``n_episodes``/逐条 demo 明细/``issues`` 列表的字典。
    失败行为: 文件不存在或不是合法 HDF5 时异常原样抛出。
    """
    path = Path(hdf5_path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    h5py = _h5py()
    issues: list[str] = []
    episodes: list[dict[str, Any]] = []
    with h5py.File(path, "r") as handle:
        data = handle.get("data")
        if data is None:
            return {"path": str(path), "format": None, "n_episodes": 0,
                    "episodes": [], "issues": ["缺少 data 组"]}
        format_name = data.attrs.get("format")
        for name in sorted(str(item) for item in data):
            if not name.startswith("demo_"):
                continue
            demo = data[name]
            complete = bool(demo.attrs.get("complete", False))
            source_tag = demo.attrs.get("source_tag")
            frames = int(demo.attrs.get("frames", 0) or 0)
            entry: dict[str, Any] = {
                "name": name,
                "source_tag": None if source_tag is None else str(source_tag),
                "complete": complete,
                "frames": frames,
                "action_shape": list(demo["action"].shape) if "action" in demo else None,
                "state_shape": list(demo["state"].shape) if "state" in demo else None,
                "state_size_shape": list(demo["state_size"].shape) if "state_size" in demo else None,
                "views": {},
            }
            if not complete:
                issues.append(f"{name}: 缺少 complete 标记")
            if entry["action_shape"] is None or int(entry["action_shape"][0]) != frames:
                issues.append(f"{name}: action 帧数与 attrs.frames 不一致")
            for key in ("state", "state_size"):
                shape = entry[f"{key}_shape"]
                if shape is None or int(shape[0]) != frames:
                    issues.append(f"{name}: {key} 帧数与 attrs.frames 不一致")
            obs = demo.get("obs")
            if obs is None:
                issues.append(f"{name}: 缺少 obs 组")
                episodes.append(entry)
                continue
            q21 = obs.get("q21")
            if q21 is None or int(q21.shape[0]) != frames:
                issues.append(f"{name}: obs/q21 帧数异常")
            for key in sorted(str(item) for item in obs):
                if not key.startswith("rgb_"):
                    continue
                dataset = obs[key]
                array = np.asarray(dataset[()])
                view = key[len("rgb_"):]
                view_entry: dict[str, Any] = {
                    "shape": list(array.shape),
                    "dtype": str(array.dtype),
                }
                if array.ndim != 4 or array.shape[-1] != 3:
                    issues.append(f"{name}: {key} 形状不是 (T,H,W,3): {array.shape}")
                elif int(array.shape[0]) != frames:
                    issues.append(f"{name}: {key} 帧数与 attrs.frames 不一致")
                else:
                    view_entry["pixel_mean"] = float(array.mean())
                    view_entry["pixel_nonzero_fraction"] = float(np.count_nonzero(array) / array.size)
                    view_entry["per_frame_mean"] = [float(item) for item in array.reshape(
                        array.shape[0], -1).mean(axis=1)]
                entry["views"][view] = view_entry
            episodes.append(entry)
    return {
        "path": str(path),
        "format": None if format_name is None else str(format_name),
        "n_episodes": len(episodes),
        "episodes": episodes,
        "issues": issues,
    }


__all__ = [
    "DATASET_FORMAT",
    "DEFAULT_HD_HEIGHT",
    "DEFAULT_HD_WIDTH",
    "LARGE_SCENE_OBJECT_COUNT",
    "MAX_SINGLE_PASS_PRODUCTS_WITH_LARGE_SCENE",
    "RenderBudgetError",
    "discover_completed_tags",
    "inspect_vla_hdf5",
    "resolve_triview_sensor_bindings",
    "sanitize_rgb_frame",
    "validate_render_budget",
    "write_vla_demo_hdf5",
]