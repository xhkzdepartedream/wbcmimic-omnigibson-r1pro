"""标准 VLA HDF5 导出：渲染预算红线、物理相机绑定、帧清洗与断点续跑。

本模块把「阶段二离线分视角重渲染 → 标准数据集落盘」这段纯逻辑收口到这里，供任务无关的
导出入口（``scripts/tools/rerender_export_dataset.py``）调用。它不导入 ``omnigibson``，也不创建
渲染会话：预算校验、相机绑定、帧清洗、HDF5 写入与质检都是可离线单测的纯函数。

依赖方向：只依赖标准库、``numpy`` 与 ``h5py``（惰性导入）。三视角相机规格属于硬件事实，
真源在 ``wbog.core.contracts.r1pro_triview``，可直接在导入期取用——不需要任何惰性导入
来躲避 ``data → evaluation`` 反向依赖，因为该依赖已经不存在。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from wbog.core.contracts.r1pro_triview import R1PRO_TRIVIEW_SPECS

# 帧清洗只有一份实现：media 层负责归一，本模块只负责写 HDF5。
from wbog.data.media.rgb_video_export import sanitize_rgb_frame

DATASET_FORMAT = "wbog.vla_hdf5.v1"
"""导出 HDF5 的根组格式标识（写入 ``data.attrs["format"]``）。"""

DEFAULT_HD_WIDTH = 320
DEFAULT_HD_HEIGHT = 180
"""D3 实测下「高分辨率」判据的宽高（同时达到才按高分辨率计）。"""

MAX_SINGLE_PASS_PRODUCTS_WITH_LARGE_SCENE = 3
"""单遍最多允许挂载的 ``RenderProduct`` 路数（场景物体数超过 150 时）。"""

LARGE_SCENE_OBJECT_COUNT = 150
"""超过该物体数即视为「大场景」，单遍不得同时挂 >= 3 路渲染产品。"""

BLACK_FRAME_PIXEL_MEAN = 1.0
"""单帧整幅像素均值不超过该值即判为近黑帧（Isaac Sim 跳帧未就绪时整幅为 0）。"""

MAX_BLACK_FRAME_RATIO = 0.02
"""单视角黑帧率上限：超过即判导出不通过（实测 stride 跳帧会产出 13%..16% 黑帧）。"""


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
      · 规格来自 ``wbog.core.contracts.r1pro_triview.R1PRO_TRIVIEW_SPECS``：每个视角声明
        ``sensor_key``（``r1pro:<link>:Camera:0``）与 ``parent_link``；
      · LeRobot 数据集里三路相机是**同 shape 同 dtype**，按顺序或按分辨率匹配会静默错配，
        因此匹配只认标识：键名/prim_path 里出现 ``sensor_key``，或父链接等于 ``parent_link``；
      · 同一视角命中多个传感器时不猜，直接抛 ``KeyError`` 报「歧义」。
    输入:
      · sensors: 传感器名到传感器对象（或 ``sensors.json`` 风格的字典条目）的映射。
      · requested_views: 需要绑定的视角名序列。
      · specs: 可选规格表覆盖（默认取 ``R1PRO_TRIVIEW_SPECS``，便于离线单测）。
    输出: ``{视角名: (匹配到的传感器键名, 传感器对象)}``，按 ``requested_views`` 顺序。
    失败行为: 视角名不在规格表、或该视角命中 0 个/多个传感器时抛 ``KeyError``。
    """
    table = specs if specs is not None else R1PRO_TRIVIEW_SPECS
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


def _demo_view_names(demo: Any) -> set[str]:
    """返回一条 demo 已写出的视角名集合（只认 ``obs/rgb_<view>``）。"""
    obs = demo.get("obs")
    if obs is None:
        return set()
    return {str(name)[len("rgb_"):] for name in obs if str(name).startswith("rgb_")}


def discover_episode_views(hdf5_path: str | Path) -> dict[str, set[str]]:
    """扫描已有导出文件，返回每个 ``source_tag`` 已写出的视角集合（分视角多遍合并用）。

    算法与依据:
      · 视角是逐遍追加的：第一遍只渲染 3 路相机里的一部分，后续遍补写其余视角；因此续跑端
        不能只看 ``complete``，必须知道「这条 demo 已经有哪些视角」才能只补缺失的；
      · 与 ``discover_completed_tags`` 不同，本函数不过滤 ``complete``：未完成的组恰恰是
        最需要知道缺哪些视角的对象；
      · 文件不存在时返回空字典（首跑语义），不抛错。
    输入: hdf5_path: 导出 HDF5 路径（可以尚不存在）。
    输出: ``{source_tag: {view, ...}}``；无 ``source_tag`` 属性的组不计入。
    失败行为: 文件存在但不是合法 HDF5 时，``h5py`` 的异常原样抛出。
    """
    path = Path(hdf5_path)
    if not path.exists():
        return {}
    h5py = _h5py()
    views_by_tag: dict[str, set[str]] = {}
    with h5py.File(path, "r") as handle:
        data = handle.get("data")
        if data is None:
            return views_by_tag
        for name in data:
            if not str(name).startswith("demo_"):
                continue
            demo = data[name]
            tag = demo.attrs.get("source_tag")
            if tag is None:
                continue
            views_by_tag.setdefault(str(tag), set()).update(_demo_view_names(demo))
    return views_by_tag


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
    expected_views: Sequence[str] | None = None,
) -> str:
    """以 append 模式写一条 demo；同一标签可分多遍补齐视角，全部就位后才置 ``complete=True``。

    算法与依据:
      · 目录布局固定为 ``data/demo_<idx>/{action,state,state_size,obs/{q21,rgb_<view>}}``，
        与 LeRobot 风格一致，下游按 ``data/demo_*`` 枚举即可；
      · 序列化状态是变长向量，按本轨最大长度右侧补零成 ``(T, S)``，真实长度另存 ``state_size``；
      · 先写数据集、后写完成标记：半途中断只会留下 ``complete`` 缺失/False 的组，
        ``discover_completed_tags`` 因此不会把它当成已导出；
      · 分视角多遍：大场景单遍挂不下全部相机（RTX 描述符上限），所以同一 ``source_tag``
        允许在已有 demo 组上追加本次新视角；已有视角一律不覆盖，帧数不一致直接拒绝，
        只有 ``obs/rgb/`` 覆盖全部 ``expected_views`` 时才算 ``complete``；
      · 根组 ``data`` 的 ``n_episodes`` 每次重算，``format`` 固定成本模块的格式标识。
    输入:
      · hdf5_path: 导出文件路径（不存在则新建）。
      · source_tag: 本轨标签（断点续跑与多遍合并的去重键）。
      · actions/q21/states/state_sizes: 逐帧数组，帧数必须一致。
      · obs_rgb_by_view: 视角名到帧序列的映射（每帧可为 RGBA/浮点，由本模块清洗）。
      · metadata/sensors_meta: 可选的 JSON 可序列化附加信息（写入 demo 组属性）。
      · expected_views: 本轨最终应当具备的全部视角；``None`` 表示就是本次传入的视角键
        （与旧行为逐字一致）。
    输出: 写出的文件路径（字符串）。
    失败行为:
      · 帧数不一致、视角帧为空、尺寸不一致、``expected_views`` 为空时抛 ``ValueError``；
      · 同一标签已完整导出（``complete=True`` 且已覆盖 ``expected_views``）时抛 ``ValueError``；
      · 已有 demo 帧数与本遍不一致时抛 ``ValueError``（绝不拼出半真半假的数据集）。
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
    if expected_views is None:
        expected = tuple(sorted(stacks))
    else:
        expected = tuple(dict.fromkeys(str(view) for view in expected_views))
    if not expected:
        raise ValueError("expected_views 不能为空")

    path = Path(hdf5_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h5py = _h5py()
    with h5py.File(path, "a") as handle:
        data = handle.get("data")
        if data is None:
            data = handle.create_group("data")
        existing = [str(name) for name in data if str(name).startswith("demo_")]
        same_tag = next(
            (name for name in existing
             if str(data[name].attrs.get("source_tag", "")) == tag), None)
        if same_tag is not None:
            demo = data[same_tag]
            stored_frames = int(demo.attrs.get("frames", -1))
            if stored_frames != frames or int(demo["action"].shape[0]) != frames:
                raise ValueError(
                    f"标签 {tag!r} 已有 demo 的帧数（{stored_frames}）与本遍（{frames}）不一致，"
                    "拒绝合并")
            present = _demo_view_names(demo)
            if bool(demo.attrs.get("complete", False)) and set(expected) <= present:
                raise ValueError(f"标签 {tag!r} 已在 {path} 中完整导出（{same_tag}）")
            added = [view for view in sorted(stacks) if view not in present]
            obs = demo.get("obs")
            if obs is None:
                obs = demo.create_group("obs")
            for view in added:
                obs.create_dataset(f"rgb_{view}", data=stacks[view].astype(np.uint8),
                                   compression="gzip", compression_opts=4)
            merged = present | set(added)
            demo.attrs["views"] = json.dumps(sorted(merged), ensure_ascii=False)
            demo.attrs["expected_views"] = json.dumps(sorted(expected), ensure_ascii=False)
            handle.flush()
            demo.attrs["complete"] = bool(set(expected) <= merged)
            data.attrs["format"] = DATASET_FORMAT
            data.attrs["n_episodes"] = len(existing)
            return str(path)
        demo = data.create_group(f"demo_{len(existing)}")
        demo.attrs["source_tag"] = tag
        demo.attrs["complete"] = False
        demo.attrs["frames"] = frames
        demo.attrs["views"] = json.dumps(sorted(stacks), ensure_ascii=False)
        demo.attrs["expected_views"] = json.dumps(sorted(expected), ensure_ascii=False)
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
        demo.attrs["complete"] = bool(set(expected) <= set(stacks))
        data.attrs["format"] = DATASET_FORMAT
        data.attrs["n_episodes"] = len([n for n in data if str(n).startswith("demo_")])
    return str(path)


def black_frame_flags(frames: np.ndarray, *, black_mean: float = BLACK_FRAME_PIXEL_MEAN) -> np.ndarray:
    """逐帧判定近黑帧，返回长度 ``T`` 的布尔数组。

    输入:
      · frames: ``(T, H, W, 3)`` 的 RGB 帧栈；
      · black_mean: 单帧整幅均值不超过该值即视为近黑。
    输出: 布尔数组，``True`` 表示该帧近黑（整幅均值 <= ``black_mean``）。
    失败行为: ``frames`` 不是 4 维时抛 ``ValueError``。
    """
    array = np.asarray(frames)
    if array.ndim != 4:
        raise ValueError(f"frames 必须是 (T,H,W,3)，收到 {array.shape}")
    per_frame = array.reshape(array.shape[0], -1).astype(np.float64).mean(axis=1)
    return per_frame <= float(black_mean)


def inspect_vla_hdf5(hdf5_path: str | Path, *,
                     max_black_frame_ratio: float = MAX_BLACK_FRAME_RATIO,
                     black_mean: float = BLACK_FRAME_PIXEL_MEAN) -> dict[str, Any]:
    """离线质检导出文件：完成标记、帧数对齐、各视角像素统计与逐帧黑帧率。

    输入:
      · hdf5_path: 导出 HDF5 路径；
      · max_black_frame_ratio: 单视角黑帧率上限，超过即写入 ``issues`` 并判不通过；
      · black_mean: 单帧整幅均值不超过该值即视为近黑帧。
    输出: 含 ``format``/``n_episodes``/``passed``/``max_black_frame_ratio``/逐条 demo 明细/
      ``issues`` 列表的字典；每条 demo 与每个视角都带 ``black_frames`` 与 ``black_frame_ratio``。
    失败行为: 文件不存在或不是合法 HDF5 时异常原样抛出。
    """
    path = Path(hdf5_path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    h5py = _h5py()
    issues: list[str] = []
    episodes: list[dict[str, Any]] = []
    black_ratio_max = 0.0
    with h5py.File(path, "r") as handle:
        data = handle.get("data")
        if data is None:
            return {"path": str(path), "format": None, "n_episodes": 0,
                    "episodes": [], "issues": ["缺少 data 组"],
                    "passed": False, "max_black_frame_ratio": float(max_black_frame_ratio),
                    "black_frame_ratio_max": 0.0}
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
                    black_flags = black_frame_flags(array, black_mean=float(black_mean))
                    black_count = int(black_flags.sum())
                    black_ratio = black_count / max(1, int(array.shape[0]))
                    view_entry["black_frames"] = black_count
                    view_entry["black_frame_ratio"] = black_ratio
                    view_entry["black_ok"] = black_ratio <= float(max_black_frame_ratio)
                    black_ratio_max = max(black_ratio_max, black_ratio)
                    if not view_entry["black_ok"]:
                        issues.append(
                            f"{name}: {key} 黑帧率 {black_ratio:.3f} 超过上限 "
                            f"{float(max_black_frame_ratio):.3f}（{black_count}/{int(array.shape[0])} 帧近黑）")
                entry["views"][view] = view_entry
            entry["black_ok"] = all(bool(item.get("black_ok", True))
                                    for item in entry["views"].values())
            episodes.append(entry)
    return {
        "path": str(path),
        "format": None if format_name is None else str(format_name),
        "n_episodes": len(episodes),
        "episodes": episodes,
        "issues": issues,
        "passed": not issues,
        "max_black_frame_ratio": float(max_black_frame_ratio),
        "black_frame_ratio_max": black_ratio_max,
    }


def render_vla_preview_grid(hdf5_path: str | Path, out_png: str | Path, *,
                            max_episodes: int = 3) -> dict[str, Any]:
    """把已完成 episode 的中段帧拼成「行=episode、列=视角」的预览横幅图（纯离线）。

    算法与依据:
      · 质检只靠 inspect 的数字很难看出相机是否对着地板，一张网格图能在不重渲的情况下
        把「视角数量、对齐、是否全黑」三件事一眼看穿；
      · 只读 ``complete=True`` 的组、只取每轨中间那一帧：中途帧最能代表稳定操作阶段，
        且只取一帧才能把内存控制在 (max_episodes × 视角数) 张图；
      · 不同视角分辨率不一致时以首个可用帧为基准做 NEAREST 缩放，缺视角的格子留黑，
        不因为个别视角缺帧而整图失败；
      · 全程只用 numpy + PIL，不导入 omnigibson，因此能在无仿真器的机器上跑。
    输入:
      · hdf5_path: 导出 HDF5 路径；out_png: 输出 PNG 路径（父目录自动创建）。
      · max_episodes: 最多拼几行（必须为正整数）。
    输出: ``{path, episodes, episode_names, views, rows, columns, tile_hw, size}``；
      ``size`` 为 ``[宽, 高]`` 像素。
    失败行为: 文件不存在抛 ``FileNotFoundError``；``max_episodes`` 非正、没有 data 组、
      或没有任何可预览的 ``obs/rgb_*`` 数据集时抛 ``ValueError``。
    """
    path = Path(hdf5_path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    if int(max_episodes) <= 0:
        raise ValueError("max_episodes 必须为正整数")
    h5py = _h5py()
    rows: list[tuple[str, dict[str, np.ndarray]]] = []
    with h5py.File(path, "r") as handle:
        data = handle.get("data")
        if data is None:
            raise ValueError(f"{path} 缺少 data 组")
        for name in sorted(str(item) for item in data):
            if not name.startswith("demo_") or len(rows) >= int(max_episodes):
                continue
            demo = data[name]
            if not bool(demo.attrs.get("complete", False)):
                continue
            obs = demo.get("obs")
            if obs is None:
                continue
            tiles: dict[str, np.ndarray] = {}
            for key in sorted(str(item) for item in obs):
                if not key.startswith("rgb_"):
                    continue
                array = np.asarray(obs[key][()])
                if array.ndim != 4 or int(array.shape[0]) == 0:
                    continue
                tiles[key[len("rgb_"):]] = array[int(array.shape[0]) // 2]
            if tiles:
                rows.append((name, tiles))
    if not rows:
        raise ValueError(f"{path} 没有可预览的 episode（缺 complete 标记或 obs/rgb_*）")
    views = sorted({view for _, tiles in rows for view in tiles})
    first = next(iter(rows[0][1].values()))
    tile_h, tile_w = int(first.shape[0]), int(first.shape[1])
    from PIL import Image

    canvas = np.zeros((tile_h * len(rows), tile_w * len(views), 3), dtype=np.uint8)
    for row_index, (_, tiles) in enumerate(rows):
        for column_index, view in enumerate(views):
            tile = tiles.get(view)
            if tile is None:
                continue
            if tile.shape[:2] != (tile_h, tile_w):
                tile = np.asarray(Image.fromarray(tile).resize((tile_w, tile_h), Image.NEAREST))
            top = row_index * tile_h
            left = column_index * tile_w
            canvas[top:top + tile_h, left:left + tile_w] = tile[:tile_h, :tile_w]
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_path)
    return {
        "path": str(out_path),
        "episodes": len(rows),
        "episode_names": [name for name, _ in rows],
        "views": views,
        "rows": len(rows),
        "columns": len(views),
        "tile_hw": [tile_h, tile_w],
        "size": [tile_w * len(views), tile_h * len(rows)],
    }


__all__ = [
    "DATASET_FORMAT",
    "DEFAULT_HD_HEIGHT",
    "DEFAULT_HD_WIDTH",
    "LARGE_SCENE_OBJECT_COUNT",
    "MAX_SINGLE_PASS_PRODUCTS_WITH_LARGE_SCENE",
    "RenderBudgetError",
    "discover_completed_tags",
    "discover_episode_views",
    "inspect_vla_hdf5",
    "render_vla_preview_grid",
    "resolve_triview_sensor_bindings",
    "sanitize_rgb_frame",
    "validate_render_budget",
    "write_vla_demo_hdf5",
]