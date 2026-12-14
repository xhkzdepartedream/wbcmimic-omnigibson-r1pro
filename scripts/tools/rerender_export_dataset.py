"""任务无关的两阶段 VLA 数据集导出入口与共享离线重渲染引擎。

本模块承担两项职责：
  1. 作为标准 VLA 数据集导出 CLI（``rerender_export_dataset``），把阶段一落盘的
     ``sim_states.npz`` 重渲染并写入 ``wbog.vla_hdf5.v1`` HDF5，同时生成质检结论与预览图；
  2. 提供共享重渲染引擎（元信息自动发现、候选筛选、耗时预估、单会话逐帧直写与黑帧重读），
     供审阅视频入口（``scripts/tools/render_demo_videos.py``）零重复复用。

设计约束：
  · 仅在 ``main`` / 渲染路径前写入 ``OMNIGIBSON_HEADLESS=1``，``--dry-run`` 绝不导入 ``omnigibson``；
  · 实跑与 ``--dry-run`` 共用唯一计划函数 ``plan_export``；
  · ``--recording`` 与 ``--task`` 默认从运行目录摘要 JSON 自动发现，无法识别时在离线阶段报错。
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from wbog.core.contracts.r1pro_triview import VIEW_NAMES

DEFAULT_VIEWS = VIEW_NAMES
FOLLOW_CAMERA_VIEWS = ("base", "center")
ALLOWED_ONLY_FILTERS = ("grasp", "passed", "visible")
STATES_FILENAME = "sim_states.npz"
VISIBILITY_FILENAME = "visibility_assessment.json"
RECORD_FILENAME = "record.json"
RUN_SUMMARY_FILENAME = "run_summary.json"
MANIFEST_FILENAME = "export_manifest.json"
PREVIEW_FILENAME = "vla_preview_grid.png"

BLACK_FRAME_PIXEL_MEAN = 1.0
"""单帧整幅均值不超过该值即视为近黑帧（与 ``inspect_vla_hdf5`` 的判据一致）。"""

MAX_BLACK_FRAME_RETRIES = 3
"""近黑帧固定重渲次数上限：实测跳帧黑帧重渲一次即可恢复，正常帧零额外开销。"""

IGNORED_METADATA_JSONS = frozenset({
    MANIFEST_FILENAME,
    "report_summary.json",
    "comparison.json",
    "eval_summary.json",
})


def build_parser() -> argparse.ArgumentParser:
    """构造 VLA 数据集导出入口的精简命令行解析器。"""
    parser = argparse.ArgumentParser(
        prog="rerender_export_dataset",
        description="把已落盘的 sim_states.npz 重渲染成标准 VLA HDF5 数据集（看视频请用 render_demo_videos）")
    parser.add_argument("--run-root", required=True,
                        help="运行根目录；其下含 sim_states.npz 的子目录视为一条候选")
    parser.add_argument("--out-hdf5", required=True,
                        help="导出的标准数据集路径（不存在则新建，已存在则追加）")
    parser.add_argument("--views", default="",
                        help="逗号分隔视角名（缺省 head,left_wrist,right_wrist；也支持 base/center 随车视角）")
    parser.add_argument("--expected-views", default="",
                        help="本轨最终应具备的全部视角（缺省同 --views）；用于大场景分视角多遍合并")
    parser.add_argument("--width", type=int, default=160, help="重渲染宽度（像素，默认 160）")
    parser.add_argument("--height", type=int, default=90, help="重渲染高度（像素，默认 90）")
    parser.add_argument("--stride", type=int, default=1, help="每 stride 帧重渲染一帧（默认 1）")
    parser.add_argument("--episodes", default="",
                        help="逗号分隔精确点名轨迹子目录；任一名字不存在立即报错")
    parser.add_argument("--only", default="",
                        help="逗号分隔筛选条件（可选 grasp/passed/visible；默认空表示不过滤）")
    parser.add_argument("--resume", action="store_true",
                        help="跳过已完整写出的同标签候选；已有部分视角时只补渲染缺失视角")
    parser.add_argument("--max-episodes", type=int, default=0,
                        help="最多导出多少条（0 表示不限制）")
    parser.add_argument("--recording", default="",
                        help="可选：覆盖自动发现的 L3 录制 HDF5 路径")
    parser.add_argument("--task", default="",
                        help="可选：覆盖自动发现的任务标识（用于挂载任务级场景补齐钩子）")
    parser.add_argument("--dry-run", action="store_true",
                        help="离线校验参数、自动发现录制/任务并输出计划与预计耗时，不导入仿真依赖")
    return parser


def parse_views(text: str) -> tuple[str, ...]:
    """把逗号分隔的视角串解析成去重且保序的元组。

    输入: text: ``"head,left_wrist"`` 或 ``"base,head,right_wrist"``。
    输出: 视角名元组；空串抛 ``ValueError``。
    失败行为: 全部为空时抛 ``ValueError``。
    """
    views: list[str] = []
    for item in str(text).split(","):
        name = item.strip()
        if name and name not in views:
            views.append(name)
    if not views:
        raise ValueError("至少需要一个视角")
    return tuple(views)


def parse_only_filters(text: str) -> frozenset[str]:
    """解析 ``--only`` 筛选条件（支持 ``grasp`` / ``passed`` / ``visible``）。

    输入: text: 逗号分隔的筛选词；空串或 ``all`` 表示不筛选。
    输出: 合法筛选词集合。
    失败行为: 出现未知筛选词时抛 ``ValueError``。
    """
    raw = str(text or "").strip().lower()
    if not raw or raw == "all":
        return frozenset()
    items = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [part for part in items if part not in ALLOWED_ONLY_FILTERS]
    if unknown:
        raise ValueError(
            f"--only 含未知条件 {unknown!r}；仅支持 {', '.join(ALLOWED_ONLY_FILTERS)} 或 all")
    return frozenset(items)


def parse_episode_filter(text: str) -> tuple[str, ...]:
    """解析 ``--episodes`` 点名列表，去重并保留输入顺序。"""
    names: list[str] = []
    for part in str(text or "").split(","):
        name = part.strip()
        if name and name not in names:
            names.append(name)
    return tuple(names)


def split_follow_and_robot_views(views: Sequence[str]) -> tuple[str, tuple[str, ...]]:
    """把视角列表拆成随车外置相机键（最多 1 个）与机载视角元组。

    输入: views: 归一化后的视角名序列。
    输出: ``(follow_key, robot_views)``，无随车相机时 ``follow_key`` 为 ``""``。
    失败行为: 同时请求多个随车相机或出现未知视角名时抛 ``ValueError``。
    """
    allowed = set(VIEW_NAMES) | set(FOLLOW_CAMERA_VIEWS)
    unknown = [name for name in views if name not in allowed]
    if unknown:
        raise ValueError(
            f"未知视角 {unknown!r}；可用视角: {', '.join((*FOLLOW_CAMERA_VIEWS, *VIEW_NAMES))}")
    follow = [name for name in views if name in FOLLOW_CAMERA_VIEWS]
    if len(follow) > 1:
        raise ValueError(f"单次会话最多支持一个随车视角，收到 {follow!r}")
    robot_views = tuple(name for name in views if name not in FOLLOW_CAMERA_VIEWS)
    return (follow[0] if follow else ""), robot_views


def resolve_follow_camera_spec(follow_key: str, width: int, height: int) -> dict[str, Any] | None:
    """按随车视角键构造覆盖分辨率后的外置相机规格。"""
    if not follow_key:
        return None
    from wbog.runtime.sim.camera_specs import default_follow_camera_spec

    spec = default_follow_camera_spec(follow_key)
    spec["sensor_kwargs"] = {
        "image_width": int(width),
        "image_height": int(height),
    }
    return spec


def discover_run_dirs(run_root: str | Path) -> list[Path]:
    """列出根目录下含 ``sim_states.npz`` 的子目录（按名字排序）。"""
    root = Path(run_root)
    if not root.exists():
        return []
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    return sorted(
        (item for item in root.iterdir()
         if item.is_dir() and (item / STATES_FILENAME).is_file()),
        key=lambda item: item.name)


def read_json_if_present(path: Path) -> dict[str, Any]:
    """读取 JSON 文件，缺失或损坏时返回空字典。"""
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def discover_run_metadata(run_root: str | Path) -> dict[str, str]:
    """从运行根目录摘要 JSON 自动发现 ``recording`` 与 ``task``。

    算法与依据:
      · 任务运行器落盘时都会在根目录写 ``summary.json`` 或 ``*_suite.json``，其中记录了
        ``recording``（及新版的 ``task``）；
      · 对早期未写 ``task`` 字段的历史目录，通过 ``task_registry.infer_task_from_recording``
        按录制路径自动反推任务标识，避免漏挂场景补齐钩子直到上卡才报错。
    输入: run_root: 运行根目录。
    输出: ``{"recording": ..., "task": ..., "source": ...}``，未发现时对应值为空串。
    失败行为: 目录不存在或 JSON 损坏时返回空串，由调用方决定是否报错。
    """
    root = Path(run_root)
    if not root.is_dir():
        return {"recording": "", "task": "", "source": ""}
    candidates = [
        path for path in sorted(root.glob("*.json"))
        if path.name not in IGNORED_METADATA_JSONS
    ]
    # 优先读取 summary.json 与 *_suite.json
    candidates.sort(key=lambda item: (
        0 if item.name == "summary.json" else (1 if item.name.endswith("_suite.json") else 2),
        item.name,
    ))
    recording = ""
    task_id = ""
    source = ""
    for path in candidates:
        payload = read_json_if_present(path)
        rec = str(payload.get("recording") or "").strip()
        task = str(payload.get("task") or "").strip()
        if rec and not recording:
            recording = rec
            source = path.name
        if task and not task_id:
            task_id = task
            if not source:
                source = path.name
        if recording and task_id:
            break
    if recording and not task_id:
        from wbog.tasks.task_registry import infer_task_from_recording

        inferred = infer_task_from_recording(recording)
        if inferred:
            task_id = inferred
    return {"recording": recording, "task": task_id, "source": source}


def resolve_recording_and_task(
    run_root: str | Path,
    *,
    recording: str = "",
    task: str = "",
) -> dict[str, str]:
    """合并显式参数与自动发现结果；最终仍缺 ``recording`` 时在离线阶段立即报错。"""
    discovered = discover_run_metadata(run_root)
    resolved_recording = str(recording or "").strip() or discovered["recording"]
    resolved_task = str(task or "").strip() or discovered["task"]
    if resolved_recording and not resolved_task:
        from wbog.tasks.task_registry import infer_task_from_recording

        resolved_task = infer_task_from_recording(resolved_recording)
    if not resolved_recording:
        raise ValueError(
            f"在 {run_root} 下未自动发现 recording 路径（无含 recording 字段的摘要 JSON），"
            "请显式传入 --recording <L3录制HDF5>")
    return {
        "recording": resolved_recording,
        "task": resolved_task,
        "metadata_source": ("cli" if str(recording or "").strip() else discovered["source"]),
    }


def read_candidate(run_dir: Path) -> dict[str, Any]:
    """汇总一条候选的运行目录事实（帧数、抓取成功、通过标记与可见性结论）。"""
    record = read_json_if_present(run_dir / RECORD_FILENAME)
    visibility = read_json_if_present(run_dir / VISIBILITY_FILENAME)
    # 筛选前只读 NPY 头，避免把整批轨迹（含未选中轨）全部解压一遍。
    with zipfile.ZipFile(run_dir / STATES_FILENAME) as archive:
        shapes = {}
        for key in ("action", "state"):
            with archive.open(f"{key}.npy") as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    with np.load(run_dir / STATES_FILENAME) as payload:
                        array = payload[key]
                        shape, dtype = array.shape, array.dtype
                if dtype.hasobject:
                    raise ValueError(f"{key} 不允许含对象数组")
                shapes[key] = shape
    frames, state_width = int(shapes["action"][0]), int(shapes["state"][1])
    wbc = record.get("wbc") or {}
    grasp = wbc.get("grasp_triggered")
    passed = record.get("passed")
    return {
        "tag": run_dir.name,
        "dir": str(run_dir),
        "frames": frames,
        "state_width": state_width,
        "grasp_triggered": None if grasp is None else bool(grasp),
        "passed": None if passed is None else bool(passed),
        "transition_steps": record.get("transition_steps"),
        "visibility_passed": None if not visibility else bool(visibility.get("passed")),
        "any_view_frame_ratio": visibility.get("any_view_frame_ratio"),
    }


def scene_object_count_hint(run_root: Path, run_dirs: Sequence[Path]) -> tuple[int, str]:
    """尽力从运行目录残留 JSON 里取场景物体数，用于离线预算预检。"""
    probe_paths: list[tuple[Path, tuple[str, ...]]] = []
    if run_dirs:
        probe_paths.append((run_dirs[0] / RECORD_FILENAME, ("scene_object_count", "scene_objects")))
        probe_paths.append((run_dirs[0] / RUN_SUMMARY_FILENAME, ("scene_object_count",)))
    probe_paths.append((run_root / "summary.json", ("scene_object_count",)))
    for path, keys in probe_paths:
        payload = read_json_if_present(path)
        for key in keys:
            value = payload.get(key)
            if isinstance(value, int):
                return int(value), f"{path.name}:{key}"
            if isinstance(value, (list, tuple, dict)):
                return len(value), f"{path.name}:{key}"
    return 0, "unknown"


def filter_candidates(
    candidates: Sequence[dict[str, Any]],
    *,
    only_filters: Iterable[str] = (),
    episodes: Sequence[str] = (),
    completed_tags: set[str] | frozenset[str] = frozenset(),
    resume: bool = False,
    max_episodes: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按点名列表、筛选条件与断点集合筛出待导出的候选并记录跳过原因。

    输入:
      · candidates: ``read_candidate`` 结果序列；
      · only_filters: 筛选词集合（``grasp`` / ``passed`` / ``visible``）；
      · episodes: 显式点名的轨迹名列表；任一名字不存在直接抛 ``ValueError``；
      · completed_tags: 已导出的标签集合；``resume=True`` 时跳过；
      · max_episodes: 数量上限（0 表示不限）。
    输出: ``(selected, skipped)``。
    失败行为: ``episodes`` 含未知轨迹名时抛 ``ValueError`` 并列出可用轨迹名。
    """
    available = {item["tag"] for item in candidates}
    requested = tuple(episodes)
    if requested:
        missing = [name for name in requested if name not in available]
        if missing:
            sample = sorted(available)[:20]
            raise ValueError(
                f"--episodes 包含不存在的轨迹 {missing!r}；可用轨迹（前 {len(sample)} 个）: {sample}")
    wanted = set(requested)
    filters = set(only_filters)
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for item in candidates:
        reason = None
        if wanted and item["tag"] not in wanted:
            reason = "not_in_episodes"
        elif "grasp" in filters and item.get("grasp_triggered") is not True:
            reason = "grasp_not_triggered"
        elif "passed" in filters and item.get("passed") is not True:
            reason = "track_not_passed"
        elif "visible" in filters and item.get("visibility_passed") is not True:
            reason = "visibility_not_passed"
        elif resume and item["tag"] in completed_tags:
            reason = "already_exported"
        if reason is not None:
            skipped.append({"tag": item["tag"], "reason": reason})
            continue
        if max_episodes and len(selected) >= int(max_episodes):
            skipped.append({"tag": item["tag"], "reason": "max_episodes_reached"})
            continue
        selected.append(item)
    return selected, skipped


def estimate_render_seconds(
    total_frames: int,
    *,
    n_views: int,
    width: int,
    height: int,
) -> dict[str, Any]:
    """按实测快径吞吐保守预估整批墙钟耗时与推荐远端超时。

    算法与依据:
      · 实测无头 + 关 viewer + ``FlatStateFastInjector`` 基准：冷启动 ~35 s，
        640×480 单视角 18.9 ms/帧（保守按 24 ms/帧计），160×90 按 18 ms/帧计，
        每多一路并发渲染视角额外加 8 ms/帧；
      · 预估超 480 s 时主动提示使用 ``wbog-remote -t <秒> --allow-long``，防撞 600 s 墙。
    """
    cold_start_s = 35
    pixels = max(1, int(width) * int(height))
    base_ms = 24.0 if pixels >= 300_000 else (20.0 if pixels >= 100_000 else 18.0)
    ms_per_frame = base_ms + max(0, int(n_views) - 1) * 8.0
    render_s = (max(0, int(total_frames)) * ms_per_frame) / 1000.0
    total_s = int(round(cold_start_s + render_s)) if total_frames > 0 else 0
    recommended_timeout_s = max(600, int(round(total_s * 1.6 / 60.0)) * 60) if total_s > 480 else 600
    return {
        "cold_start_s": cold_start_s,
        "ms_per_frame": round(ms_per_frame, 1),
        "total_export_frames": int(total_frames),
        "estimated_seconds": total_s,
        "recommended_timeout_s": recommended_timeout_s,
        "needs_allow_long": bool(total_s > 480),
    }


def ensure_headless_env() -> dict[str, Any]:
    """把无头开关落在任何 ``omnigibson`` 导入之前（只碰环境变量，不导入仿真）。"""
    os.environ.setdefault("OMNIGIBSON_HEADLESS", "1")
    return {"headless_env": os.environ.get("OMNIGIBSON_HEADLESS")}


def enable_offline_render_defaults() -> dict[str, Any]:
    """离线重渲染的渲染侧减负默认：无头 app + 关掉 viewer 相机。"""
    applied: dict[str, Any] = ensure_headless_env()
    try:
        from omnigibson.macros import gm

        gm.RENDER_VIEWER_CAMERA = False
        applied["render_viewer_camera"] = bool(gm.RENDER_VIEWER_CAMERA)
        applied["headless"] = bool(gm.HEADLESS)
    except Exception as error:  # noqa: BLE001 - 无仿真依赖时只留痕不阻断
        applied["error"] = f"{type(error).__name__}: {error}"
    return applied


def disable_unrequested_cameras(
    og: Any,
    *,
    keep: Iterable[str],
    robot_sensors: Mapping[str, Any],
    external: Mapping[str, Any],
) -> list[str]:
    """关掉本次不参与导出的相机 render product，避免它们每帧白渲。"""
    keep_names = {str(name) for name in keep}
    targets: list[tuple[str, Any]] = []
    for name, sensor in list(robot_sensors.items()):
        if str(name) not in keep_names:
            targets.append((str(name), sensor))
    for name, sensor in list(external.items()):
        if str(name) not in keep_names:
            targets.append((str(name), sensor))
    disabled: list[str] = []
    pending = []
    for name, sensor in targets:
        texture = getattr(getattr(sensor, "render_product", None), "hydra_texture", None)
        if texture is None or not bool(getattr(texture, "updates_enabled", False)):
            continue
        pending.append((name, texture))
    if not pending:
        return disabled
    with og.sim.editing_usd():
        for name, texture in pending:
            texture.updates_enabled = False
            disabled.append(name)
    og.sim.render()
    return disabled


def _sensor_rgb(sensor: Any) -> Any:
    """从相机 ``get_obs`` 结果里取 RGB 原始帧（缺 ``rgb`` 键时取第一个模态）。"""
    observation = sensor.get_obs()
    payload = observation[0] if isinstance(observation, tuple) else observation
    if isinstance(payload, dict):
        if "rgb" in payload:
            return payload["rgb"]
        return next(iter(payload.values()))
    return payload


def _black_views(frames: Mapping[str, Any], *, black_mean: float) -> int:
    """用 1/16 稀疏采样统计近黑视角数（实测 0.10 ms，与全幅同判）。"""
    count = 0
    for frame in frames.values():
        sampled = np.asarray(frame)[::4, ::4]
        if float(sampled.mean()) <= float(black_mean):
            count += 1
    return count


def capture_views_with_black_retry(
    render: Any,
    read_view: Any,
    views: Sequence[str],
    *,
    sanitize: Any,
    retries: int = MAX_BLACK_FRAME_RETRIES,
    black_mean: float = BLACK_FRAME_PIXEL_MEAN,
) -> tuple[dict[str, Any], int, int]:
    """读取当前帧的各视角 RGB，遇近黑帧时重渲重读（最多 ``retries`` 次）。"""
    if int(retries) < 0:
        raise ValueError("retries 不能为负")
    names = [str(view) for view in views]

    def _read() -> dict[str, Any]:
        return {view: sanitize(read_view(view)) for view in names}

    frames = _read()
    retried = 0
    while retried < int(retries) and _black_views(frames, black_mean=black_mean) > 0:
        render()
        retried += 1
        frames = _read()
    return frames, retried, _black_views(frames, black_mean=black_mean)


def run_rerender_session(
    *,
    recording: str,
    task_id: str,
    run_root: str | Path,
    views: Sequence[str],
    width: int,
    height: int,
    stride: int,
    selected: Sequence[dict[str, Any]],
    manifest: dict[str, Any],
    manifest_path: Path,
    resolve_episode_views: Callable[[dict[str, Any]], list[str] | None],
    episode_consumer: Callable[
        [dict[str, Any], list[str], dict[str, Any], list[int]],
        tuple[Callable[[int, dict[str, np.ndarray]], None], Callable[[dict[str, Any]], dict[str, Any]]],
    ],
    after_session: Callable[[dict[str, Any]], None] | None = None,
    video_only: bool = False,
    existing_session: Any = None,
) -> dict[str, Any]:
    """共享单会话重渲染引擎：被 VLA 导出与 Demo 视频导出共同复用。

    流程:
      1. 按 ``recording`` 建无头 L3 会话，或借用任务已建好的场景与随车相机；
      2. 校验渲染预算 → 绑定随车/机载相机 → 挂载距离防呆 → 停用未用相机；
      3. 仅新建场景执行可选补齐钩子 → 建立 ``FlatStateFastInjector``（失败自动回退 ``load_state``）；
      4. 逐轨抽帧、单遍渲染、黑帧自动重试，并实时流式交给 ``episode_consumer`` 落盘。
    """
    from wbog.data.storage.json_files import atomic_write_json
    from wbog.data.storage.vla_dataset_export import (
        resolve_triview_sensor_bindings,
        sanitize_rgb_frame,
        validate_render_budget,
    )
    from wbog.runtime.sim.camera_specs import export_robot_sensors_metadata
    from wbog.runtime.sim.environment import (
        FlatStateFastInjector,
        assert_cameras_mounted_near_robot,
        build_l3_environment_config,
        create_omnigibson_session,
        ensure_invisible_ground_plane,
        external_cameras,
        flush_render_pipeline,
        missing_object_classes,
        missing_scene_class,
        needs_flat_ground_plane,
        read_l3_recording_scene,
        safe_simulation_shutdown,
    )

    follow_key, robot_views = split_follow_and_robot_views(views)
    follow_spec = resolve_follow_camera_spec(follow_key, width, height)
    reuse = existing_session is not None
    # 同会话审阅沿用任务快径。独立审阅默认加速，显式设 0 可复现旧路径。
    fast_video = video_only and (reuse or os.environ.get("WBOG_FAST_L3") in (None, "1"))
    if video_only:
        manifest["fast_video"] = fast_video
    if reuse:
        if not video_only or robot_views or follow_spec is None:
            raise ValueError("任务会话只支持随车视角的审阅视频")
        session = existing_session
        manifest["offline_render"] = {"reused_task_session": True}
    else:
        scene = read_l3_recording_scene(recording)
        missing = dict(missing_object_classes(scene.scene))
        missing_scene = missing_scene_class(scene.scene)
        if missing_scene is not None:
            missing["__scene__"] = missing_scene
        flat_ground = needs_flat_ground_plane(scene)
        substitute = bool(missing) or flat_ground
        # 仅外置视角的审阅视频无需额外创建三路机载 RGB；训练导出仍保留标定。
        follow_only = fast_video and not robot_views
        config = build_l3_environment_config(
            scene,
            keep_scene_robots=True,
            camera_specs=[follow_spec] if follow_spec is not None else [],
            substitute_missing_classes=substitute,
            robot_obs_modalities=None if follow_only else ["rgb"],
            robot_sensor_resolution=None if follow_only else (int(width), int(height)))
        manifest["offline_render"] = enable_offline_render_defaults()
        session = create_omnigibson_session(config)
    try:
        with nullcontext() if reuse else safe_simulation_shutdown(session.og):
            if not reuse and flat_ground and substitute:
                ensure_invisible_ground_plane(session.og)
            budget = validate_render_budget(
                scene_object_count=len(session.env.scene.objects),
                views=list(views), modalities=["rgb"],
                width=int(width), height=int(height))
            robot_sensors = (getattr(session.robot, "sensors", None)
                             or getattr(session.robot, "_sensors", None)
                             or getattr(session.env, "sensors", None) or {})
            ext_cameras = external_cameras(session.env)
            bindings: dict[str, tuple[str, Any]] = {}
            if follow_spec is not None:
                cam_name = str(follow_spec["name"])
                if cam_name not in ext_cameras:
                    raise KeyError(f"外置相机 {cam_name!r} 未创建；可选 {sorted(ext_cameras)}")
                manifest["mount_distance_m"] = assert_cameras_mounted_near_robot(
                    session.env, session.robot)
                bindings[follow_key] = (cam_name, ext_cameras[cam_name])
            if robot_views:
                bindings.update(resolve_triview_sensor_bindings(robot_sensors, list(robot_views)))
            unbindable = [view for view in views if view not in bindings]
            if unbindable:
                raise KeyError(f"视角 {unbindable!r} 未绑定到任何相机；可选 {sorted(bindings)}")
            manifest["disabled_cameras"] = disable_unrequested_cameras(
                session.og,
                keep={name for name, _sensor in bindings.values()},
                robot_sensors=robot_sensors,
                external=ext_cameras)
            manifest["task"] = task_id
            if task_id and not reuse:
                from wbog.tasks.task_registry import task_rerender_preparer

                preparer = task_rerender_preparer(task_id)
                if preparer is not None:
                    preparer(session, str(run_root))
                    manifest["scene_prepared_by_task"] = task_id
            # 在场景补齐钩子之后建立快速状态注入器，确保对象列表与落盘状态对齐。
            injector = FlatStateFastInjector(session.og, session.env.scene)
            flush_render_pipeline(session.og, passes=2)
            manifest["budget"] = budget
            manifest["sensor_bindings"] = {view: name for view, (name, _) in bindings.items()}
            manifest["sensors_meta"] = export_robot_sensors_metadata(session.robot)
            for item in selected:
                started = time.time()
                run_dir = Path(item["dir"])
                tag = item["tag"]
                episode_views = resolve_episode_views(item)
                if not episode_views:
                    manifest["skipped"].append({"tag": tag, "reason": "already_exported"})
                    continue
                try:
                    with np.load(run_dir / STATES_FILENAME) as payload:
                        states = np.asarray(payload["state"])
                        sizes = np.asarray(payload["state_size"])
                        actions = np.asarray(payload["action"])
                        q21 = np.asarray(payload["q21"])
                    indices = list(range(0, int(states.shape[0]), max(1, int(stride))))
                    episode_arrays = {
                        "states": states, "sizes": sizes,
                        "actions": actions, "q21": q21,
                    }
                    with episode_consumer(
                        item, episode_views, episode_arrays, indices
                    ) as (on_frame, on_finish):
                        retried_frames = 0
                        residual_black_frames = 0
                        fast_frames = 0
                        fast_fallbacks = 0
                        previous = None
                        for position, index in enumerate(indices):
                            flat = states[index][:int(sizes[index])]
                            # 首帧完整恢复，跨轨或回退后不使用上一帧的位姿缓存。
                            if position > 0 and injector.inject(flat, previous=previous):
                                fast_frames += 1
                                previous = flat if fast_video else None
                            else:
                                previous = None
                                if position > 0:
                                    fast_fallbacks += 1
                                session.og.sim.load_state(
                                    session.torch.tensor(flat.tolist(),
                                                         dtype=session.torch.float32),
                                    serialized=True)
                                if fast_video:
                                    session.og.sim.sync_physx_to_fabric()
                            if position == 0:
                                flush_render_pipeline(session.og, passes=3)
                                if fast_video:
                                    # 跨轨瞬移后，相机可能先看到新背景、下一次读回才有物体。
                                    # 丢弃过渡画面，只刷新渲染，不推进物理或消耗轨迹帧。
                                    for view in episode_views:
                                        _sensor_rgb(bindings[view][1])
                                    flush_render_pipeline(session.og, passes=3)
                            else:
                                session.og.sim.render()
                            frames, retried, residual_black = capture_views_with_black_retry(
                                session.og.sim.render,
                                lambda view: _sensor_rgb(bindings[view][1]),
                                episode_views,
                                retries=MAX_BLACK_FRAME_RETRIES,
                                sanitize=lambda frame: sanitize_rgb_frame(
                                    frame, expected_hw=(int(height), int(width))))
                            retried_frames += int(retried)
                            residual_black_frames += int(residual_black)
                            on_frame(position, frames)
                        stats = {
                            "tag": tag,
                            "exported_frames": len(indices),
                            "source_frames": int(states.shape[0]),
                            "rendered_views": list(episode_views),
                            "retried_frames": retried_frames,
                            "residual_black_frames": residual_black_frames,
                            "fast_frames": fast_frames,
                            "fast_fallbacks": fast_fallbacks,
                            "seconds": round(time.time() - started, 2),
                        }
                        manifest["episodes"].append(on_finish(stats))
                except Exception as error:  # noqa: BLE001 - 单轨失败不拖垮整批
                    manifest["failed"].append({
                        "tag": tag, "error": f"{type(error).__name__}: {error}"})
                atomic_write_json(manifest_path, manifest)
            manifest["fast_state"] = dict(injector.stats())
            if after_session is not None:
                after_session(manifest)
            manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            atomic_write_json(manifest_path, manifest)
    except BaseException:
        manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        atomic_write_json(manifest_path, manifest)
        raise
    return manifest


def plan_export(args: argparse.Namespace) -> dict[str, Any]:
    """离线生成 VLA 数据集导出计划：参数校验、自动发现、筛选、断点跳过、预算与耗时预估。"""
    from wbog.data.storage.vla_dataset_export import (
        discover_completed_tags,
        discover_episode_views,
        validate_render_budget,
    )

    views = parse_views(args.views) if str(args.views or "").strip() else DEFAULT_VIEWS
    split_follow_and_robot_views(views)
    expected_text = str(getattr(args, "expected_views", "") or "").strip()
    expected_views = parse_views(expected_text) if expected_text else views
    split_follow_and_robot_views(expected_views)
    only_filters = parse_only_filters(getattr(args, "only", ""))
    episodes = parse_episode_filter(getattr(args, "episodes", ""))
    meta = resolve_recording_and_task(
        args.run_root, recording=getattr(args, "recording", ""), task=getattr(args, "task", ""))
    out_hdf5 = str(args.out_hdf5).strip()
    resume = bool(args.resume) and bool(out_hdf5)
    exported_views = discover_episode_views(out_hdf5) if resume else {}
    completed = discover_completed_tags(out_hdf5) if resume else set()
    satisfied = {tag for tag, present in exported_views.items()
                 if set(views) <= present} | completed
    run_root = Path(args.run_root)
    run_dirs = discover_run_dirs(run_root)
    candidates = [read_candidate(item) for item in run_dirs]
    selected, skipped = filter_candidates(
        candidates, only_filters=only_filters, episodes=episodes,
        completed_tags=satisfied, resume=resume, max_episodes=args.max_episodes)
    object_count, count_source = scene_object_count_hint(run_root, run_dirs)
    budget = validate_render_budget(
        scene_object_count=object_count, views=list(views), modalities=["rgb"],
        width=args.width, height=args.height)
    budget["scene_object_count_source"] = count_source
    stride = max(1, int(args.stride))
    selected_plan = [
        {"tag": item["tag"], "dir": item["dir"], "frames": item["frames"],
         "export_frames": len(range(0, item["frames"], stride)),
         "grasp_triggered": item["grasp_triggered"],
         "passed": item["passed"],
         "visibility_passed": item["visibility_passed"],
         "missing_views": sorted(set(views) - exported_views.get(item["tag"], set()))}
        for item in selected
    ]
    total_frames = sum(item["export_frames"] for item in selected_plan)
    return {
        "dry_run": True,
        "run_root": str(args.run_root),
        "out_hdf5": out_hdf5,
        "recording": meta["recording"],
        "task": meta["task"],
        "metadata_source": meta["metadata_source"],
        "views": list(views),
        "expected_views": list(expected_views),
        "only": sorted(only_filters),
        "episodes": list(episodes),
        "width": int(args.width),
        "height": int(args.height),
        "stride": stride,
        "discovered": len(candidates),
        "selected": selected_plan,
        "skipped": skipped,
        "budget": budget,
        "estimate": estimate_render_seconds(
            total_frames, n_views=len(views), width=args.width, height=args.height),
    }


def render_candidates(
    args: argparse.Namespace,
    selected: Sequence[dict[str, Any]],
    skipped: Sequence[dict[str, Any]],
    *,
    meta: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """在单次仿真会话里重渲染所选候选并写入标准 VLA HDF5 与同目录预览图/清单。"""
    from wbog.data.storage.vla_dataset_export import (
        discover_episode_views,
        inspect_vla_hdf5,
        render_vla_preview_grid,
        write_vla_demo_hdf5,
    )

    resolved_meta = dict(meta) if meta is not None else resolve_recording_and_task(
        args.run_root, recording=getattr(args, "recording", ""), task=getattr(args, "task", ""))
    views = parse_views(args.views) if str(args.views or "").strip() else DEFAULT_VIEWS
    expected_text = str(getattr(args, "expected_views", "") or "").strip()
    expected_views = parse_views(expected_text) if expected_text else views
    stride = max(1, int(args.stride))
    out_path = Path(args.out_hdf5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path.parent / MANIFEST_FILENAME
    manifest: dict[str, Any] = {
        "out_hdf5": str(out_path),
        "recording": resolved_meta["recording"],
        "task": resolved_meta["task"],
        "views": list(views),
        "expected_views": list(expected_views),
        "width": int(args.width),
        "height": int(args.height),
        "stride": stride,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dry_run": False,
        "episodes": [],
        "failed": [],
        "skipped": list(skipped),
    }
    resume_enabled = bool(args.resume)
    exported_views = discover_episode_views(out_path) if resume_enabled else {}

    def _resolve_views(item: dict[str, Any]) -> list[str] | None:
        present = exported_views.get(item["tag"], set())
        missing = [view for view in views if view not in present]
        if resume_enabled and not missing:
            return None
        return missing if missing else list(views)

    @contextmanager
    def _consumer(
        item: dict[str, Any],
        episode_views: list[str],
        arrays: dict[str, Any],
        indices: list[int],
    ):
        frames_by_view: dict[str, list[np.ndarray]] = {view: [] for view in episode_views}
        tag = item["tag"]
        present = exported_views.get(tag, set())

        def _on_frame(_position: int, frames: dict[str, np.ndarray]) -> None:
            for view in episode_views:
                frames_by_view[view].append(frames[view])

        def _on_finish(stats: dict[str, Any]) -> dict[str, Any]:
            write_vla_demo_hdf5(
                out_path,
                source_tag=tag,
                actions=arrays["actions"][indices],
                q21=arrays["q21"][indices],
                states=arrays["states"][indices],
                state_sizes=arrays["sizes"][indices],
                obs_rgb_by_view=frames_by_view,
                metadata={"run_dir": item["dir"], "frames": len(indices),
                          "stride": stride, "source_frames": int(arrays["states"].shape[0])},
                sensors_meta=manifest["sensors_meta"],
                expected_views=expected_views)
            exported_views[tag] = present | set(episode_views)
            stats["merged_into_existing"] = bool(present)
            return stats

        yield _on_frame, _on_finish

    def _after(final_manifest: dict[str, Any]) -> None:
        final_manifest["inspection"] = inspect_vla_hdf5(out_path) if out_path.is_file() else None
        if final_manifest["inspection"] is not None:
            final_manifest["inspection_passed"] = bool(final_manifest["inspection"].get("passed"))
            final_manifest["black_frame_ratio_max"] = float(
                final_manifest["inspection"].get("black_frame_ratio_max") or 0.0)
        if out_path.is_file():
            preview_path = out_path.parent / PREVIEW_FILENAME
            try:
                final_manifest["preview"] = render_vla_preview_grid(out_path, preview_path)
            except (FileNotFoundError, ValueError) as error:
                final_manifest["preview_error"] = f"{type(error).__name__}: {error}"

    return run_rerender_session(
        recording=resolved_meta["recording"],
        task_id=resolved_meta["task"],
        run_root=args.run_root,
        views=views,
        width=int(args.width),
        height=int(args.height),
        stride=stride,
        selected=selected,
        manifest=manifest,
        manifest_path=manifest_path,
        resolve_episode_views=_resolve_views,
        episode_consumer=_consumer,
        after_session=_after,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """入口：``--dry-run`` 输出计划与耗时预估 JSON，否则真渲染并写 HDF5 与清单。"""
    ensure_headless_env()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.stride < 1:
        parser.error("--stride 必须 >= 1")
    if args.width <= 0 or args.height <= 0:
        parser.error("--width/--height 必须为正")
    try:
        plan = plan_export(args)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    selected, skipped = plan["selected"], plan["skipped"]
    if not selected:
        print(json.dumps({"dry_run": False, "selected": [], "skipped": skipped},
                         ensure_ascii=False, indent=2))
        return 0
    manifest = render_candidates(
        args, selected, skipped,
        meta={"recording": plan["recording"], "task": plan["task"]})
    print(json.dumps({
        "out_hdf5": manifest["out_hdf5"],
        "episodes": len(manifest["episodes"]),
        "failed": len(manifest["failed"]),
        "manifest": str(Path(args.out_hdf5).parent / MANIFEST_FILENAME),
    }, ensure_ascii=False, indent=2))
    return 0 if manifest["episodes"] else 1


if __name__ == "__main__":
    sys.exit(main())
