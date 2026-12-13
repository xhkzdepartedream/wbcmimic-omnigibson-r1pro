"""任务无关的两阶段数据集导出入口：状态流回放 → 分视角重渲染 → 标准 HDF5。

本脚本只消费运行目录里已经存在的 ``sim_states.npz``（阶段一落盘的序列化物理状态），
在同一个仿真会话里逐帧 ``load_state`` 后重渲染指定视角并写成标准数据集：

  1. 候选筛选（``visibility_assessment.json`` 通过 / 抓取成功 / 断点续跑）纯逻辑完成，
     ``--dry-run`` 时绝不导入 ``omnigibson``；计划由 ``plan_export`` 唯一产出，
     实跑与 ``--dry-run`` 消费同一份计划，不存在第二套选片逻辑；
  2. 真渲染时整段包在 ``safe_simulation_shutdown`` 内，退出前写 ``export_manifest.json``。

复用既有通道而不是新造：会话与相机配置走 ``wbog/runtime/sim/environment.py`` 的
``build_l3_environment_config`` + ``create_omnigibson_session``，预算红线、相机绑定、帧清洗与
HDF5 写入走 ``wbog/data/storage/vla_dataset_export.py``。

当前范围：只支持 L3 录制（``--recording`` 必须是 L3 录制 HDF5，场景由
``read_l3_recording_scene`` 解码）。BEHAVIOR-1K 场景需要另一条建模通路（``build_behavior_environment``
+ 逐场景相机绑定），本脚本尚未覆盖，需按任务另开入口而不是在此加分支。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from wbog.core.contracts.r1pro_triview import VIEW_NAMES

DEFAULT_VIEWS = VIEW_NAMES
STATES_FILENAME = "sim_states.npz"
VISIBILITY_FILENAME = "visibility_assessment.json"
RECORD_FILENAME = "record.json"
RUN_SUMMARY_FILENAME = "run_summary.json"
MANIFEST_FILENAME = "export_manifest.json"
PREVIEW_FILENAME = "vla_preview_grid.png"

BLACK_FRAME_PIXEL_MEAN = 1.0
"""单帧整幅均值不超过该值即视为近黑帧（与 ``inspect_vla_hdf5`` 的判据一致）。"""

MAX_BLACK_FRAME_RETRIES = 3
"""近黑帧最多重渲次数：实测跳帧黑帧重渲一次即可拿到有效帧，三次是安全余量。"""


def build_parser() -> argparse.ArgumentParser:
    """构造导出入口的命令行解析器。"""
    parser = argparse.ArgumentParser(
        prog="rerender_export_dataset",
        description="把已落盘的物理状态流重渲染成标准 VLA 数据集（离线可分视角执行）")
    parser.add_argument("--run-root", required=True,
                        help="扫描根目录；其下含 sim_states.npz 的子目录视为一条候选")
    parser.add_argument("--recording", required=True,
                        help="L3 录制 HDF5 路径，用于建立重渲染所需的场景配置")
    parser.add_argument("--out-hdf5", required=True,
                        help="导出的标准数据集路径（不存在则新建，已存在则追加）")
    parser.add_argument("--views", default=",".join(DEFAULT_VIEWS),
                        help="逗号分隔的视角名，缺省 head,left_wrist,right_wrist")
    parser.add_argument("--expected-views", default="",
                        help="本轨最终应具备的全部视角（缺省同 --views）；用于分视角多遍合并")
    parser.add_argument("--preview-out", default="",
                        help="预览横幅图输出路径；缺省写到 --out-hdf5 同目录的 vla_preview_grid.png")
    parser.add_argument("--width", type=int, default=160, help="重渲染宽度（像素）")
    parser.add_argument("--height", type=int, default=90, help="重渲染高度（像素）")
    parser.add_argument("--stride", type=int, default=1, help="每 stride 帧重渲染一帧")
    parser.add_argument("--external-camera", default="",
                        help="外置随车相机简写（center/base）；给定时只渲染该相机，"
                             "按 --width/--height 覆盖分辨率并做挂载距离防呆，不建 3 路机载相机")
    parser.add_argument("--render-passes", type=int, default=1,
                        help="每帧 load_state 后执行几次 og.sim.render() 再读帧（默认 1；"
                             ">1 可压掉 RTX 时域降噪噪点与闪烁）")
    parser.add_argument("--black-retries", type=int, default=MAX_BLACK_FRAME_RETRIES,
                        help=f"近黑帧最多重渲次数（默认 {MAX_BLACK_FRAME_RETRIES}，可调高消 Fabric 黑帧）")
    parser.add_argument("--filter-visibility", action="store_true",
                        help="只导出 visibility_assessment.json 中 passed 为真的目录")
    parser.add_argument("--require-grasp", action="store_true",
                        help="跳过 record.json 中 grasp_triggered 为假的失败目录")
    parser.add_argument("--require-passed", action="store_true",
                        help="跳过 record.json 中 passed 不为真的目录（适用于纯物理抓取任务）")
    parser.add_argument("--resume", action="store_true",
                        help="跳过已完整写出的同标签候选；已有部分视角时只补渲染缺失视角")
    parser.add_argument("--max-episodes", type=int, default=0,
                        help="最多导出多少条（0 表示不限制）")
    parser.add_argument("--manifest-out", default="",
                        help="清单输出路径，缺省与 --out-hdf5 同目录的 export_manifest.json")
    parser.add_argument("--dry-run", action="store_true",
                        help="只做筛选、断点跳过与预算预检并输出计划，不导入仿真依赖")
    return parser


def parse_views(text: str) -> tuple[str, ...]:
    """把逗号分隔的视角串解析成去重且保序的元组。

    输入: text: ``"head,left_wrist"`` 形式。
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


def discover_run_dirs(run_root: str | Path) -> list[Path]:
    """列出根目录下含 ``sim_states.npz`` 的子目录（按名字排序）。

    输入: run_root: 扫描根目录。
    输出: 候选运行目录列表；根目录不存在时为空列表。
    失败行为: 根目录不是目录时抛 ``NotADirectoryError``。
    """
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
    """读取 JSON 文件，缺失或损坏时返回空字典（筛选逻辑按「缺失即不满足」处理）。"""
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def read_candidate(run_dir: Path) -> dict[str, Any]:
    """汇总一条候选的运行目录事实（帧数、抓取成功、可见性结论）。

    输入: run_dir: 含 ``sim_states.npz`` 的运行目录。
    输出: 含 tag/frames/grasp_triggered/visibility_passed/transition_steps 等字段的字典。
    失败行为: ``sim_states.npz`` 缺少必需数组时抛 ``KeyError``。
     """
    import numpy as np

    record = read_json_if_present(run_dir / RECORD_FILENAME)
    visibility = read_json_if_present(run_dir / VISIBILITY_FILENAME)
    with np.load(run_dir / STATES_FILENAME) as payload:
        frames = int(np.asarray(payload["action"]).shape[0])
        state_width = int(np.asarray(payload["state"]).shape[1])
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


def scene_object_count_hint(run_dir: Path) -> tuple[int, str]:
    """尽力从运行目录残留的 JSON 里取场景物体数，用于离线预算预检。

    输入: run_dir: 运行目录。
    输出: ``(物体数, 来源说明)``；取不到时返回 ``(0, "unknown")``。
    失败行为: 无（JSON 缺失或字段缺失都退化为 unknown）。
    """
    for name, keys in ((RECORD_FILENAME, ("scene_object_count", "scene_objects")),
                       (RUN_SUMMARY_FILENAME, ("scene_object_count",))):
        payload = read_json_if_present(run_dir / name)
        for key in keys:
            value = payload.get(key)
            if isinstance(value, int):
                return int(value), f"{name}:{key}"
            if isinstance(value, (list, tuple, dict)):
                return len(value), f"{name}:{key}"
    return 0, "unknown"


def filter_candidates(
    candidates: Sequence[dict[str, Any]],
    *,
    require_grasp: bool,
    filter_visibility: bool,
    completed_tags: set[str],
    resume: bool,
    max_episodes: int = 0,
    require_passed: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按命令行开关筛出可导出的候选，并记录每一条的跳过原因。

    输入:
      · candidates: ``read_candidate`` 的结果序列。
      · require_grasp / filter_visibility: 抓取与可见性门禁开关。
      · completed_tags: 导出文件里已完整写出的标签集合。
      · resume: 是否启用断点续跑跳过。
      · max_episodes: 上限（0 表示不限）。
    输出: ``(选中列表, 跳过列表)``，跳过项含 ``tag`` 与 ``reason``。
    失败行为: 无（纯筛选）。
    """
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for item in candidates:
        reason = None
        if require_grasp and item.get("grasp_triggered") is not True:
            reason = "grasp_not_triggered"
        elif require_passed and item.get("passed") is not True:
            reason = "track_not_passed"
        elif filter_visibility and item.get("visibility_passed") is not True:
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


def external_camera_key(args: argparse.Namespace) -> str:
    """返回归一化的外置随车相机简写（``''`` 表示不用外置相机、走机载三视角）。"""
    return str(getattr(args, "external_camera", "") or "").strip().lower()


def resolve_external_camera_spec(args: argparse.Namespace) -> dict[str, Any] | None:
    """按 ``--external-camera`` 构造覆盖分辨率后的外置随车相机规格。

    输入: args: 命令行命名空间（含 ``external_camera``/``width``/``height``）。
    输出: OmniGibson external_sensors 规格字典；未启用外置相机时返回 ``None``。
    失败行为: 相机简写未知时由 ``default_follow_camera_spec`` 抛 ``ValueError``。
    """
    key = external_camera_key(args)
    if not key:
        return None
    from wbog.runtime.sim.camera_specs import default_follow_camera_spec

    spec = default_follow_camera_spec(key)
    spec["sensor_kwargs"] = {
        "image_width": int(args.width),
        "image_height": int(args.height),
    }
    return spec


def resolve_expected_views(args: argparse.Namespace) -> tuple[str, ...]:
    """取本轨最终应具备的视角集合（``--expected-views`` 缺省时等于 ``--views``）。

    输入: args: 命令行命名空间。
    输出: 视角元组（去重保序）。
    失败行为: 两个参数都为空时由 ``parse_views`` 抛 ``ValueError``。
    """
    text = str(getattr(args, "expected_views", "") or "").strip()
    return parse_views(text if text else args.views)


def plan_export(args: argparse.Namespace) -> dict[str, Any]:
    """离线生成导出计划：候选筛选、断点跳过与渲染预算预检。

    输入: args: ``build_parser`` 解析出的命名空间（``--dry-run`` 路径）。
    输出: 含 ``selected``/``skipped``/``budget``/``views`` 的计划字典；预算超限时抛
      ``RenderBudgetError``（不静默降级）。
    失败行为: 视角为空或预算超限时抛异常。
    """
    from wbog.data.storage.vla_dataset_export import (
        discover_completed_tags,
        discover_episode_views,
        validate_render_budget,
    )

    ext_key = external_camera_key(args)
    views = (ext_key,) if ext_key else parse_views(args.views)
    expected_views = (ext_key,) if ext_key else resolve_expected_views(args)
    exported_views = discover_episode_views(args.out_hdf5) if args.resume else {}
    completed = discover_completed_tags(args.out_hdf5) if args.resume else set()
    # 已「满足本次请求」的标签：要么已置 complete，要么已含本次 --views 的全部视角。
    satisfied = {tag for tag, present in exported_views.items()
                 if set(views) <= present} | completed
    run_dirs = discover_run_dirs(args.run_root)
    candidates = [read_candidate(item) for item in run_dirs]
    selected, skipped = filter_candidates(
        candidates, require_grasp=args.require_grasp,
        filter_visibility=args.filter_visibility,
        completed_tags=satisfied, resume=args.resume,
        max_episodes=args.max_episodes,
        require_passed=bool(getattr(args, "require_passed", False)))
    object_count, count_source = (0, "unknown")
    if run_dirs:
        object_count, count_source = scene_object_count_hint(run_dirs[0])
    budget = validate_render_budget(
        scene_object_count=object_count, views=list(views), modalities=["rgb"],
        width=args.width, height=args.height)
    budget["scene_object_count_source"] = count_source
    return {
        "dry_run": True,
        "run_root": str(args.run_root),
        "out_hdf5": str(args.out_hdf5),
        "recording": str(args.recording),
        "views": list(views),
        "expected_views": list(expected_views),
        "width": int(args.width),
        "height": int(args.height),
        "stride": int(args.stride),
        "discovered": len(candidates),
        "selected": [{"tag": item["tag"], "dir": item["dir"], "frames": item["frames"],
                      "export_frames": len(range(0, item["frames"], max(1, int(args.stride)))),
                      "grasp_triggered": item["grasp_triggered"],
                      "visibility_passed": item["visibility_passed"],
                      "missing_views": sorted(set(views) - exported_views.get(item["tag"], set()))
                      } for item in selected],
        "skipped": skipped,
        "budget": budget,
    }


def _sensor_rgb(sensor: Any) -> Any:
    """从相机 ``get_obs`` 结果里取 RGB 原始帧（缺 ``rgb`` 键时取第一个模态）。"""
    observation = sensor.get_obs()
    payload = observation[0] if isinstance(observation, tuple) else observation
    if isinstance(payload, dict):
        if "rgb" in payload:
            return payload["rgb"]
        return next(iter(payload.values()))
    return payload


def capture_views_with_black_retry(
    render: Any,
    read_view: Any,
    views: Sequence[str],
    *,
    sanitize: Any,
    retries: int = MAX_BLACK_FRAME_RETRIES,
    black_mean: float = BLACK_FRAME_PIXEL_MEAN,
) -> tuple[dict[str, Any], int, int]:
    """读取当前帧的各视角 RGB，遇近黑帧时重渲重读（最多 ``retries`` 次）。

    算法与依据:
      · Isaac Sim 在 ``load_state`` 后跳帧（stride > 1）时，``OgnSdRenderProductCamera`` 偶发
        ``cannot read data from Fabric``，整幅返回 0；实测 stride=10 时 13%..16% 帧全黑。
        重渲一次即可拿到有效帧，而正常帧不该付任何额外开销；
      · 先读一次（调用方已负责首帧 ``flush_render_pipeline`` 或前置 ``og.sim.render()``），
        只有当任一视角整幅均值 <= ``black_mean`` 时才再 ``render()`` 并重读，最多 ``retries`` 次；
      · 重试仍黑就如实返回，交由调用方统计残余黑帧，不伪造像素。
    输入:
      · render: 无参回调（通常为 ``og.sim.render``）；
      · read_view: 接受视角名、返回该相机原始 RGB 的回调；
      · views: 需要的视角名序列；
      · sanitize: 帧清洗回调（``sanitize_rgb_frame`` 的偏函数）；
      · retries: 最多重渲次数（0 表示不重试）；``black_mean``: 近黑判据。
    输出: ``(frames, retried, residual_black)``；``retried`` 为实际额外重渲次数，
      ``residual_black`` 为最终仍近黑的视角数。
    失败行为: ``retries`` 为负时抛 ``ValueError``；``read_view``/``sanitize`` 的异常原样抛出。
    """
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


def _black_views(frames: Mapping[str, Any], *, black_mean: float) -> int:
    """统计一批视角帧里整幅均值 <= ``black_mean`` 的视角数。"""
    count = 0
    for frame in frames.values():
        if float(np.asarray(frame).reshape(-1).astype(np.float64).mean()) <= float(black_mean):
            count += 1
    return count


def render_candidates(
    args: argparse.Namespace,
    selected: Sequence[dict[str, Any]],
    skipped: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """在仿真会话里逐轨回放状态流、重渲染并存盘，返回清单内容。

    算法与依据:
      · 建会话用 ``build_l3_environment_config(..., keep_scene_robots=True, camera_specs=[],
        robot_obs_modalities=["rgb"], robot_sensor_resolution=(width, height))``——这是 D3 已
        验证的机载相机通道，不经过 ``TrajectoryStepper``；
      · 每轨首帧 ``flush_render_pipeline(og, passes=3)`` 清残影，后续每帧 ``og.sim.render()``；
      · 每条 demo 全部数据集写完后才置 ``complete=True``，因此中途崩溃不会产生脏完成标记。
    输入: args: 命令行命名空间；selected/skipped: 筛选结果。
    输出: 导出清单字典（含预算、绑定、逐轨耗时与质检结果）。
    失败行为: 预算超限抛 ``RenderBudgetError``；单轨异常记入清单后继续下一条。
    """
    import numpy as np

    from wbog.data.storage.json_files import atomic_write_json
    from wbog.data.storage.vla_dataset_export import (
        discover_episode_views,
        inspect_vla_hdf5,
        render_vla_preview_grid,
        resolve_triview_sensor_bindings,
        sanitize_rgb_frame,
        validate_render_budget,
        write_vla_demo_hdf5,
    )
    from wbog.runtime.sim.camera_specs import export_robot_sensors_metadata
    from wbog.runtime.sim.environment import (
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

    ext_key = external_camera_key(args)
    ext_spec = resolve_external_camera_spec(args)
    # 外置随车相机模式：只渲染这一路，写入 obs/rgb_<ext_key>；不开 3 路机载相机。
    views = (ext_key,) if ext_key else parse_views(args.views)
    expected_views = (ext_key,) if ext_key else resolve_expected_views(args)
    render_passes = max(1, int(getattr(args, "render_passes", 1)))
    black_retries = max(0, int(getattr(args, "black_retries", MAX_BLACK_FRAME_RETRIES)))
    stride = max(1, int(args.stride))
    out_path = Path(args.out_hdf5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest_out) if args.manifest_out else out_path.parent / MANIFEST_FILENAME
    manifest: dict[str, Any] = {
        "out_hdf5": str(out_path),
        "recording": str(args.recording),
        "views": list(views),
        "expected_views": list(expected_views),
        "width": int(args.width),
        "height": int(args.height),
        "stride": stride,
        "external_camera": ext_key,
        "render_passes": render_passes,
        "black_retries": black_retries,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dry_run": False,
        "episodes": [],
        "failed": [],
        "skipped": list(skipped),
    }
    scene = read_l3_recording_scene(args.recording)
    missing = dict(missing_object_classes(scene.scene))
    missing_scene = missing_scene_class(scene.scene)
    if missing_scene is not None:
        missing["__scene__"] = missing_scene
    flat_ground = needs_flat_ground_plane(scene)
    substitute = bool(missing) or flat_ground
    config = build_l3_environment_config(
        scene,
        keep_scene_robots=True,
        camera_specs=[ext_spec] if ext_spec is not None else [],
        substitute_missing_classes=substitute,
        robot_obs_modalities=["rgb"],
        robot_sensor_resolution=(int(args.width), int(args.height)))
    session = create_omnigibson_session(config)
    try:
        with safe_simulation_shutdown(session.og):
            if flat_ground and substitute:
                ensure_invisible_ground_plane(session.og)
            budget = validate_render_budget(
                scene_object_count=len(session.env.scene.objects),
                views=list(views), modalities=["rgb"],
                width=int(args.width), height=int(args.height))
            if ext_spec is not None:
                # 外置随车相机：绑到 env 的 external_sensors，并做挂载距离防呆。
                ext_cameras = external_cameras(session.env)
                cam_name = str(ext_spec["name"])
                if cam_name not in ext_cameras:
                    raise KeyError(f"外置相机 {cam_name!r} 未创建；可选 {sorted(ext_cameras)}")
                distances = assert_cameras_mounted_near_robot(session.env, session.robot)
                manifest["mount_distance_m"] = distances
                bindings = {ext_key: (cam_name, ext_cameras[cam_name])}
            else:
                robot_sensors = (getattr(session.robot, "sensors", None)
                                 or getattr(session.robot, "_sensors", None)
                                 or getattr(session.env, "sensors", None) or {})
                bindings = resolve_triview_sensor_bindings(robot_sensors, views)
            # 场景序列化维度：回放状态可能比本会话多出尾部物体（录制时装了会话里没有的
            # 支撑体，state_size 因此更长）。尾部多出的值属于新增物体，截到场景长度即恢复
            # 本体状态；会话不提供 dump_state 或长度不可测时按 0 处理（表示不截断）。
            scene_state_len = 0
            dump_state = getattr(session.og.sim, "dump_state", None)
            if callable(dump_state):
                try:
                    probe_state = dump_state(serialized=True)
                    if hasattr(probe_state, "detach"):
                        probe_state = probe_state.detach().cpu().numpy()
                    scene_state_len = int(
                        np.asarray(probe_state, dtype=np.float32).reshape(-1).size)
                except Exception:  # noqa: BLE001 - 长度探测失败不阻断渲染
                    scene_state_len = 0
            manifest["scene_state_len"] = scene_state_len
            flush_render_pipeline(session.og, passes=2)
            # 分视角多遍：先查出每条标签已写出的视角，只补渲染缺失的那几路。
            exported_views = discover_episode_views(out_path) if args.resume else {}
            manifest["budget"] = budget
            manifest["sensor_bindings"] = {view: name for view, (name, _) in bindings.items()}
            manifest["sensors_meta"] = export_robot_sensors_metadata(session.robot)
            for item in selected:
                started = time.time()
                run_dir = Path(item["dir"])
                tag = item["tag"]
                present = exported_views.get(tag, set())
                missing = [view for view in views if view not in present]
                if args.resume and not missing:
                    manifest["skipped"].append({"tag": tag, "reason": "already_exported"})
                    continue
                try:
                    for view in missing:
                        if view not in bindings:
                            raise KeyError(f"视角 {view!r} 未绑定到任何机载相机")
                    with np.load(run_dir / STATES_FILENAME) as payload:
                        states = np.asarray(payload["state"])
                        sizes = np.asarray(payload["state_size"])
                        actions = np.asarray(payload["action"])
                        q21 = np.asarray(payload["q21"])
                    indices = list(range(0, int(states.shape[0]), stride))
                    frames_by_view: dict[str, list[Any]] = {view: [] for view in missing}
                    retried_frames = 0
                    residual_black_frames = 0
                    for position, index in enumerate(indices):
                        flat = states[index][:int(sizes[index])]
                        if scene_state_len > 0 and flat.size > scene_state_len:
                            flat = flat[:scene_state_len]
                        session.og.sim.load_state(
                            session.torch.tensor(flat.tolist(), dtype=session.torch.float32),
                            serialized=True)
                        if position == 0:
                            flush_render_pipeline(session.og, passes=3)
                        # 每帧 load_state 后渲染 render_passes 次再读帧（默认 1，与旧行为逐位一致）；
                        # >1 时多遍渲染压掉 RTX 时域降噪噪点与闪烁。首帧已有 flush 覆盖，不再额外渲染。
                        if position > 0:
                            for _ in range(render_passes):
                                session.og.sim.render()
                        frames, retried, residual_black = capture_views_with_black_retry(
                            session.og.sim.render,
                            lambda view: _sensor_rgb(bindings[view][1]),
                            missing,
                            retries=black_retries,
                            sanitize=lambda frame: sanitize_rgb_frame(
                                frame, expected_hw=(int(args.height), int(args.width))))
                        retried_frames += int(retried)
                        residual_black_frames += int(residual_black)
                        for view in missing:
                            frames_by_view[view].append(frames[view])
                    write_vla_demo_hdf5(
                        out_path,
                        source_tag=tag,
                        actions=actions[indices],
                        q21=q21[indices],
                        states=states[indices],
                        state_sizes=sizes[indices],
                        obs_rgb_by_view=frames_by_view,
                        metadata={"run_dir": str(run_dir), "frames": len(indices),
                                  "stride": stride, "source_frames": int(states.shape[0])},
                        sensors_meta=manifest["sensors_meta"],
                        expected_views=expected_views)
                    exported_views[tag] = present | set(missing)
                    manifest["episodes"].append({
                        "tag": tag,
                        "exported_frames": len(indices),
                        "source_frames": int(states.shape[0]),
                        "merged_into_existing": bool(present),
                        "rendered_views": list(missing),
                        "retried_frames": retried_frames,
                        "residual_black_frames": residual_black_frames,
                        "seconds": round(time.time() - started, 2),
                    })
                except Exception as error:  # noqa: BLE001 - 单轨失败不拖垮整批
                    manifest["failed"].append({
                        "tag": tag, "error": f"{type(error).__name__}: {error}"})
                # 每处理完一轨就落盘：中断后仍能看到已成功/已失败的轨。
                atomic_write_json(manifest_path, manifest)
            manifest["inspection"] = inspect_vla_hdf5(out_path) if out_path.is_file() else None
            if manifest["inspection"] is not None:
                manifest["inspection_passed"] = bool(manifest["inspection"].get("passed"))
                manifest["black_frame_ratio_max"] = float(
                    manifest["inspection"].get("black_frame_ratio_max") or 0.0)
            if out_path.is_file():
                preview_text = str(getattr(args, "preview_out", "") or "").strip()
                preview_path = (Path(preview_text) if preview_text
                                else out_path.parent / PREVIEW_FILENAME)
                try:
                    manifest["preview"] = render_vla_preview_grid(out_path, preview_path)
                except (FileNotFoundError, ValueError) as error:
                    manifest["preview_error"] = f"{type(error).__name__}: {error}"
            manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            atomic_write_json(manifest_path, manifest)
    except BaseException:
        manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        atomic_write_json(manifest_path, manifest)
        raise
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """入口：``--dry-run`` 输出计划 JSON，否则真渲染并写清单。

    输入: argv: 命令行参数；None 时取 ``sys.argv[1:]``。
    输出: 进程退出码（0 成功；2 参数错误；1 有候选全部失败）。
    失败行为: 参数错误由 argparse 抛 ``SystemExit``；预算超限抛 ``RenderBudgetError``。
    """
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.stride < 1:
        parser.error("--stride 必须 >= 1")
    if args.width <= 0 or args.height <= 0:
        parser.error("--width/--height 必须为正")
    if getattr(args, "render_passes", 1) < 1:
        parser.error("--render-passes 必须 >= 1")
    if getattr(args, "black_retries", 3) < 0:
        parser.error("--black-retries 必须 >= 0")
    ext_key = external_camera_key(args)
    if ext_key and ext_key not in ("base", "center", "base_follow_camera", "center_follow_camera"):
        parser.error(f"--external-camera 仅支持 center/base（收到 {ext_key!r}）")
    # 实跑与 --dry-run 共用同一份计划：选片与预算预检都不再有第二处实现。
    plan = plan_export(args)
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    selected, skipped = plan["selected"], plan["skipped"]
    if not selected:
        print(json.dumps({"dry_run": False, "selected": [], "skipped": skipped},
                         ensure_ascii=False, indent=2))
        return 0
    manifest = render_candidates(args, selected, skipped)
    print(json.dumps({
        "out_hdf5": manifest["out_hdf5"],
        "episodes": len(manifest["episodes"]),
        "failed": len(manifest["failed"]),
        "manifest": str(Path(args.manifest_out) if args.manifest_out
                        else Path(args.out_hdf5).parent / MANIFEST_FILENAME),
    }, ensure_ascii=False, indent=2))
    return 0 if manifest["episodes"] else 1


if __name__ == "__main__":
    sys.exit(main())
