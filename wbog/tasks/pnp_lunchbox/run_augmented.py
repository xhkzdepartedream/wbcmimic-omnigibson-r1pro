"""PnP 轨迹增广的命令入口：解析参数、建环境、恢复源起点后调用任务包。

薄壳职责：解析参数、按任务 YAML 装配外部相机、按 HDF5 建环境并恢复源起点帧，
然后调用 ``wbog.tasks.pnp_lunchbox.orchestration.run_pnp_augmentation``。候选提议来自已有物理
筛查或 ``screen_candidates`` 输出的 ``proposals`` 字段，本入口不重新采样，
也不覆盖旧运行。

同一场景的多组配置可通过 ``--batch-manifest`` 共享一次冷启动；
``--source-cache-dir`` 落盘前摇产物，命中时跳过 401 帧前缀恢复与 790 帧源路径回放。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from typing import Any, Sequence

import numpy as np
import yaml

from wbog.runtime.sim.camera_specs import resolve_camera_from_task_config
from wbog.runtime.sim.environment import (
    SimulationSession,
    build_behavior_environment,
    external_cameras,
    safe_simulation_shutdown,
)
from wbog.core.geometry.rigid_transforms import pose_to_matrix_xyzw
from wbog.data.config.batch_manifest import (
    load_batch_manifest,
    normalize_tags,
)
from wbog.data.storage.behavior_hdf5_demonstrations import (
    load_hdf5_episode_arrays,
    load_hdf5_episode_states,
    load_hdf5_prefix_states,
)
from wbog.data.storage.json_files import read_json, write_json
from wbog.runtime.sim.trajectory_stepper import ExecutionConfig, QpRequest
from wbog.tasks.pnp_lunchbox.orchestration import run_pnp_augmentation
from wbog.runtime.sim.trajectory_source import load_source_path_npz
from wbog.tasks.task_registry import add_shared_execution_arguments
from wbog.data.storage.prefix_cache import (
    SOURCE_JSON_NAME,
    SOURCE_NPZ_NAME,
    describe_cache_mismatch,
    load_source_entry,
    read_meta,
    source_fingerprint,
    store_source_entry,
)
from wbog.runtime.sim.r1pro_robot_runtime import R1ProRobotRuntime

# 汇总 JSON 同时写文件：退出时 Kit 会接管标准输出，缓冲区里的打印可能丢失。
SUMMARY_NAME = "run_summary.json"

# 必须由 --task-config YAML、--replay-from 或显式 CLI 提供的核心任务字段（不再内置三明治默认值）。
REQUIRED_TASK_FIELDS: tuple[str, ...] = (
    "hdf5", "start", "end", "object", "box", "board", "active_arm", "source_mode",
)

# 允许从 --task-config 的 run_defaults 块或 --replay-from 的 run_config 块继承的字段。
_YAML_SCALAR_FIELDS: tuple[str, ...] = (
    "hdf5", "candidates_json", "start", "end", "object", "box", "board", "counter",
    "tags", "active_arm", "source_mode", "qp_config", "qp_preset", "qp_backend",
    "cap_base_linear", "base_weight", "base_weight_cap", "waist_weight",
    "manipulability_weight", "camera", "review_camera_config", "source_cache_dir",
    "settle_steps", "wait_steps", "lift_clearance_z", "gate_wait_steps",
    "arm_obstacle_radius_scale", "base_radius", "arm_obstacle_influence_m",
    "arm_obstacle_gain",
)
_YAML_BOOL_FIELDS: tuple[str, ...] = (
    "all", "baseline_only", "skip_baseline", "safe_stack", "approach_replay",
    "avoid_base_obstacles", "avoid_arm_obstacles", "decouple_idle_arm",
    "save_all_frames", "record_sim_states", "no_track_left", "no_track_right",
    "lock_base", "require_cache_hit",
)


def _load_candidates(path: str | None, tags: str | None, use_all: bool) -> tuple[list[dict], str | None]:
    """从既有物理筛查结果读取候选提议与支撑台面名。"""
    if not path:
        raise ValueError("缺少 --candidates-json（请在 CLI 或任务 YAML 中显式指定）")
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    proposals = [item for item in data.get("proposals", []) if item.get("tag") != "baseline"]
    if not use_all:
        if not tags:
            raise ValueError("未传 --all 时必须显式指定 --tags（不再使用隐式默认 tag）")
        wanted = {item.strip() for item in str(tags).split(",") if item.strip()}
        proposals = [item for item in proposals if item.get("tag") in wanted]
        missing = wanted - {item["tag"] for item in proposals}
        if missing:
            raise ValueError(f"候选结果缺少 tags: {sorted(missing)}")
    if not proposals:
        raise ValueError("没有可执行的候选")
    counter = (data.get("support_analysis") or {}).get("under_support_object")
    return proposals, counter


def _build_parser() -> argparse.ArgumentParser:
    """构造任务参数解析器（默认不内置任何单任务实体/窗口，优先通过 --task-config YAML 加载）。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-config", default=None,
                        help="任务 YAML 路径（优先方式，如 configs/tasks/mobile_pnp_ep120020.yaml）；提供 run_defaults 与机位定义")
    parser.add_argument("--replay-from", default=None,
                        help="从已有运行目录的 run_summary.json 继承已验证参数，仅覆写 --tags/--camera/--out 等")
    parser.add_argument("--require-cache-hit", action="store_true",
                        help="开启后在启动仿真前校验前摇缓存必须命中，未命中立即打印参数差异并报错退出")
    parser.add_argument("--hdf5", default=None, help="源示范 HDF5 路径（由 --task-config 或 CLI 提供）")
    parser.add_argument("--out", default=None, help="新运行目录；默认按时间戳生成")
    parser.add_argument("--candidates-json", default=None, help="候选提议 JSON 路径")
    parser.add_argument("--start", type=int, default=None, help="源轨迹起始帧（由 --task-config 或 CLI 提供）")
    parser.add_argument("--end", type=int, default=None, help="源轨迹结束帧（由 --task-config 或 CLI 提供）")
    parser.add_argument("--object", default=None, help="被抓物实体名（由 --task-config 或 CLI 提供）")
    parser.add_argument("--box", default=None, help="放置目标实体名（由 --task-config 或 CLI 提供）")
    parser.add_argument("--board", default=None, help="源初态支撑面实体名（由 --task-config 或 CLI 提供）")
    parser.add_argument("--counter", default=None, help="支撑台面名；缺省取候选 JSON")
    parser.add_argument("--tags", default=None, help="逗号分隔的候选 tag；未传 --all 时必填")
    parser.add_argument("--all", action="store_true", help="执行候选 JSON 中的全部候选")
    parser.add_argument("--baseline-only", action="store_true",
                        help="只回放源动作并跑 WBC 基线，不执行候选")
    parser.add_argument("--skip-baseline", action="store_true",
                        help="跳过 WBC 基线；用于基线已验证后的分批候选")
    parser.add_argument("--settle-steps", type=int, default=60)
    parser.add_argument("--wait-steps", type=int, default=500,
                        help="首路点/释放前路点最大收敛步数；0 恢复逐帧推进")
    parser.add_argument("--cap-base-linear", type=float, default=None,
                        help="PnP WBC 基座线速度上限 m/s；缺省走 QP 配置/预设（不再复写为 0.35）")
    parser.add_argument("--base-weight", type=float, default=None,
                        help="PnP WBC 基座速度正则权重；缺省走 QP 配置/预设")
    parser.add_argument("--qp-config", default=None,
                        help="速度 QP 覆盖 YAML 路径（支持 preset/overrides/frozen）；优先级高于预设、低于显式 CLI")
    parser.add_argument("--qp-preset", default=None,
                        help="QP 配置预设：legacy / daqp / pink_t11；缺省用 WholeBodyQpConfig 默认值")
    parser.add_argument("--active-arm", choices=("left", "right"), default=None,
                        help="抓取检测所使用的手臂（left 或 right；由 --task-config 或 CLI 提供）")
    parser.add_argument("--source-mode", choices=("replay", "hdf5_states"), default=None,
                        help="源目标解码方式：replay 或 hdf5_states（由 --task-config 或 CLI 提供）")
    parser.add_argument("--base-weight-cap", type=float, default=None,
                        help="底盘权重乘子上限 min(k, cap)；调低让底盘近目标时仍参与；缺省走 QP 配置/预设")
    parser.add_argument("--waist-weight", type=float, default=None,
                        help="腰部(躯干4轴)独立速度正则权重；缺省为 None，即沿用 y_weight")
    parser.add_argument("--manipulability-weight", type=float, default=None,
                        help="可操作度梯度项缩放系数；缺省走 QP 配置/预设，设 0.0 完全关闭该项")
    parser.add_argument("--qp-backend", default=None,
                        help="QP 求解后端；缺省走 QP 配置/预设，可选 daqp（需把 .deps 加入 PYTHONPATH）")
    parser.add_argument("--review-camera-config", default=None,
                        help="相机定义 YAML；默认沿用 --task-config")
    parser.add_argument("--camera", default=None,
                        help="回放取帧机位：none 为纯物理零渲染；或 base / center / world / YAML 机位键名")
    parser.add_argument("--dump-scene-geometry", default=None,
                        help="可选：在恢复到 args.start 初态后把全部场景物体 pos/orn_xyzw/aabb 落盘到指定 JSON")
    parser.add_argument("--source-cache-dir", default=None,
                        help="可选：前摇缓存根目录；命中时跳过前缀恢复与源路径回放，缺省不缓存")
    parser.add_argument("--batch-manifest", default=None,
                        help="可选：批清单 YAML/JSON；同一场景多组配置共享一次冷启动")
    # 跨任务执行开关只在 task_registry.SHARED_EXECUTION_OPTIONS 里声明一次；
    # task_side=True 取任务 runner 的默认值，与原先手写 16 项逐项等价。
    add_shared_execution_arguments(parser, task_side=True)
    return parser


def _load_task_config_defaults(path: str) -> dict[str, Any]:
    """从任务 YAML 读取 ``run_defaults`` 字典。"""
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"任务配置 YAML 顶层必须是映射: {path}")
    defaults = data.get("run_defaults") or {}
    if not isinstance(defaults, dict):
        raise ValueError(f"任务配置 run_defaults 必须是映射: {path}")
    allowed = set(_YAML_SCALAR_FIELDS) | set(_YAML_BOOL_FIELDS)
    unknown = sorted(set(defaults) - allowed)
    if unknown:
        raise ValueError(f"任务配置 {path} 的 run_defaults 含未知键: {unknown}")
    return dict(defaults)


def _load_replay_defaults(run_dir: str) -> dict[str, Any]:
    """从已有运行目录的 ``run_summary.json`` 读取可继承的运行配置。"""
    summary_path = os.path.join(run_dir, SUMMARY_NAME)
    if not os.path.isfile(summary_path):
        raise SystemExit(f"--replay-from 目录缺少 {SUMMARY_NAME}: {summary_path}")
    summary = read_json(summary_path)
    if not isinstance(summary, dict):
        raise SystemExit(f"--replay-from 摘要格式无效: {summary_path}")
    inherited: dict[str, Any] = {}
    run_config = summary.get("run_config")
    if isinstance(run_config, dict):
        inherited.update(run_config)
    else:
        # 兼容历史目录：从 source / control / camera 尽量还原已验证字段。
        source = summary.get("source") or {}
        control = summary.get("control") or {}
        camera = summary.get("camera") or {}
        if isinstance(source, dict):
            for key in ("hdf5", "start", "end", "object", "box", "board", "active_arm"):
                if source.get(key) is not None:
                    inherited[key] = source[key]
        if isinstance(control, dict):
            if control.get("source_mode") is not None:
                inherited["source_mode"] = control["source_mode"]
            if control.get("qp_config") is not None:
                inherited["qp_config"] = control["qp_config"]
        if isinstance(camera, dict) and camera.get("config_path"):
            inherited.setdefault("review_camera_config", camera["config_path"])
    return inherited


def _apply_defaults_to_args(args: argparse.Namespace, defaults: dict[str, Any],
                            *, parser_defaults: argparse.Namespace) -> None:
    """把来自 YAML / replay-from 的默认配置填回未被 CLI 显式覆盖的字段。"""
    for key in _YAML_SCALAR_FIELDS:
        if key not in defaults or defaults[key] is None:
            continue
        current = getattr(args, key, None)
        base_default = getattr(parser_defaults, key, None)
        if current is None or current == base_default:
            setattr(args, key, defaults[key])
    for key in _YAML_BOOL_FIELDS:
        if key not in defaults:
            continue
        if bool(defaults[key]) and not bool(getattr(args, key, False)):
            setattr(args, key, True)


def _resolve_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析参数并按 显式 CLI > --replay-from > --task-config 合并，缺必填项立即报错。"""
    parser = _build_parser()
    parser_defaults = parser.parse_args([])
    args = parser.parse_args(argv)

    # 先读 --replay-from（若其记录了 task_config 且 CLI 未传，也可一并继承）。
    replay_defaults: dict[str, Any] = {}
    if args.replay_from:
        replay_defaults = _load_replay_defaults(args.replay_from)
        if not args.task_config and replay_defaults.get("task_config"):
            args.task_config = str(replay_defaults["task_config"])

    # 合并顺序：先应用 replay（高优先于 YAML），再应用 task_config（只补仍为空的项）。
    if replay_defaults:
        _apply_defaults_to_args(args, replay_defaults, parser_defaults=parser_defaults)
    if args.task_config:
        yaml_defaults = _load_task_config_defaults(args.task_config)
        _apply_defaults_to_args(args, yaml_defaults, parser_defaults=parser_defaults)
        if not args.review_camera_config:
            args.review_camera_config = args.task_config

    if args.camera is None:
        args.camera = "none"
    if str(args.camera).strip().lower() != "none" and not args.review_camera_config:
        raise SystemExit(
            f"指定了 --camera {args.camera!r} 但缺少机位 YAML：请传 --task-config <yaml> 或 --review-camera-config <yaml>"
        )

    missing = [field for field in REQUIRED_TASK_FIELDS if getattr(args, field, None) is None]
    if missing:
        raise SystemExit(
            "缺少必填任务参数（已移除静态三明治默认参数）: "
            + ", ".join(missing)
            + "\n请通过 --task-config configs/tasks/mobile_pnp_ep120020.yaml"
            + "（或 configs/tasks/pnp_lunchbox_v1.yaml / --replay-from <run_dir>）提供。"
        )
    return args


def _run_config_snapshot(args: argparse.Namespace) -> dict[str, Any]:
    """生成写入 ``run_summary.json`` 的自描述运行配置，供后续 ``--replay-from`` 零偏差复现。"""
    snapshot: dict[str, Any] = {
        "task_config": args.task_config,
        "review_camera_config": args.review_camera_config,
    }
    for key in (*_YAML_SCALAR_FIELDS, *_YAML_BOOL_FIELDS):
        if key == "require_cache_hit":
            continue
        value = getattr(args, key, None)
        if value is not None:
            snapshot[key] = value
    return snapshot


def _verify_required_cache_hit(args: argparse.Namespace, digest: str | None) -> None:
    """开启 ``--require-cache-hit`` 时在启动仿真前 0 秒校验前摇缓存必须命中。"""
    if not getattr(args, "require_cache_hit", False):
        return
    if not args.source_cache_dir:
        raise SystemExit("开启 --require-cache-hit 时必须同时提供 --source-cache-dir")
    if digest is None:
        raise SystemExit(
            f"--require-cache-hit 仅适用于 source_mode=hdf5_states，当前为 {args.source_mode!r}"
        )
    if read_meta(args.source_cache_dir, digest) is None:
        detail = describe_cache_mismatch(
            args.source_cache_dir,
            requested={
                "hdf5": args.hdf5, "start": args.start, "end": args.end,
                "active_arm": args.active_arm, "object": args.object,
                "box": args.box, "source_mode": args.source_mode,
            },
        )
        print(detail, file=sys.stderr, flush=True)
        raise SystemExit(2)


def _resolve_camera(args: argparse.Namespace) -> dict[str, Any]:
    """按 ``--camera`` 解析相机装配参数；none 表示纯物理零渲染。"""
    if str(args.camera).strip().lower() == "none":
        return {"no_camera": True, "camera_spec": None, "camera_key": "none",
                "camera_mode": "none", "camera_specs": [], "review_camera": None,
                "camera_names": set()}
    spec, key, mode = resolve_camera_from_task_config(args.review_camera_config, args.camera)
    if mode == "mount":
        specs, review = [spec], None
    else:
        specs, review = None, spec
    return {"no_camera": False, "camera_spec": spec, "camera_key": key,
            "camera_mode": mode, "camera_specs": specs, "review_camera": review,
            "camera_names": {spec["name"]}}


def _camera_metadata(args: argparse.Namespace, camera: dict[str, Any],
                     cameras: dict[str, Any]) -> dict[str, Any]:
    """生成写进 ``camera.json`` 的元信息。"""
    capture = {"control_dt": 1.0 / 30.0, "frame_stride": 1}
    metadata: dict[str, Any] = {
        "selection": args.camera,
        "preset": camera["camera_key"],
        "mode": camera["camera_mode"],
        "source": "none" if camera["no_camera"] else "project_yaml",
        "config_path": os.path.abspath(args.review_camera_config),
        "cameras": sorted(cameras),
        "capture": capture,
        "encode_fps": 1.0 / (capture["control_dt"] * capture["frame_stride"]),
    }
    spec = camera["camera_spec"]
    if spec is not None:
        metadata.update({
            "position": spec["position"],
            "orientation_xyzw": spec["orientation"],
            "image_width": spec["sensor_kwargs"]["image_width"],
            "image_height": spec["sensor_kwargs"]["image_height"],
        })
        if camera["camera_mode"] == "mount":
            metadata["mount"] = "base_link"
    return metadata


def _cache_digest(args: argparse.Namespace) -> str | None:
    """计算前摇缓存指纹；未开启缓存或缓存不适用时返回 None。

    源路径解码只存在于 ``hdf5_states`` 模式；``replay`` 模式的源路径由回放即时生成，
    本来就没有可省的解码开销，因此不建条目，避免留下永远不会命中的空目录。
    """
    if not args.source_cache_dir:
        return None
    if args.source_mode != "hdf5_states":
        return None
    return source_fingerprint(
        hdf5_path=args.hdf5, start=args.start, end=args.end,
        active_arm=args.active_arm, object_name=args.object,
        box_name=args.box, source_mode=args.source_mode,
    )


def _prepare_scene(args: argparse.Namespace, env: Any, session: SimulationSession,
                   digest: str | None) -> dict[str, Any]:
    """建好环境后恢复到源起点帧，返回各分组的共享输入。

    算法与依据:
      · BEHAVIOR-1K 的逐帧状态是增量写法，只能从 f=0 顺序恢复到 start，
        这段前缀回放不可缓存，本函数每次都跑。
      · 源路径回放成本约 26 s，缓存命中时直接复用已验证的逐帧数组。
    输入: args: 解析结果；env: 已建环境；session: 会话句柄；digest: 缓存指纹或 None。
    输出: 返回含 ``actions``/``hdf5_states``/``source_pose``/``baseline_dump`` 等字段的字典，
        并附 ``prefix_ms``/``source_hit``/``cache_warnings`` 便于回报分段耗时。
    失败行为: HDF5 帧区间非法时抛 ``ValueError``；缓存损坏记录到 ``cache_warnings`` 后回退完整前摇。
    """
    import omnigibson as og
    import torch  # 延迟导入：本机离线环境未装 omnigibson/torch 时仍可导入本模块做参数与计划测试

    prepared: dict[str, Any] = {"source_hit": False, "prefix_ms": 0.0,
                                "cache_warnings": []}
    cached_source = None
    if digest is not None:
        try:
            meta, cached_source = load_source_entry(
                args.source_cache_dir, digest, load_source_path_npz)
        except Exception as exc:  # noqa: BLE001 - 缓存损坏一律回退
            meta, cached_source = None, None
            prepared["cache_warnings"].append(f"源路径缓存不可用: {exc}")
        prepared["cache_meta"] = meta
        prepared["source_hit"] = cached_source is not None

    started = time.perf_counter()
    if args.source_mode == "hdf5_states":
        actions, hdf5_states = load_hdf5_episode_states(args.hdf5, args.start, args.end)
        if args.start > 0:
            # 增量 state_size 场景下从 f=0 累积恢复到 start，确保已休眠物体位姿与真值完全一致。
            for prefix_state in load_hdf5_prefix_states(args.hdf5, args.start):
                og.sim.load_state(torch.tensor(prefix_state, dtype=torch.float32), serialized=True)
        else:
            og.sim.load_state(torch.tensor(hdf5_states[0], dtype=torch.float32), serialized=True)
    else:
        actions, state = load_hdf5_episode_arrays(args.hdf5, args.start, args.end)
        hdf5_states = None
        og.sim.load_state(torch.tensor(state, dtype=torch.float32), serialized=True)
    prepared["prefix_ms"] = (time.perf_counter() - started) * 1000.0
    prepared["hdf5_states"] = hdf5_states if args.source_mode == "hdf5_states" else None
    prepared["actions"] = np.asarray(cached_source.actions) if cached_source is not None else actions

    sandwich = next(obj for obj in env.scene.objects if obj.name == args.object)
    source_pos = np.asarray(sandwich.get_position().detach().cpu())
    source_orn = np.asarray(sandwich.get_orientation().detach().cpu())
    prepared["source_pose"] = pose_to_matrix_xyzw(source_pos, source_orn)
    prepared["source_orn"] = source_orn
    for _ in range(2):
        og.sim.step_physics()
    prepared["baseline_dump"] = og.sim.dump_state(serialized=False)
    prepared["cache_source"] = cached_source
    prepared["digest"] = digest

    if args.dump_scene_geometry:
        _dump_scene_geometry(env, args)
    return prepared


def _dump_scene_geometry(env: Any, args: argparse.Namespace) -> None:
    """把全部物体位姿与 AABB 落盘，供离线核对场景规模。"""
    geom_objects = {}
    for obj in env.scene.objects:
        try:
            pos = np.asarray(obj.get_position().detach().cpu(), dtype=float).tolist()
            orn = np.asarray(obj.get_orientation().detach().cpu(), dtype=float).tolist()
            aabb_min = np.asarray(obj.aabb[0].detach().cpu(), dtype=float).tolist()
            aabb_max = np.asarray(obj.aabb[1].detach().cpu(), dtype=float).tolist()
        except Exception:  # noqa: BLE001
            continue
        geom_objects[str(obj.name)] = {
            "name": str(obj.name), "pos": pos, "orn_xyzw": orn,
            "aabb_min": aabb_min, "aabb_max": aabb_max,
        }
    geom_path = os.path.abspath(args.dump_scene_geometry)
    os.makedirs(os.path.dirname(geom_path), exist_ok=True)
    with open(geom_path, "w", encoding="utf-8") as handle:
        json.dump({"frame": int(args.start), "area_objects": geom_objects},
                  handle, indent=2, ensure_ascii=False)


def _store_cache(args: argparse.Namespace, out_dir: str, prepared: dict[str, Any]) -> None:
    """把本次前摇产物写入缓存条目；``meta.json`` 由缓存层最后落盘。"""
    digest = prepared.get("digest")
    if digest is None or args.source_cache_dir is None:
        return
    source_npz = os.path.join(out_dir, SOURCE_NPZ_NAME)
    if not os.path.isfile(source_npz):
        return
    source = load_source_path_npz(source_npz)
    errors_path = os.path.join(out_dir, SOURCE_JSON_NAME)
    if os.path.isfile(errors_path):
        decoded = read_json(errors_path)
        if isinstance(decoded, dict):
            # source_path.json 里除误差外还有 mode/grasp_source 等字符串，不能强制转 float。
            source.decode_errors = {str(key): value for key, value in decoded.items()}
    store_source_entry(
        args.source_cache_dir, digest, source=source,
        saver=lambda target: shutil.copy2(source_npz, os.path.join(target, SOURCE_NPZ_NAME)),
        meta={"hdf5": os.path.abspath(args.hdf5), "start": int(args.start),
              "end": int(args.end), "active_arm": str(args.active_arm),
              "object": str(args.object), "box": str(args.box),
              "source_mode": str(args.source_mode),
              "prefix_ms": round(float(prepared.get("prefix_ms", 0.0)), 1)},
    )


def _apply_safe_stack(effective: argparse.Namespace) -> None:
    """把统一安全栈展开成四个既有开关；未开启时不动任何参数。"""
    if not getattr(effective, "safe_stack", False):
        return
    effective.avoid_base_obstacles = True
    effective.avoid_arm_obstacles = True
    # 单臂任务：闲置臂一律改到底盘局部系收姿，避免被活动臂的旋转增量甩飞。
    effective.decouple_idle_arm = True
    if not effective.gate_wait_steps:
        effective.gate_wait_steps = 30


def _group_args(args: argparse.Namespace,
                settings: dict[str, Any] | None) -> argparse.Namespace:
    """把一个批清单分组解析成有效参数（未声明的键沿用命令行）。"""
    effective = argparse.Namespace(**vars(args))
    _apply_safe_stack(effective)
    if settings is None:
        if effective.out is None:
            effective.out = time.strftime("outputs/runs/pnp_tabletop_augmented_%Y%m%d_%H%M%S")
        return effective
    effective.out = settings["out"]
    for key in ("candidates_json", "tags"):
        if settings.get(key) is not None:
            # 清单把 tags 存成列表，任务侧只接受逗号串：在此统一折叠，避免下游 split 崩。
            value = normalize_tags(settings[key]) if key == "tags" else settings[key]
            setattr(effective, key, value)
    if "all" in settings:
        effective.all = bool(settings["all"])
    if "save_all_frames" in settings:
        effective.save_all_frames = bool(settings["save_all_frames"])
    if "skip_baseline" in settings:
        effective.skip_baseline = bool(settings["skip_baseline"])
    if "avoid_base_obstacles" in settings:
        effective.avoid_base_obstacles = bool(settings["avoid_base_obstacles"])
    for key in ("decouple_idle_arm", "avoid_arm_obstacles", "safe_stack"):
        if key in settings:
            setattr(effective, key, bool(settings[key]))
    for key in ("lift_clearance_z", "gate_wait_steps", "arm_obstacle_radius_scale"):
        if settings.get(key) is not None:
            setattr(effective, key, settings[key])
    if settings.get("qp_config") is not None:
        effective.qp_config = settings["qp_config"]
    _apply_safe_stack(effective)
    return effective


def _run_group(args: argparse.Namespace, effective: argparse.Namespace, env: Any,
               runtime: Any, cameras: dict[str, Any], prepared: dict[str, Any],
               camera_metadata: dict[str, Any],
               candidates: list[dict] | None = None,
               counter_from_json: str | None = None) -> dict[str, Any]:
    """执行一组候选并把摘要写回该组目录。"""
    out_dir = effective.out
    counter = effective.counter
    if effective.baseline_only:
        candidates, counter = [], counter or "countertop_kelker_0"
    elif candidates is None:
        candidates, counter_from_json = _load_candidates(
            effective.candidates_json, effective.tags, effective.all)
    counter = counter or counter_from_json
    if not effective.baseline_only and not counter:
        raise SystemExit("候选 JSON 未给出支撑台面，且未传 --counter")
    # 执行策略与 QP 覆盖项各构造一次：往下只传两个对象，不再逐参转发二十余个开关。
    execution = ExecutionConfig(
        wait_steps=args.wait_steps,
        save_all_frames=effective.save_all_frames,
        record_sim_states=bool(getattr(args, "record_sim_states", False)),
        approach_replay=args.approach_replay,
        active_arm=args.active_arm,
        decouple_idle_arm=effective.decouple_idle_arm,
        base_radius_m=args.base_radius,
        arm_obstacle_influence_m=args.arm_obstacle_influence_m,
        arm_obstacle_gain=args.arm_obstacle_gain,
        gate_wait_steps=effective.gate_wait_steps,
    )
    qp_request = QpRequest(
        config_path=effective.qp_config,
        preset=args.qp_preset,
        backend=args.qp_backend,
        cap_base_linear=args.cap_base_linear,
        base_weight=args.base_weight,
        base_weight_cap=args.base_weight_cap,
        waist_weight=args.waist_weight,
        manipulability_weight=args.manipulability_weight,
        track_left=not args.no_track_left,
        track_right=not args.no_track_right,
        lock_base=args.lock_base,
    )
    summary = run_pnp_augmentation(
        env, runtime, prepared["baseline_dump"], prepared["actions"], candidates, out_dir,
        args.object, args.box, args.board, counter,
        prepared["source_pose"], prepared["source_orn"],
        settle_steps=args.settle_steps, cameras=cameras,
        run_baseline=not effective.skip_baseline,
        execution_config=execution,
        qp_request=qp_request,
        hdf5_states=prepared["hdf5_states"],
        source_path_override=prepared["cache_source"],
        avoid_base_obstacles=effective.avoid_base_obstacles,
        avoid_arm_obstacles=effective.avoid_arm_obstacles,
        lift_clearance_z_m=effective.lift_clearance_z,
        arm_obstacle_radius_scale=effective.arm_obstacle_radius_scale,
    )
    summary["camera"] = camera_metadata
    if prepared.get("cache_source") is not None and args.source_mode == "hdf5_states":
        # 缓存命中时没有 hdf5_states 可传，编排层会按 replay 记录；这里恢复真实模式。
        summary["control"]["source_mode"] = "hdf5_states"
    with open(os.path.join(out_dir, "camera.json"), "w", encoding="utf-8") as handle:
        json.dump(camera_metadata, handle, indent=2, ensure_ascii=False)
    return summary


def _summary_payload(summary: dict[str, Any], out_dir: str,
                     camera_metadata: dict[str, Any]) -> dict[str, Any]:
    """把编排摘要裁剪成对外 JSON 结构。"""
    return {
        "out_dir": os.path.abspath(out_dir),
        "camera": camera_metadata,
        "source": summary["source"],
        "baseline_raw": summary["baseline_raw"],
        "baseline_wbc": summary["baseline_wbc"],
        "candidates": [{
            "tag": item.get("tag"),
            "status": item.get("status"),
            "initial_state_legal": item.get("initial_state_legal"),
            "delta_translation_m": item.get("delta_translation_m"),
            "wbc": item.get("wbc"),
        } for item in summary["candidates"]],
    }


def main(argv: Sequence[str] | None = None) -> None:
    """解析参数、建环境并执行 PnP 候选增广（单组或批清单多组）。

    输入: argv: 参数列表；None 时读 ``sys.argv``。
    输出: 无返回值（推送到标准输出的 JSON 摘要即结果）。
    失败行为:
      · 运行目录已存在且非空、无可用相机、候选 JSON 缺 tag 时抛 ``SystemExit`` / ``ValueError``；
        批清单下单组失败记录到该组 ``error`` 字段并继续，最终以非零退出码结束；
        仿真异常原样上抛，并在 ``finally`` 里关闭环境。
    """
    args = _resolve_args(argv)

    groups: list[tuple[str | None, dict[str, Any] | None]] = [(None, None)]
    if args.batch_manifest:
        manifest = load_batch_manifest(args.batch_manifest)
        groups = [(group.name, manifest.resolved(group)) for group in manifest.groups]

    # 建环境之前先把所有输出目录、候选与必中缓存校验一遍，避免白跑一次 140 s 冷启动。
    planned: list[tuple[argparse.Namespace, list[dict] | None, str | None]] = []
    for group_name, settings in groups:
        effective = _group_args(args, settings)
        if os.path.exists(effective.out) and os.listdir(effective.out):
            raise SystemExit(f"运行目录已存在且非空，拒绝覆盖: {effective.out}")
        candidates = None
        counter_from_json = None
        if not effective.baseline_only:
            candidates, counter_from_json = _load_candidates(
                effective.candidates_json, effective.tags, effective.all)
            if not effective.counter and not counter_from_json:
                raise SystemExit("候选 JSON 未给出支撑台面，且未传 --counter")
        planned.append((effective, candidates, counter_from_json))

    camera = _resolve_camera(args)
    digest = _cache_digest(args)
    _verify_required_cache_hit(args, digest)

    for effective, _, _ in planned:
        os.makedirs(effective.out, exist_ok=False)

    import omnigibson as og  # 延迟导入：参数/YAML/缓存全部过关后再加载仿真引擎
    import torch

    results: list[dict[str, Any]] = []
    with safe_simulation_shutdown(og):
        env, _, _, _ = build_behavior_environment(
            args.hdf5, review_camera=camera["review_camera"],
            camera_specs=camera["camera_specs"])
        cameras = external_cameras(env) if not camera["no_camera"] else {}
        cameras = {name: sensor for name, sensor in cameras.items()
                   if name in camera["camera_names"]}
        if not camera["no_camera"] and not cameras:
            raise SystemExit("没有可用展示相机，无法保留关键帧")
        camera_metadata = _camera_metadata(args, camera, cameras)
        session = SimulationSession(og=og, env=env, robot=env.scene.robots[0],
                                    torch=torch, config={})
        prepared = _prepare_scene(args, env, session, digest)
        runtime = R1ProRobotRuntime(og, env, env.scene.robots[0], torch)
        cold_start = {
            "cache_enabled": digest is not None,
            "source_hit": bool(prepared["source_hit"]),
            "prefix_ms": round(float(prepared["prefix_ms"]), 1),
            "cache_warnings": prepared["cache_warnings"],
        }
        store_failed = False
        for index, (effective, group_candidates, counter_from_json) in enumerate(planned):
            payload: dict[str, Any]
            try:
                summary = _run_group(args, effective, env, runtime, cameras,
                                     prepared, camera_metadata, group_candidates,
                                     counter_from_json)
                payload = _summary_payload(summary, effective.out, camera_metadata)
            except BaseException as exc:  # noqa: BLE001 - 单组失败不拖垮其余分组
                if len(planned) == 1:
                    raise
                payload = {"out_dir": os.path.abspath(effective.out),
                           "error": f"{type(exc).__name__}: {exc}"}
                store_failed = True
            results.append(payload)
            if index == 0 and digest is not None and not prepared["source_hit"]:
                try:
                    _store_cache(args, effective.out, prepared)
                except Exception as exc:  # noqa: BLE001 - 缓存写失败不影响主流程
                    cold_start["cache_warnings"].append(f"写入缓存失败: {exc}")
            if len(planned) > 1:
                # 同一进程内的后续分组复用同一份前摇，跳过再次回放源路径。
                cold_start["warm_reuse"] = True
                prepared["cache_source"] = prepared.get("cache_source") or _cached_source(
                    args, digest, effective.out)

        run_config = _run_config_snapshot(args)
        if len(results) == 1 and args.batch_manifest is None:
            payload: dict[str, Any] = dict(results[0])
            payload["cold_start"] = cold_start
            payload["run_config"] = run_config
        else:
            payload = {"cold_start": cold_start, "run_config": run_config, "runs": results}
        # 必须在 with 内落盘：退出 with 时 og.shutdown() 会直接终止进程，之后的代码跑不到。
        write_json(os.path.join(results[0]["out_dir"], SUMMARY_NAME), payload)
        try:
            print(json.dumps(payload, ensure_ascii=False, indent=2, default=str), flush=True)
        except Exception:  # noqa: BLE001 - 标准输出被关闭时忽略，汇总已经落盘
            pass
        if store_failed:
            raise SystemExit(1)


def _cached_source(args: argparse.Namespace, digest: str | None, out_dir: str) -> Any:
    """同一进程内后续分组复用首组产出的源路径，避免重复回放。"""
    source_npz = os.path.join(out_dir, SOURCE_NPZ_NAME)
    if os.path.isfile(source_npz):
        return load_source_path_npz(source_npz)
    if digest is not None and args.source_cache_dir:
        _, source = load_source_entry(args.source_cache_dir, digest, load_source_path_npz)
        return source
    return None


if __name__ == "__main__":
    raise SystemExit(main())
