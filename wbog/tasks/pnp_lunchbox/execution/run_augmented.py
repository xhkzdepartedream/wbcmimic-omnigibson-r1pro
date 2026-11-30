"""PnP 轨迹增广的命令入口：解析参数、建环境、恢复源起点后调用任务包。

薄壳职责：解析参数、按任务 YAML 装配外部相机、按 HDF5 建环境并恢复源起点帧，
然后调用 ``wbog.tasks.pnp_lunchbox.execution.orchestration.run_pnp_augmentation``。候选提议来自已有物理
筛查或 ``screen_candidates`` 输出的 ``proposals`` 字段，本入口不重新采样，
也不覆盖旧运行。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Sequence

import torch

import numpy as np

import omnigibson as og  # noqa: E402
from wbog.tasks.pnp_lunchbox.setup.env import (  # noqa: E402
    build_environment,
    external_cameras,
    resolve_pnp_camera_from_config,
)
from wbog.core.geometry.rigid_transforms import pose_to_matrix_xyzw  # noqa: E402
from wbog.data.storage.behavior_hdf5_demonstrations import (  # noqa: E402
    load_hdf5_episode_arrays,
    load_hdf5_episode_states,
    load_hdf5_prefix_states,
)
from wbog.tasks.pnp_lunchbox import run_pnp_augmentation  # noqa: E402
from wbog.runtime.sim.r1pro_robot_runtime import R1ProRobotRuntime  # noqa: E402
from wbog.runtime.sim.omnigibson_session import safe_simulation_shutdown  # noqa: E402

DEFAULT_OBJECT = "club_sandwich_209"
DEFAULT_BOX = "packing_box_210"
DEFAULT_BOARD = "chopping_board_211"
DEFAULT_CANDIDATES = "outputs/runs/pnp_tabletop_random_20261123/comparison.json"


def _load_candidates(path: str, tags: str | None, use_all: bool) -> tuple[list[dict], str | None]:
    """从既有物理筛查结果读取候选提议与支撑台面名。"""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    proposals = [item for item in data.get("proposals", []) if item.get("tag") != "baseline"]
    if not use_all:
        wanted = {item.strip() for item in (tags or "cand_00,cand_04").split(",") if item.strip()}
        proposals = [item for item in proposals if item.get("tag") in wanted]
        missing = wanted - {item["tag"] for item in proposals}
        if missing:
            raise ValueError(f"候选结果缺少 tags: {sorted(missing)}")
    if not proposals:
        raise ValueError("没有可执行的候选")
    counter = (data.get("support_analysis") or {}).get("under_support_object")
    return proposals, counter


def main(argv: Sequence[str] | None = None) -> None:
    """解析参数、建环境并执行一次 PnP 候选增广。

    输入: argv: 参数列表；None 时读 ``sys.argv``。
    输出: 无返回值（推送到标准输出的 JSON 摘要即结果）。
    失败行为:
      · 运行目录已存在且非空、无可用相机、候选 JSON 缺 tag 时抛 ``SystemExit`` / ``ValueError``；
        仿真异常原样上抛，并在 ``finally`` 里关闭环境。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", default="/home/binjie/pnp_stage/episode_00120020.hdf5")
    parser.add_argument("--out", default=None, help="新运行目录；默认按时间戳生成")
    parser.add_argument("--candidates-json", default=DEFAULT_CANDIDATES)
    parser.add_argument("--start", type=int, default=1191)
    parser.add_argument("--end", type=int, default=1843)
    parser.add_argument("--object", default=DEFAULT_OBJECT)
    parser.add_argument("--box", default=DEFAULT_BOX)
    parser.add_argument("--board", default=DEFAULT_BOARD)
    parser.add_argument("--counter", default=None, help="支撑台面名；缺省取候选 JSON")
    parser.add_argument("--tags", default=None, help="逗号分隔的候选 tag；默认最近与最远")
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
    parser.add_argument("--active-arm", choices=("left", "right"), default="right",
                        help="抓取检测所使用的手臂（left 或 right）；默认 right")
    parser.add_argument("--source-mode", choices=("replay", "hdf5_states"), default="replay",
                        help="源目标解码方式：replay（默认开环重放）或 hdf5_states（逐帧真值零漂移解码）")
    parser.add_argument("--save-all-frames", action="store_true",
                        help="每步保存外部相机帧，用于导出连续视频")
    parser.add_argument("--approach-replay", action="store_true",
                        help="逐帧重放接近段(0..close_start)，不做单目标伺服")
    parser.add_argument("--no-track-left", action="store_true",
                        help="左手不作为 QP 跟踪约束（仅受速度/限位与正则支配，通常保持不动）")
    parser.add_argument("--no-track-right", action="store_true",
                        help="右手不作为 QP 跟踪约束")
    parser.add_argument("--lock-base", action="store_true",
                        help="底盘三轴速度锁死为 0，仅求解手臂")
    parser.add_argument("--base-weight-cap", type=float, default=None,
                        help="底盘权重乘子上限 min(k, cap)；调低让底盘近目标时仍参与；缺省走 QP 配置/预设")
    parser.add_argument("--waist-weight", type=float, default=None,
                        help="腰部(躯干4轴)独立速度正则权重；缺省为 None，即沿用 y_weight")
    parser.add_argument("--manipulability-weight", type=float, default=None,
                        help="可操作度梯度项缩放系数；缺省走 QP 配置/预设，设 0.0 完全关闭该项")
    parser.add_argument("--qp-backend", default=None,
                        help="QP 求解后端；缺省走 QP 配置/预设，可选 daqp（需把 .deps 加入 PYTHONPATH）")
    parser.add_argument("--avoid-base-obstacles", action="store_true",
                        help="开启底盘二维避障半空间约束；默认关闭，关闭时与原有行为位级一致")
    parser.add_argument("--base-radius", type=float, default=0.40,
                        help="底盘避障用半径（米）；默认 0.40，来自 ep120020 轮电机实测 0.403 m")
    parser.add_argument("--review-camera-config", default="configs/tasks/pnp_lunchbox_v1.yaml",
                        help="任务 YAML；含随底盘与固定世界系机位定义")
    parser.add_argument("--camera", default="base",
                        help="回放取帧机位：none 为纯物理零渲染；或 base / center / world / YAML 机位键名")
    parser.add_argument("--dump-scene-geometry", default=None,
                        help="可选：在恢复到 args.start 初态后把全部场景物体 pos/orn_xyzw/aabb 落盘到指定 JSON")
    args = parser.parse_args(argv)

    out_dir = args.out or time.strftime("outputs/runs/pnp_tabletop_augmented_%Y%m%d_%H%M%S")
    if os.path.exists(out_dir) and os.listdir(out_dir):
        raise SystemExit(f"运行目录已存在且非空，拒绝覆盖: {out_dir}")
    os.makedirs(out_dir, exist_ok=False)
    if args.baseline_only:
        candidates, counter = [], args.counter or "countertop_kelker_0"
    else:
        candidates, counter_from_json = _load_candidates(
            args.candidates_json, args.tags, args.all)
        counter = args.counter or counter_from_json
        if not counter:
            raise SystemExit("候选 JSON 未给出支撑台面，且未传 --counter")

    no_camera = str(args.camera).strip().lower() == "none"
    if no_camera:
        camera_spec = None
        camera_key, camera_mode = "none", "none"
        camera_specs = []
        review_camera = None
        camera_names: set[str] = set()
    else:
        camera_spec, camera_key, camera_mode = resolve_pnp_camera_from_config(
            args.review_camera_config, args.camera)
        if camera_mode == "mount":
            camera_specs = [camera_spec]
            review_camera = None
        else:
            camera_specs = None
            review_camera = camera_spec
        camera_names = {camera_spec["name"]}

    env = None
    with safe_simulation_shutdown(og):
        env, _, _, _ = build_environment(
            args.hdf5, review_camera=review_camera, camera_specs=camera_specs)
        cameras = external_cameras(env) if not no_camera else {}
        cameras = {name: sensor for name, sensor in cameras.items() if name in camera_names}
        if not no_camera and not cameras:
            raise SystemExit("没有可用展示相机，无法保留关键帧")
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
        sandwich = next(obj for obj in env.scene.objects if obj.name == args.object)
        source_pos = np.asarray(sandwich.get_position().detach().cpu())
        source_orn = np.asarray(sandwich.get_orientation().detach().cpu())
        source_pose = pose_to_matrix_xyzw(source_pos, source_orn)
        for _ in range(2):
            og.sim.step_physics()
        baseline_dump = og.sim.dump_state(serialized=False)
        if args.dump_scene_geometry:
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
                    "name": str(obj.name),
                    "pos": pos,
                    "orn_xyzw": orn,
                    "aabb_min": aabb_min,
                    "aabb_max": aabb_max,
                }
            geom_path = os.path.abspath(args.dump_scene_geometry)
            os.makedirs(os.path.dirname(geom_path), exist_ok=True)
            with open(geom_path, "w", encoding="utf-8") as handle:
                json.dump({"frame": int(args.start), "area_objects": geom_objects},
                          handle, indent=2, ensure_ascii=False)
        runtime = R1ProRobotRuntime(og, env, env.scene.robots[0], torch)
        summary = run_pnp_augmentation(
            env, runtime, baseline_dump, actions, candidates, out_dir,
            args.object, args.box, args.board, counter,
            source_pose, source_orn, args.settle_steps, cameras,
            run_baseline=not args.skip_baseline,
            wait_steps=args.wait_steps,
            cap_base_linear=args.cap_base_linear,
            base_weight=args.base_weight, save_all_frames=args.save_all_frames,
            approach_replay=args.approach_replay,
            track_left=not args.no_track_left,
            track_right=not args.no_track_right,
            lock_base=args.lock_base,
            base_weight_cap=args.base_weight_cap,
            waist_weight=args.waist_weight,
            manipulability_weight=args.manipulability_weight,
            qp_backend=args.qp_backend,
            qp_preset=args.qp_preset,
            qp_config_path=args.qp_config,
            active_arm=args.active_arm,
            hdf5_states=hdf5_states,
            avoid_base_obstacles=args.avoid_base_obstacles,
            base_radius_m=args.base_radius)
        capture = {"control_dt": 1.0 / 30.0, "frame_stride": 1}
        camera_metadata = {
            "selection": args.camera,
            "preset": camera_key,
            "mode": camera_mode,
            "source": "project_yaml" if not no_camera else "none",
            "config_path": os.path.abspath(args.review_camera_config),
            "cameras": sorted(cameras),
            "capture": capture,
            "encode_fps": 1.0 / (capture["control_dt"] * capture["frame_stride"]),
        }
        if camera_spec is not None:
            camera_metadata.update({
                "position": camera_spec["position"],
                "orientation_xyzw": camera_spec["orientation"],
                "image_width": camera_spec["sensor_kwargs"]["image_width"],
                "image_height": camera_spec["sensor_kwargs"]["image_height"],
            })
            if camera_mode == "mount":
                camera_metadata["mount"] = "base_link"
        summary["camera"] = camera_metadata
        with open(os.path.join(out_dir, "camera.json"), "w", encoding="utf-8") as handle:
            json.dump(camera_metadata, handle, indent=2, ensure_ascii=False)
        print(json.dumps({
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
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
