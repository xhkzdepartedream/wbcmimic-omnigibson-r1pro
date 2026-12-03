"""PnP 台面增广编排：源回放、候选初态、D(k) 与 WBC 执行。"""
from __future__ import annotations

import copy
import os
from dataclasses import replace
from typing import Any

import numpy as np

from wbog.core.geometry.end_effector_targets import transform_end_effector_targets_per_frame
from wbog.data.storage.json_files import write_json
from wbog.runtime.robots.r1pro_kinematics import default_guard_spheres, resolve_guard_spheres
from wbog.runtime.sim.environment import flush_render_pipeline
from wbog.runtime.sim.scene_probe import extract_planar_obstacles, extract_spatial_obstacles
from wbog.runtime.sim.trajectory_stepper import ExecutionConfig
from .settle_check import prepare_candidate
from .controller import build_delta_profile, run_controller_trajectory
from wbog.runtime.sim.trajectory_source import (
    DecodedSourcePath,
    record_source_path,
    record_source_path_from_hdf5_states,
    save_source_path_npz,
)

def build_candidate_targets(source_targets: np.ndarray, transforms: np.ndarray) -> np.ndarray:
    """构造候选双臂目标：左右臂都左乘 D(k)，跟随变换后的轨迹。"""
    arms = [transform_end_effector_targets_per_frame(source_targets[:, i], transforms)
            for i in range(source_targets.shape[1])]
    return np.stack(arms, axis=1)


def run_pnp_augmentation(
    env: Any,
    runtime: Any,
    baseline_dump: Any,
    actions: np.ndarray,
    candidates: list[dict[str, Any]],
    out_dir: str,
    object_name: str,
    box_name: str,
    board_name: str,
    counter_name: str,
    source_pose: np.ndarray,
    source_orientation: np.ndarray,
    settle_steps: int = 60,
    cameras: dict[str, Any] | None = None,
    run_baseline: bool = True,
    wait_steps: int = 500,
    cap_base_linear: float | None = None,
    base_weight: float | None = None,
    save_all_frames: bool = False,
    approach_replay: bool = False,
    track_left: bool = True,
    track_right: bool = True,
    lock_base: bool = False,
    base_weight_cap: float | None = None,
    waist_weight: float | None = None,
    manipulability_weight: float | None = None,
    qp_backend: str | None = None,
    qp_preset: str | None = None,
    qp_config_path: str | None = None,
    frozen: Any = None,
    active_arm: str = "right",
    hdf5_states: Any = None,
    source_path_override: DecodedSourcePath | None = None,
    avoid_base_obstacles: bool = False,
    base_radius_m: float = 0.40,
    base_obstacle_margin_m: float = 0.03,
    base_obstacle_influence_m: float = 0.25,
    base_obstacle_gain: float = 3.0,
    decouple_idle_arm: bool = False,
    lift_clearance_z_m: float | None = None,
    avoid_arm_obstacles: bool = False,
    arm_guard_spheres: list[dict[str, Any]] | None = None,
    arm_obstacle_influence_m: float = 0.12,
    arm_obstacle_gain: float = 1.0,
    arm_obstacle_radius_scale: float = 1.0,
    gate_wait_steps: int = 0,
) -> dict[str, Any]:
    """回放源动作、构造分段增量并在候选初态上执行 WBC 增广。

    ``qp_preset`` 非空时由 ``controller.build_qp_config`` 先取预设（legacy/daqp/pink_t11），
    再叠加显式传入的覆盖项；未传的覆盖项保持 None，不静默覆盖预设值。
    """
    import omnigibson as og

    os.makedirs(out_dir, exist_ok=True)
    by_name = {obj.name: obj for obj in env.scene.objects}
    if box_name not in by_name:
        raise ValueError(f"场景缺少放置盒 {box_name}")

    og.sim.load_state(copy.deepcopy(baseline_dump), serialized=False)
    if source_path_override is not None:
        # 前摇缓存命中时直接复用已验证的源路径，省掉 790 帧逐帧回放。
        source = source_path_override
        save_source_path_npz(out_dir, source)
    elif hdf5_states is not None:
        source = record_source_path_from_hdf5_states(
            env, runtime, actions, hdf5_states, object_name, box_name, out_dir, cameras,
            active_arm=active_arm)
    else:
        source = record_source_path(
            env, runtime, actions, object_name, box_name, out_dir, cameras,
            active_arm=active_arm)
    write_json(os.path.join(out_dir, "source_path.json"), source.decode_errors)
    summary: dict[str, Any] = {
        "source": {
            "grasp_step": source.grasp_step,
            "release_step": source.release_step,
            "close_start": source.close_start,
            "release_start": source.release_start,
            "decode_errors": source.decode_errors,
        },
        "baseline_raw": {
            "grasp_step": source.grasp_step,
            "release_step": source.release_step,
            "final_object_pos": source.object_pose[-1][:3, 3].tolist(),
            "final_distance_to_box_m": float(np.linalg.norm(
                source.object_pose[-1][:3, 3] - source.box_pose[-1][:3, 3])),
        },
        "baseline_wbc": None,
        "control": {"wait_steps": int(wait_steps),
                    "cap_base_linear": None if cap_base_linear is None else float(cap_base_linear),
                    "base_weight": None if base_weight is None else float(base_weight),
                    "approach_replay": bool(approach_replay),
                    "track_left": bool(track_left),
                    "track_right": bool(track_right),
                    "lock_base": bool(lock_base),
                    "base_weight_cap": (None if base_weight_cap is None
                                        else float(base_weight_cap)),
                    "waist_weight": None if waist_weight is None else float(waist_weight),
                    "manipulability_weight": (None if manipulability_weight is None
                                              else float(manipulability_weight)),
                    "qp_backend": None if qp_backend is None else str(qp_backend),
                    "qp_preset": qp_preset,
                    "qp_config_path": qp_config_path,
                    "active_arm": str(active_arm),
                    "source_mode": "hdf5_states" if hdf5_states is not None else "replay",
                    "avoid_base_obstacles": bool(avoid_base_obstacles),
                    "base_radius_m": float(base_radius_m),
                    "base_obstacle_margin_m": float(base_obstacle_margin_m),
                    "base_obstacle_influence_m": float(base_obstacle_influence_m),
                    "base_obstacle_gain": float(base_obstacle_gain),
                    "decouple_idle_arm": bool(decouple_idle_arm),
                    "lift_clearance_z_m": (None if lift_clearance_z_m is None
                                           else float(lift_clearance_z_m)),
                    "avoid_arm_obstacles": bool(avoid_arm_obstacles),
                    "arm_obstacle_influence_m": float(arm_obstacle_influence_m),
                    "arm_obstacle_gain": float(arm_obstacle_gain),
                    "arm_obstacle_radius_scale": float(arm_obstacle_radius_scale),
                    "gate_wait_steps": int(gate_wait_steps)},
        "base_obstacle_avoidance": None,
        "arm_obstacle_avoidance": None,
        "candidates": [],
    }
    base_obstacles = []
    if avoid_base_obstacles:
        extraction = extract_planar_obstacles(
            env, robot=env.scene.robots[0],
            exclude_names=(object_name, box_name, board_name))
        base_obstacles = extraction["obstacles"]
        avoidance = {
            "enabled": True,
            "base_radius_m": float(base_radius_m),
            "margin_m": float(base_obstacle_margin_m),
            "influence_distance_m": float(base_obstacle_influence_m),
            "approach_gain": float(base_obstacle_gain),
            "obstacle_names": [item.name for item in base_obstacles],
            "obstacles": [{"name": item.name, "min_xy": list(item.min_xy),
                           "max_xy": list(item.max_xy)} for item in base_obstacles],
            "extraction": {key: value for key, value in extraction.items() if key != "obstacles"},
        }
        summary["base_obstacle_avoidance"] = avoidance
        write_json(os.path.join(out_dir, "base_obstacles.json"), avoidance)

    arm_obstacles: list[Any] = []
    arm_obstacle_exempt: dict[str, dict[str, Any]] = {}
    guard_spheres: list[dict[str, Any]] = []
    skipped_guard_links: list[str] = []
    if avoid_arm_obstacles:
        specs = arm_guard_spheres if arm_guard_spheres is not None else default_guard_spheres()
        guard_spheres, skipped_guard_links = resolve_guard_spheres(
            runtime.kinematic_model, specs, radius_scale=arm_obstacle_radius_scale)
        # 手臂球体只关心固体几何：微波炉门/抽屉等可动附件同样会擦碰，故 3D 版不要求 fixed_base。
        # 只排除被操作物与放置容器（抓取目标本身），支撑面/砧板留在障碍列表里，改为按球体+窗口豁免。
        extraction3d = extract_spatial_obstacles(
            env, robot=env.scene.robots[0],
            exclude_names=(object_name, box_name),
            fixed_only=False,
            min_top_z_m=0.05)
        arm_obstacles = extraction3d["obstacles"]
        # 支撑面（台面/砧板）对**活动臂全部球体**全程豁免：抓取本来就要把手腕/手背压到支撑面上，
        # 3D 气囊若在贴近支撑面时拦截，夹爪会被顶在半空，门控只能空等、抓取直接落空。
        # 支撑面对**闲置臂**仍然生效（防止底盘大位移把闲置手拖进台面）。
        arm_prefix = f"{str(active_arm).strip().lower()}_"
        active_spheres = tuple(
            spec["name"] for spec in guard_spheres if str(spec["name"]).startswith(arm_prefix))
        full_window = [(0, 10**6)]
        arm_obstacle_exempt = {
            str(name): {"windows": full_window, "spheres": active_spheres}
            for name in (board_name, counter_name) if name and active_spheres
        }
        # 台面高度以下且顶面不高于抓取手部的家具（工作台/砧板/柜面）对活动臂同样不构成障碍：
        # 抓取本就要在这个高度上作业，若当成障碍会把手臂挡在半空，只能空等门控并错过物体。
        if active_spheres:
            grasp_index = int(source.grasp_step) if source.grasp_step is not None else 0
            local_active = 0 if str(active_arm).strip().lower() == "left" else 1
            targets = np.asarray(source.targets, dtype=np.float64)
            grasp_z = float(targets[grasp_index, local_active, 2, 3])
            for item in arm_obstacles:
                if float(item.high[2]) <= grasp_z + 0.05:
                    arm_obstacle_exempt.setdefault(
                        str(item.name), {"windows": full_window, "spheres": active_spheres})
        arm_avoidance = {
            "enabled": True,
            "influence_distance_m": float(arm_obstacle_influence_m),
            "gain": float(arm_obstacle_gain),
            "radius_scale": float(arm_obstacle_radius_scale),
            "spheres": [{"name": str(item.get("name", item["link"])),
                         "link": str(item["link"]),
                         "radius_m": float(item.get("radius", 0.0)),
                         "offset": [float(v) for v in item.get("offset", (0.0, 0.0, 0.0))]}
                        for item in guard_spheres],
            "skipped_links": sorted(set(skipped_guard_links)),
            "obstacle_names": [item.name for item in arm_obstacles],
            "obstacles": [{"name": item.name, "low": list(item.low), "high": list(item.high)}
                          for item in arm_obstacles],
            "exempt": {name: {"windows": [[lo, hi] for lo, hi in spec["windows"]],
                              "spheres": list(spec["spheres"])}
                       for name, spec in arm_obstacle_exempt.items()},
            "extraction": {key: value for key, value in extraction3d.items() if key != "obstacles"},
        }
        summary["arm_obstacle_avoidance"] = arm_avoidance
        write_json(os.path.join(out_dir, "arm_obstacles.json"), arm_avoidance)

    active_index = 0 if str(active_arm).strip().lower() == "left" else 1
    gate_candidates = [
        (source.close_start or 0) - 1,
        (source.release_step if source.release_step is not None else 0) - 1,
    ]
    candidate_gate_steps = tuple(sorted({step for step in gate_candidates if step > 0}))
    idle_reference = None
    # 执行开关只在两处差异：baseline 从第 0 帧逐帧跟源，候选从预抓取帧起并开伺服/避障/门控。
    # 共通部分先构一次，候选用 replace 派生，避免逐参转发时漏项或无意义地打开 baseline 的开关。
    common_execution = ExecutionConfig(
        control_dt=1.0 / 30.0,
        wait_steps=wait_steps,
        start_index=0,
        save_all_frames=save_all_frames,
        active_arm=active_arm,
        base_obstacles=base_obstacles,
        base_radius_m=base_radius_m,
        base_obstacle_margin_m=base_obstacle_margin_m,
        base_obstacle_influence_m=base_obstacle_influence_m,
        base_obstacle_gain=base_obstacle_gain,
    )
    baseline_execution = common_execution
    candidate_execution = replace(
        common_execution,
        start_index=source.close_start,
        approach_replay=approach_replay,
        decouple_idle_arm=decouple_idle_arm,
        idle_arm_reference=idle_reference,
        arm_obstacles=arm_obstacles,
        arm_guard_spheres=guard_spheres,
        arm_obstacle_influence_m=arm_obstacle_influence_m,
        arm_obstacle_gain=arm_obstacle_gain,
        arm_obstacle_exempt=arm_obstacle_exempt,
        gate_steps=candidate_gate_steps,
        gate_wait_steps=gate_wait_steps,
    )

    # shortcut: 首等待用 command_targets[close_start]，仍是初始物体位姿的全局 Δ；若预抓取仍不可达，再改成 close 帧的物体相对位姿。
    if source.close_start is None:
        raise ValueError("源路径缺少 close_start，无法从预抓取帧开始候选轨迹")

    if run_baseline:
        baseline_dir = os.path.join(out_dir, "baseline_wbc")
        os.makedirs(baseline_dir, exist_ok=True)
        og.sim.load_state(copy.deepcopy(baseline_dump), serialized=False)
        baseline_flush = 0
        if cameras:
            # 恢复初态只写物理，不刷新 RTX 管线；先冲一次渲染，首帧才是本轨迹画面。
            baseline_flush = flush_render_pipeline(og)
        summary["baseline_wbc"] = run_controller_trajectory(
            env, runtime, source, source.targets, baseline_dir,
            object_name, box_name, cameras,
            cap_base_linear=cap_base_linear, base_weight=base_weight,
            track_left=track_left, track_right=track_right, lock_base=lock_base,
            base_weight_cap=base_weight_cap, waist_weight=waist_weight,
            manipulability_weight=manipulability_weight, qp_backend=qp_backend,
            qp_preset=qp_preset, qp_config_path=qp_config_path, frozen=frozen,
            execution_config=baseline_execution)
        summary["baseline_wbc"]["control_dt"] = 1.0 / 30.0
        if cameras:
            summary["baseline_wbc"]["render_flush_passes"] = baseline_flush

    for candidate in candidates:
        tag = candidate["tag"]
        candidate_dir = os.path.join(out_dir, tag)
        os.makedirs(candidate_dir, exist_ok=True)
        prepared = prepare_candidate(
            env, baseline_dump, candidate, source_orientation,
            object_name, board_name, counter_name, settle_steps)
        record = dict(prepared["record"])
        if cameras:
            # 候选初态恢复同样不刷新渲染管线，逐候选冲掉上一条轨迹的残帧。
            record["render_flush_passes"] = flush_render_pipeline(og)
        if not prepared["legal"]:
            record.update(status="INITIAL_STATE_ILLEGAL", wbc=None)
            write_json(os.path.join(candidate_dir, "record.json"), record)
            summary["candidates"].append(record)
            continue
        if source.release_step is None:
            record["profile_warning"] = "源回放未记录释放步，D(k) 保持到末帧"
        lift_kwargs: dict[str, Any] = {}
        if lift_clearance_z_m is not None:
            lift_kwargs = {
                "clearance_z_m": float(lift_clearance_z_m),
                "source_eef_z": np.asarray(
                    source.targets[:, active_index, 2, 3], dtype=np.float64),
            }
        transforms, delta = build_delta_profile(
            source_pose, prepared["pose"], source.grasp_step,
            source.release_step, len(source.actions),
            place_delta=candidate.get("place_delta_m"), **lift_kwargs)
        transformed_targets = build_candidate_targets(source.targets, transforms)
        object_reference = np.einsum("tij,tjk->tik", transforms, source.object_pose)
        np.savez_compressed(os.path.join(candidate_dir, "object_reference.npz"),
                            reference=object_reference)
        np.savez_compressed(os.path.join(candidate_dir, "delta_profile.npz"),
                            transforms=transforms, delta=delta)
        record["delta_translation_m"] = delta[:3, 3].tolist()
        place_delta_raw = candidate.get("place_delta_m")
        record["place_delta_m"] = (
            [float(v) for v in place_delta_raw] if place_delta_raw is not None else [0.0, 0.0, 0.0]
        )
        goal_object_pos = source.object_pose[-1][:3, 3] + np.asarray(record["place_delta_m"], dtype=np.float64)
        record["goal_object_pos"] = goal_object_pos.tolist()
        record["transformed_targets"] = True
        record["wbc"] = run_controller_trajectory(
            env, runtime, source, transformed_targets, candidate_dir,
            object_name, box_name, cameras,
            cap_base_linear=cap_base_linear, base_weight=base_weight,
            track_left=track_left, track_right=track_right, lock_base=lock_base,
            base_weight_cap=base_weight_cap, waist_weight=waist_weight,
            manipulability_weight=manipulability_weight, qp_backend=qp_backend,
            qp_preset=qp_preset, qp_config_path=qp_config_path, frozen=frozen,
            execution_config=candidate_execution)
        wbc = record["wbc"]
        if wbc.get("final_object_pos") is not None:
            record["final_error_vs_goal_m"] = float(np.linalg.norm(
                np.asarray(wbc["final_object_pos"], dtype=np.float64) - goal_object_pos))
        record["timing"] = {
            "source_grasp_step": source.grasp_step,
            "candidate_grasp_step": wbc.get("grasp_step"),
            "candidate_grasp_source_index": wbc.get("grasp_source_index"),
            "source_release_step": source.release_step,
            "candidate_release_step": wbc.get("release_step"),
            "candidate_release_source_index": wbc.get("release_source_index"),
        }
        record["status"] = "EXECUTED"
        write_json(os.path.join(candidate_dir, "record.json"), record)
        summary["candidates"].append(record)

    write_json(os.path.join(out_dir, "comparison.json"), summary)
    return summary
