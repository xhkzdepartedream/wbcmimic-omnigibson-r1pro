"""PnP 台面增广编排：源回放、候选初态、D(k) 与 WBC 执行。"""
from __future__ import annotations

import copy
import os
from typing import Any

import numpy as np

from wbog.core.geometry.end_effector_targets import transform_end_effector_targets_per_frame
from wbog.data.storage.json_files import write_json
from ..candidates.settle_check import prepare_candidate
from .controller import build_delta_profile, run_controller_trajectory
from ..setup.source_path import PnpSourcePath, record_source_path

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
    cap_base_linear: float = 0.35,
    base_weight: float = 0.01,
    save_all_frames: bool = False,
    approach_replay: bool = False,
    track_left: bool = True,
    track_right: bool = True,
    lock_base: bool = False,
    base_weight_cap: float = 1000.0,
    waist_weight: float | None = None,
    manipulability_weight: float = 1.0,
    qp_backend: str = "osqp",
) -> dict[str, Any]:
    """回放源动作、构造分段增量并在候选初态上执行 WBC 增广。"""
    import omnigibson as og

    os.makedirs(out_dir, exist_ok=True)
    by_name = {obj.name: obj for obj in env.scene.objects}
    if box_name not in by_name:
        raise ValueError(f"场景缺少放置盒 {box_name}")

    og.sim.load_state(copy.deepcopy(baseline_dump), serialized=False)
    source = record_source_path(env, runtime, actions, object_name, box_name, out_dir, cameras)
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
                    "cap_base_linear": float(cap_base_linear),
                    "base_weight": float(base_weight),
                    "approach_replay": bool(approach_replay),
                    "track_left": bool(track_left),
                    "track_right": bool(track_right),
                    "lock_base": bool(lock_base),
                    "base_weight_cap": float(base_weight_cap),
                    "waist_weight": None if waist_weight is None else float(waist_weight),
                    "manipulability_weight": float(manipulability_weight),
                    "qp_backend": str(qp_backend)},
        "candidates": [],
    }

    # shortcut: 首等待用 command_targets[close_start]，仍是初始物体位姿的全局 Δ；若预抓取仍不可达，再改成 close 帧的物体相对位姿。
    if source.close_start is None:
        raise ValueError("源路径缺少 close_start，无法从预抓取帧开始候选轨迹")

    if run_baseline:
        baseline_dir = os.path.join(out_dir, "baseline_wbc")
        os.makedirs(baseline_dir, exist_ok=True)
        og.sim.load_state(copy.deepcopy(baseline_dump), serialized=False)
        summary["baseline_wbc"] = run_controller_trajectory(
            env, runtime, source, source.targets, baseline_dir,
            object_name, box_name, cameras,
            wait_steps=wait_steps, cap_base_linear=cap_base_linear,
            base_weight=base_weight, start_index=0, save_all_frames=save_all_frames,
            track_left=track_left, track_right=track_right, lock_base=lock_base,
            base_weight_cap=base_weight_cap, waist_weight=waist_weight,
            manipulability_weight=manipulability_weight, qp_backend=qp_backend)
        summary["baseline_wbc"]["control_dt"] = 1.0 / 30.0

    for candidate in candidates:
        tag = candidate["tag"]
        candidate_dir = os.path.join(out_dir, tag)
        os.makedirs(candidate_dir, exist_ok=True)
        prepared = prepare_candidate(
            env, baseline_dump, candidate, source_orientation,
            object_name, board_name, counter_name, settle_steps)
        record = dict(prepared["record"])
        if not prepared["legal"]:
            record.update(status="INITIAL_STATE_ILLEGAL", wbc=None)
            write_json(os.path.join(candidate_dir, "record.json"), record)
            summary["candidates"].append(record)
            continue
        if source.release_step is None:
            record["profile_warning"] = "源回放未记录释放步，D(k) 保持到末帧"
        transforms, delta = build_delta_profile(
            source_pose, prepared["pose"], source.grasp_step,
            source.release_step, len(source.actions))
        transformed_targets = build_candidate_targets(source.targets, transforms)
        object_reference = np.einsum("tij,tjk->tik", transforms, source.object_pose)
        np.savez_compressed(os.path.join(candidate_dir, "object_reference.npz"),
                            reference=object_reference)
        np.savez_compressed(os.path.join(candidate_dir, "delta_profile.npz"),
                            transforms=transforms, delta=delta)
        record["delta_translation_m"] = delta[:3, 3].tolist()
        record["transformed_targets"] = True
        record["wbc"] = run_controller_trajectory(
            env, runtime, source, transformed_targets, candidate_dir,
            object_name, box_name, cameras,
            wait_steps=wait_steps, cap_base_linear=cap_base_linear,
            base_weight=base_weight, start_index=source.close_start,
            save_all_frames=save_all_frames, approach_replay=approach_replay,
            track_left=track_left, track_right=track_right, lock_base=lock_base,
            base_weight_cap=base_weight_cap, waist_weight=waist_weight,
            manipulability_weight=manipulability_weight, qp_backend=qp_backend)
        wbc = record["wbc"]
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
