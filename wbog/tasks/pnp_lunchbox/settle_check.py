"""PnP 候选初态：从基线恢复、搬物沉降与合法性检查。

支撑面判定（``evaluate_support_contacts`` / ``resolve_required_supports``）与接触/机器人
恢复原语已下沉到 ``wbog/runtime/sim/scene_probe.py``，本模块只保留薄转发，对外名字不变。
"""
from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np

from wbog.core.geometry.rigid_transforms import pose_to_matrix_xyzw
from wbog.runtime.sim.scene_probe import (
    _robot_field_diffs,
    _robot_signature,
    contact_objects,
    evaluate_support_contacts,
    query_aabb_overlaps,
    resolve_required_supports,
)
from wbog.runtime.sim.trajectory_source import to_numpy

STABILITY_LIN_MPS = 0.02
STABILITY_ANG_RPS = 0.1
ORIENTATION_TOL_DEG = 25.0
MAX_SETTLE_SLIDE_M = 0.10


def prepare_candidate(
    env: Any,
    baseline_dump: Any,
    candidate: dict[str, Any],
    source_orientation: np.ndarray,
    object_name: str,
    board_name: str,
    counter_name: str,
    settle_steps: int = 60,
    required_supports: Sequence[str] | None = None,
) -> dict[str, Any]:
    """从基线快照恢复，把物体放到候选提议位姿，物理沉降并检查初态合法性。

    若 ``required_supports`` 显式给定，或候选字典带有 ``required_support`` / ``start_surface``
    （且属于允许支撑面），则强制要求沉降后接触到对应必含支撑面，防止物体滑落到相邻低台面却被误判合法。
    """
    import omnigibson as og
    import torch

    by_name = {obj.name: obj for obj in env.scene.objects}
    sand = by_name[object_name]
    robot = env.scene.robots[0]
    og.sim.load_state(copy.deepcopy(baseline_dump), serialized=False)

    robot_state = robot.dump_state(serialized=False)
    robot_reference = _robot_signature(robot)
    xy, z = candidate["proposal_xy"], candidate["proposal_z"]
    position = torch.tensor([xy[0], xy[1], z], dtype=torch.float32,
                            device=sand.get_position().device)
    orientation = torch.tensor(source_orientation, dtype=torch.float32, device=position.device)
    sand.set_position_orientation(position, orientation)
    try:
        sand.set_linear_velocity(torch.zeros(3, device=position.device))
        sand.set_angular_velocity(torch.zeros(3, device=position.device))
        sand.wake()
    except Exception:  # noqa: BLE001 - 部分刚体无显式速度接口
        pass
    for _ in range(settle_steps):
        og.sim.step_physics()
    robot.load_state(robot_state, serialized=False)
    # empty_is_inf 保持历史口径：字段缺失按「未恢复」处理，不静默放行。
    robot_diffs = _robot_field_diffs(robot, robot_reference, empty_is_inf=True)
    robot_restore_diff = max(robot_diffs.values()) if robot_diffs else 0.0

    settled_position = to_numpy(sand.get_position())
    settled_orientation = to_numpy(sand.get_orientation())
    pose = pose_to_matrix_xyzw(settled_position, settled_orientation)
    linear = float(np.linalg.norm(to_numpy(sand.get_linear_velocity())))
    angular = float(np.linalg.norm(to_numpy(sand.get_angular_velocity())))
    contacts = contact_objects(env, sand)
    allowed_supports = [name for name in (board_name, counter_name) if name]
    effective_required = resolve_required_supports(candidate, allowed_supports, required_supports)
    support_check = evaluate_support_contacts(contacts, allowed_supports, effective_required)
    supports = support_check["supports"]
    forbidden = support_check["forbidden"]
    orientation_delta = 0.0
    if np.isfinite(settled_orientation).all() and np.linalg.norm(settled_orientation) > 0:
        q1 = settled_orientation / np.linalg.norm(settled_orientation)
        q2 = np.asarray(source_orientation) / np.linalg.norm(source_orientation)
        dot = min(1.0, abs(float(np.dot(q1, q2))))
        orientation_delta = float(np.degrees(2.0 * np.arccos(dot)))
    slide = float(np.linalg.norm(settled_position - np.array([xy[0], xy[1], z])))
    nearby = [obj for obj in env.scene.objects if obj is not sand
              and float(np.linalg.norm(to_numpy(obj.get_position()) - settled_position)) < 0.35]
    overlaps = query_aabb_overlaps(sand, nearby, margin_m=1e-3)
    legality = {
        "supported": bool(support_check["supported"]),
        "required_support_matched": bool(support_check["required_support_matched"]),
        "stable": bool(linear <= STABILITY_LIN_MPS and angular <= STABILITY_ANG_RPS),
        "no_forbidden_contact": bool(support_check["no_forbidden_contact"]),
        "orientation_ok": bool(orientation_delta <= ORIENTATION_TOL_DEG),
        "not_slid_off": bool(slide <= MAX_SETTLE_SLIDE_M),
        "robot_restored": bool(robot_restore_diff <= 1e-4),
    }
    return {
        "pose": pose,
        "legal": all(legality.values()),
        "record": {
            "tag": candidate.get("tag"),
            "proposal_pos": [float(xy[0]), float(xy[1]), float(z)],
            "settled_pos": settled_position.tolist(),
            "settled_orn": settled_orientation.tolist(),
            "settled_linear_speed": linear,
            "settled_angular_speed": angular,
            "settled_slide_m": slide,
            "orientation_delta_deg": orientation_delta,
            "robot_restore_max_diff": robot_restore_diff,
            "robot_restore_diffs": robot_diffs,
            "contact_objects": contacts,
            "support_objects": supports,
            "required_supports": effective_required,
            "forbidden_contacts": forbidden,
            "aabb_overlap_objects": overlaps,
            "legality_checks": legality,
            "initial_state_legal": all(legality.values()),
        },
    }
