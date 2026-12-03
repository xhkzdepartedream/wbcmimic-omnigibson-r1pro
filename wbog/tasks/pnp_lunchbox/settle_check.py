"""PnP 候选初态：从基线恢复、搬物沉降与合法性检查。"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np

from wbog.core.geometry.rigid_transforms import pose_to_matrix_xyzw
from wbog.runtime.sim.scene_probe import link_object_map, object_for_prim
from wbog.runtime.sim.trajectory_source import to_numpy

STABILITY_LIN_MPS = 0.02
STABILITY_ANG_RPS = 0.1
ORIENTATION_TOL_DEG = 25.0
MAX_SETTLE_SLIDE_M = 0.10


def _contact_objects(env: Any, obj: Any, mapping: dict[str, str]) -> list[str]:
    """返回与 ``obj`` 接触的其它物体名。"""
    from omnigibson.utils.usd_utils import RigidContactAPI

    pairs = RigidContactAPI.get_contact_pairs(getattr(env.scene, "idx", 0), {obj}, None, True)
    names = []
    for _, other in pairs:
        name = object_for_prim(other, mapping)
        if name and name != obj.name and name not in names:
            names.append(name)
    return names


def _aabb_overlaps(target: Any, candidates: list[Any], margin: float = 1e-3) -> list[str]:
    """返回与 target 的 AABB 三轴重叠超过 margin 的候选物体名。"""
    tmin, tmax = to_numpy(target.aabb[0]), to_numpy(target.aabb[1])
    overlaps = []
    for obj in candidates:
        try:
            omin, omax = to_numpy(obj.aabb[0]), to_numpy(obj.aabb[1])
        except Exception:  # noqa: BLE001
            continue
        overlap = np.minimum(tmax, omax) - np.maximum(tmin, omin)
        if np.all(overlap > margin):
            overlaps.append(obj.name)
    return overlaps


def _robot_signature(robot: Any) -> dict[str, np.ndarray]:
    """记录机器人基座位姿/速度与关节位置/速度，用于沉降后恢复校验。"""
    position, orientation = robot.get_position_orientation()
    return {
        "base_pos": to_numpy(position),
        "base_orn": to_numpy(orientation),
        "base_lin": to_numpy(robot.get_linear_velocity()),
        "base_ang": to_numpy(robot.get_angular_velocity()),
        "joint_pos": to_numpy(robot.get_joint_positions()),
        "joint_vel": to_numpy(robot.get_joint_velocities()),
    }


def _robot_field_diffs(robot: Any, reference: dict[str, np.ndarray]) -> dict[str, float]:
    """返回机器人各显式字段与参考值的最大绝对差。"""
    current = _robot_signature(robot)
    diffs = {}
    for key, expected in reference.items():
        actual = np.asarray(current[key], dtype=np.float64)
        expected = np.asarray(expected, dtype=np.float64)
        diffs[key] = (float(np.max(np.abs(actual - expected)))
                      if actual.shape == expected.shape and actual.size else float("inf"))
    return diffs


def prepare_candidate(
    env: Any,
    baseline_dump: Any,
    candidate: dict[str, Any],
    source_orientation: np.ndarray,
    object_name: str,
    board_name: str,
    counter_name: str,
    settle_steps: int = 60,
) -> dict[str, Any]:
    """从基线快照恢复，把物体放到候选提议位姿，物理沉降并检查初态合法性。"""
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
    robot_diffs = _robot_field_diffs(robot, robot_reference)
    robot_restore_diff = max(robot_diffs.values()) if robot_diffs else 0.0

    settled_position = to_numpy(sand.get_position())
    settled_orientation = to_numpy(sand.get_orientation())
    pose = pose_to_matrix_xyzw(settled_position, settled_orientation)
    linear = float(np.linalg.norm(to_numpy(sand.get_linear_velocity())))
    angular = float(np.linalg.norm(to_numpy(sand.get_angular_velocity())))
    mapping = link_object_map(env)
    contacts = _contact_objects(env, sand, mapping)
    support_names = {name for name in (board_name, counter_name) if name}
    supports = [name for name in contacts if name in support_names]
    forbidden = [name for name in contacts if name not in support_names]
    orientation_delta = 0.0
    if np.isfinite(settled_orientation).all() and np.linalg.norm(settled_orientation) > 0:
        q1 = settled_orientation / np.linalg.norm(settled_orientation)
        q2 = np.asarray(source_orientation) / np.linalg.norm(source_orientation)
        dot = min(1.0, abs(float(np.dot(q1, q2))))
        orientation_delta = float(np.degrees(2.0 * np.arccos(dot)))
    slide = float(np.linalg.norm(settled_position - np.array([xy[0], xy[1], z])))
    nearby = [obj for obj in env.scene.objects if obj is not sand
              and float(np.linalg.norm(to_numpy(obj.get_position()) - settled_position)) < 0.35]
    overlaps = _aabb_overlaps(sand, nearby)
    legality = {
        "supported": bool(supports),
        "stable": bool(linear <= STABILITY_LIN_MPS and angular <= STABILITY_ANG_RPS),
        "no_forbidden_contact": not forbidden,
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
            "forbidden_contacts": forbidden,
            "aabb_overlap_objects": overlaps,
            "legality_checks": legality,
            "initial_state_legal": all(legality.values()),
        },
    }
