"""PnP 候选初态：从基线恢复、搬物沉降与合法性检查。"""
from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import numpy as np

from wbog.core.geometry.rigid_transforms import pose_to_matrix_xyzw
from wbog.runtime.sim.scene_probe import link_object_map, object_for_prim
from wbog.runtime.sim.trajectory_source import to_numpy

STABILITY_LIN_MPS = 0.02
STABILITY_ANG_RPS = 0.1
ORIENTATION_TOL_DEG = 25.0
MAX_SETTLE_SLIDE_M = 0.10


def evaluate_support_contacts(
    contacts: Sequence[str],
    allowed_supports: Sequence[str],
    required_supports: Sequence[str] | None = None,
) -> dict[str, Any]:
    """判定沉降后的接触对象是否满足允许支撑面与必含支撑面约束（纯逻辑可离线单测）。

    算法与依据:
      · ``supports`` 为命中允许支撑集合的物体列表，``forbidden`` 为所有其它接触物体；
      · 当指定 ``required_supports``（如只许落在砧板或候选声明的 ``start_surface``）时，
        即使物体落在另一合法支撑面（如低 5 cm 台面），未命中必含集合仍判 ``supported=False``。
    输入:
      · contacts: 物理沉降后与目标物接触的物体名列表。
      · allowed_supports: 允许接触的支撑面名称集合（如砧板与主台面）。
      · required_supports: 可选必含支撑面集合；为空或 ``None`` 时退化为「命中任一允许支撑面即可」。
    输出: 含 ``supports`` / ``forbidden`` / ``required_supports`` / ``required_support_matched`` /
      ``supported`` / ``no_forbidden_contact`` 的字典。
    失败行为: 纯内存集合运算，不抛异常。
    """
    allowed = {str(name) for name in allowed_supports if name}
    required = sorted({str(name) for name in (required_supports or ()) if name})
    contact_list = [str(name) for name in contacts if name]
    supports = [name for name in contact_list if name in allowed]
    forbidden = [name for name in contact_list if name not in allowed]
    required_matched = True if not required else any(name in required for name in contact_list)
    return {
        "supports": supports,
        "forbidden": forbidden,
        "required_supports": required,
        "required_support_matched": bool(required_matched),
        "supported": bool(supports) and bool(required_matched),
        "no_forbidden_contact": not forbidden,
    }


def resolve_required_supports(
    candidate: Mapping[str, Any],
    allowed_supports: Sequence[str],
    required_supports: Sequence[str] | None = None,
) -> list[str]:
    """解析本次沉降校验生效的必含支撑面列表。

    规则: 显式传参 ``required_supports`` 优先；否则若候选字典声明了
      ``required_support`` 或 ``start_surface`` 且它属于 ``allowed_supports``，自动启用该支撑面约束；
      旧候选未声明这些字段时返回空列表（与历史「任一允许支撑面即可」口径完全一致）。
    输入: candidate 为候选提议字典；allowed_supports 为允许支撑面列表；required_supports 为显式覆盖。
    输出: 升序去重的必含支撑面名称列表；空列表表示不限制具体落到哪一块允许支撑面。
    """
    if required_supports is not None:
        return sorted({str(name) for name in required_supports if name})
    allowed = {str(name) for name in allowed_supports if name}
    for key in ("required_support", "start_surface"):
        raw = candidate.get(key)
        if isinstance(raw, str) and raw.strip() and raw.strip() in allowed:
            return [raw.strip()]
    return []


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
    robot_diffs = _robot_field_diffs(robot, robot_reference)
    robot_restore_diff = max(robot_diffs.values()) if robot_diffs else 0.0

    settled_position = to_numpy(sand.get_position())
    settled_orientation = to_numpy(sand.get_orientation())
    pose = pose_to_matrix_xyzw(settled_position, settled_orientation)
    linear = float(np.linalg.norm(to_numpy(sand.get_linear_velocity())))
    angular = float(np.linalg.norm(to_numpy(sand.get_angular_velocity())))
    mapping = link_object_map(env)
    contacts = _contact_objects(env, sand, mapping)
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
    overlaps = _aabb_overlaps(sand, nearby)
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
