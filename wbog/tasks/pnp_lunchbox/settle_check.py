"""PnP 候选初态：从基线恢复、搬物沉降与合法性检查。

落地式沉降门与支撑面判定已下沉到 ``wbog/runtime/sim/scene_probe.py``
（``settle_object_pose`` / ``evaluate_support_contacts`` / ``resolve_required_supports``），
本模块只保留任务口径适配：把候选提议翻译成目标位姿、按 PnP 历史阈值调用共享沉降门、
再把返回值映射回本任务既有的 ``record`` 契约（键名与数值口径与下沉前一致）。
"""
from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np

from wbog.runtime.sim.scene_probe import resolve_required_supports, settle_object_pose

#: PnP 候选初态的历史阈值：不与 r06 统一，改口径等于改数据。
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
    穿模只记录不设门、朝向用「与源朝向的夹角 ≤ 25°」而非「离竖直 ≤ 15°」，均为 PnP 历史口径。
    """
    import omnigibson as og

    by_name = {obj.name: obj for obj in env.scene.objects}
    sand = by_name[object_name]
    og.sim.load_state(copy.deepcopy(baseline_dump), serialized=False)

    xy, z = candidate["proposal_xy"], candidate["proposal_z"]
    target_pos = np.asarray([xy[0], xy[1], z], dtype=np.float64)
    allowed_supports = [name for name in (board_name, counter_name) if name]
    effective_required = resolve_required_supports(candidate, allowed_supports, required_supports)
    settled = settle_object_pose(
        og, env, sand, target_pos, source_orientation,
        settle_steps=int(settle_steps),
        allowed_supports=allowed_supports,
        required_supports=effective_required,
        max_tilt_deg=None,
        max_slide_m=MAX_SETTLE_SLIDE_M,
        pre_overlap_check=False,
        reference_orn_xyzw=source_orientation,
        max_orientation_delta_deg=ORIENTATION_TOL_DEG,
        max_lin_speed=STABILITY_LIN_MPS,
        max_ang_speed=STABILITY_ANG_RPS,
        robot_diff_empty_is_inf=True,
    )
    if settled["failure_stage"] in ("apply_updates", "settling"):
        # 写入位姿或推进物理本身失败：不能返回半截 record，按历史行为让异常上抛。
        raise RuntimeError(
            f"候选沉降在 {settled['failure_stage']} 阶段失败: {settled['details']!r}")

    checks = settled["checks"]
    legality = {
        "supported": bool(checks["supported"]),
        "required_support_matched": bool(checks["required_support_matched"]),
        "stable": bool(checks["stable"]),
        "no_forbidden_contact": bool(checks["no_forbidden_contact"]),
        "orientation_ok": bool(checks["orientation_ok"]),
        "not_slid_off": bool(checks["not_slid"]),
        "robot_restored": bool(checks["robot_restored"]),
    }
    legal = all(legality.values())
    return {
        "pose": settled["pose"],
        "legal": legal,
        "record": {
            "tag": candidate.get("tag"),
            "proposal_pos": [float(v) for v in target_pos[:3]],
            "settled_pos": list(settled["settled_pos"]),
            "settled_orn": list(settled["settled_orn"]),
            "settled_linear_speed": float(settled["settled_linear_speed"]),
            "settled_angular_speed": float(settled["settled_angular_speed"]),
            "settled_slide_m": float(settled["slide_m"]),
            "orientation_delta_deg": float(settled["orientation_delta_deg"]),
            "robot_restore_max_diff": float(settled["robot_restore_max_diff"]),
            "robot_restore_diffs": dict(settled["robot_restore_diffs"]),
            "contact_objects": list(settled["contact_objects"]),
            "support_objects": list(settled["support_objects"]),
            "required_supports": list(settled["required_supports"]),
            "forbidden_contacts": list(settled["forbidden_contacts"]),
            "aabb_overlap_objects": list(settled["aabb_overlap_objects"]),
            "legality_checks": legality,
            "initial_state_legal": legal,
        },
    }
