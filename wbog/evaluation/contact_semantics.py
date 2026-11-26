"""两阶段接触语义裁判：区分「活动夹爪合法贴合」与「非活动部位撞物」。

本模块属于离线质量判定层，只消费执行记录里的逐帧接触标志与接触对明细，
不参与仿真、控制或动作生成，也不依赖 omnigibson。
判定口径：

· 阶段一（接近与抓取）：机器人任意部位撞盒子即判撞；机器人撞物体时，
  只有该步全部接触对都落在「活动夹爪」（本次执行负责抓取的夹爪部位）时才允许，
  并记入 ``active_gripper_touch_steps``；其余部位（前臂、躯干、非活动夹爪）撞物判撞。
· 阶段二（搬运与入盒）：机器人任意部位撞盒子仍判撞；物体与盒子在释放前的接触只登记。

为什么不按帧数豁免：早期 PnP 实现用 ``PRE_GRASP_EXEMPT_FRAMES`` 把抓取前的固定帧数
排除在判定之外，该阈值来自单一场景的扫描结果（close_start=279 时取 80），换任务、
换抓取时机或换机器人即失效，且无法区分「爪子贴合物体」与「前臂撞走物体」。
本模块改为按接触对的部位语义判定，阈值只剩位移容差，与时间无关。
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

STAGE1_BOX_DISP_TOL_M = 0.005
"""阶段一盒子位移容差（米），沿用 PnP 实测口径。"""
STAGE1_OBJECT_DISP_TOL_M = 0.010
"""阶段一物体位移容差（米）：抓取前的推动超过该值即视为「把物体推走」。"""
STAGE2_BOX_DISP_TOL_M = 0.020
"""阶段二盒子位移容差（米）。"""


def summarize_contact_parts(pairs: Iterable[Mapping[str, Any]]) -> set[str]:
    """返回一组接触对里出现的部位名集合。

    输入:
      · pairs: 接触对列表，每项含 ``part`` 字段（如 ``right_gripper`` / ``left_gripper``
        / ``other_robot`` / ``object``）；缺字段时记为 ``unknown``。
    输出: 部位名集合，空列表返回空集合。
    """
    parts: set[str] = set()
    for pair in pairs:
        if isinstance(pair, Mapping):
            parts.add(str(pair.get("part", "unknown")))
        else:
            parts.add("unknown")
    return parts


def step_contact_parts(contact_pairs_by_step: Mapping[int, Any], step: int,
                       key: str) -> set[str]:
    """取出某执行步某类接触对涉及的部位名集合。

    输入:
      · contact_pairs_by_step: 执行步号 → 该步 ``sample_pnp_contacts`` 返回的接触明细。
      · step: 执行步号；key: ``robot_box`` / ``robot_object`` / ``object_box``。
    输出: 部位名集合；该步或该类无明细时返回空集合（调用方按缺失自行判定）。
    """
    entry = contact_pairs_by_step.get(int(step))
    if not isinstance(entry, Mapping):
        return set()
    pairs = entry.get("pairs", {})
    if not isinstance(pairs, Mapping):
        return set()
    return summarize_contact_parts(pairs.get(key, []) or [])


def evaluate_two_stage_contact_semantics(
    *,
    robot_box_contact: np.ndarray,
    robot_object_contact: np.ndarray,
    object_box_contact: np.ndarray,
    stage1_indices: Sequence[int],
    stage2_indices: Sequence[int],
    source_index: Sequence[int],
    contact_pairs_by_step: Mapping[int, Any] | None = None,
    active_gripper_parts: Iterable[str] = ("right_gripper",),
    release_step: int | None = None,
    stage1_box_disp_tol_m: float = STAGE1_BOX_DISP_TOL_M,
    stage1_obj_disp_tol_m: float = STAGE1_OBJECT_DISP_TOL_M,
    stage2_box_disp_tol_m: float = STAGE2_BOX_DISP_TOL_M,
    stage1_box_displacement_m: float = 0.0,
    stage1_object_displacement_m: float = 0.0,
    stage2_box_displacement_m: float = 0.0,
) -> dict[str, Any]:
    """按接触部位语义判定一次执行是否发生碰撞。

    算法与依据:
      · 阶段一：``robot_box`` 任一帧命中判撞；``robot_object`` 命中时用该步接触对的
        ``part`` 判定，全部属于 ``active_gripper_parts`` 才允许（记为活动夹爪贴合），
        无接触明细时按撞物处理（fail-closed，避免漏判）。
      · 位移容差独立判定：阶段一盒子/物体、阶段二盒子位移超过容差即判撞。
      · 阶段二：``robot_box`` 命中判撞；``object_box`` 在释放前只登记步号。
      输入:
      · robot_box_contact/robot_object_contact/object_box_contact: 形状 (T,) 的布尔接触标志。
      · stage1_indices/stage2_indices: 两阶段执行步号；source_index: 形状 (T,) 的源帧索引。
      · contact_pairs_by_step: 可选，执行步号 → 该步接触明细（含 ``pairs``）。
      · active_gripper_parts: 本次执行负责抓取的夹爪部位名，默认右手夹爪。
      · 各 ``*_disp_tol_m``: 位移容差；各 ``*_displacement_m``: 实测最大位移。
      输出: 含 ``passed`` / ``stage1`` / ``stage2`` / ``first_collision`` 的字典；
        ``first_collision`` 为首次判撞的执行步、源帧、原因与接触对，未判撞时为 None。
    """
    pairs_by_step = dict(contact_pairs_by_step or {})
    active_parts = {str(part) for part in active_gripper_parts}
    source = np.asarray(source_index)
    first: dict[str, Any] | None = None

    def record_hit(stage: str, step: int, reason: str, extra: Mapping[str, Any] | None = None) -> None:
        nonlocal first
        if first is not None:
            return
        entry = pairs_by_step.get(int(step), {})
        pairs = entry.get("pairs", {}) if isinstance(entry, Mapping) else {}
        first = {
            "stage": stage,
            "step": int(step),
            "source_index": int(source[step]) if 0 <= step < source.shape[0] else -1,
            "reason": reason,
            "pairs": pairs,
        }
        if extra:
            first.update(dict(extra))

    allowed_touch_steps: list[int] = []
    blocked_object_steps: list[int] = []
    robot_box_stage1 = [int(i) for i in stage1_indices if 0 <= i < len(robot_box_contact) and robot_box_contact[i]]
    for step in stage1_indices:
        if not (0 <= step < len(robot_box_contact)) or not robot_box_contact[step]:
            continue
        record_hit("stage1", step, "robot_box_contact")
    for step in stage1_indices:
        if not (0 <= step < len(robot_object_contact)) or not robot_object_contact[step]:
            continue
        parts = step_contact_parts(pairs_by_step, step, "robot_object")
        if parts and parts <= active_parts:
            allowed_touch_steps.append(int(step))
            continue
        blocked_object_steps.append(int(step))
        record_hit("stage1", step, "inactive_part_hits_object", {"contact_parts": sorted(parts)})

    robot_box_stage2 = [int(i) for i in stage2_indices if 0 <= i < len(robot_box_contact) and robot_box_contact[i]]
    for step in robot_box_stage2:
        record_hit("stage2", step, "robot_box_contact")
    pre_release_object_box_steps: list[int] = []
    for step in stage2_indices:
        if not (0 <= step < len(object_box_contact)) or not object_box_contact[step]:
            continue
        if release_step is None or step < release_step:
            pre_release_object_box_steps.append(int(step))

    stage1_box_clear = not robot_box_stage1 and stage1_box_displacement_m <= stage1_box_disp_tol_m
    stage1_object_clear = (
        not blocked_object_steps and stage1_object_displacement_m <= stage1_obj_disp_tol_m
    )
    stage2_box_clear = not robot_box_stage2 and stage2_box_displacement_m <= stage2_box_disp_tol_m

    if first is None and not (stage1_box_clear and stage1_object_clear and stage2_box_clear):
        candidates = (
            ("stage1", "stage1_box_displacement_exceeded", not stage1_box_clear),
            ("stage1", "stage1_object_displacement_exceeded", not stage1_object_clear),
            ("stage2", "stage2_box_displacement_exceeded", not stage2_box_clear),
        )
        for stage, reason, failed in candidates:
            if failed:
                first = {
                    "stage": stage,
                    "step": -1,
                    "source_index": -1,
                    "reason": reason,
                    "pairs": {},
                    "note": "位移超限，具体步号由调用方用位姿序列补齐",
                }
                break

    return {
        "passed": bool(stage1_box_clear and stage1_object_clear and stage2_box_clear),
        "mode": "physx_contact_semantics",
        "thresholds": {
            "stage1_box_disp_tol_m": float(stage1_box_disp_tol_m),
            "stage1_obj_disp_tol_m": float(stage1_obj_disp_tol_m),
            "stage2_box_disp_tol_m": float(stage2_box_disp_tol_m),
        },
        "active_gripper_parts": sorted(active_parts),
        "stage1": {
            "box_clear": bool(stage1_box_clear),
            "object_clear": bool(stage1_object_clear),
            "box_displacement_m": float(stage1_box_displacement_m),
            "object_displacement_m": float(stage1_object_displacement_m),
            "contact_steps": int(len(robot_box_stage1) + len(allowed_touch_steps) + len(blocked_object_steps)),
            "active_gripper_touch_steps": allowed_touch_steps,
            "blocked_object_contact_steps": blocked_object_steps,
        },
        "stage2": {
            "box_clear": bool(stage2_box_clear),
            "box_displacement_m": float(stage2_box_displacement_m),
            "contact_steps": int(len(robot_box_stage2)),
            "pre_release_object_box_steps": pre_release_object_box_steps,
        },
        "first_collision": first,
    }
