"""两阶段接触语义裁判：区分「活动夹爪合法贴合」与「非活动部位撞物」。

本模块属于离线质量判定层，只消费执行记录里的逐帧接触标志与接触对明细，
不参与仿真、控制或动作生成，也不依赖 omnigibson。
判定口径：

· 阶段一（接近与抓取）：机器人任意部位撞盒子即判撞；机器人撞物体时，
  只有该步全部接触对都落在「活动夹爪」（本次执行负责抓取的夹爪部位）时才允许，
  并记入 ``active_gripper_touch_steps``；其余部位（前臂、躯干、非活动夹爪）撞物判撞。
  目标物位移分两档：超过软告警容差（默认 10 mm）但未超硬失败容差（默认 30 mm）时
  记入 ``warnings`` 而不判失败；超过硬失败容差即判撞。
· 阶段二（搬运与入盒）：机器人任意部位撞盒子仍判撞；物体与盒子在释放前的接触只登记。
· 同体模式（可选 ``same_body=True``）：目标物与支撑盒是同一个刚体时，阶段一把
  ``robot_box`` 与 ``robot_object`` 两类接触合并后统一按活动夹爪白名单判定、只查物体位移；
  阶段二跳过盒子接触与盒子位移判定（搬运中的就是同一体），避免同体任务必误报。
· 统一裁决入口：``classify_run_verdict`` 把执行元数据与可选碰撞判定合成
  ``passed`` / ``boundary`` / ``failed``，供 ``scripts/tools/summarize_run.py`` 复用。
· 中立返回物：``AssessmentOutcome``（判定载荷 + 落盘路径 + 是否通过）也住在本模块，
  由碰撞评估器与任务注册表共用，避免为一个 3 字段冻结数据类单独开文件。
· 底盘姿态（可选）：传入最大底盘倾角时，达到或超过倾角红线（默认 15°）直接判失败。

为什么不按帧数豁免：早期 PnP 实现用 ``PRE_GRASP_EXEMPT_FRAMES`` 把抓取前的固定帧数
排除在判定之外，该阈值来自单一场景的扫描结果（close_start=279 时取 80），换任务、
换抓取时机或换机器人即失效，且无法区分「爪子贴合物体」与「前臂撞走物体」。
本模块改为按接触对的部位语义判定，阈值只剩位移与倾角容差，与时间无关。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class AssessmentOutcome:
    """一次离线评估的结果：判定载荷、落盘路径与是否通过。

    输入/输出: 三个字段都是纯数据，无方法；本类是 ``wbog.evaluation`` 的中立返回物契约，
    供碰撞评估器与任务注册表共用，因此不导入 omnigibson / torch / wbog.tasks。
    """

    payload: Mapping[str, Any]
    out_path: str | None
    passed: bool

STAGE1_BOX_DISP_TOL_M = 0.005
"""阶段一盒子位移容差（米），沿用实测口径。"""
STAGE1_OBJECT_DISP_WARN_M = 0.010
"""阶段一物体位移软告警阈值（米）：超过该值但未超硬容差时记入 warnings。"""
STAGE1_OBJECT_DISP_TOL_M = 0.030
"""阶段一物体位移硬容差（米）：无非活动部位撞击时超过该值视为把物体推走。"""
STAGE2_BOX_DISP_TOL_M = 0.020
"""阶段二盒子位移容差（米）。"""
BASE_TILT_TOL_DEG = 15.0
"""底盘最大倾角红线（度）：达到或超过该值视为失稳或倾翻。"""


def classify_run_verdict(
    row: Mapping[str, Any],
    *,
    error_threshold_m: float = 0.05,
    tilt_threshold_deg: float = 15.0,
) -> str:
    """把执行元数据与可选碰撞判定合并成统一的 ``passed`` / ``boundary`` / ``failed``。

    背景与依据:
      · 历史上汇总与碰撞离线裁判各判各的：``summarize_run`` 只看执行记录，
        ``assess_run_collisions`` 只看接触与位移，同一 run 会出现「汇总 passed、裁判 failed」。
        本函数是唯一裁决入口：先判硬失败（初态非法、执行中止、碰撞判定失败），
        再看精度容差与倾角红线，最后才算 passed。
      · ``collision_passed`` 为 None（目录里没有碰撞评估 JSON）时与旧逻辑逐条一致，
        缺文件不改变任何既有结论。
    输入:
      · row: 汇总行，读取 ``initial_state_legal`` / ``failure`` / ``collision_passed`` /
        ``executed_actions`` / ``status`` / ``grasp_step`` / ``grasp_triggered`` /
        ``base_tilt_max_deg`` / ``final_error_vs_goal_m``。
      · ``grasping_mode='physical'`` 时没有辅助抓取边沿，不套用抓取 gate。
      · error_threshold_m: 末位误差边界线（米），超过即 boundary。
      · tilt_threshold_deg: 底盘倾角红线（度），达到即 failed。
    输出: ``"passed"`` / ``"boundary"`` / ``"failed"`` 三值字符串；字段缺失视为不违规。
    """
    if row.get("initial_state_legal") is False:
        return "failed"
    if row.get("failure") is not None:
        return "failed"
    if row.get("collision_passed") is False:
        return "failed"
    if row.get("visibility_passed") is False:
        return "failed"
    executed = row.get("executed_actions")
    if executed is not None and int(executed) <= 0:
        return "failed"
    tilt = row.get("base_tilt_max_deg")
    if tilt is not None and float(tilt) >= float(tilt_threshold_deg):
        return "failed"
    if (row.get("grasping_mode") != "physical" and row.get("status") != "BASELINE"
            and row.get("grasp_step") is None
            and row.get("grasp_triggered") is False):
        return "failed"
    err = row.get("final_error_vs_goal_m")
    if err is not None and float(err) > float(error_threshold_m):
        return "boundary"
    return "passed"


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
      · contact_pairs_by_step: 执行步号 → 该步接触采样返回的接触明细。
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
    stage1_obj_disp_warn_m: float = STAGE1_OBJECT_DISP_WARN_M,
    stage1_obj_disp_tol_m: float = STAGE1_OBJECT_DISP_TOL_M,
    stage2_box_disp_tol_m: float = STAGE2_BOX_DISP_TOL_M,
    stage1_box_displacement_m: float = 0.0,
    stage1_object_displacement_m: float = 0.0,
    stage2_box_displacement_m: float = 0.0,
    max_base_tilt_deg: float | None = None,
    base_tilt_tol_deg: float = BASE_TILT_TOL_DEG,
    same_body: bool = False,
    manipulated_body: str | None = None,
    support_body: str | None = None,
) -> dict[str, Any]:
    """按接触部位语义与位移/倾角容差判定一次执行是否发生碰撞或失稳。

    算法与依据:
      · 阶段一：``robot_box`` 任一帧命中判撞；``robot_object`` 命中时用该步接触对的
        ``part`` 判定，全部属于 ``active_gripper_parts`` 才允许（记为活动夹爪贴合），
        无接触明细时按撞物处理（fail-closed，避免漏判）。
      · 位移分档：阶段一盒子、阶段一物体、阶段二盒子超过对应硬容差即判撞；
        阶段一物体在无非活动部位撞击且处于 ``(stage1_obj_disp_warn_m, stage1_obj_disp_tol_m]``
        区间时，视为抓前轻触微动，记入 ``warnings`` 而不判失败。
      · 底盘倾角：传入 ``max_base_tilt_deg`` 且达到或超过 ``base_tilt_tol_deg`` 时直接判失败。
      · 阶段二：``robot_box`` 命中判撞；``object_box`` 在释放前只登记步号。
      · 同体模式：``same_body=True``（或 ``manipulated_body`` 与 ``support_body`` 同名）时
        物体与盒子是同一刚体，阶段一把两类接触对合并后统一走活动夹爪白名单（缺明细或
        含非活动部位仍 fail-closed），且只查物体位移；阶段二跳过盒子接触与盒子位移判定。
        合同名时手上拿的就是“盒子”本身，再按三体假设判撞必出误报。
    输入:
      · robot_box_contact/robot_object_contact/object_box_contact: 形状 (T,) 的布尔接触标志。
      · stage1_indices/stage2_indices: 两阶段执行步号；source_index: 形状 (T,) 的源帧索引。
      · contact_pairs_by_step: 可选，执行步号 → 该步接触明细（含 ``pairs``）。
      · active_gripper_parts: 本次执行负责抓取的夹爪部位名，默认右手夹爪。
      · 各 ``*_disp_tol_m`` / ``*_warn_m``: 位移硬容差与软告警线；各 ``*_displacement_m``: 实测最大位移。
      · max_base_tilt_deg / base_tilt_tol_deg: 可选，底盘最大倾角及红线（度）。
      · same_body / manipulated_body / support_body: 同体模式开关与两个角色名；
        角色名同名视为同体，两者均缺省时按旧的三体假设判定。
    输出: 含 ``passed`` / ``warnings`` / ``base`` / ``stage1`` / ``stage2`` / ``same_body`` /
      ``body_roles`` / ``first_collision`` 的字典；
      ``first_collision`` 为首次判撞或失稳的执行步、源帧、原因与接触对，未违例时为 None。
    """
    pairs_by_step = dict(contact_pairs_by_step or {})
    active_parts = {str(part) for part in active_gripper_parts}
    same_body_effective = bool(same_body) or (
        manipulated_body is not None and manipulated_body == support_body)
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
    robot_box_stage1 = [int(i) for i in stage1_indices
                        if 0 <= i < len(robot_box_contact) and robot_box_contact[i]]
    if same_body_effective:
        # 同体模式：目标物与支撑盒是同一刚体，两类接触信号合并后统一按部位白名单判定。
        for step in stage1_indices:
            box_hit = 0 <= step < len(robot_box_contact) and bool(robot_box_contact[step])
            object_hit = (0 <= step < len(robot_object_contact)
                          and bool(robot_object_contact[step]))
            if not (box_hit or object_hit):
                continue
            parts = (step_contact_parts(pairs_by_step, step, "robot_box")
                     | step_contact_parts(pairs_by_step, step, "robot_object"))
            if parts and parts <= active_parts:
                allowed_touch_steps.append(int(step))
                continue
            blocked_object_steps.append(int(step))
            record_hit("stage1", step, "inactive_part_hits_object",
                       {"contact_parts": sorted(parts), "same_body": True})
    else:
        for step in stage1_indices:
            box_hit = (0 <= step < len(robot_box_contact)
                       and bool(robot_box_contact[step]))
            object_hit = (0 <= step < len(robot_object_contact)
                          and bool(robot_object_contact[step]))
            if box_hit:
                record_hit("stage1", step, "robot_box_contact")
            if not object_hit:
                continue
            parts = step_contact_parts(pairs_by_step, step, "robot_object")
            if parts and parts <= active_parts:
                allowed_touch_steps.append(int(step))
                continue
            blocked_object_steps.append(int(step))
            record_hit("stage1", step, "inactive_part_hits_object", {"contact_parts": sorted(parts)})

    robot_box_stage2 = [int(i) for i in stage2_indices
                        if 0 <= i < len(robot_box_contact) and robot_box_contact[i]]
    if not same_body_effective:
        for step in robot_box_stage2:
            record_hit("stage2", step, "robot_box_contact")
    pre_release_object_box_steps: list[int] = []
    for step in stage2_indices:
        if not (0 <= step < len(object_box_contact)) or not object_box_contact[step]:
            continue
        if release_step is None or step < release_step:
            pre_release_object_box_steps.append(int(step))

    stage1_box_clear = same_body_effective or (
        not robot_box_stage1 and stage1_box_displacement_m <= stage1_box_disp_tol_m)
    stage1_object_clear = (
        not blocked_object_steps and stage1_object_displacement_m <= stage1_obj_disp_tol_m
    )
    stage2_box_clear = same_body_effective or (
        not robot_box_stage2 and stage2_box_displacement_m <= stage2_box_disp_tol_m)
    tilt_value = None if max_base_tilt_deg is None else float(max_base_tilt_deg)
    base_tilt_clear = tilt_value is None or tilt_value < float(base_tilt_tol_deg)

    warnings: list[dict[str, Any]] = []
    if stage1_object_clear and stage1_object_displacement_m > stage1_obj_disp_warn_m:
        warnings.append({
            "stage": "stage1",
            "reason": "stage1_object_minor_displacement",
            "displacement_m": float(stage1_object_displacement_m),
            "warn_tol_m": float(stage1_obj_disp_warn_m),
            "hard_tol_m": float(stage1_obj_disp_tol_m),
        })

    passed = bool(stage1_box_clear and stage1_object_clear and stage2_box_clear and base_tilt_clear)
    if first is None and not passed:
        candidates = (
            ("stage1", "stage1_box_displacement_exceeded", not stage1_box_clear,
             "位移超限，具体步号由调用方用位姿序列补齐"),
            ("stage1", "stage1_object_displacement_exceeded", not stage1_object_clear,
             "位移超限，具体步号由调用方用位姿序列补齐"),
            ("stage2", "stage2_box_displacement_exceeded", not stage2_box_clear,
             "位移超限，具体步号由调用方用位姿序列补齐"),
            ("base", "base_tilt_exceeded", not base_tilt_clear,
             "底盘倾角超限，具体步号由调用方用底盘位姿序列补齐"),
        )
        for stage, reason, failed, note in candidates:
            if failed:
                first = {
                    "stage": stage,
                    "step": -1,
                    "source_index": -1,
                    "reason": reason,
                    "pairs": {},
                    "note": note,
                }
                break

    return {
        "passed": passed,
        "mode": "physx_contact_semantics",
        "same_body": bool(same_body_effective),
        "body_roles": {
            "manipulated_body": None if manipulated_body is None else str(manipulated_body),
            "support_body": None if support_body is None else str(support_body),
        },
        "thresholds": {
            "stage1_box_disp_tol_m": float(stage1_box_disp_tol_m),
            "stage1_obj_disp_warn_m": float(stage1_obj_disp_warn_m),
            "stage1_obj_disp_tol_m": float(stage1_obj_disp_tol_m),
            "stage2_box_disp_tol_m": float(stage2_box_disp_tol_m),
            "base_tilt_tol_deg": float(base_tilt_tol_deg),
        },
        "active_gripper_parts": sorted(active_parts),
        "warnings": warnings,
        "base": {
            "tilt_clear": bool(base_tilt_clear),
            "max_tilt_deg": tilt_value,
        },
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
            "box_contact_steps_ignored": ([int(step) for step in robot_box_stage2]
                                          if same_body_effective else []),
            "pre_release_object_box_steps": pre_release_object_box_steps,
        },
        "first_collision": first,
    }
