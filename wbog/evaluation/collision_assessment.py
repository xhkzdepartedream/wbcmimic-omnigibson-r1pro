"""通用两阶段碰撞离线评估：PhysX 只读接触采样与几何回退裁判（含 CLI）。

链路位置：本模块位于 ``wbog.evaluation``，只消费 ``wbog.core.geometry``、
``wbog.data.storage`` 与同层的 ``contact_semantics``，不导入 omnigibson / torch / wbog.tasks。

任务无关：目标物与支撑盒的名字由调用方以 ``object_name`` / ``box_name`` 传入，
几何回退分支再经 ``geometry_object_name`` / ``geometry_box_name`` 取几何键；任务包只
负责提供自己的默认实体名（见 ``wbog.tasks.pnp_lunchbox.collision``）。

两阶段接触语义（活动夹爪贴合 vs 非活动部位撞物）由 ``contact_semantics`` 负责，
本模块只读取 run 目录、切分阶段、回填步号与给出最早违例。
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from wbog.core.geometry.oriented_boxes import (
    Obb,
    obb_from_aabb,
    obb_from_pose,
    obb_intersects,
    obb_sweep_intersects,
    open_top_box_walls,
)
from wbog.evaluation.contact_semantics import (
    BASE_TILT_TOL_DEG,
    STAGE1_BOX_DISP_TOL_M,
    STAGE1_OBJECT_DISP_TOL_M,
    STAGE1_OBJECT_DISP_WARN_M,
    STAGE2_BOX_DISP_TOL_M,
    evaluate_two_stage_contact_semantics,
)
from wbog.runtime.sim.scene_probe import (
    classify_robot_contact_part as _gripper_part,
    link_object_map,
    object_for_prim,
    sample_body_contacts,
)
from wbog.data.storage.json_files import write_json
from wbog.evaluation.outcome import AssessmentOutcome

GRIPPER_HALF_EXTENTS_M = (0.05, 0.05, 0.05)
"""夹爪实体 OBB 半尺寸（米）；远端真实 source_path.npz 自检校准：原 (0.06,0.05,0.07) 在 dxy=0 时误报 80 次侧壁撞击，缩小后为 0。"""
GRIPPER_LOCAL_OFFSET_M = (0.0, 0.0, -0.05)
"""夹爪包围盒相对末端目标帧的平移（米）。

依据 r1pro_kinematics.py:62-64 的 ``T_gripper_eef = trans(0,0,-0.06) @ rot_y(pi)``，
末端目标帧的 -Z 指向 gripper_link（手腕/夹爪本体），因此该偏移把 OBB 从 eef 原点
前移到夹爪实体一侧，而不是“下沉到指尖”；数值经 dxy=0 源示范自检校准。
"""
BOX_WALL_THICKNESS_M = 0.005
"""开口盒侧壁厚度（米），仅向外扩；0.015 m 时 dxy=0 源示范被搬三明治在 step 598  falsely 撞 x_min 壁，0.005 m 时 0 次。"""
PRE_GRASP_EXEMPT_FRAMES = 80
"""预抓豁免帧数：仅几何回退分支使用。

远端实测 half=0.05³ 时三明治首次合法接近命中在 step 208，close_start=279；
豁免 70 仍命中 1 次，80 对应扫描至 198 零命中，取最小有效值。
注意：PhysX 接触分支已不再用帧数豁免，改由 ``wbog/evaluation/contact_semantics``
按接触部位语义判定（帧阈值是场景相关经验值，换任务或换抓取时机即失效）。
"""
SAME_BODY_POSE_ATOL = 1e-6
"""同体兜底判定的位姿重合容差（米）：同一刚体的 object_pose 与 box_pose 逐元相等。"""


def sample_pnp_contacts(env: Any, robot: Any, sand: Any, box: Any,
                        link_map: Mapping[str, str] | None = None) -> dict[str, Any]:
    """向后兼容转发：按 PnP 三组（机器人／被搬运物／放置容器）采样当前步接触对。

    实现已下沉到 ``wbog.runtime.sim.scene_probe.sample_body_contacts``，返回结构与
    降级语义不变；``box`` 允许为 ``None``（此时 ``robot_box`` / ``object_box`` 恒 False）。

    输入: link_map: 可选的 ``link_object_map(env)`` 缓存；单轨迹内复用一次构建结果。
    失败行为: 无 omnigibson 或 API 异常时返回 ``available=False``，不伪装为通过。
    """
    return sample_body_contacts(env, robot, sand, box, link_map=link_map)


def _max_displacement(poses: np.ndarray, reference: np.ndarray, indices: Iterable[int]) -> float:
    """返回给定帧相对参考平移的最大距离。"""
    selected = [i for i in indices if 0 <= i < poses.shape[0]]
    if not selected:
        return 0.0
    points = poses[np.asarray(selected, dtype=int)][:, :3, 3]
    return float(np.max(np.linalg.norm(points - reference, axis=1)))


def _first_displacement_step(poses: np.ndarray, reference: np.ndarray,
                             indices: Iterable[int], tolerance: float) -> int | None:
    """返回给定执行步中首次平移严格超过阈值的步号，未超限返回 None。

    输入:
      · poses: 形状 (T,4,4) 的位姿序列；reference: 形状 (3,) 的参考平移。
      · indices: 待检查的执行步；tolerance: 位移阈值（米）。
    输出: 首个超限执行步，全部未超限返回 None。
    """
    for i in indices:
        if 0 <= i < poses.shape[0] and \
                float(np.linalg.norm(poses[i, :3, 3] - reference)) > tolerance:
            return int(i)
    return None


def _base_tilt_series_deg(data: Mapping[str, np.ndarray], count: int) -> np.ndarray | None:
    """从 ``base_pose`` 序列计算逐帧底盘倾角（度）；缺字段或为空时返回 None。"""
    if count <= 0 or "base_pose" not in data:
        return None
    base_poses = np.asarray(data["base_pose"], dtype=np.float64)
    if base_poses.ndim != 3 or base_poses.shape[0] < count or base_poses.shape[1:] != (4, 4):
        return None
    return np.degrees(np.arccos(np.clip(base_poses[:count, 2, 2], -1.0, 1.0)))


def _first_tilt_step(tilt_deg: np.ndarray | None, tolerance_deg: float) -> int | None:
    """返回底盘倾角首次严格超过红线的执行步，未超限时返回 None。"""
    if tilt_deg is None or tilt_deg.size == 0:
        return None
    exceeded = np.flatnonzero(tilt_deg > float(tolerance_deg))
    return int(exceeded[0]) if exceeded.size else None


def _read_npz(path: str) -> dict[str, np.ndarray]:
    """读取 npz 全部数组到内存字典。"""
    with np.load(path) as loaded:
        return {key: loaded[key] for key in loaded.files}


def _load_record(run_dir: str, override: Mapping[str, Any] | None) -> dict[str, Any]:
    """合并 record.json 的阶段边界与显式覆盖，兼容嵌套与扁平两种格式。

    真实候选 record.json 把边界放在 ``record["wbc"]`` / ``record["timing"]``，
    旧测试夹具则用顶层扁平键；优先顺序为显式覆盖 > 顶层 > 嵌套 wbc > timing。
    ``close_start`` 顶层缺失时回退同目录 source_path.npz 的源帧号，
    因为基线的扁平 record 只记 ``start_index``（执行起点），并非接近段结束帧。
    """
    record: dict[str, Any] = {}
    path = os.path.join(run_dir, "record.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            record.update(loaded)
    wbc = record.get("wbc") if isinstance(record.get("wbc"), dict) else {}
    timing = record.get("timing") if isinstance(record.get("timing"), dict) else {}

    # 逐键取值：显式覆盖 > 顶层 > wbc > timing；close_start 再回退同目录或父目录 source_path。
    resolved: dict[str, Any] = {}
    close = (override or {}).get("close_start")
    if close is None:
        close = record.get("close_start")
    if close is None:
        for candidate in (
            os.path.join(run_dir, "source_path.npz"),
            os.path.join(os.path.dirname(os.path.abspath(run_dir)), "source_path.npz"),
        ):
            if os.path.isfile(candidate):
                with np.load(candidate) as loaded_npz:
                    if "close_start" in loaded_npz:
                        close = loaded_npz["close_start"].item()
                        break
    # 仅在跳过接近段（start_index > 0）的老 PnP 候选上用 start_index 回退；start_index==0 时
    # 绝不能把它当成 close_start=0，否则 stage1 会空窗（evaluated=False）。
    if close is None and wbc.get("start_index") is not None and int(wbc["start_index"]) > 0:
        close = wbc["start_index"]
    resolved["close_start"] = close
    for key, timing_key in (("grasp_step", "candidate_grasp_step"),
                            ("release_step", "candidate_release_step")):
        value = (override or {}).get(key)
        if value is None:
            value = record.get(key)
        if value is None:
            value = wbc.get(key)
        if value is None:
            value = timing.get(timing_key)
        resolved[key] = value
    for key, value in resolved.items():
        record[key] = int(value) if value is not None else None
    return record


def _phase_indices(count: int, record: Mapping[str, Any],
                   source_index: np.ndarray | None = None) -> tuple[list[int], list[int]]:
    """按 ``source_index`` 的实际帧号切分接近段与搬运段。

    算法与依据:
      · close_start / grasp_step 是不同坐标系：前者是源帧号，后者是执行步号。
        阶段 1 必须逐执行步读 ``source_index[i]`` 判定是否仍在闭爪之前，
        不能拿源帧号直接截 ``range(0, close_start)``（首等待帧会全部漏掉）。
    输入:
      · count: 执行步总数；record: 已归一化的阶段边界字典。
      · source_index: 长度 count 的源帧号数组，缺省时按 0..count-1 处理。
    输出: (stage1 执行步号列表, stage2 执行步号列表)。
    """
    indices = (np.arange(count) if source_index is None
               else np.asarray(source_index)[:count])
    close = record.get("close_start")
    grasp = record.get("grasp_step")
    if close is None:
        close = max(0, int(grasp) - 10) if grasp is not None else 0
    close = int(close)
    stage1 = [i for i in range(count)
              if int(indices[i]) < close and (grasp is None or i < int(grasp))]
    if grasp is not None and 0 <= int(grasp) < count:
        start2 = int(grasp)
    else:
        start2 = next((i for i in range(count) if int(indices[i]) >= close), count)
    stage2 = list(range(start2, count))
    return stage1, stage2


def _phase_report(record: Mapping[str, Any], count: int,
                  stage1: list[int], stage2: list[int]) -> dict[str, Any]:
    """生成两阶段实际执行步范围描述，空阶段显式标 ``evaluated=False``。"""
    return {
        "stage1": {
            "indices": [stage1[0], stage1[-1]] if stage1 else [0, 0],
            "steps": len(stage1),
            "evaluated": bool(stage1),
        },
        "stage2": {
            "indices": [stage2[0], stage2[-1]] if stage2 else [count, count],
            "steps": len(stage2),
            "evaluated": bool(stage2),
        },
    }


def _geometry_assess(data: Mapping[str, np.ndarray], geometry: Mapping[str, Any],
                     record: Mapping[str, Any], thresholds: Mapping[str, float],
                     *, geometry_object_name: str, geometry_box_name: str,
                     same_body: bool = False) -> dict[str, Any]:
    """无 PhysX 接触时用 OBB 与 5 面薄壁逐帧回退检测历史 run。

    ``same_body=True`` 时目标物与支撑盒是同一刚体，跳过所有盒子侧壁与盒子位移判定，
    只保留夹爪撞目标物的判定（否则同体 run 在回退分支也必误报）。
    """
    measured = np.asarray(data.get("measured_eef", np.zeros((0, 2, 4, 4))))
    object_poses = np.asarray(data.get("object_pose", np.zeros((0, 4, 4))))
    box_poses = np.asarray(data.get("box_pose", np.zeros((0, 4, 4))))
    count = min(len(measured), len(object_poses), len(box_poses))
    if count == 0:
        raise ValueError("轨迹缺少 measured_eef/object_pose/box_pose，无法回退几何检测")
    source_index = np.asarray(data.get("source_index", np.arange(count)))[:count]
    try:
        sand = geometry[geometry_object_name]
        box = geometry[geometry_box_name]
    except KeyError as error:
        raise ValueError(
            f"geometry 缺少实体键 {error.args[0]!r}；需按 geometry_object_name / "
            f"geometry_box_name 提供 AABB") from error
    sand_half = (np.asarray(sand["aabb_max"]) - np.asarray(sand["aabb_min"])) / 2.0
    box_min = np.asarray(box["aabb_min"])
    box_max = np.asarray(box["aabb_max"])
    solid_box = obb_from_aabb(box_min, box_max, BOX_WALL_THICKNESS_M)
    walls = {name: wall for name, wall in open_top_box_walls(
        box_min, box_max, BOX_WALL_THICKNESS_M).items()
             if name != "bottom"}
    stage1_idx, stage2_idx = _phase_indices(count, record, source_index)
    first: dict[str, Any] | None = None
    stage1_hits: list[dict[str, Any]] = []
    stage2_hits: list[dict[str, Any]] = []
    close = record.get("close_start")
    sand_cut = max(0, int(close) - PRE_GRASP_EXEMPT_FRAMES) if close is not None else 0

    def hit(stage: str, index: int, reason: str) -> None:
        nonlocal first
        entry = {"stage": stage, "step": int(index),
                 "source_index": int(source_index[index]), "reason": reason, "pairs": []}
        (stage1_hits if stage == "stage1" else stage2_hits).append(entry)
        if first is None:
            first = entry

    for arm_name, arm_idx in (("left", 0), ("right", 1)):
        for i in stage1_idx:
            gripper = obb_from_pose(
                measured[i, arm_idx], GRIPPER_HALF_EXTENTS_M, GRIPPER_LOCAL_OFFSET_M)
            if not same_body and obb_intersects(gripper, solid_box):
                hit("stage1", i, f"{arm_name}_gripper_hits_box")
            if obb_intersects(gripper, obb_from_pose(object_poses[i], sand_half)) \
                    and int(source_index[i]) < sand_cut:
                hit("stage1", i, f"{arm_name}_gripper_hits_object")
        if same_body:
            continue
        for i in stage2_idx:
            gripper = obb_from_pose(
                measured[i, arm_idx], GRIPPER_HALF_EXTENTS_M, GRIPPER_LOCAL_OFFSET_M)
            for name, wall in walls.items():
                if obb_intersects(gripper, wall):
                    hit("stage2", i, f"{arm_name}_gripper_hits_box.{name}")
    if not same_body:
        for i in stage2_idx:
            carried = obb_from_pose(object_poses[i], sand_half)
            for name, wall in walls.items():
                if obb_intersects(carried, wall):
                    hit("stage2", i, f"object_hits_box.{name}")
    box_ref = box_poses[0][:3, 3]
    obj_ref = object_poses[0][:3, 3]
    box_disp1 = _max_displacement(box_poses, box_ref, stage1_idx)
    obj_disp1 = _max_displacement(object_poses, obj_ref, stage1_idx)
    box_disp2 = _max_displacement(box_poses, box_ref, stage2_idx)
    box_clear1 = not any("hits_box" in h["reason"] for h in stage1_hits)
    object_clear1 = not any("hits_object" in h["reason"] for h in stage1_hits)
    box_clear2 = not any("hits_box" in h["reason"] for h in stage2_hits)
    box_ok1 = True if same_body else bool(
        box_clear1 and box_disp1 <= thresholds["stage1_box_disp_tol_m"])
    object_ok1 = bool(object_clear1 and obj_disp1 <= thresholds["stage1_obj_disp_tol_m"])
    box_ok2 = True if same_body else bool(
        box_clear2 and box_disp2 <= thresholds["stage2_box_disp_tol_m"])
    tilt_deg = _base_tilt_series_deg(data, count)
    max_tilt_deg = float(np.max(tilt_deg)) if tilt_deg is not None and tilt_deg.size else None
    base_ok = max_tilt_deg is None or max_tilt_deg <= thresholds["base_tilt_tol_deg"]
    warnings: list[dict[str, Any]] = []
    if object_ok1 and obj_disp1 > thresholds["stage1_obj_disp_warn_m"]:
        warnings.append({
            "stage": "stage1",
            "reason": "stage1_object_minor_displacement",
            "displacement_m": float(obj_disp1),
            "warn_tol_m": float(thresholds["stage1_obj_disp_warn_m"]),
            "hard_tol_m": float(thresholds["stage1_obj_disp_tol_m"]),
        })
    for ok, reason, indices, field, tol_key, pose_arr, ref in (
        (box_ok1, "stage1_box_displacement_exceeded", stage1_idx,
         "stage1_box_displacement_m", "stage1_box_disp_tol_m", box_poses, box_ref),
        (object_ok1, "stage1_object_displacement_exceeded", stage1_idx,
         "stage1_object_displacement_m", "stage1_obj_disp_tol_m", object_poses, obj_ref),
        (box_ok2, "stage2_box_displacement_exceeded", stage2_idx,
         "stage2_box_displacement_m", "stage2_box_disp_tol_m", box_poses, box_ref),
    ):
        if not ok and first is None:
            step = _first_displacement_step(pose_arr, ref, indices, thresholds[tol_key])
            if step is None:
                step = indices[0] if indices else 0
            first = {"stage": reason[:6], "step": step,
                     "source_index": int(source_index[step]) if len(source_index) > step else 0,
                     "reason": reason, "pairs": [],
                     field: thresholds[tol_key]}
    if not base_ok and first is None:
        tilt_step = _first_tilt_step(tilt_deg, thresholds["base_tilt_tol_deg"])
        step = 0 if tilt_step is None else tilt_step
        first = {"stage": "base", "step": step,
                 "source_index": int(source_index[step]) if len(source_index) > step else 0,
                 "reason": "base_tilt_exceeded", "pairs": [],
                 "max_base_tilt_deg": max_tilt_deg}
    return {
        "passed": bool(box_ok1 and object_ok1 and box_ok2 and base_ok),
        "mode": "offline_geometry_fallback",
        "same_body": bool(same_body),
        "thresholds": {key: float(value) for key, value in thresholds.items()},
        "warnings": warnings,
        "base": {"tilt_clear": bool(base_ok), "max_tilt_deg": max_tilt_deg},
        "phases": {
            **_phase_report(record, count, stage1_idx, stage2_idx),
            "close_start": record.get("close_start"),
            "grasp_step": record.get("grasp_step"),
            "release_step": record.get("release_step"),
        },
        "stage1": {
            "box_clear": box_ok1,
            "object_clear": object_ok1,
            "box_displacement_m": box_disp1,
            "object_displacement_m": obj_disp1,
            "contact_steps": len(stage1_hits),
        },
        "stage2": {
            "box_clear": box_ok2,
            "box_displacement_m": box_disp2,
            "contact_steps": len(stage2_hits),
            "pre_release_object_box_steps": [],
        },
        "first_collision": first,
    }


def _resolve_same_body(data: Mapping[str, np.ndarray], record: Mapping[str, Any], *,
                       object_name: str | None,
                       box_name: str | None,
                       same_body: bool | None) -> tuple[bool, str, dict[str, str | None]]:
    """判定本次运行的目标物与支撑盒是否同一个刚体。

    算法与依据:
      先看显式入参（调用方最清楚），再看名字（入参或 record.json 里落盘的对象名），
      最后用轨迹位姿兜底：同体运行时 ``object_pose`` 与 ``box_pose`` 是同一物体的位姿，
      必然逐元素重合，而异体时两者至少相差一个抓取高度。这条兜底让已有同体 run
      目录不带任何参数就能被正确识别。
    输入:
      · data: ``trajectory.npz`` 数组字典（可选 ``object_pose`` / ``box_pose``）。
      · record: 已合并的 record.json 字典，可能带 ``object``/``box`` 或
        ``object_name``/``box_name`` 元数据。
      · object_name / box_name: 调用方传入的物体与盒子名，缺省时读元数据。
      · same_body: 显式同体开关；None 表示未指定。
    输出: (是否同体, 来源标记, 角色名字典)；来源标记为 ``explicit`` / ``names`` /
      ``identical_poses`` / ``default``。
    失败行为: 缺位姿字段或长度为 0 时跳过兜底，不抛异常。
    """
    resolved_object = object_name or record.get("object_name") or record.get("object")
    resolved_box = box_name or record.get("box_name") or record.get("box")
    roles: dict[str, str | None] = {
        "manipulated_body": None if resolved_object is None else str(resolved_object),
        "support_body": None if resolved_box is None else str(resolved_box),
    }
    if same_body is not None:
        return bool(same_body), "explicit", roles
    if roles["manipulated_body"] and roles["manipulated_body"] == roles["support_body"]:
        return True, "names", roles
    object_poses = np.asarray(data.get("object_pose", np.zeros((0,))))
    box_poses = np.asarray(data.get("box_pose", np.zeros((0,))))
    if (object_poses.ndim == 3 and box_poses.shape == object_poses.shape
            and object_poses.shape[0] and np.any(object_poses != 0.0)
            and np.any(box_poses != 0.0)
            and np.allclose(object_poses, box_poses, atol=SAME_BODY_POSE_ATOL)):
        return True, "identical_poses", roles
    return False, "default", roles


def assess_run_collisions(
    run_dir: str,
    *,
    geometry: Mapping[str, Any] | None = None,
    close_start: int | None = None,
    grasp_step: int | None = None,
    release_step: int | None = None,
    stage1_box_disp_tol_m: float = STAGE1_BOX_DISP_TOL_M,
    stage1_obj_disp_warn_m: float = STAGE1_OBJECT_DISP_WARN_M,
    stage1_obj_disp_tol_m: float = STAGE1_OBJECT_DISP_TOL_M,
    stage2_box_disp_tol_m: float = STAGE2_BOX_DISP_TOL_M,
    base_tilt_tol_deg: float = BASE_TILT_TOL_DEG,
    active_gripper_parts: Iterable[str] = ("right_gripper",),
    object_name: str | None = None,
    box_name: str | None = None,
    same_body: bool | None = None,
    geometry_object_name: str | None = None,
    geometry_box_name: str | None = None,
) -> dict[str, Any]:
    """对一次 PnP 运行做两阶段碰撞判定，优先使用 PhysX 只读接触记录。

    输入:
      · run_dir: 含 ``trajectory.npz`` 与可选 ``contacts.json`` 的运行目录。
      · geometry: 无 PhysX 接触记录时使用的场景几何（键为物体名，值为 AABB）。
      · close_start/grasp_step/release_step: 覆盖 record.json 中的阶段边界。
      · 各 ``*_tol_m`` / ``*_warn_m`` / ``base_tilt_tol_deg``: 默认直接引用通用层
        ``wbog.evaluation.contact_semantics`` 的位移与倾角容差常量。
      · active_gripper_parts: 本次执行负责抓取的夹爪部位名，仅 PhysX 接触分支使用；
        该部位与物体的接触允许（记为活动夹爪贴合），其余部位撞物判撞。
      · object_name / box_name: 目标物与支撑盒名；与 record.json 元数据共同参与
        同体判定（同名即同一刚体）。
      · same_body: 显式同体开关；None 时按名字或轨迹位姿重合自动识别。
      · geometry_object_name / geometry_box_name: 几何回退时 ``geometry`` 里目标物与
        支撑盒的键名；缺省回落到 ``object_name`` / ``box_name``，两者都没有时抛 ValueError。
    输出: 判定字典，含 ``passed`` / ``mode`` / ``thresholds`` / ``warnings`` / ``base`` /
      ``phases`` / ``stage1`` / ``stage2`` / ``body_roles`` / ``first_collision``。
    失败行为: 无接触记录且未给 geometry 时抛 ValueError。
    """
    thresholds = {
        "stage1_box_disp_tol_m": float(stage1_box_disp_tol_m),
        "stage1_obj_disp_warn_m": float(stage1_obj_disp_warn_m),
        "stage1_obj_disp_tol_m": float(stage1_obj_disp_tol_m),
        "stage2_box_disp_tol_m": float(stage2_box_disp_tol_m),
        "base_tilt_tol_deg": float(base_tilt_tol_deg),
    }
    data = _read_npz(os.path.join(run_dir, "trajectory.npz"))
    record = _load_record(run_dir, {
        "close_start": close_start, "grasp_step": grasp_step, "release_step": release_step})
    same_body_flag, same_body_source, body_roles = _resolve_same_body(
        data, record, object_name=object_name, box_name=box_name, same_body=same_body)
    roles_payload = {"same_body": bool(same_body_flag),
                     "same_body_source": same_body_source,
                     **body_roles}
    count = int(data.get("source_index", np.zeros(0)).shape[0])
    contacts: dict[str, Any] = {}
    contacts_path = os.path.join(run_dir, "contacts.json")
    if os.path.isfile(contacts_path):
        with open(contacts_path, encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            contacts = loaded
    probe_available = False
    if "contact_probe_available" in data:
        arr = np.asarray(data["contact_probe_available"]).astype(bool)
        probe_available = bool(arr.size and np.any(arr))
    if not probe_available:
        probe_available = bool(contacts.get("contact_probe_available", False))
    if not probe_available:
        if geometry is None:
            raise ValueError("无 PhysX 接触记录时必须提供 geometry 以回退几何检测")
        object_key = geometry_object_name or object_name
        box_key = geometry_box_name or box_name
        if object_key is None or box_key is None:
            raise ValueError(
                "几何回退检测需要物体键名，请给出 geometry_object_name / geometry_box_name"
                "（或 object_name / box_name）")
        fallback = _geometry_assess(
            data, geometry, record, thresholds,
            geometry_object_name=object_key, geometry_box_name=box_key,
            same_body=same_body_flag)
        fallback["body_roles"] = roles_payload
        return fallback

    def flag(key: str) -> np.ndarray:
        arr = np.asarray(data.get(key, np.zeros(0)), dtype=bool)
        if arr.shape[0] >= count:
            return arr[:count]
        return np.pad(arr, (0, count - arr.shape[0]))

    box_contact = flag("contact_robot_box")
    object_contact = flag("contact_robot_object")
    object_box_contact = flag("contact_object_box")
    source_index = np.asarray(data.get("source_index", np.arange(count)))[:count]
    stage1_idx, stage2_idx = _phase_indices(count, record, source_index)
    box_poses = np.asarray(data.get("box_pose", np.zeros((count, 4, 4))))[:count]
    object_poses = np.asarray(data.get("object_pose", np.zeros((count, 4, 4))))[:count]
    box_disp1 = _max_displacement(box_poses, box_poses[0][:3, 3], stage1_idx)
    obj_disp1 = _max_displacement(object_poses, object_poses[0][:3, 3], stage1_idx)
    box_disp2 = _max_displacement(box_poses, box_poses[0][:3, 3], stage2_idx)
    tilt_deg = _base_tilt_series_deg(data, count)
    max_tilt_deg = float(np.max(tilt_deg)) if tilt_deg is not None and tilt_deg.size else None
    pairs_by_step = {int(event.get("step", -1)): event
                     for event in contacts.get("events", [])
                     if isinstance(event, Mapping) and "step" in event}
    semantics = evaluate_two_stage_contact_semantics(
        robot_box_contact=box_contact,
        robot_object_contact=object_contact,
        object_box_contact=object_box_contact,
        stage1_indices=stage1_idx,
        stage2_indices=stage2_idx,
        source_index=source_index,
        contact_pairs_by_step=pairs_by_step,
        active_gripper_parts=active_gripper_parts,
        release_step=record.get("release_step"),
        stage1_box_disp_tol_m=thresholds["stage1_box_disp_tol_m"],
        stage1_obj_disp_warn_m=thresholds["stage1_obj_disp_warn_m"],
        stage1_obj_disp_tol_m=thresholds["stage1_obj_disp_tol_m"],
        stage2_box_disp_tol_m=thresholds["stage2_box_disp_tol_m"],
        stage1_box_displacement_m=box_disp1,
        stage1_object_displacement_m=obj_disp1,
        stage2_box_displacement_m=box_disp2,
        max_base_tilt_deg=max_tilt_deg,
        base_tilt_tol_deg=thresholds["base_tilt_tol_deg"],
        same_body=same_body_flag,
        manipulated_body=body_roles["manipulated_body"],
        support_body=body_roles["support_body"],
    )
    first: dict[str, Any] | None = semantics["first_collision"]
    # 综合比较接触违例、位移超限与底盘倾角超限步号，使 first_collision 始终报告时间上最早的违例；
    # 避免阶段二晚步接触盖住阶段一更早发生的位移或倾角超限。
    if not semantics["passed"]:
        box_ref = box_poses[0][:3, 3] if count else np.zeros(3)
        object_ref = object_poses[0][:3, 3] if count else np.zeros(3)
        candidates: list[dict[str, Any]] = []
        if first is not None and int(first.get("step", -1)) >= 0:
            candidates.append(dict(first))
        for stage, reason, indices, pose_arr, reference, tolerance in (
            ("stage1", "stage1_box_displacement_exceeded",
             stage1_idx, box_poses, box_ref, thresholds["stage1_box_disp_tol_m"]),
            ("stage1", "stage1_object_displacement_exceeded",
             stage1_idx, object_poses, object_ref, thresholds["stage1_obj_disp_tol_m"]),
            ("stage2", "stage2_box_displacement_exceeded",
             stage2_idx, box_poses, box_ref, thresholds["stage2_box_disp_tol_m"]),
        ):
            if same_body_flag and "box_displacement" in reason:
                # 同体模式下物体就是盒子，“盒子被推走”没有意义（搬运中必然发生）。
                continue
            step = _first_displacement_step(pose_arr, reference, indices, tolerance)
            if step is not None:
                candidates.append({
                    "stage": stage,
                    "step": int(step),
                    "source_index": int(source_index[step]),
                    "reason": reason,
                    "pairs": pairs_by_step.get(int(step), {}).get("pairs", {}),
                })
        tilt_step = _first_tilt_step(tilt_deg, thresholds["base_tilt_tol_deg"])
        if tilt_step is not None:
            candidates.append({
                "stage": "base",
                "step": int(tilt_step),
                "source_index": int(source_index[tilt_step]),
                "reason": "base_tilt_exceeded",
                "pairs": pairs_by_step.get(int(tilt_step), {}).get("pairs", {}),
                "tilt_deg": float(tilt_deg[tilt_step]),
            })
        if candidates:
            first = min(candidates, key=lambda item: int(item["step"]))
    return {
        "passed": bool(semantics["passed"]),
        "mode": "physx_contacts",
        "contact_semantics": semantics["mode"],
        "thresholds": thresholds,
        "warnings": semantics["warnings"],
        "base": semantics["base"],
        "phases": {
            **_phase_report(record, count, stage1_idx, stage2_idx),
            "close_start": record.get("close_start"),
            "grasp_step": record.get("grasp_step"),
            "release_step": record.get("release_step"),
        },
        "stage1": semantics["stage1"],
        "stage2": semantics["stage2"],
        "body_roles": roles_payload,
        "first_collision": first,
    }


def _add_assess_arguments(parser: argparse.ArgumentParser) -> None:
    """给评估参数解析器加上几何与阶段覆盖选项，供本模块 CLI 与任务注册器共用。

    输入: parser: 待追加选项的解析器。
    输出: 无返回值，直接修改解析器。
    失败行为: 选项重复添加时由 argparse 抛 ``ArgumentError``。
    """
    parser.add_argument("--geom", default=None, help="场景几何 JSON（无 PhysX 接触时的回退模式必需）")
    parser.add_argument("--close-start", type=int, default=None, help="覆盖阶段边界 close_start")
    parser.add_argument("--grasp-step", type=int, default=None, help="覆盖抓起步 grasp_step")
    parser.add_argument("--release-step", type=int, default=None, help="覆盖释放步 release_step")
    parser.add_argument("--out", default=None, help="输出 JSON 路径，默认 <run_dir>/collision_assessment.json")
    parser.add_argument("--object-name", default=None, help="目标物名，与 --box-name 同名即视为同一刚体")
    parser.add_argument("--box-name", default=None, help="支撑盒名，与 --object-name 同名即视为同一刚体")
    parser.add_argument("--same-body", dest="same_body", action="store_true", default=None,
                        help="显式声明目标物与支撑盒是同一刚体；缺省时按名字或轨迹位姿自动识别")
    parser.add_argument("--active-arm", choices=("left", "right"), default=None,
                        help="本次执行负责抓取的手臂（决定合法夹爪白名单）；缺省按 record.json 或 right 判定")
    parser.add_argument("--stage1-obj-disp-tol", type=float, default=None,
                        help="覆盖阶段一目标物位移硬容差（米）；缺省沿用通用常量 STAGE1_OBJECT_DISP_TOL_M")


def _resolve_active_gripper_parts(run_dir: str, active_arm: str | None) -> tuple[str, ...]:
    """按显式参数或 record.json 解析阶段一允许贴合目标物的活动夹爪部位名。"""
    arm = active_arm
    if arm is None:
        rec_path = os.path.join(run_dir, "record.json")
        if os.path.isfile(rec_path):
            try:
                with open(rec_path, encoding="utf-8") as handle:
                    rec = json.load(handle)
                if isinstance(rec, Mapping):
                    raw = rec.get("active_arm")
                    if raw is None and isinstance(rec.get("wbc"), Mapping):
                        raw = rec["wbc"].get("active_arm")
                    if isinstance(raw, str) and raw.strip().lower() in ("left", "right"):
                        arm = raw.strip().lower()
            except (OSError, ValueError):
                pass
    if str(arm or "right").strip().lower() == "left":
        return ("left_gripper",)
    return ("right_gripper",)


def _assess_from_args(run_dir: str, args: argparse.Namespace, *,
                      default_object_name: str | None = None,
                      default_box_name: str | None = None) -> AssessmentOutcome:
    """按已解析参数执行一次两阶段碰撞判定并落盘。

    输入: run_dir: 运行目录；args: 含 ``geom`` / ``close_start`` / ``grasp_step`` /
      ``release_step`` / ``object_name`` / ``box_name`` / ``same_body`` / ``active_arm`` /
      ``stage1_obj_disp_tol`` / ``out`` 的解析结果。
    输出: 返回含判定字典、落盘路径与是否通过的 ``AssessmentOutcome``。
    失败行为: 几何文件不可读、缺几何且无接触记录、轨迹字段缺失时抛 ``OSError`` / ``ValueError``。
    """
    geometry = None
    if args.geom:
        with open(args.geom, encoding="utf-8") as handle:
            geometry = json.load(handle)
    kwargs: dict[str, Any] = {
        "geometry": geometry,
        "close_start": args.close_start,
        "grasp_step": args.grasp_step,
        "release_step": args.release_step,
        "object_name": getattr(args, "object_name", None),
        "box_name": getattr(args, "box_name", None),
        "same_body": getattr(args, "same_body", None),
        "active_gripper_parts": _resolve_active_gripper_parts(
            run_dir, getattr(args, "active_arm", None)),
    }
    if geometry is not None:
        kwargs["geometry_object_name"] = kwargs["object_name"] or default_object_name
        kwargs["geometry_box_name"] = kwargs["box_name"] or default_box_name
    obj_disp_tol = getattr(args, "stage1_obj_disp_tol", None)
    if obj_disp_tol is not None:
        kwargs["stage1_obj_disp_tol_m"] = float(obj_disp_tol)
    result = assess_run_collisions(run_dir, **kwargs)
    out_path = args.out or f"{run_dir.rstrip('/')}/collision_assessment.json"
    write_json(out_path, result)
    return AssessmentOutcome(payload=result, out_path=out_path, passed=bool(result["passed"]))


def assess_with_overrides(run_dir: str, argv: Sequence[str] = (), *,
                          default_object_name: str | None = None,
                          default_box_name: str | None = None,
                          prog: str = "collision assess") -> AssessmentOutcome:
    """接受透传参数执行离线判定，供 ``scripts/eval/assess_run.py`` 经注册表调用。

    输入:
      · run_dir: 待评估运行目录。
      · argv: 评估专属参数，与 ``main`` 的同名选项一致（``--geom`` 等）。
    输出: 返回 ``AssessmentOutcome``，其中 ``passed`` 直接取自判定字典。
    失败行为: 参数不认识、几何文件不可读或轨迹字段缺失时抛 ``SystemExit`` / ``OSError`` / ``ValueError``。
    """
    parser = argparse.ArgumentParser(prog=prog, add_help=False)
    _add_assess_arguments(parser)
    return _assess_from_args(
        run_dir, parser.parse_args(list(argv)),
        default_object_name=default_object_name, default_box_name=default_box_name)


def main(argv: Sequence[str] | None = None, *,
         default_object_name: str | None = None,
         default_box_name: str | None = None,
         prog: str = "collision-assess",
         description: str = "运行碰撞离线裁判") -> int:
    """命令行入口：对单个 run 做两阶段碰撞判定并打印摘要。

    输入: argv: 参数列表；None 时读 ``sys.argv``。
    输出: 固定返回 0（保持旧入口行为）；判定结论看打印的 ``passed`` 与落盘 JSON。
    失败行为: 参数或轨迹非法时由 argparse 与 ``assess_run_collisions`` 抛异常。
    """
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument("run_dir", help="包含 trajectory.npz 的运行目录")
    _add_assess_arguments(parser)
    args = parser.parse_args(argv)

    outcome = _assess_from_args(
        args.run_dir, args,
        default_object_name=default_object_name, default_box_name=default_box_name)
    summary = {
        "out": outcome.out_path, "passed": outcome.passed,
        "mode": outcome.payload["mode"],
        "first_collision": outcome.payload["first_collision"],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0
