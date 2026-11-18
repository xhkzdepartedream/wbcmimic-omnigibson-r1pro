"""房间级候选池的可复现采样与几何排序（纯数值逻辑）。

本模块只处理 NumPy 数组与已解析的几何代理，不导入 OG、torch 或具体任务。
它把"一批随机种子"变成"按几何净空排序的候选清单"，只决定尝试顺序，
不判定候选合法性——合法性仍由真实 PhysX 路径对检查裁决。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from wbog.geometry.floor_candidate_sampling import (
    FloorSamplingError,
    RoomTaskPoseSample,
    sample_room_task_poses,
)
from wbog.geometry.placement_scoring import (
    PlacementScoringError,
    score_candidate,
    score_group_sets,
    transform_box_pose,
    transform_box_xy,
)


class CandidateRankingError(ValueError):
    """候选池排序输入非法或采样失败时抛出。"""


@dataclass(frozen=True)
class RankedCandidate:
    """一个候选的采样结果与几何分数。

    属性:
      · random_seed: 产生该候选的整数种子。
      · object_xy_world / robot_xy_world: 两者选中位置，单位 m。
      · object_yaw_rad / robot_yaw_rad: 两者世界偏航，单位 rad。
      · score: 几何净空分数，越大越好。
      · min_separation_m: 移动代理盒与静态盒的最小分离距离，单位 m。
      · penalty: 总几何惩罚。
      · sampling_detail: 采样的过滤前后数量等细节，可 JSON 序列化。
    """

    random_seed: int
    object_xy_world: np.ndarray
    robot_xy_world: np.ndarray
    object_yaw_rad: float
    robot_yaw_rad: float
    score: float
    min_separation_m: float
    penalty: float
    sampling_detail: Mapping[str, object] = field(default_factory=dict)

    def to_record(self) -> dict[str, object]:
        """转成可 JSON 序列化的记录。

        输入:
          · 无外部输入。
        输出:
          · 含种子、坐标、偏航、分数与采样细节的字典。
        失败行为:
          · 无；numpy 标量已显式转 Python float。
        """
        return {
            "random_seed": self.random_seed,
            "object_xy_world": [float(v) for v in self.object_xy_world],
            "robot_xy_world": [float(v) for v in self.robot_xy_world],
            "object_yaw_rad": float(self.object_yaw_rad),
            "robot_yaw_rad": float(self.robot_yaw_rad),
            "score": float(self.score),
            "min_separation_m": float(self.min_separation_m),
            "penalty": float(self.penalty),
            "sampling_detail": dict(self.sampling_detail),
        }


def _as_box_list(value, name: str) -> list[np.ndarray]:
    """把一组局部盒转成 (N, 3, 2) 数组列表。

    输入:
      · value: 可迭代的 (3, 2) 或单盒数组。
      · name: 出错信息名字。
    输出:
      · 每个元素为 (3, 2) 的 float64 盒。
    失败行为:
      · 形状非法时抛 ``CandidateRankingError``。
    """
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        return []
    if array.ndim == 2:
        array = array[None, ...]
    if array.ndim != 3 or array.shape[1:] != (3, 2):
        raise CandidateRankingError(f"{name} must be (3, 2) or (N, 3, 2), got {array.shape}")
    return [np.asarray(box, dtype=np.float64) for box in array]


def rank_room_candidates(
    object_candidates_xy,
    robot_candidates_xy,
    object_source_xy,
    robot_source_xy,
    min_source_distance_m: float,
    min_pair_distance_m: float,
    random_seeds: list[int],
    operated_group_boxes,
    controlled_robot_boxes,
    static_boxes,
    clearance_m: float = 0.05,
    tie_break_seed: int = 0,
) -> dict[str, object]:
    """对一批种子逐个复现采样并按几何净空排序。

    算法与依据:
      · 每个种子独立用 ``numpy.random.default_rng(seed)`` 调 ``sample_room_task_poses``，
        与单请求单候选的既有行为一致：同一个种子总得到同一坐标与偏航。
      · 局部盒在实体原点、零偏航坐标系下给出；用候选的世界 xy/yaw 经
        ``transform_box_xy`` 搬到世界系后与静态盒打分。
      · 排序只对同分候选用固定种子加极小扰动打破并列，保证可复现。
      · 本函数只排序，不拒绝：几何分低的候选仍保留在清单里，只是排在后面。
    输入:
      · object_candidates_xy / robot_candidates_xy: 两组地面候选点，形状 (N, 2)。
      · object_source_xy / robot_source_xy: 本次实测两组源位置，长度 2 或 3。
      · min_source_distance_m / min_pair_distance_m: 采样距离下限，单位 m。
      · random_seeds: 整数种子池，顺序即"原顺序"。
      · operated_group_boxes: 被操作组局部盒，形状 (N, 3, 2)。
      · controlled_robot_boxes: 机器人局部盒，形状 (M, 3, 2)；无盒传空数组。
      · static_boxes: 世界系静态盒，形状 (K, 3, 2)。
      · clearance_m: 期望净空，单位 m。
      · tie_break_seed: 打破并列的整数种子。
    输出:
      · dict: candidates 按分数降序；original_order 与 ranked_order 都是种子列表，
        分别供原顺序与排序顺序的等预算对照。
    失败行为:
      · 种子非整数、采样失败或打分输入非法时抛 ``CandidateRankingError``。
    """
    if not isinstance(random_seeds, (list, tuple)) or not random_seeds:
        raise CandidateRankingError("random_seeds 必须是非空整数列表")
    if any(not isinstance(seed, (int, np.integer)) for seed in random_seeds):
        raise CandidateRankingError("random_seeds 必须全部是整数")
    operated = _as_box_list(operated_group_boxes, "operated_group_boxes")
    robot = _as_box_list(controlled_robot_boxes, "controlled_robot_boxes")
    static = _as_box_list(static_boxes, "static_boxes")

    records: list[RankedCandidate] = []
    for seed in random_seeds:
        try:
            sample: RoomTaskPoseSample = sample_room_task_poses(
                object_candidates_xy,
                robot_candidates_xy,
                object_source_xy,
                robot_source_xy,
                min_source_distance_m,
                min_source_distance_m,
                min_pair_distance_m,
                np.random.default_rng(int(seed)),
            )
        except FloorSamplingError as exc:
            raise CandidateRankingError(f"种子 {seed} 采样失败: {exc}") from exc
        object_world = np.array([
            transform_box_xy(box, sample.object_xy_world, sample.object_yaw_rad)
            for box in operated
        ]).reshape(-1, 3, 2)
        robot_world = np.array([
            transform_box_xy(box, sample.robot_xy_world, sample.robot_yaw_rad)
            for box in robot
        ]).reshape(-1, 3, 2)
        try:
            score = score_candidate(object_world, robot_world, static, clearance_m)
        except PlacementScoringError as exc:
            raise CandidateRankingError(f"种子 {seed} 打分失败: {exc}") from exc
        records.append(RankedCandidate(
            random_seed=int(seed),
            object_xy_world=sample.object_xy_world,
            robot_xy_world=sample.robot_xy_world,
            object_yaw_rad=sample.object_yaw_rad,
            robot_yaw_rad=sample.robot_yaw_rad,
            score=score["score"],
            min_separation_m=score["min_separation_m"],
            penalty=score["penalty"],
            sampling_detail=sample.detail,
        ))

    tie_rng = np.random.default_rng(int(tie_break_seed))
    keys = [
        (item.score + float(tie_rng.uniform(0.0, 1e-9)), -index)
        for index, item in enumerate(records)
    ]
    ranked_indices = [i for i, _ in sorted(enumerate(keys), key=lambda pair: pair[1], reverse=True)]
    return {
        "candidates": [records[i].to_record() for i in ranked_indices],
        "original_order": [int(seed) for seed in random_seeds],
        "ranked_order": [records[i].random_seed for i in ranked_indices],
        "clearance_m": float(clearance_m),
    }


def pose_from_xy_yaw(source_pose, xy_world, yaw_world: float) -> np.ndarray:
    """用源位姿的高度与朝向倾角，加上候选世界 xy 与偏航构造 4x4 位姿。

    输入:
      · source_pose: 源世界位姿，形状 (4, 4)；只取其 z 平移与 pitch/roll。
      · xy_world: 候选世界 xy，长度 2 或 3。
      · yaw_world: 候选世界偏航，单位 rad。
    输出:
      · 形状 (4, 4) 的刚体变换。
    失败行为:
      · 位姿非 (4, 4)、坐标非有限或 yaw 非有限时抛 ``CandidateRankingError``。
    """
    source = np.asarray(source_pose, dtype=np.float64)
    if source.shape != (4, 4) or not np.isfinite(source).all():
        raise CandidateRankingError("source_pose must be a finite (4, 4) transform")
    xy = np.asarray(xy_world, dtype=np.float64).reshape(-1)
    if xy.size not in (2, 3) or not np.isfinite(xy).all():
        raise CandidateRankingError("xy_world must be a finite 2- or 3-vector")
    if not np.isfinite(yaw_world):
        raise CandidateRankingError("yaw_world must be finite")
    cos = float(np.cos(yaw_world))
    sin = float(np.sin(yaw_world))
    rotation = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation
    pose[0, 3] = float(xy[0])
    pose[1, 3] = float(xy[1])
    pose[2, 3] = float(source[2, 3])
    return pose


def rank_fixed_candidates(
    candidates: list[dict[str, object]],
    group_boxes: list[np.ndarray],
    group_source_poses: list[np.ndarray],
    static_boxes: np.ndarray,
    clearance_m: float = 0.05,
    tie_break_seed: int = 0,
) -> dict[str, object]:
    """对位姿已固定的候选池按几何风险排序，位姿不随排序改变。

    算法与依据:
      · 每个候选给出每组的世界 xy 与偏航；用 ``pose_from_xy_yaw`` 得到候选位姿，
        再把该组局部盒经 ``transform_box_pose`` 搬到世界系。
      · 用 ``score_group_sets`` 评组间两两与组对静态场景的风险；同组内部不计分。
      · 排序只改变尝试顺序，不修改候选位姿；同分用固定种子打破并列，保证可复现。
      · AABB 重叠只影响排序，不替代真实 PhysX 路径对检查。
    输入:
      · candidates: 每项含 ``candidate_id``、``random_seed``、``group_xy_world``
        （每组 xy 的列表）与 ``group_yaw_world``（每组偏航的列表）。
      · group_boxes: 每组局部盒 (N, 3, 2)，顺序与 candidates 内的组顺序一致。
      · group_source_poses: 每组源世界位姿 (4, 4)，用于取高度。
      · static_boxes: 静态场景盒 (K, 3, 2)。
      · clearance_m: 期望净空，单位 m。
      · tie_break_seed: 打破并列的整数种子。
    输出:
      · dict: candidates 按分数降序，含 candidate_id/seed/位姿/分数；
        original_order 与 ranked_order 为 candidate_id 列表。
    失败行为:
      · 组数不一致、候选缺字段或打分失败时抛 ``CandidateRankingError``。
    """
    if len(group_boxes) != len(group_source_poses):
        raise CandidateRankingError("group_boxes 与 group_source_poses 数量不一致")
    group_count = len(group_boxes)
    boxes = _as_box_list_grouped(group_boxes, "group_boxes")
    scored: list[dict[str, object]] = []
    for index, candidate in enumerate(candidates):
        xy_list = candidate.get("group_xy_world")
        yaw_list = candidate.get("group_yaw_world")
        if not isinstance(xy_list, (list, tuple)) or len(xy_list) != group_count:
            raise CandidateRankingError(f"候选 {index} group_xy_world 组数不一致")
        if not isinstance(yaw_list, (list, tuple)) or len(yaw_list) != group_count:
            raise CandidateRankingError(f"候选 {index} group_yaw_world 组数不一致")
        world_groups: list[np.ndarray] = []
        for group_index in range(group_count):
            pose = pose_from_xy_yaw(
                group_source_poses[group_index], xy_list[group_index], yaw_list[group_index]
            )
            world_boxes = np.array([
                transform_box_pose(box, pose) for box in boxes[group_index]
            ]).reshape(-1, 3, 2)
            world_groups.append(world_boxes)
        try:
            result = score_group_sets(world_groups, static_boxes, clearance_m)
        except PlacementScoringError as exc:
            raise CandidateRankingError(f"候选 {index} 打分失败: {exc}") from exc
        scored.append({
            "candidate_id": str(candidate.get("candidate_id", index)),
            "random_seed": candidate.get("random_seed"),
            "group_xy_world": [list(map(float, xy)) for xy in xy_list],
            "group_yaw_world": [float(yaw) for yaw in yaw_list],
            "score": float(result["score"]),
            "min_separation_m": float(result["min_separation_m"]),
            "penalty": float(result["penalty"]),
            "group_pair_penalty": float(result["group_pair_penalty"]),
            "static_penalty": float(result["static_penalty"]),
        })

    tie_rng = np.random.default_rng(int(tie_break_seed))
    keys = [
        (item["score"] + float(tie_rng.uniform(0.0, 1e-9)), -index)
        for index, item in enumerate(scored)
    ]
    ranked_indices = [i for i, _ in sorted(enumerate(keys), key=lambda pair: pair[1], reverse=True)]
    return {
        "candidates": [scored[i] for i in ranked_indices],
        "original_order": [str(c.get("candidate_id", i)) for i, c in enumerate(candidates)],
        "ranked_order": [scored[i]["candidate_id"] for i in ranked_indices],
        "clearance_m": float(clearance_m),
        "group_count": group_count,
    }


def _as_box_list_grouped(value, name: str) -> list[list[np.ndarray]]:
    """把每组盒数组转成组内盒列表。

    输入:
      · value: 组列表，每组为 (N, 3, 2) 数组。
      · name: 出错信息名字。
    输出:
      · 每组为 (N, 3, 2) 数组，保留空组。
    失败行为:
      · 形状非法时抛 ``CandidateRankingError``。
    """
    result: list[list[np.ndarray]] = []
    for index, group in enumerate(value):
        array = np.asarray(group, dtype=np.float64)
        if array.size == 0:
            result.append([])
            continue
        if array.ndim != 3 or array.shape[1:] != (3, 2):
            raise CandidateRankingError(f"{name}[{index}] must be (N, 3, 2), got {array.shape}")
        result.append([np.asarray(box, dtype=np.float64) for box in array])
    return result
