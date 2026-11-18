"""房间级摆放候选的纯几何打分。

本模块只处理 NumPy 数组，不认识任务对象、OG 类型或刚体路径。
输入是"随组搬移的代理碰撞盒"和"场景静态碰撞盒"，输出是候选的分离分数与排序。
粗筛只决定尝试顺序，不永久排除任何候选；最终合法性仍由真实路径对检查裁决。
"""
from __future__ import annotations

import numpy as np


class PlacementScoringError(ValueError):
    """打分输入非法时抛出。"""


def _as_boxes(value, name: str) -> np.ndarray:
    """把一盒或多盒转成 (N, 3, 2) 的世界系 AABB 数组。

    输入:
      · value: 单个 (3, 2) 或多盒 (N, 3, 2) 的 [min, max] 数组。
      · name: 出错信息中的名字。
    输出:
      · 形状 (N, 3, 2) 的 float64 数组。
    失败行为:
      · 形状错误、min > max 或含非有限值时抛 ``PlacementScoringError``。
    """
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        return array.reshape(0, 3, 2)
    if array.ndim == 2:
        array = array[None, ...]
    if array.ndim != 3 or array.shape[1:] != (3, 2):
        raise PlacementScoringError(f"{name} must be (3, 2) or (N, 3, 2), got {array.shape}")
    if not np.isfinite(array).all():
        raise PlacementScoringError(f"{name} contains non-finite values")
    if np.any(array[..., 0] > array[..., 1]):
        raise PlacementScoringError(f"{name} has min > max")
    return array


def yaw_rotation(yaw_rad: float) -> np.ndarray:
    """构造绕世界 z 轴的 2D 旋转矩阵。

    输入:
      · yaw_rad: 世界偏航，单位 rad。
    输出:
      · 形状 (2, 2) 的旋转矩阵。
    失败行为:
      · 输入非有限时抛 ``PlacementScoringError``。
    """
    if not np.isfinite(yaw_rad):
        raise PlacementScoringError("yaw_rad must be finite")
    cos = float(np.cos(yaw_rad))
    sin = float(np.sin(yaw_rad))
    return np.array([[cos, -sin], [sin, cos]], dtype=np.float64)


def transform_box_xy(box: np.ndarray, xy_world: np.ndarray, yaw_rad: float) -> np.ndarray:
    """把局部系 AABB 用世界 xy 与偏航搬到世界系，取旋转后包络。

    算法与依据:
      · 把 AABB 的四个 xy 角点乘旋转矩阵，再取轴对齐包络；z 不变。
      · 包络比真实旋转盒保守，用于粗筛排序，不作为碰撞判据。
    输入:
      · box: 形状 (3, 2) 的局部 [min, max]。
      · xy_world: 新位置的世界 xy，单位 m。
      · yaw_rad: 世界偏航，单位 rad。
    输出:
      · 形状 (3, 2) 的世界系 AABB。
    失败行为:
      · 输入形状或数值非法时抛 ``PlacementScoringError``。
    """
    local = _as_boxes(box, "box")[0]
    xy = np.asarray(xy_world, dtype=np.float64).reshape(-1)
    if xy.size not in (2, 3) or not np.isfinite(xy).all():
        raise PlacementScoringError("xy_world must be a finite 2- or 3-vector")
    rotation = yaw_rotation(yaw_rad)
    corners = np.array([
        [local[0, 0], local[1, 0]],
        [local[0, 0], local[1, 1]],
        [local[0, 1], local[1, 0]],
        [local[0, 1], local[1, 1]],
    ], dtype=np.float64)
    rotated = corners @ rotation.T + xy[:2]
    return np.array([
        [rotated[:, 0].min(), rotated[:, 0].max()],
        [rotated[:, 1].min(), rotated[:, 1].max()],
        [local[2, 0], local[2, 1]],
    ], dtype=np.float64)


def box_separation(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个 AABB 的轴对齐最大分离距离；正值表示分离，负值表示重叠深度。

    输入:
      · a、b: 各为 (3, 2) 的 [min, max]。
    输出:
      · 返回标量，单位 m。每个轴上取 max(b.min - a.max, a.min - b.max)，
        三轴取最大；两盒相交时该值为负。
    失败行为:
      · 输入形状或数值非法时抛 ``PlacementScoringError``。
    """
    left = _as_boxes(a, "a")[0]
    right = _as_boxes(b, "b")[0]
    gaps = np.maximum(right[..., 0] - left[..., 1], left[..., 0] - right[..., 1])
    return float(gaps.max())


def overlap_volume(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个 AABB 的交叠体积，单位 m³；不相交时为零。

    输入:
      · a、b: 各为 (3, 2) 的 [min, max]。
    输出:
      · 非负标量。
    失败行为:
      · 输入形状或数值非法时抛 ``PlacementScoringError``。
    """
    left = _as_boxes(a, "a")[0]
    right = _as_boxes(b, "b")[0]
    lengths = np.minimum(left[..., 1], right[..., 1]) - np.maximum(left[..., 0], right[..., 0])
    lengths = np.maximum(lengths, 0.0)
    return float(np.prod(lengths))


def score_candidate(
    object_boxes_world: np.ndarray,
    robot_boxes_world: np.ndarray,
    static_boxes_world: np.ndarray,
    clearance_m: float = 0.05,
) -> dict[str, float]:
    """给一个候选摆放打分：越大越好，正值表示代理几何与静态场景留有净空。

    算法与依据:
      · 对每个移动代理盒与每个静态盒计算 AABB 分离距离；小于 clearance 的间隙
        记惩罚 (clearance - gap)，相交时按交叠体积再罚。
      · 不把分数当作合法性判据，只用于同批候选排序；真实路径对检查另做。
    输入:
      · object_boxes_world: 柜体组代理盒，形状 (N, 3, 2)。
      · robot_boxes_world: 机器人代理盒，形状 (M, 3, 2)；无代理时传空数组。
      · static_boxes_world: 静态场景代理盒，形状 (K, 3, 2)。
      · clearance_m: 期望净空，单位 m，必须非负有限。
    输出:
      · dict: score 越大越好；min_separation_m 为最小分离；penalty 为总惩罚。
    失败行为:
      · 输入形状或数值非法、clearance 非有限或为负时抛 ``PlacementScoringError``。
    """
    moving = np.concatenate((
        _as_boxes(object_boxes_world, "object_boxes_world"),
        _as_boxes(robot_boxes_world, "robot_boxes_world"),
    ), axis=0)
    static = _as_boxes(static_boxes_world, "static_boxes_world")
    if not np.isfinite(clearance_m) or clearance_m < 0:
        raise PlacementScoringError("clearance_m must be a non-negative finite number")
    if static.shape[0] == 0 or moving.shape[0] == 0:
        return {"score": 0.0, "min_separation_m": 0.0, "penalty": 0.0}
    separations = []
    penalty = 0.0
    worst = np.inf
    for item in moving:
        for obstacle in static:
            gap = box_separation(item, obstacle)
            separations.append(gap)
            worst = min(worst, gap)
            if gap < clearance_m:
                penalty += clearance_m - gap
                if gap < 0:
                    penalty += overlap_volume(item, obstacle)
    return {
        "score": float(-penalty),
        "min_separation_m": float(worst),
        "penalty": float(penalty),
    }


def rank_candidates(scores: list[dict[str, float]], rng: np.random.Generator | None = None) -> list[int]:
    """按分数降序给出候选下标，同分用稳定随机打破并列。

    输入:
      · scores: 每个候选的打分字典，必须含 ``score``。
      · rng: 可选随机数生成器；None 时用下标顺序打破并列。
    输出:
      · 下标列表，从最优到最差。
    失败行为:
      · 分数缺失、非有限或 rng 类型错误时抛 ``PlacementScoringError``。
    """
    values = []
    for index, item in enumerate(scores):
        value = float(item["score"])
        if not np.isfinite(value):
            raise PlacementScoringError(f"score[{index}] is not finite")
        values.append(value)
    if rng is None:
        keys = [(value, -index) for index, value in enumerate(values)]
    else:
        if not isinstance(rng, np.random.Generator):
            raise PlacementScoringError("rng must be numpy.random.Generator")
        noise = rng.uniform(0.0, 1e-9, size=len(values))
        keys = [(value + float(noise[index]), -index) for index, value in enumerate(values)]
    return [index for index, _ in sorted(enumerate(keys), key=lambda pair: pair[1], reverse=True)]


def transform_box_pose(box: np.ndarray, pose_world: np.ndarray) -> np.ndarray:
    """用 4x4 世界位姿变换局部 AABB，取旋转后的世界轴对齐包络。

    算法与依据:
      · 取局部盒 8 角点，按世界位姿做刚体变换，再取轴对齐包络。
      · AABB 包络比真实旋转盒保守，只用于候选排序，不是碰撞判据。
    输入:
      · box: 形状 (3, 2) 的局部 [min, max]。
      · pose_world: 形状 (4, 4) 的刚体变换。
    输出:
      · 形状 (3, 2) 的世界 AABB。
    失败行为:
      · 位姿非 (4, 4)、盒非法或含非有限值时抛 ``PlacementScoringError``。
    """
    local = _as_boxes(box, "box")[0]
    pose = np.asarray(pose_world, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise PlacementScoringError("pose_world must be a finite (4, 4) transform")
    corners = np.array([
        [x, y, z]
        for x in (local[0, 0], local[0, 1])
        for y in (local[1, 0], local[1, 1])
        for z in (local[2, 0], local[2, 1])
    ], dtype=np.float64)
    world = (pose[:3, :3] @ corners.T).T + pose[:3, 3]
    return np.stack([world.min(axis=0), world.max(axis=0)], axis=1)


def score_group_sets(
    groups_world: list[np.ndarray],
    static_boxes_world: np.ndarray,
    clearance_m: float = 0.05,
) -> dict[str, float]:
    """对多个随动组的世界盒评分：组间两两 + 每组对静态场景。

    算法与依据:
      · 同组内部的盒对不计分（整组联动，内部相对关系保持）。
      · 不同组之间两两计分；每组每个盒与静态盒计分。
      · 间隙小于 clearance 记惩罚，交叠按体积再罚；分数为负惩罚总和，越大越好。
    输入:
      · groups_world: 组列表，每组为形状 (N, 3, 2) 的世界 AABB；空组传 (0, 3, 2)。
      · static_boxes_world: 静态场景盒，形状 (K, 3, 2)。
      · clearance_m: 期望净空，单位 m，非负有限。
    输出:
      · dict: score、min_separation_m、penalty，另含 group_pair_penalty 与 static_penalty。
    失败行为:
      · 输入形状或数值非法、clearance 非有限或为负时抛 ``PlacementScoringError``。
    """
    if not np.isfinite(clearance_m) or clearance_m < 0:
        raise PlacementScoringError("clearance_m must be a non-negative finite number")
    groups = [_as_boxes(group, f"groups_world[{i}]") for i, group in enumerate(groups_world)]
    static = _as_boxes(static_boxes_world, "static_boxes_world")
    worst = np.inf
    pair_penalty = 0.0
    static_penalty = 0.0

    def accumulate(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
        """计算两组盒之间的最小分离与惩罚总和。

        输入:
          · first、second: 各为 (N, 3, 2) 的盒数组。
        输出:
          · 返回 (最小分离距离, 惩罚总和)；无盒对时最小分离为 inf、惩罚为 0。
        失败行为:
          · 无；调用方已校验输入。
        """
        local_worst = np.inf
        local_penalty = 0.0
        for item in first:
            for other in second:
                gap = box_separation(item, other)
                local_worst = min(local_worst, gap)
                if gap < clearance_m:
                    value = clearance_m - gap
                    if gap < 0:
                        value += overlap_volume(item, other)
                    local_penalty += value
        return local_worst, local_penalty

    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            group_worst, group_penalty = accumulate(groups[i], groups[j])
            worst = min(worst, group_worst)
            pair_penalty += group_penalty
        static_worst, static_value = accumulate(groups[i], static)
        worst = min(worst, static_worst)
        static_penalty += static_value
    total = pair_penalty + static_penalty
    return {
        "score": float(-total),
        "min_separation_m": float(worst) if np.isfinite(worst) else 0.0,
        "penalty": float(total),
        "group_pair_penalty": float(pair_penalty),
        "static_penalty": float(static_penalty),
    }
