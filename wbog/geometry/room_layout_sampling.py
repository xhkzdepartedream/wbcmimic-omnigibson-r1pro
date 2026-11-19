"""房间二维布局采样：支撑点、角色足迹和障碍矩形直接生成候选位姿。

只消费米制平面几何，不知道任务角色或仿真对象。输出仍是候选提议，正式合法性由现有初态检查裁决。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Rect2D:
    """世界系有向矩形足迹。"""

    center_world_m: np.ndarray
    half_extents_m: np.ndarray
    yaw_rad: float = 0.0

    def corners(self) -> np.ndarray:
        """返回矩形四个世界角点。

        输入:
          · 无。
        输出:
          · 形状 (4, 2) 的世界角点。
        失败行为:
          · 非法尺寸由 NumPy 抛出。
        """
        yaw = float(self.yaw_rad)
        cos_yaw = float(np.cos(yaw))
        sin_yaw = float(np.sin(yaw))
        rotation = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])
        local = np.array([
            [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0],
        ], dtype=np.float64) * np.asarray(self.half_extents_m, dtype=np.float64)
        return local @ rotation.T + np.asarray(self.center_world_m, dtype=np.float64)


@dataclass(frozen=True)
class LayoutSample:
    """一次二维布局采样结果与统计。"""

    object_xy_world_m: np.ndarray
    object_yaw_rad: float
    robot_xy_world_m: np.ndarray
    robot_yaw_rad: float
    stats: Mapping[str, object] = field(default_factory=dict)


def _rects_intersect(first: Rect2D, second: Rect2D, margin_m: float) -> bool:
    """二维分离轴判断有向矩形是否相交。

    输入:
      · first / second: 世界系有向矩形。
      · margin_m: 额外余量。
    输出:
      · 相交返回 True，否则 False。
    失败行为:
      · 数据非法由 NumPy 抛出。
    """
    axes = []
    for rect in (first, second):
        yaw = float(rect.yaw_rad)
        axes.extend((
            np.array([np.cos(yaw), np.sin(yaw)]),
            np.array([-np.sin(yaw), np.cos(yaw)]),
        ))
    delta = np.asarray(second.center_world_m, dtype=np.float64) - np.asarray(
        first.center_world_m, dtype=np.float64
    )
    for axis in axes:
        first_projection = first.corners() @ axis
        second_projection = second.corners() @ axis
        if (first_projection.max() + margin_m < second_projection.min()
                or second_projection.max() + margin_m < first_projection.min()):
            return False
    return True


def _footprint_supported(rect: Rect2D, tree: cKDTree, tolerance_m: float) -> bool:
    """判断矩形内部采样点是否都落在支撑点覆盖内。

    输入:
      · rect: 世界系足迹矩形。
      · tree: 支撑点 K-D 树。
      · tolerance_m: 到最近支撑点的容许距离。
    输出:
      · 全部内部点被支撑返回 True，否则 False。
    失败行为:
      · 输入为空由 K-D 树抛出。
    """
    half = np.asarray(rect.half_extents_m, dtype=np.float64)
    steps = np.maximum(2, np.ceil(half / max(float(tolerance_m), 0.05)).astype(int))
    local_x = np.linspace(-half[0], half[0], steps[0] * 2 + 1)
    local_y = np.linspace(-half[1], half[1], steps[1] * 2 + 1)
    grid_x, grid_y = np.meshgrid(local_x, local_y, indexing="ij")
    local = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    yaw = float(rect.yaw_rad)
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    points = local @ rotation.T + np.asarray(rect.center_world_m, dtype=np.float64)
    distances, _ = tree.query(points)
    return bool(np.all(distances <= tolerance_m))


def sample_constrained_room_layout(
    object_support_xy,
    robot_support_xy,
    obstacles: Sequence[Rect2D],
    object_footprint_half_m,
    robot_footprint_half_m,
    object_source_xy,
    robot_source_xy,
    min_source_distance_m: float,
    min_pair_distance_m: float,
    rng: np.random.Generator,
    object_attempts: int = 64,
    robot_attempts_per_object: int = 32,
    support_tolerance_m: float = 0.15,
    obstacle_margin_m: float = 0.05,
    pair_margin_m: float = 0.05,
) -> LayoutSample:
    """联合采样资产与机器人平面位姿，避开障碍与彼此足迹。

    算法与依据:
      · 支撑点来自地图腐蚀；这里用 K-D 树检查旋转后的四角仍被支撑点覆盖。
      · 障碍和足迹表示为世界系有向矩形，用分离轴做保守排斥。
      · 先按随机顺序尝试资产中心，再在给定资产布局下尝试机器人中心；预算耗尽时明确报错。
    输入:
      · object_support_xy / robot_support_xy: (N,2) 世界支撑点，单位 m。
      · obstacles: 世界系障碍矩形。
      · object_footprint_half_m / robot_footprint_half_m: 局部足迹半长。
      · object_source_xy / robot_source_xy: 源位置。
      · min_source_distance_m: 各角色离源最小距离。
      · min_pair_distance_m: 两角色根点最小距离。
      · rng: 显式随机数生成器。
      · object_attempts: 资产中心最大尝试数。
      · robot_attempts_per_object: 每个资产布局下机器人中心最大尝试数。
      · support_tolerance_m: 角点到最近支撑点的距离。
      · obstacle_margin_m / pair_margin_m: 排斥余量。
    输出:
      · LayoutSample，stats 含尝试和排除计数。
    失败行为:
      · 候选为空或预算耗尽时抛 ValueError，不回退源位姿。
    """
    object_points = np.asarray(object_support_xy, dtype=np.float64).reshape(-1, 2)
    robot_points = np.asarray(robot_support_xy, dtype=np.float64).reshape(-1, 2)
    object_source = np.asarray(object_source_xy, dtype=np.float64).reshape(2)
    robot_source = np.asarray(robot_source_xy, dtype=np.float64).reshape(2)
    object_half = np.asarray(object_footprint_half_m, dtype=np.float64).reshape(2)
    robot_half = np.asarray(robot_footprint_half_m, dtype=np.float64).reshape(2)
    if (object_points.size == 0 or robot_points.size == 0
            or not np.isfinite(object_points).all() or not np.isfinite(robot_points).all()):
        raise ValueError("二维布局需要非空且有限的支撑点")
    if not np.isfinite(object_source).all() or not np.isfinite(robot_source).all():
        raise ValueError("源位置必须有限")

    object_tree = cKDTree(object_points)
    robot_tree = cKDTree(robot_points)
    object_indices = rng.permutation(object_points.shape[0])
    stats = {
        "object_support_count": int(object_points.shape[0]),
        "robot_support_count": int(robot_points.shape[0]),
        "obstacle_count": int(len(obstacles)),
        "object_attempts": 0,
        "object_rejected_source": 0,
        "object_rejected_support": 0,
        "object_rejected_obstacle": 0,
        "robot_attempts": 0,
        "robot_rejected_source": 0,
        "robot_rejected_pair": 0,
        "robot_rejected_support": 0,
        "robot_rejected_obstacle": 0,
        "robot_rejected_object": 0,
        "robot_budget_exhausted_for_object": 0,
    }

    for object_index in object_indices[:int(object_attempts)]:
        stats["object_attempts"] += 1
        object_xy = object_points[int(object_index)]
        if np.linalg.norm(object_xy - object_source) < min_source_distance_m:
            stats["object_rejected_source"] += 1
            continue
        object_yaw = float(rng.uniform(-np.pi, np.pi))
        object_rect = Rect2D(object_xy, object_half, object_yaw)
        if not _footprint_supported(object_rect, object_tree, support_tolerance_m):
            stats["object_rejected_support"] += 1
            continue
        if any(_rects_intersect(object_rect, obstacle, obstacle_margin_m) for obstacle in obstacles):
            stats["object_rejected_obstacle"] += 1
            continue

        robot_indices = rng.permutation(robot_points.shape[0])
        for robot_index in robot_indices[:int(robot_attempts_per_object)]:
            stats["robot_attempts"] += 1
            robot_xy = robot_points[int(robot_index)]
            if np.linalg.norm(robot_xy - robot_source) < min_source_distance_m:
                stats["robot_rejected_source"] += 1
                continue
            if np.linalg.norm(robot_xy - object_xy) < min_pair_distance_m:
                stats["robot_rejected_pair"] += 1
                continue
            robot_yaw = float(rng.uniform(-np.pi, np.pi))
            robot_rect = Rect2D(robot_xy, robot_half, robot_yaw)
            if not _footprint_supported(robot_rect, robot_tree, support_tolerance_m):
                stats["robot_rejected_support"] += 1
                continue
            if any(_rects_intersect(robot_rect, obstacle, obstacle_margin_m) for obstacle in obstacles):
                stats["robot_rejected_obstacle"] += 1
                continue
            if _rects_intersect(robot_rect, object_rect, pair_margin_m):
                stats["robot_rejected_object"] += 1
                continue
            return LayoutSample(
                object_xy_world_m=np.asarray(object_xy, dtype=np.float64).copy(),
                object_yaw_rad=object_yaw,
                robot_xy_world_m=np.asarray(robot_xy, dtype=np.float64).copy(),
                robot_yaw_rad=robot_yaw,
                stats={**stats, "succeeded": True},
            )
        stats["robot_budget_exhausted_for_object"] += 1

    stats["succeeded"] = False
    raise ValueError(f"二维布局预算耗尽，没有找到满足约束的位姿: {stats}")
