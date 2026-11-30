"""通用平面避障半空间：底盘圆盘与二维矩形障碍的净空和线性速度约束。

本模块只依赖标准库与 NumPy，属于纯数学通用层，不感知仿真器、机器人型号或任务对象。
调用方传入世界系底盘位姿、底盘圆盘半径与二维障碍矩形列表，得到作用于底盘局部线速度
``(u_x, u_y)`` 的线性不等式行，可直接拼进速度级 QP 的 ``A`` 矩阵前两列。

约束形式（控制屏障函数的速度形式）：

    n_b^T u_base_xy >= -approach_gain * max(0, clearance)

其中 ``n_b`` 是世界系外法向旋转到底盘局部系后的单位向量，``clearance`` 是底盘圆盘
表面到障碍矩形的最近净空。该式在 ``u_base = 0`` 时恒成立（``0 >= -k * max(0, c)``），
因此多面墙夹击时也不会让 QP 不可行；贴边时法向接近速度被锁在 0，切向侧滑仍然自由。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

# 速度 QP 中前 21 维为底盘/躯干/双臂的关节与底盘速度，避障约束只占底盘前两列。
BASE_VELOCITY_DIM = 21


@dataclass(frozen=True)
class PlanarObstacle2D:
    """世界系轴对齐的二维矩形障碍，``min_xy`` 与 ``max_xy`` 为角点。"""

    name: str
    min_xy: tuple[float, float]
    max_xy: tuple[float, float]


def _as_xy(value: Sequence[float], name: str) -> np.ndarray:
    """把输入转成形状 (2,) 的有限 float64 向量。"""
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.shape != (2,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} 必须是有限二维向量")
    return arr


def _as_pose4(pose: Any, name: str = "base_pose_world") -> np.ndarray:
    """把输入转成有限 4x4 刚体变换矩阵。"""
    arr = np.asarray(pose, dtype=np.float64)
    if arr.shape != (4, 4) or not np.isfinite(arr).all():
        raise ValueError(f"{name} 必须是有限 4x4 矩阵")
    return arr


def compute_planar_obstacle_clearance(point_xy: Sequence[float],
                                      obstacle: PlanarObstacle2D,
                                      *,
                                      eps: float = 1e-12) -> tuple[float, np.ndarray]:
    """求点到矩形障碍的最近距离与指向障碍外侧的单位法向。

    算法与依据:
      · 最近点取 ``q = clip(p, min_xy, max_xy)``，矩形外时 ``dist = ||p - q||``，
        外法向为 ``(p - q) / dist``；这是凸集上最近点的标准闭式解。
      · 点落在矩形内部（退化情形）时，改取四条边中垂距最小的边，返回负距离与
        指向该边外侧的单位法向，保证不除零、不出 NaN。
    输入:
      · point_xy: 世界系二维点，一般为底盘中心投影。
      · obstacle: 二维矩形障碍。
      · eps: 视为重合点的阈值，用于避免除零。
    输出: ``(signed_distance_m, normal_world_unit)``，矩形内为负距离。
    """
    point = _as_xy(point_xy, "point_xy")
    lo = _as_xy(obstacle.min_xy, "obstacle.min_xy")
    hi = _as_xy(obstacle.max_xy, "obstacle.max_xy")
    if np.any(hi < lo):
        raise ValueError(f"障碍 {obstacle.name} 的 max_xy 不能小于 min_xy")

    nearest = np.clip(point, lo, hi)
    delta = point - nearest
    distance = float(np.linalg.norm(delta))
    if distance > eps:
        return distance, delta / distance

    # 退化一：点落在矩形边界或内部，取垂距最小的边朝外。
    edge_depth = np.array([point[0] - lo[0], hi[0] - point[0],
                           point[1] - lo[1], hi[1] - point[1]], dtype=np.float64)
    edge_depth = np.maximum(edge_depth, 0.0)
    index = int(np.argmin(edge_depth))
    normal = np.zeros(2, dtype=np.float64)
    normal[index // 2] = -1.0 if index % 2 == 0 else 1.0
    return -float(edge_depth[index]), normal


def build_base_obstacle_inequalities(base_pose_world: Any,
                                     obstacles: Sequence[PlanarObstacle2D],
                                     *,
                                     base_radius_m: float,
                                     margin_m: float = 0.03,
                                     influence_distance_m: float = 0.25,
                                     approach_gain: float = 3.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """对近边界障碍构造底盘局部线速度的线性不等式行。

    算法与依据:
      · 有效净空 ``clearance = dist - base_radius_m - margin_m``；仅当
        ``clearance <= influence_distance_m`` 时该障碍才产生一行约束，避免影响远处障碍。
      · 世界系外法向旋转到底盘局部系 ``n_b = R_2x2^T n_w``（``R_2x2`` 取底盘位姿左上角）。
      · 行写为 ``n_b^T u_base_xy >= -approach_gain * max(0, clearance)``，右端恒 <= 0，
        因此 ``u_base = 0`` 永远可行，QP 不会因避障约束而 INFEASIBLE。
    输入:
      · base_pose_world: 世界系底盘位姿 4x4。
      · obstacles: 二维矩形障碍列表。
      · base_radius_m: 底盘圆盘等效半径。
      · margin_m: 额外安全余量。
      · influence_distance_m: 开始施加速度阻尼的净空阈值。
      · approach_gain: 允许接近速度的增益，越大越保守。
    输出: ``(A_extra (m,21), lo (m,), hi (m,), debug)``；``A_extra`` 只有底盘局部
       线速度两列（0=x、1=y）非零，其余列全 0，可直接注入 21 维或更宽的 QP；
       ``debug`` 逐障碍记录
      距离、净空、是否生效、局部法向与右端，供产物审计。
    """
    pose = _as_pose4(base_pose_world)
    radius = float(base_radius_m)
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("base_radius_m 必须是非负有限数")
    margin = max(0.0, float(margin_m))
    gain = float(approach_gain)
    if not np.isfinite(gain) or gain <= 0.0:
        raise ValueError("approach_gain 必须是正有限数")

    rotation_2d = pose[:2, :2]
    origin_xy = pose[:2, 3]
    obstacle_list = list(obstacles)

    if not obstacle_list:
        empty_rows = np.zeros((0, BASE_VELOCITY_DIM), dtype=np.float64)
        empty_bounds = np.zeros((0,), dtype=np.float64)
        return empty_rows, empty_bounds, np.full(0, np.inf), []

    lows = np.stack([_as_xy(item.min_xy, "obstacle.min_xy") for item in obstacle_list])
    highs = np.stack([_as_xy(item.max_xy, "obstacle.max_xy") for item in obstacle_list])
    if np.any(highs < lows):
        bad = next(item.name for item in obstacle_list
                   if np.any(np.asarray(item.max_xy) < np.asarray(item.min_xy)))
        raise ValueError(f"障碍 {bad} 的 max_xy 不能小于 min_xy")

    nearest = np.clip(origin_xy, lows, highs)
    delta = origin_xy - nearest
    distances = np.linalg.norm(delta, axis=1)
    outside = distances > 1e-12
    edge_depth = np.stack([
        origin_xy[0] - lows[:, 0],
        highs[:, 0] - origin_xy[0],
        origin_xy[1] - lows[:, 1],
        highs[:, 1] - origin_xy[1],
    ], axis=1)
    edge_depth = np.maximum(edge_depth, 0.0)
    edge_index = np.argmin(edge_depth, axis=1)
    degenerate_depth = edge_depth[np.arange(len(obstacle_list)), edge_index]
    normals_world = np.zeros((len(obstacle_list), 2), dtype=np.float64)
    normals_world[outside] = delta[outside] / distances[outside, None]
    degenerate_rows = ~outside
    if np.any(degenerate_rows):
        idx = edge_index[degenerate_rows]
        normals_world[degenerate_rows, idx // 2] = np.where(idx % 2 == 0, -1.0, 1.0)
    distances = np.where(outside, distances, -degenerate_depth)

    clearances = distances - radius - margin
    active = clearances <= float(influence_distance_m)
    normals_base = normals_world @ rotation_2d
    norms = np.linalg.norm(normals_base, axis=1)
    safe = norms > 1e-12
    normals_base[safe] /= norms[safe, None]
    normals_base[~safe] = np.array([1.0, 0.0])
    lowers = -gain * np.maximum(0.0, clearances)

    active_count = int(np.count_nonzero(active))
    matrix = np.zeros((active_count, BASE_VELOCITY_DIM), dtype=np.float64)
    if active_count:
        matrix[:, :2] = normals_base[active]
    lower_bounds = lowers[active]
    upper_bounds = np.full(active_count, np.inf, dtype=np.float64)

    debug: list[dict] = []
    for obstacle, distance, clearance, active_flag, normal_world, normal_base, lower in zip(
        obstacle_list, distances, clearances, active, normals_world, normals_base, lowers
    ):
        record = {
            "name": obstacle.name,
            "distance_m": float(distance),
            "clearance_m": float(clearance),
            "active": bool(active_flag),
            "normal_world": normal_world.tolist(),
        }
        if active_flag:
            record["normal_base"] = normal_base.tolist()
            record["lower_bound"] = float(lower)
        debug.append(record)
    return matrix, lower_bounds, upper_bounds, debug
