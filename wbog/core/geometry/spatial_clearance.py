"""3D 球体-AABB 有向距离与速度屏障不等式（纯 NumPy，零仿真依赖）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

BASE_VELOCITY_DIM = 21
_EPS = 1e-12


@dataclass(frozen=True)
class BoxObstacle3D:
    """轴对齐 3D 障碍盒（世界系）。"""
    name: str
    low: np.ndarray
    high: np.ndarray


def make_box_obstacle(name: str, low: Any, high: Any) -> BoxObstacle3D:
    """把名称与上下界规范成 BoxObstacle3D。

    输入: low/high 为长度 3 的向量（任意可转 float 序列）。
    输出: 冻结数据类；失败的形状或非有限值抛 ValueError。
    """
    lo = np.asarray(low, dtype=np.float64).reshape(-1)
    hi = np.asarray(high, dtype=np.float64).reshape(-1)
    if lo.shape != (3,) or hi.shape != (3,):
        raise ValueError("障碍盒上下界必须是长度 3 的向量")
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("障碍盒上下界必须为有限值")
    if np.any(lo > hi):
        raise ValueError("障碍盒下界不得大于上界")
    return BoxObstacle3D(name=str(name), low=lo, high=hi)


def sphere_aabb_signed_distance(center: Any, low: Any, high: Any) -> tuple[float, np.ndarray]:
    """单球-单盒有向距离与法向（外部为正，内部为负）。

    输入: center 长度 3；low/high 长度 3 的盒上下界。
    输出: ``(distance, normal)``，normal 为单位向量，沿它移动会增大距离。
    失败行为: 形状非法抛 ValueError。
    """
    c = np.asarray(center, dtype=np.float64).reshape(-1)
    lo = np.asarray(low, dtype=np.float64).reshape(-1)
    hi = np.asarray(high, dtype=np.float64).reshape(-1)
    if c.shape != (3,) or lo.shape != (3,) or hi.shape != (3,):
        raise ValueError("球心与盒上下界必须是长度 3 的向量")
    delta = c - np.clip(c, lo, hi)
    distance = float(np.linalg.norm(delta))
    if distance > _EPS:
        return distance, delta / distance
    gaps = np.stack([c - lo, hi - c], axis=1)
    axis, side = np.unravel_index(int(np.argmin(gaps)), gaps.shape)
    normal = np.zeros(3, dtype=np.float64)
    normal[axis] = -1.0 if side == 0 else 1.0
    return -float(gaps[axis, side]), normal


def sphere_aabb_clearances(
    centers: np.ndarray,
    obstacles: Sequence[BoxObstacle3D],
    radii: Any = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """向量化计算多球对多盒的表面有向距离与法向。

    输入: centers 形状 (S, 3)；obstacles 序列；radii 标量或 (S,) 球半径。
    输出: ``(clearance, normals)``：clearance 形状 (S, M) 为球面到盒面的有向距离（外部为正），
          normals 形状 (S, M, 3) 为对应单位法向（零距离退化为最小间隙轴向外）。
    失败行为: 形状非法抛 ValueError。
    """
    cs = np.asarray(centers, dtype=np.float64)
    if cs.ndim != 2 or cs.shape[1] != 3:
        raise ValueError("centers 必须是 (S, 3)")
    count = cs.shape[0]
    radius = np.asarray(radii, dtype=np.float64).reshape(-1)
    if radius.size == 1:
        radius = np.full(count, float(radius[0]))
    if radius.shape != (count,):
        raise ValueError("radii 必须是标量或 (S,) 向量")
    if not obstacles:
        return np.zeros((count, 0)), np.zeros((count, 0, 3))
    lows = np.stack([ob.low for ob in obstacles])
    highs = np.stack([ob.high for ob in obstacles])
    deltas = cs[:, None, :] - np.clip(cs[:, None, :], lows[None], highs[None])
    distances = np.linalg.norm(deltas, axis=2)
    normals = np.zeros_like(deltas)
    outside = distances > _EPS
    normals[outside] = deltas[outside] / distances[outside][:, None]
    inside = ~outside
    if np.any(inside):
        gaps_lo = cs[:, None, :] - lows[None]
        gaps_hi = highs[None] - cs[:, None, :]
        flat = np.stack([gaps_lo, gaps_hi], axis=2).reshape(count, len(obstacles), 6)
        index = np.argmin(flat, axis=2)
        side = index // 3
        axis = index % 3
        depth = np.take_along_axis(flat, index[..., None], axis=2)[..., 0]
        eye = np.eye(3)
        normals_inside = np.where(side[..., None] == 0, -eye[axis], eye[axis])
        normals[inside] = normals_inside[inside]
        distances = np.where(outside, distances, -depth)
    return distances - radius[:, None], normals



def build_spatial_clearance_inequalities(
    sphere_centers_world: np.ndarray,
    sphere_jacobians_world: Sequence[np.ndarray],
    obstacles: Sequence[BoxObstacle3D],
    radii: Any,
    *,
    influence_distance_m: float = 0.12,
    gain: float = 1.0,
    sphere_names: Sequence[str] | None = None,
    exempt: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """构造球体避障速度屏障不等式 ``n^T J u >= -gain * max(0, clearance)``。

    输入:
      · sphere_centers_world: (S, 3) 世界系球心；sphere_jacobians_world: S 个 (3, 21) 世界系线速度雅可比。
      · obstacles: 3D AABB 序列；radii: 标量或 (S,) 球半径。
      · influence_distance_m: 仅对表面距离不超过该值的球-盒对生成约束。
      · gain: 屏障增益（1/s 量纲，单位距离误差转换为要求法向速度）。
      · sphere_names: 可选球名（用于调试与豁免）；exempt: 可选 (S, M) 布尔矩阵，True 表示该对不生成约束。
    输出: ``(matrix, lower, upper, debug)``；matrix 为 (rows, 21)，lower 为 (rows,)，upper 全 inf；
          rows=0 时返回形状正确的空数组。u=0 恒可行（右端 <= 0）。
    失败行为: 形状不一致或非有限输入抛 ValueError。
    """
    ex = np.arange(BASE_VELOCITY_DIM)
    centers = np.asarray(sphere_centers_world, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 3:
        raise ValueError("sphere_centers_world 必须是 (S, 3)")
    count = centers.shape[0]
    if len(sphere_jacobians_world) != count:
        raise ValueError("sphere_jacobians_world 数量必须与球心数量一致")
    jacobians = []
    for item in sphere_jacobians_world:
        arr = np.asarray(item, dtype=np.float64)
        if arr.shape != (3, BASE_VELOCITY_DIM):
            raise ValueError("每个球体雅可比必须是 (3, 21)")
        if not np.all(np.isfinite(arr)):
            raise ValueError("球体雅可比含非有限值")
        jacobians.append(arr)
    if not obstacles or count == 0:
        return (np.zeros((0, BASE_VELOCITY_DIM)), np.zeros(0), np.full(0, np.inf), [])
    radius_array = np.broadcast_to(np.asarray(radii, dtype=np.float64).reshape(-1), (count,)) \
        if np.ndim(radii) else np.full(count, float(radii))
    clearance, normals = sphere_aabb_clearances(centers, obstacles, radius_array)
    names = list(sphere_names) if sphere_names is not None else [f"sphere_{i}" for i in range(count)]
    if len(names) != count:
        raise ValueError("sphere_names 数量必须与球心数量一致")
    exempt_matrix = np.zeros((count, len(obstacles)), dtype=bool)
    if exempt is not None:
        arr = np.asarray(exempt, dtype=bool)
        if arr.shape != exempt_matrix.shape:
            raise ValueError("exempt 形状必须是 (S, M)")
        exempt_matrix = arr
    active = clearance <= float(influence_distance_m)
    pair_index = np.argwhere(active & ~exempt_matrix)
    rows = len(pair_index)
    matrix = np.zeros((rows, BASE_VELOCITY_DIM), dtype=np.float64)
    lower = np.zeros(rows, dtype=np.float64)
    for row, (si, oi) in enumerate(pair_index):
        matrix[row] = normals[si, oi] @ jacobians[si]
        lower[row] = -float(gain) * max(0.0, float(clearance[si, oi]))
    debug: list[dict] = []
    for si, oi in pair_index:
        debug.append({
            "sphere": names[si],
            "obstacle": obstacles[oi].name,
            "clearance_m": float(clearance[si, oi]),
            "normal_world": normals[si, oi].tolist(),
            "lower_bound": float(-float(gain) * max(0.0, float(clearance[si, oi]))),
            "active": True,
        })
    return matrix, lower, np.full(rows, np.inf), debug
