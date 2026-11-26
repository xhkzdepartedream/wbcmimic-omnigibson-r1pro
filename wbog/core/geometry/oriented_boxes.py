"""通用有向包围盒（OBB）几何：15 轴 SAT、扫掠相交、开口盒与批量 AABB 预筛。

本模块只依赖标准库与 NumPy，属于纯数学通用层，不感知任何任务对象或仿真状态。
函数按语义分段：构造 → 判定 → 扫掠 → 批量预筛，调用方负责传入世界系位姿与半尺寸。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

@dataclass(frozen=True)
class Obb:
    """三维有向包围盒：``axes`` 的各列为局部正交单位轴。"""

    center: np.ndarray
    axes: np.ndarray
    half_extents: np.ndarray


def _as_vec3(value: Sequence[float], name: str) -> np.ndarray:
    """把输入转成形状 (3,) 的有限 float64 向量。"""
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} 必须是有限三维向量")
    return arr


def _as_pose4(pose: Any, name: str = "pose") -> np.ndarray:
    """把输入转成有限 4x4 刚体变换矩阵。"""
    arr = np.asarray(pose, dtype=np.float64)
    if arr.shape != (4, 4) or not np.isfinite(arr).all():
        raise ValueError(f"{name} 必须是有限 4x4 矩阵")
    return arr


def obb_from_aabb(aabb_min: Sequence[float], aabb_max: Sequence[float],
                  margin: float = 0.0) -> Obb:
    """由轴对齐 AABB 构造世界轴对齐 OBB，并逐轴外扩 ``margin``。"""
    lo = _as_vec3(aabb_min, "aabb_min")
    hi = _as_vec3(aabb_max, "aabb_max")
    if np.any(hi < lo):
        raise ValueError("aabb_max 不能小于 aabb_min")
    half = (hi - lo) / 2.0 + max(0.0, float(margin))
    return Obb(center=(hi + lo) / 2.0, axes=np.eye(3), half_extents=half)


def obb_from_pose(pose_4x4: np.ndarray, half_extents: Sequence[float],
                  local_offset: Sequence[float] = (0.0, 0.0, 0.0)) -> Obb:
    """由 4x4 位姿、局部半尺寸与局部偏移构造世界系 OBB。"""
    pose = _as_pose4(pose_4x4)
    half = np.abs(_as_vec3(half_extents, "half_extents"))
    offset = _as_vec3(local_offset, "local_offset")
    center = pose[:3, :3] @ offset + pose[:3, 3]
    return Obb(center=center, axes=pose[:3, :3].copy(), half_extents=half)


def obb_intersects(a: Obb, b: Obb, eps: float = 1e-9) -> bool:
    """用 15 轴分离轴定理判断两个 OBB 是否相交；退化叉积轴跳过。

    算法与依据:
      · 15 轴 = 双方各 3 条局部轴 + 3×3 条两轴叉积。
      · 对轴 L（单位向量），若 |delta·L| > ra(L)+rb(L) 则分离，其中
        ra(L)=Σ ha[i]·|A_i·L|、rb(L)=Σ hb[i]·|B_i·L|。
      · 15 条轴一次性向量化：局部轴直接取，叉积轴手写计算后按模长归一化；
        模长 < eps 的退化叉积轴除零无意义，其 separation 置 0（等价于跳过）。
    """
    a_axes = a.axes.T  # 行 = 局部轴 A_i（世界系）
    b_axes = b.axes.T  # 行 = 局部轴 B_j（世界系）
    # 9 条叉积轴，全部用广播手写计算，不调用 np.cross。
    # shape: (i, j, xyz) = (3, 3, 3)。
    cx = a_axes[:, None, 1] * b_axes[None, :, 2] - a_axes[:, None, 2] * b_axes[None, :, 1]
    cy = a_axes[:, None, 2] * b_axes[None, :, 0] - a_axes[:, None, 0] * b_axes[None, :, 2]
    cz = a_axes[:, None, 0] * b_axes[None, :, 1] - a_axes[:, None, 1] * b_axes[None, :, 0]
    crosses = np.stack((cx.ravel(), cy.ravel(), cz.ravel()), axis=1)
    axes = np.concatenate((a_axes, b_axes, crosses), axis=0)  # (15, 3)，未归一化
    norms = np.linalg.norm(axes, axis=1)
    valid = norms >= eps
    unit_axes = axes[valid] / norms[valid, None]
    delta = b.center - a.center
    # 局部轴是 axes 的列：unit_axes @ a.axes 的第 (k,i) = L_k · A_i。
    ra_proj = np.abs(unit_axes @ a.axes) @ a.half_extents
    rb_proj = np.abs(unit_axes @ b.axes) @ b.half_extents
    separation = np.abs(unit_axes @ delta) - (ra_proj + rb_proj) + eps
    return not bool(np.any(separation > 0.0))


def _axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """用罗德里格公式把单位轴与转角转成 3x3 旋转矩阵。"""
    if abs(angle) < 1e-12:
        return np.eye(3)
    x, y, z = axis
    kmat = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * kmat + (1.0 - np.cos(angle)) * (kmat @ kmat)


def _interpolate_pose(pose_start: np.ndarray, pose_end: np.ndarray,
                      alpha: float) -> np.ndarray:
    """在两个刚体变换间插值：平移线性、旋转用轴角 slerp，全程只用 NumPy。"""
    start = _as_pose4(pose_start, "pose_start")
    end = _as_pose4(pose_end, "pose_end")
    result = start.copy()
    result[:3, 3] = (1.0 - alpha) * start[:3, 3] + alpha * end[:3, 3]
    relative = start[:3, :3].T @ end[:3, :3]
    cos_theta = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if theta < 1e-9:
        rotation = start[:3, :3]
    else:
        axis = np.array([
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ])
        norm = float(np.linalg.norm(axis))
        axis = axis / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0])
        rotation = start[:3, :3] @ _axis_angle_matrix(axis, theta * alpha)
    result[:3, :3] = rotation
    return result


def obb_sweep_intersects(pose_start: np.ndarray, pose_end: np.ndarray,
                         half_extents: Sequence[float], local_offset: Sequence[float],
                         obstacles: Mapping[str, Obb], step_m: float = 0.02) -> str | None:
    """按不超过 ``step_m`` 的平移步长与 0.1 rad 旋转步长扫掠 OBB。"""
    start = _as_pose4(pose_start, "pose_start")
    end = _as_pose4(pose_end, "pose_end")
    step = max(1e-6, float(step_m))
    translation = float(np.linalg.norm(end[:3, 3] - start[:3, 3]))
    cos_theta = float(np.clip((np.trace(start[:3, :3].T @ end[:3, :3]) - 1.0) / 2.0, -1.0, 1.0))
    rotation_delta = float(np.arccos(cos_theta))
    count = max(1, int(np.ceil(translation / step)), int(np.ceil(rotation_delta / 0.1)))
    for index in range(count + 1):
        moving = obb_from_pose(
            _interpolate_pose(start, end, index / count), half_extents, local_offset)
        for name, obstacle in obstacles.items():
            if obb_intersects(moving, obstacle):
                return str(name)
    return None


def open_top_box_walls(box_min: Sequence[float], box_max: Sequence[float],
                       wall_thickness: float = 0.01,
                       margin: float = 0.0) -> dict[str, Obb]:
    """把轴对齐盒拆成 bottom 与四面侧壁 OBB，顶口保持敞开。"""
    lo = _as_vec3(box_min, "box_min")
    hi = _as_vec3(box_max, "box_max")
    size = hi - lo
    if np.any(size <= 0):
        raise ValueError("box_max 必须逐轴大于 box_min")
    pad = max(0.0, float(margin))
    thickness = float(np.clip(wall_thickness, 1e-5, float(np.min(size)) / 4.0))
    xlo, xhi = lo[0] - pad, hi[0] + pad
    ylo, yhi = lo[1] - pad, hi[1] + pad
    zlo, zhi = lo[2] - pad, hi[2] + pad
    return {
        "bottom": obb_from_aabb([xlo, ylo, zlo], [xhi, yhi, zlo + thickness]),
        "x_min": obb_from_aabb([xlo, ylo, zlo], [xlo + thickness, yhi, zhi]),
        "x_max": obb_from_aabb([xhi - thickness, ylo, zlo], [xhi, yhi, zhi]),
        "y_min": obb_from_aabb([xlo, ylo, zlo], [xhi, ylo + thickness, zhi]),
        "y_max": obb_from_aabb([xlo, yhi - thickness, zlo], [xhi, yhi, zhi]),
    }



def poses_to_centers(poses: np.ndarray,
                     offset: Sequence[float] | np.ndarray | None = None) -> np.ndarray:
    """批量计算 OBB 中心：``pose @ offset + translation``。"""
    local = np.zeros(3) if offset is None else np.asarray(offset, dtype=float)
    return np.einsum("tij,j->ti", poses[:, :3, :3], local) + poses[:, :3, 3]




def poses_aabb_bounds(poses: np.ndarray, half_extents: Sequence[float] | np.ndarray,
                       local_offset: Sequence[float] | np.ndarray | None = None
                       ) -> tuple[np.ndarray, np.ndarray]:
    """批量算 OBB 序列的世界轴对齐包围盒，作为比外接球更紧的预筛。"""
    center = poses_to_centers(poses, local_offset)
    h = np.asarray(half_extents, dtype=float)
    rotation = poses[:, :3, :3]
    extent = (np.abs(rotation[:, :, 0]) * h[0]
              + np.abs(rotation[:, :, 1]) * h[1]
              + np.abs(rotation[:, :, 2]) * h[2])
    return center - extent, center + extent


