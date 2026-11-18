"""一组实体共用同一刚体变换时的位姿计算。

本模块只做纯 NumPy 运算：由实体原位姿与新位姿求出刚体变换 ``D``，再把同一 ``D`` 施加到
随行成员，使成员相对该实体的位姿保持不变；同时提供相对位姿与误差分解，供任务初始化器比较
搬移前后几何。它不识别柜子、抽屉或任务角色，也不知道哪些实体应该随行。
"""
from __future__ import annotations

from typing import Mapping

import numpy as np


def as_rigid_pose(pose, name: str = "pose") -> np.ndarray:
    """把输入转成有限 4×4 刚体变换并复制。

    输入:
      · pose: 形状为 (4, 4) 的数组。
      · name: 出错信息里使用的名字。
    输出:
      · 返回 float64 数组，不共享输入内存。
    失败行为:
      · 形状不是 (4, 4) 或含非有限值时抛 ``ValueError``。
    """
    matrix = np.asarray(pose, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"{name} must be a 4x4 matrix, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains non-finite values")
    return matrix.copy()


def rigid_delta(source_pose_world, target_pose_world) -> np.ndarray:
    """求出把源位姿送到目标位姿的刚体变换 ``D = O' @ inv(O)``。

    算法与依据:
      · 位姿为世界系 4×4 齐次变换，左乘 ``D`` 表示"整体搬到新位置"；因此成员 ``M`` 的新位姿
        为 ``D @ M``，其相对 ``O`` 的位姿 ``inv(O) @ M`` 保持不变。
    输入:
      · source_pose_world: 实体原世界位姿。
      · target_pose_world: 实体新世界位姿。
    输出:
      · 返回形状 (4, 4) 的 float64 变换，不修改输入。
    失败行为:
      · 任一位姿非法时抛 ``ValueError``。
    """
    source = as_rigid_pose(source_pose_world, "source_pose_world")
    target = as_rigid_pose(target_pose_world, "target_pose_world")
    return target @ np.linalg.inv(source)


def transform_group_poses(poses: Mapping[object, np.ndarray], delta) -> dict:
    """把同一个刚体变换施加到一组实体位姿上。

    输入:
      · poses: 键到 (4, 4) 世界位姿的映射，键可以是实体引用或名字。
      · delta: 形状 (4, 4) 的刚体变换。
    输出:
      · 返回同键的新字典，值为 ``delta @ pose``；不修改输入。
    失败行为:
      · ``delta`` 或任一位姿非法时抛 ``ValueError``。
    """
    transform = as_rigid_pose(delta, "delta")
    return {key: transform @ as_rigid_pose(pose, f"pose[{key!r}]") for key, pose in poses.items()}


def relative_pose_world(parent_pose_world, child_pose_world) -> np.ndarray:
    """求出子实体相对父实体的位姿 ``inv(O) @ M``。

    输入:
      · parent_pose_world: 父实体（例如柜体）世界位姿。
      · child_pose_world: 子实体（例如柜内成员）世界位姿。
    输出:
      · 返回形状 (4, 4) 的相对位姿。
    失败行为:
      · 任一位姿非法时抛 ``ValueError``。
    """
    parent = as_rigid_pose(parent_pose_world, "parent_pose_world")
    child = as_rigid_pose(child_pose_world, "child_pose_world")
    return np.linalg.inv(parent) @ child


def pose_difference(actual_pose_world, expected_pose_world) -> tuple[float, float]:
    """计算两个世界位姿的位置误差与转角误差。

    算法与依据:
      · 位置误差取平移差的三维范数，单位 m。
      · 转角误差取相对旋转矩阵的轴角模长，单位 rad，不使用 Frobenius 范数。
    输入:
      · actual_pose_world: 实测位姿。
      · expected_pose_world: 期望位姿。
    输出:
      · 返回 ``(位置误差 m, 转角误差 rad)``。
    失败行为:
      · 任一位姿非法时抛 ``ValueError``；相对旋转无法分解时由 ``scipy`` 抛 ``ValueError``。
    """
    from scipy.spatial.transform import Rotation

    actual = as_rigid_pose(actual_pose_world, "actual_pose_world")
    expected = as_rigid_pose(expected_pose_world, "expected_pose_world")
    position = float(np.linalg.norm(expected[:3, 3] - actual[:3, 3]))
    relative = actual[:3, :3].T @ expected[:3, :3]
    rotation = float(Rotation.from_matrix(relative).magnitude())
    return position, rotation


def planar_pose(source_pose_world, translation_xy, yaw_rad) -> np.ndarray:
    """在实体自身原点施加平面平移与偏航，得到新世界位姿。

    算法与依据:
      · 偏航绕实体自己的根原点：``pose @ Rz(yaw)``；平移按世界系叠加到平移列：``+ [dx, dy, 0]``。
      · 因此不会把实体位置绕世界原点旋转，偏心实体的朝向变化与位置变化彼此独立。
    输入:
      · source_pose_world: 实体原世界位姿。
      · translation_xy: 世界系平面平移，长度 2 或 3，单位 m；z 分量必须为 0。
      · yaw_rad: 绕实体自身 z 轴的偏航，单位 rad。
    输出:
      · 返回新的 (4, 4) 世界位姿，不修改输入。
    失败行为:
      · 平移不是有限长度 2 或 3 的序列、z 非零、或偏航非有限时抛 ``ValueError``。
    """
    source = as_rigid_pose(source_pose_world, "source_pose_world")
    offset = np.asarray(translation_xy, dtype=np.float64).reshape(-1)
    if offset.size not in (2, 3) or not np.isfinite(offset).all():
        raise ValueError("translation_xy must be a finite 2- or 3-vector")
    if offset.size == 3 and offset[2] != 0.0:
        raise ValueError("planar translation must have zero z offset")
    yaw = float(yaw_rad)
    if not np.isfinite(yaw):
        raise ValueError("yaw_rad must be finite")
    cos, sin = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    target = source @ np.block([[rotation, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
    target[:3, 3] = source[:3, 3] + np.array([offset[0], offset[1], 0.0])
    return target