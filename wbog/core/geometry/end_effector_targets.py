"""物体相对末端目标的世界系刚体变换。

本模块以源物体与目标物体的世界位姿之差构造刚体变换 delta，再用它把世界坐标系下的
末端（EEF）目标位姿整体搬到新物体位置上，从而保持目标相对物体的位姿不变。
所有位姿均为 4x4 齐次变换矩阵，平移单位 m，旋转为无量纲旋转矩阵。
"""
from __future__ import annotations

import numpy as np


def _poses(value, name):
    """校验输入含有限 4x4 刚体变换，并返回 float64 数组。
    输入: value: 形状以 (4, 4) 结尾的位姿数组；name: 报错时使用的字段名。
    输出: 返回 float64 位姿数组，形状不变。
    失败行为: 非有限、末两维非 (4,4)、底行非 (0,0,0,1)、旋转非正交或行列式非 +1 时抛 ValueError。
    """
    poses = np.asarray(value, dtype=np.float64)
    if poses.shape[-2:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError(f"{name} must contain finite 4x4 poses")
    if not np.allclose(poses[..., 3, :], (0., 0., 0., 1.), atol=1e-7):
        raise ValueError(f"{name} must use homogeneous rigid transforms")
    rotations = poses[..., :3, :3]
    gram = np.swapaxes(rotations, -1, -2) @ rotations
    det = np.linalg.det(rotations)
    if not np.allclose(gram, np.eye(3), atol=1e-5) or not np.allclose(det, 1., atol=1e-5):
        raise ValueError(f"{name} rotation must be orthonormal with determinant +1")
    return poses


def compute_object_pose_transform(source_object_world, target_object_world):
    """计算物体从源位姿到目标位姿的增量变换。
    输入: source_object_world: 形状 (4, 4) 的源物体世界位姿；target_object_world: 形状 (4, 4) 的目标物体世界位姿。
    输出: 返回 4x4 变换 T = T_target_object_world @ inverse(T_source_object_world)。
    失败行为: 任一输入不是有限刚体变换或形状非 (4,4) 时抛 ValueError。
    """
    source = _poses(source_object_world, "source_object_world")
    target = _poses(target_object_world, "target_object_world")
    if source.shape != (4, 4) or target.shape != (4, 4):
        raise ValueError("object poses must each have shape (4, 4)")
    return target @ np.linalg.inv(source)


def transform_end_effector_targets(source_eef_world, source_object_world, target_object_world):
    """在世界系平移末端目标序列，同时保持其相对物体的位姿不变。
    输入: source_eef_world: 形状 (T, 4, 4) 的源末端目标序列；source_object_world/target_object_world: 各为 (4, 4) 源与目标物体世界位姿。
    输出: 返回形状 (T, 4, 4) 的搬移后目标序列，逐帧为 T_new = O_new @ inv(O_source) @ T_source。
    失败行为: source_eef_world 形状非 (T,4,4) 或任一输入非有限刚体变换时抛 ValueError。
    """
    targets = _poses(source_eef_world, "source_eef_world")
    if targets.ndim != 3:
        raise ValueError("source_eef_world must have shape (T, 4, 4)")
    delta = compute_object_pose_transform(source_object_world, target_object_world)
    return np.einsum("ij,tjk->tik", delta, targets)


def transform_end_effector_targets_per_frame(source_eef_world, transforms):
    """对每帧末端目标左乘各自的刚体变换，用于分段/渐变增广。

    输入:
      · source_eef_world: 形状 (T, 4, 4) 的源世界系末端目标序列。
      · transforms: 形状 (T, 4, 4) 的逐帧左乘变换，例如抓取段用物体增量、搬运段平滑回到单位阵。
    输出: 返回形状 (T, 4, 4) 的目标序列，逐帧为 transforms[t] @ source_eef_world[t]。
    失败行为: 两个输入形状不一致、非有限刚体变换或不是 (T, 4, 4) 时抛 ValueError。
    """
    targets = _poses(source_eef_world, "source_eef_world")
    profiles = _poses(transforms, "transforms")
    if targets.ndim != 3 or targets.shape != profiles.shape:
        raise ValueError("source_eef_world and transforms must both have shape (T, 4, 4)")
    return np.einsum("tij,tjk->tik", profiles, targets)
