"""为 WBCMimic 风格增广提供物体相对刚体目标变换。

以源物体与目标物体的世界位姿之差构造刚体变换 delta，再用它把世界坐标系下的
末端（EEF）目标位姿整体搬到新物体位置上，从而保持目标相对物体的位姿不变。
所有位姿均为 4x4 齐次变换矩阵，平移单位 m，旋转为无量纲旋转矩阵。
"""

import numpy as np


def _poses(value, name):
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


def object_pose_delta(source_object_world, target_object_world):
    """返回 T_target_object_world * inverse(T_source_object_world)，即物体从源位姿到目标位姿的增量。"""
    source = _poses(source_object_world, "source_object_world")
    target = _poses(target_object_world, "target_object_world")
    if source.shape != (4, 4) or target.shape != (4, 4):
        raise ValueError("object poses must each have shape (4, 4)")
    return target @ np.linalg.inv(source)


def transform_eef_targets(source_eef_world, source_object_world, target_object_world):
    """在世界坐标系下平移末端目标，同时保持其相对物体的位姿不变。

    source_eef_world 形状为 (T, 4, 4)，返回同形状的搬移后目标序列。
    """
    targets = _poses(source_eef_world, "source_eef_world")
    if targets.ndim != 3:
        raise ValueError("source_eef_world must have shape (T, 4, 4)")
    delta = object_pose_delta(source_object_world, target_object_world)
    return np.einsum("ij,tjk->tik", delta, targets)
