"""Object-relative rigid target transforms for WBCMimic-style augmentation."""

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
    """Return T_target_object_world * inverse(T_source_object_world)."""
    source = _poses(source_object_world, "source_object_world")
    target = _poses(target_object_world, "target_object_world")
    if source.shape != (4, 4) or target.shape != (4, 4):
        raise ValueError("object poses must each have shape (4, 4)")
    return target @ np.linalg.inv(source)


def transform_eef_targets(source_eef_world, source_object_world, target_object_world):
    """Move world-frame EEF targets while preserving their pose relative to the object."""
    targets = _poses(source_eef_world, "source_eef_world")
    if targets.ndim != 3:
        raise ValueError("source_eef_world must have shape (T, 4, 4)")
    delta = object_pose_delta(source_object_world, target_object_world)
    return np.einsum("ij,tjk->tik", delta, targets)
