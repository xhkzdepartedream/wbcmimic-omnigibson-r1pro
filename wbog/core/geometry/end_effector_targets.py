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


def base_local_hold_reference(T_world_base, T_world_idle):
    """把闲置臂的一次世界系位姿表达到底盘局部系，作为收姿参考。

    输入: T_world_base 参考时刻实测底盘位姿 4x4；T_world_idle 同一时刻实测闲置末端位姿 4x4。
    输出: ``T_base_idle_ref = inv(T_world_base) @ T_world_idle``。此后按当前实测底盘位姿投影，
        闲置手随车体平移而不被底盘大位移或活动臂旋转甩进障碍。
    失败行为: 位姿非法时抛 ValueError。
    """
    base = _poses(T_world_base, "T_world_base")
    idle = _poses(T_world_idle, "T_world_idle")
    return np.linalg.inv(base) @ idle


def project_base_local(reference, T_world_base):
    """把底盘局部系位姿按当前实测底盘位姿投影回世界系。

    输入: reference 底盘局部系位姿 4x4（由 ``base_local_hold_reference`` 得到）；T_world_base 当前底盘位姿。
    输出: ``T_world_base @ reference`` 形式的 4x4 世界系目标。
    失败行为: 位姿非法时抛 ValueError。
    """
    base = _poses(T_world_base, "T_world_base")
    return base @ _poses(reference, "reference")


def horizontal_offset_ramp(heights, clearance_z_m, *, ramp_m=0.05):
    """按源末端高度曲线生成水平偏移引入系数（0→1，单调不回退）。

    算法与依据:
      · 手低于安全高度线时系数为 0，让抬升段沿原示范的安全区垂直抬起，避免低空切角蹭碍碍面/桌沿；
      · 越过安全高度线后在 ``ramp_m`` 范围内用 smoothstep 平滑过渡到 1；
      · 对全程取单调累积最大，保证一旦引入水平偏移就不再回退（后续下探到释放点时仍保持完整偏移）。
    输入: heights 形状 (T,) 的源末端高度（m）；clearance_z_m 安全高度线（m）；ramp_m 过渡宽度（m，默认 0.05）。
    输出: 形状 (T,) 的系数数组，取值 [0, 1]。
    失败行为: 高度非一维/非有限、或 ramp_m 非正时抛 ValueError。
    """
    curve = np.asarray(heights, dtype=np.float64).reshape(-1)
    if curve.size == 0:
        raise ValueError("heights 不能为空")
    if not np.all(np.isfinite(curve)):
        raise ValueError("heights 必须为有限值")
    width = float(ramp_m)
    if width <= 0.0:
        raise ValueError("ramp_m 必须为正")
    line = float(clearance_z_m)
    ratio = np.clip((curve - line) / width, 0.0, 1.0)
    smooth = ratio * ratio * (3.0 - 2.0 * ratio)
    return np.maximum.accumulate(smooth)

