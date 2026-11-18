"""相机朝向四元数工具。

本模块承接旧 ``util.py`` 的 ``look_at_quat_wxyz`` 与 ``usd_look_at_quat_wxyz``：
前者是 OmniGibson VisionSensor 的相机约定，后者是 USD 相机 prim 的约定。
相机朝向不属于几何层，旋转矩阵转四元数复用 A 组
``wbog.geometry.rigid_transforms.matrix_to_quaternion_wxyz``，不复制数学。
本模块不创建环境、不读取文件、不在导入时计算。
"""
from __future__ import annotations

import numpy as np

from wbog.geometry.rigid_transforms import matrix_to_quaternion_wxyz


def look_at_quat_wxyz(
    eye, target, up=(0.0, 0.0, 1.0)
) -> np.ndarray:
    """计算 OmniGibson VisionSensor 所用的相机朝向四元数。

    输入:
      · eye: 相机位置，形状 (3,)。
      · target: 注视目标位置，形状 (3,)。
      · up: 参考上方向，形状 (3,)。
    输出:
      · 返回 (w, x, y, z) 次序的四元数，约定与旧 ``look_at_quat_wxyz`` 完全一致。
    失败行为:
      · eye 与 target 重合导致视线为零向量时向上抛出 ``ZeroDivisionError``；
        up 与视线平行时按旧语义取 ``(1, 0, 0)`` 作为 x 轴。
    """
    eye_array = np.asarray(eye, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    up_array = np.asarray(up, dtype=np.float64)
    z = target_array - eye_array
    z = z / np.linalg.norm(z)
    x = np.cross(z, up_array)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    rotation = np.stack([x, y, z], axis=1)
    return matrix_to_quaternion_wxyz(rotation)


def usd_look_at_quat_wxyz(
    eye, target, up=(0.0, 0.0, 1.0)
) -> np.ndarray:
    """计算 USD 相机 prim 的朝向四元数。

    输入:
      · eye: 相机位置，形状 (3,)。
      · target: 注视目标位置，形状 (3,)。
      · up: 参考上方向，形状 (3,)。
    输出:
      · 返回 (w, x, y, z) 次序的四元数，约定与旧 ``usd_look_at_quat_wxyz`` 完全一致。
    失败行为:
      · eye 与 target 重合导致视线为零向量时向上抛出 ``ZeroDivisionError``；
        up 与视线平行时按旧语义退化处理。
    """
    eye_array = np.asarray(eye, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    up_array = np.asarray(up, dtype=np.float64)
    z = np.asarray(eye_array - target_array, dtype=np.float64)
    z = z / np.linalg.norm(z)
    x = np.cross(up_array, z)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return matrix_to_quaternion_wxyz(np.stack([x, y, z], axis=1))
