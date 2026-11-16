"""公共工具：位姿数学、运行目录、JSON 证据。

三块内容：
- 旋转/位姿：四元数（w, x, y, z）与旋转矩阵互换、位姿矩阵求逆、两旋转夹角（rad）、
  SO(3) 对数映射、相机朝向四元数。
- 证据落盘：``make_run_dir`` 按 ``<tag>_<时间戳>`` 建运行目录并预建 evidence 子目录，
  ``write_json`` / ``read_json`` / ``save_rgb`` 读写结果。
- 四元数次序：OmniGibson 用 (x, y, z, w)，本模块的 ``xyzw_to_wxyz`` / ``wxyz_to_xyzw``
  与 ``pose_to_mat_xyzw`` 把这一转换收在一处，避免调用点各自手写。
"""
from __future__ import annotations

import json
import os
import time

import numpy as np


# ----------------------------------------------------------------------------- 旋转
def quat_wxyz_to_mat(q):
    w, x, y, z = [float(v) for v in q]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n == 0:
        raise ValueError("zero quaternion")
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat_wxyz(R):
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return q


def pose_to_mat(pos, quat_wxyz):
    T = np.eye(4)
    T[:3, :3] = quat_wxyz_to_mat(quat_wxyz)
    T[:3, 3] = np.asarray(pos, dtype=np.float64)
    return T


def mat_to_pose(T):
    T = np.asarray(T, dtype=np.float64)
    return T[:3, 3].copy(), mat_to_quat_wxyz(T[:3, :3])


def pose_inv(T):
    T = np.asarray(T, dtype=np.float64)
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def rot_angle_between(R1, R2):
    """相对旋转角，单位 rad（绝不要用四元数相减）。"""
    R = np.asarray(R1, dtype=np.float64).T @ np.asarray(R2, dtype=np.float64)
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def rotvec_from_mat(R):
    """对数映射 SO(3) -> 旋转向量（轴 * 角度，单位 rad）。"""
    R = np.asarray(R, dtype=np.float64)
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = float(np.arccos(c))
    if theta < 1e-9:
        return np.array(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
        ) * 0.5
    if np.pi - theta < 1e-6:
        # 接近 pi：用对称部分求解
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        k = int(np.argmax(axis))
        if axis[k] > 1e-9:
            axis = A[:, k] / axis[k]
        axis = axis / np.linalg.norm(axis)
        return axis * theta
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return axis * (theta / (2.0 * np.sin(theta)))


def look_at_quat_wxyz(eye, target, up=(0.0, 0.0, 1.0)):
    """OmniGibson VisionSensor 所用的相机约定：+Z 朝前、+X 朝右？返回的四元数对应
    列向量为 (x=右, y=下, z=前) 的旋转，遵循标准 USD 相机坐标系（-Y 朝上、+Z 朝前）。"""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    return mat_to_quat_wxyz(R)


# ----------------------------------------------------------------------------- 证据
def make_run_dir(root, tag):
    os.makedirs(root, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(root, f"{tag}_{stamp}")
    os.makedirs(os.path.join(path, "evidence"), exist_ok=False)
    return path


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=_fallback)
    return path


def _fallback(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return repr(obj)


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save_rgb(path, rgb):
    from PIL import Image

    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0.0, 1.0) * 255.0 if arr.max() <= 1.001 else arr
        arr = arr.astype(np.uint8)
    Image.fromarray(arr).save(path)
    return path


def usd_look_at_quat_wxyz(eye, target, up=(0.0, 0.0, 1.0)):
    """USD 相机 prim 的四元数（朝 -Z 方向看，+Y 朝上）。"""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    d = target - eye
    d /= np.linalg.norm(d)
    z = -d
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return mat_to_quat_wxyz(np.stack([x, y, z], axis=1))


def xyzw_to_wxyz(q):
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[3], q[0], q[1], q[2]])


def wxyz_to_xyzw(q):
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[1], q[2], q[3], q[0]])


def pose_to_mat_xyzw(pos, quat_xyzw):
    """OmniGibson 把四元数存为 (x, y, z, w)；这个辅助函数把该转换收在一处。"""
    return pose_to_mat(pos, xyzw_to_wxyz(quat_xyzw))
