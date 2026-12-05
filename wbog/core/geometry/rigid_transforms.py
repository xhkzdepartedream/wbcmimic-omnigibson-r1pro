"""刚体位姿与四元数数学。

本模块承载 WBCMimic 数值链路中所有 (w, x, y, z) 次序的四元数与 4x4 齐次变换：
四元数与旋转矩阵互换、位姿矩阵构造与求逆、两旋转夹角、SO(3) 对数映射，
以及 OmniGibson 的 (x, y, z, w) 次序与本模块 (w, x, y, z) 次序之间的转换。
函数名把四元数分量次序写进名字，避免调用点混用两种约定。
相机朝向四元数不属于本模块，见 wbog.data.media.review_camera。
底盘初态扰动、直立倾角与落点 XY 余量缩放也是纯 NumPy 刚体数学，一并下沉在本模块，
让任务层只保留单任务实体名与套件定义。
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def as_finite_vec3(value, name):
    """把输入转成形状 (3,) 的有限 float64 向量。
    输入: value: 任意可转数组的序列；name: 报错时使用的字段名。
    输出: 返回 float64 数组，不复制有效输入以外的内容。
    失败行为: 形状不是 (3,) 或含非有限值时抛 ValueError。
    """
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} 必须是有限三维向量")
    return arr


def as_pose4(pose, name="pose"):
    """把输入转成有限 4x4 刚体变换（不复制）。
    输入: pose: 任意可转数组的位姿；name: 报错时使用的字段名。
    输出: 返回 float64 的 (4, 4) 数组，与输入可能共享内存。
    失败行为: 形状不是 (4, 4) 或含非有限值时抛 ValueError。
    """
    arr = np.asarray(pose, dtype=np.float64)
    if arr.shape != (4, 4) or not np.isfinite(arr).all():
        raise ValueError(f"{name} 必须是有限 4x4 矩阵")
    return arr


def as_rigid_pose(pose, name="pose"):
    """校验 4x4 刚体位姿并返回独立副本。
    输入: pose: 任意可转数组的位姿；name: 报错时使用的字段名。
    输出: 返回 float64 的 (4, 4) 数组，不共享输入内存。
    失败行为: 形状不是 (4, 4) 或含非有限值时抛 ValueError。
    """
    matrix = np.asarray(pose, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"{name} must be a 4x4 matrix, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains non-finite values")
    return matrix.copy()


def as_pose_series(value, name):
    """校验位姿序列：末两维为 (4, 4)、有限、齐次底行、旋转正交且行列式 +1。
    输入: value: 形状以 (..., 4, 4) 结尾的位姿数组；name: 报错时使用的字段名。
    输出: 返回 float64 数组，形状不变。
    失败行为: 任一校验失败时抛 ValueError，错误信息区分缺失项。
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


def pose_error(actual, target):
    """计算实测位姿到目标位姿的位置误差与转角误差。
    输入: actual/target: 各为形状 (4, 4) 的位姿。
    输出: 返回 (位置误差 m, 转角误差 rad)，转角取相对旋转矩阵的轴角模长。
    失败行为: 形状不符时由 NumPy 抛 ValueError；旋转含 NaN 时由 scipy 抛 ValueError。
    """
    actual = np.asarray(actual, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    position = float(np.linalg.norm(target[:3, 3] - actual[:3, 3]))
    rotation = float(Rotation.from_matrix(actual[:3, :3].T @ target[:3, :3]).magnitude())
    return position, rotation


def quaternion_wxyz_to_matrix(q):
    """把 (w, x, y, z) 四元数转成 3x3 旋转矩阵。
    输入: q: 形状 (4,) 的有限四元数，分量次序为 (w, x, y, z)。
    输出: 返回 3x3 float64 旋转矩阵；输入先归一化再套用标准公式。
    失败行为: q 含零向量时抛 ValueError('zero quaternion')。
    """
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


def matrix_to_quaternion_wxyz(R):
    """把 3x3 旋转矩阵转成 (w, x, y, z) 四元数。
    输入: R: 形状 (3, 3) 的旋转矩阵。
    输出: 返回归一化且标量分量非负的 4 维 float64 四元数 (w, x, y, z)。
    失败行为:
      · 非正交或奇异矩阵在无分支保护时可能得到非有限值；本函数沿用原实现的分支公式，不额外校验。
    """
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


def pose_to_matrix(position, quaternion_wxyz):
    """把平移向量与 (w, x, y, z) 四元数拼成 4x4 齐次变换。
    输入:
      · position: 形状 (3,) 的平移向量，单位 m。
      · quaternion_wxyz: 形状 (4,) 的四元数，次序 (w, x, y, z)。
    输出: 返回 4x4 float64 刚体变换矩阵。
    失败行为: 四元数为零向量时由 quaternion_wxyz_to_matrix 抛 ValueError。
    """
    T = np.eye(4)
    T[:3, :3] = quaternion_wxyz_to_matrix(quaternion_wxyz)
    T[:3, 3] = np.asarray(position, dtype=np.float64)
    return T


def matrix_to_pose(T):
    """把 4x4 齐次变换拆成平移向量与 (w, x, y, z) 四元数。
    输入: T: 形状 (4, 4) 的刚体变换矩阵。
    输出: 返回二元组 (平移副本 float64 数组, 四元数 (w, x, y, z) 数组)。
    失败行为: 旋转块非正交时沿用 matrix_to_quaternion_wxyz 的分支公式，不额外校验。
    """
    T = np.asarray(T, dtype=np.float64)
    return T[:3, 3].copy(), matrix_to_quaternion_wxyz(T[:3, :3])


def pose_inverse(T):
    """求刚体变换的逆矩阵，只利用旋转正交性而不调用通用求逆。
    输入: T: 形状 (4, 4) 的刚体变换矩阵。
    输出: 返回 4x4 float64 逆变换。
    失败行为:
      · 旋转块非正交时结果不再是严格逆；本函数沿用原实现，不额外校验。
    """
    T = np.asarray(T, dtype=np.float64)
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def rotation_angle_between(R1, R2):
    """计算两旋转矩阵之间的相对旋转角，单位 rad。
    输入: R1, R2: 两个形状 (3, 3) 的旋转矩阵。
    输出: 返回标量 float 角度，等于 arccos((trace(R1.T @ R2) - 1) / 2)。
    失败行为: 非有限输入会得到 nan 或在 arccos 截断后返回边界角，不额外校验。
    """
    R = np.asarray(R1, dtype=np.float64).T @ np.asarray(R2, dtype=np.float64)
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def rotation_vector_from_matrix(R):
    """SO(3) 对数映射：把旋转矩阵转成旋转向量（轴乘角度，单位 rad）。
    输入: R: 形状 (3, 3) 的旋转矩阵。
    输出: 返回 3 维 float64 旋转向量；小角度用一阶近似，接近 pi 用对称部分求轴。
    失败行为:
      · 非有限输入会得到非有限结果；本函数沿用原实现，不额外校验。
    """
    R = np.asarray(R, dtype=np.float64)
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = float(np.arccos(c))
    if theta < 1e-9:
        return np.array(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
        ) * 0.5
    if np.pi - theta < 1e-6:
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        k = int(np.argmax(axis))
        if axis[k] > 1e-9:
            axis = A[:, k] / axis[k]
        axis = axis / np.linalg.norm(axis)
        return axis * theta
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return axis * (theta / (2.0 * np.sin(theta)))


def quaternion_xyzw_to_wxyz(q):
    """把 (x, y, z, w) 四元数重排为 (w, x, y, z)。
    输入: q: 形状 (4,) 的四元数，次序 (x, y, z, w)。
    输出: 返回形状 (4,) 的 float64 数组，次序 (w, x, y, z)。
    失败行为:
      · q 长度不足 4 时抛 IndexError；本函数只做重排，不校验有限性。
    """
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[3], q[0], q[1], q[2]])


def quaternion_wxyz_to_xyzw(q):
    """把 (w, x, y, z) 四元数重排为 (x, y, z, w)。
    输入: q: 形状 (4,) 的四元数，次序 (w, x, y, z)。
    输出: 返回形状 (4,) 的 float64 数组，次序 (x, y, z, w)。
    失败行为:
      · q 长度不足 4 时抛 IndexError；本函数只做重排，不校验有限性。
    """
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[1], q[2], q[3], q[0]])


def pose_to_matrix_xyzw(position, quaternion_xyzw):
    """把平移与 (x, y, z, w) 四元数拼成 4x4 刚体变换。
    输入:
      · position: 形状 (3,) 的平移向量，单位 m。
      · quaternion_xyzw: 形状 (4,) 的四元数，次序 (x, y, z, w)。
    输出: 返回 4x4 float64 刚体变换矩阵。
    失败行为: 四元数为零向量时由 quaternion_wxyz_to_matrix 抛 ValueError。
    """
    return pose_to_matrix(position, quaternion_xyzw_to_wxyz(quaternion_xyzw))


def rotation_z(degrees: float) -> np.ndarray:
    """返回绕世界 z 轴旋转的 3x3 矩阵。

    输入: degrees: 旋转角，单位度。
    输出: 形状 (3, 3) 的正交旋转矩阵。
    失败行为: 非有限角度抛 ``ValueError``。
    """
    angle = float(np.deg2rad(degrees))
    if not np.isfinite(angle):
        raise ValueError("旋转角必须有限")
    cos, sin = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def perturbed_base_pose(source_base_pose: np.ndarray, delta) -> np.ndarray:
    """把底盘初态按 ``(dx, dy, dyaw_deg)`` 平移并绕世界 z 轴旋转。

    输入: source_base_pose: 源底盘世界位姿 (4, 4)；delta: ``(dx, dy, dyaw_deg)``。
    输出: 形状 (4, 4) 的扰动后世界位姿；旋转左乘（世界系偏航），平移叠加在世界系。
    失败行为: 位姿形状非法或含非有限值时抛 ``ValueError``。
    """
    pose = np.asarray(source_base_pose, dtype=np.float64)
    if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
        raise ValueError("底盘位姿必须是有限的 (4, 4) 矩阵")
    dx, dy, dyaw = (float(v) for v in delta)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rotation_z(dyaw) @ pose[:3, :3]
    out[:3, 3] = pose[:3, 3] + np.array([dx, dy, 0.0], dtype=np.float64)
    return out


def upright_tilt_deg(quat_xyzw) -> float:
    """由物体世界系 xyzw 四元数计算相对世界 +Z 轴的直立倾角。

    输入: quat_xyzw: 形状 (4,) 的 OmniGibson 次序四元数 ``(x, y, z, w)``。
    输出: 倾角度数，0° 为完全正立；取旋转矩阵第三行第三列（世界 z 与物体 z 的夹角余弦）。
    失败行为: 含非有限值或零范数四元数时抛 ``ValueError``。
    """
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(-1)[:4]
    norm = float(np.linalg.norm(q))
    if not np.all(np.isfinite(q)) or norm < 1e-12:
        raise ValueError(f"非法四元数: {quat_xyzw!r}")
    rot = quaternion_wxyz_to_matrix(quaternion_xyzw_to_wxyz(q / norm))
    return float(np.degrees(np.arccos(np.clip(rot[2, 2], -1.0, 1.0))))


def aabb_xy_margin(point_xy, low_xy, high_xy) -> float:
    """计算二维点到轴对齐矩形边界的最小有向余量。

    输入: point_xy 为 (2,) 点；low_xy/high_xy 为矩形两角。
    输出: 余量（米），点在矩形内为正，越界为负。
    失败行为: 形状不符时由 NumPy 抛异常。
    """
    point = np.asarray(point_xy, dtype=np.float64)[:2]
    low = np.asarray(low_xy, dtype=np.float64)[:2]
    high = np.asarray(high_xy, dtype=np.float64)[:2]
    return float(np.min(np.concatenate([point - low, high - point])))


def fit_delta_in_box(
    delta,
    reference_xy,
    low_xy,
    high_xy,
    *,
    keep_margin_m: float = 0.05,
) -> tuple[np.ndarray, float]:
    """把期望三维偏移按目标区域 XY 边界等比收缩，使目标中心留足边距。

    录制里的 ``object_pose`` 在该资产上是全零，落点只能以场景实测位置为参照；台面/托盘
    尺寸随资产变化，故按可用余量缩放而不是硬编码偏移量。只缩放 xy，z 原样保留。

    输入: delta: 期望偏移 ``(dx, dy, dz)``；reference_xy: 参照点；low_xy/high_xy: 区域
        AABB 的 xy 边界；keep_margin_m: 收缩后要保留的最小边距。
    输出: ``(applied_delta, scale)``，``scale`` 为实际缩放比例（1.0 表示未收缩）。
    失败行为: delta 形状不是 (3,) 时抛 ``ValueError``。
    """
    vector = np.asarray(delta, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError("delta 必须是形状 (3,) 的平移向量")
    ref = np.asarray(reference_xy, dtype=np.float64)[:2]
    low = np.asarray(low_xy, dtype=np.float64)[:2]
    high = np.asarray(high_xy, dtype=np.float64)[:2]
    scale = 1.0
    for axis in range(2):
        want = float(vector[axis])
        if want == 0.0:
            continue
        room = (high[axis] - ref[axis] - keep_margin_m) if want > 0 else \
            (ref[axis] - low[axis] - keep_margin_m)
        room = max(0.0, float(room))
        if abs(want) > room:
            scale = min(scale, room / abs(want))
    applied = vector.copy()
    applied[:2] *= scale
    return applied, float(scale)


def end_effector_error(actual: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """计算末端到目标的位置误差与转角误差。

    输入:
      · actual: 实测 4×4 末端位姿。
      · target: 目标 4×4 末端位姿。
    输出: 返回 ``(位置误差 m, 转角误差 rad)``；转角用旋转矩阵相对旋转的轴角模长，不是 Frobenius 范数。
    失败行为: 形状不符时由 NumPy 抛 ``ValueError``。
    """
    return pose_error(actual, target)
