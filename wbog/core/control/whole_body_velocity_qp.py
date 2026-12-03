"""适配到 R1Pro 的速度级全身二次规划：问题组装与顶层求解门面。

方法来源（Apache-2.0，ByteDance 2025）：`manip-as-in-sim-suite@757b2ea`，`wbcmimic/.../utils/robots/wbc_controller_dual.py::step_robot`；RPY 伺服遵循 Robotics Toolbox 的 `p_servo(method="rpy")`。
链路位置：本模块负责由实测底盘位姿、21 维实测状态与左右世界系末端目标组装凸 QP（决策变量为 21 维速度加每手 6 维松弛，共 `nv = 21 + 6*|goals|`），并通过 `solve_whole_body_velocity` 串联求解。
模块分工：配置/分组/预设位于 `qp_config.py`，OSQP/DAQP 后端与残差校验循环位于 `qp_backends.py`；本模块同时 re-export 二者的全部公开符号以保持历史导入零破坏。
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .qp_backends import (
    QP_BACKENDS,
    _daqp_status,
    resolve_qp_backend,
    shared_daqp_backend,
    shared_osqp_backend,
    solve_velocity_qp,
)
from .qp_config import (
    JointSafetyConfig,
    JointWeightConfig,
    PostureTaskConfig,
    SolverConfig,
    TrackingConfig,
    VelocityKinematicModel,
    WholeBodyQpConfig,
    apply_qp_overrides,
    resolve_qp_preset,
    validate_strategy_config,
)

_validate_strategy = validate_strategy_config


def end_effector_pose_error(actual: np.ndarray, target: np.ndarray) -> np.ndarray:
    """计算末端到目标的 6 维误差（目标系位置 + xyz 欧拉角），供期望速度使用。

    输入: actual: 4x4 实测末端位姿；target: 4x4 目标末端位姿（世界系）。
    输出: 6 维数组，前 3 维为 `solve(actual, target)[:3, 3]`，后 3 维为相对旋转的 xyz 欧拉角。
    失败行为: `actual` 奇异时抛 `LinAlgError`；旋转非正交时 `as_euler` 抛 `ValueError`。
    """
    rel = np.linalg.solve(actual, target)
    return np.r_[rel[:3, 3], Rotation.from_matrix(rel[:3, :3]).as_euler('xyz')]


def compute_manipulability_gradient(model: VelocityKinematicModel, base: np.ndarray, q: np.ndarray,
                                    arm: str) -> np.ndarray:
    """用中心差分估计可操作度梯度，只覆盖躯干与指定手臂列，不含底盘三轴。

    算法与依据:
      · 可操作度取雅可比奇异值乘积 `∏σ(J)`。
      · 对每列 `j` 用 `±1e-5` 扰动求二阶中心差分 `(m(q + h e_j) - m(q - h e_j)) / 2h`。
    输入: model 为运动学模型；base 为 4x4 底盘世界变换；q 形状 (21,)；arm 为 `'left'` 或 `'right'`。
    输出: 21 维梯度数组，非躯干/手臂列为 0。
    失败行为: `arm` 不在 `arm_cols` 时抛 `KeyError`。
    """
    cols = model.trunk_cols + model.arm_cols[arm]
    grad = np.zeros(21)
    for j in cols:
        vals = []
        for sign in (1., -1.):
            qq = q.copy()
            qq[j] += sign * 1e-5
            J = model.compute_end_effector_jacobians(base, qq)[arm][:, cols]
            vals.append(float(np.prod(np.linalg.svd(J, compute_uv=False))))
        grad[j] = (vals[0] - vals[1]) / 2e-5
    return grad


def _validate_and_filter_goals(cfg: WholeBodyQpConfig, q: Any,
                               goals: Mapping[str, np.ndarray]
                               ) -> tuple[np.ndarray, float, dict[str, np.ndarray]]:
    """校验实测状态与目标字典，并按 `track_left` / `track_right` 过滤不跟踪的手。

    输入: cfg 为配置；q 为形状 (21,) 实测状态；goals 为 `{left|right: 4x4}` 世界系目标。
    输出: `(q, manipulability_weight, filtered_goals)`。
    失败行为: 状态形状、目标键、可操作度权重不合法或过滤后无目标时抛 `ValueError`。
    """
    q = np.asarray(q, dtype=float)
    if q.shape != (21,) or not goals or set(goals) - {'left', 'right'}:
        raise ValueError('Expected 21 actual state variables and left/right goals')
    manipulability_weight = float(cfg.manipulability_weight)
    if not np.isfinite(manipulability_weight) or manipulability_weight < 0.0:
        raise ValueError('manipulability_weight must be finite and non-negative')
    goals = {arm: T for arm, T in goals.items()
             if (arm == 'left' and cfg.track_left) or (arm == 'right' and cfg.track_right)}
    if not goals:
        raise ValueError('No end-effector goals remain after track_left/track_right filtering')
    return q, manipulability_weight, goals


def _joint_weight_vector(model: VelocityKinematicModel, cfg: WholeBodyQpConfig) -> np.ndarray:
    """按分层权重构造 21 维关节正则向量（不含松弛项与底盘乘子）。

    公式与依据:
      · 全部 21 列默认取 `y_weight`；躯干 3..6 取 `waist_weight`，偏航列 6 再优先取 `trunk_yaw_weight`。
      · 双臂前 4 轴取 `arm_proximal_weight`，后 3 轴取 `arm_wrist_weight`。
      · 底盘列 0..1 取 `base_xy_weight`，列 2 基础值同列 1（偏航倍数在调用方乘上）。
    输入: model 提供 `arm_cols`；cfg 为配置。
    输出: 形状 (21,) 的正权重向量。
    """
    fallback = float(cfg.y_weight)
    weights = np.full(21, fallback)
    waist = fallback if cfg.waist_weight is None else float(cfg.waist_weight)
    weights[3:7] = waist
    weights[6] = waist if cfg.trunk_yaw_weight is None else float(cfg.trunk_yaw_weight)
    proximal = fallback if cfg.arm_proximal_weight is None else float(cfg.arm_proximal_weight)
    wrist = fallback if cfg.arm_wrist_weight is None else float(cfg.arm_wrist_weight)
    for cols in model.arm_cols.values():
        cols = list(cols)
        weights[cols[:4]] = proximal
        weights[cols[4:]] = wrist
    base_xy = fallback if cfg.base_xy_weight is None else float(cfg.base_xy_weight)
    weights[:2] = base_xy
    weights[2] = weights[1]
    return weights


def _posture_terms(cfg: WholeBodyQpConfig, model: VelocityKinematicModel, q: np.ndarray,
                   posture_reference: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """构造舒适姿态回归的二次项对角增量与线性项增量（只作用于躯干与双臂）。

    算法与依据:
      · 目标速度为 `v_post[j] = posture_gain / dt * (ref[j] - q[j])`。
      · 在二次目标加入 `0.5 * w_j * (u_j - v_post[j]) ** 2`，对应对角加 `w_j`、线性项减 `w_j * v_post[j]`。
    输入: cfg/model/q 为配置与当前状态；posture_reference 为形状 (21,) 参考构型或 `None`。
    输出: `(diag_extra, linear_extra)`，未启用时全为零。
    失败行为: `posture_reference` 形状非 (21,) 时抛 `ValueError`。
    """
    diag_extra = np.zeros(21)
    linear_extra = np.zeros(21)
    if posture_reference is None:
        return diag_extra, linear_extra
    if float(cfg.trunk_posture_cost) == 0.0 and float(cfg.arm_posture_cost) == 0.0:
        return diag_extra, linear_extra
    reference = np.asarray(posture_reference, dtype=float).reshape(-1)
    if reference.shape != (21,):
        raise ValueError('posture_reference must have shape (21,)')
    target = (float(cfg.posture_gain) / float(cfg.dt)) * (reference - q)
    trunk = list(model.trunk_cols)
    arms = [col for cols in model.arm_cols.values() for col in cols]
    diag_extra[trunk] = float(cfg.trunk_posture_cost)
    diag_extra[arms] = float(cfg.arm_posture_cost)
    linear_extra = diag_extra * target
    return diag_extra, linear_extra


def _build_weight_diagonal(model: VelocityKinematicModel, cfg: WholeBodyQpConfig, k: float,
                           nv: int, base_weight_cap: float | None) -> np.ndarray:
    """组装决策变量的二次项对角（分层速度正则 + 松弛正则）。

    公式与依据:
      · 前 21 维取分层正则，松弛维取 `k`。
      · 底盘三轴再乘 `min(k, effective_base_cap)`，偏航轴再乘 `yaw_extra_weight`。
    输入: model/cfg/k/nv 及可选的函数级 `base_weight_cap` 覆盖值。
    输出: 形状 `(nv,)` 的正对角向量。
    """
    diag = np.r_[_joint_weight_vector(model, cfg), np.full(nv - 21, k)]
    effective_base_cap = cfg.base_weight_cap if base_weight_cap is None else float(base_weight_cap)
    diag[:3] *= min(k, effective_base_cap)
    diag[2] *= cfg.yaw_extra_weight
    return diag


def _normalize_face_target(base_face_target_world: Sequence[float] | None) -> np.ndarray | None:
    """校验并归一化底盘朝向目标点。

    输入: base_face_target_world: `None`、世界系 `(x, y)` 或 `(x, y, z)` 点。
    输出: 形状 `(3,)` 的世界系点（二维输入补 `z=0`），或 `None` 表示沿用旧行为。
    失败行为: 长度非 2/3 或含非有限值时抛 `ValueError`。
    """
    if base_face_target_world is None:
        return None
    point = np.asarray(base_face_target_world, dtype=float).reshape(-1)
    if point.size not in (2, 3):
        raise ValueError(f"base_face_target_world 需为 (x, y) 或 (x, y, z)，收到长度 {point.size}")
    if not np.isfinite(point).all():
        raise ValueError("base_face_target_world 含 NaN 或无穷值")
    return np.r_[point[:2], point[2] if point.size == 3 else 0.0]


def _face_bearings(base: np.ndarray, poses: Mapping[str, np.ndarray],
                   goals: Mapping[str, np.ndarray],
                   face_target_world: np.ndarray | None) -> list[float]:
    """求各跟踪手在底盘系下的方位角，作为朝向项输入。

    公式与依据:
      · 旧路径：目标点即该手世界系位置，`atan2(y_b, x_b)` 直接取自 `solve(base, pose)` 的平移。
      · 给定 `base_face_target_world` 时：把同一世界点投到底盘系，全部跟踪手共用该方位角，
        使底盘朝向与手臂是否够得着解耦（大转向请求由此解除封印）。
    输入: base 为 `T_world_base`；poses/goals 为跟踪手当前位姿与目标；face_target_world 为已归一化点或 `None`。
    输出: 与 `goals` 同序的底盘系方位角（弧度）列表。
    """
    if face_target_world is None:
        return [float(np.arctan2(*np.linalg.solve(base, poses[a])[:2, 3][::-1])) for a in goals]
    rotation = np.asarray(base, dtype=float)[:3, :3]
    offset = face_target_world - np.asarray(base, dtype=float)[:3, 3]
    local = rotation.T @ offset
    bearing = float(np.arctan2(local[1], local[0]))
    return [bearing for _ in goals]


def _build_linear_cost(model: VelocityKinematicModel, cfg: WholeBodyQpConfig, base: np.ndarray,
                       q: np.ndarray, poses: Mapping[str, np.ndarray], goals: Mapping[str, np.ndarray],
                       nv: int, manipulability_weight: float,
                       face_target_world: np.ndarray | None = None) -> np.ndarray:
    """组装线性项：可操作度梯度（可关闭）与底盘朝向项。

    公式与依据:
      · `c[:21] -= manipulability_weight * ∇m`，各跟踪手梯度累加；权重为 0 时跳过梯度求值。
      · `c[2] = -base_face_gain * mean(atan2(y_b, x_b))`，覆盖索引 2 处的可操作度贡献（与第一代一致）。
      · `face_target_world` 非空时 `atan2` 改为相对该世界点的方位，`face_target_world=None` 与旧逻辑逐位一致。
    输入: model/cfg/base/q/poses/goals/nv/manipulability_weight，可选已归一化的 `face_target_world`。
    输出: 形状 `(nv,)` 的线性项向量。
    """
    c = np.zeros(nv)
    if manipulability_weight > 0.0:
        for arm in goals:
            c[:21] -= manipulability_weight * compute_manipulability_gradient(model, base, q, arm)
    bearings = _face_bearings(base, poses, goals, face_target_world)
    c[2] = -cfg.base_face_gain * float(np.mean(bearings))
    return c


def _build_tracking_equations(poses: Mapping[str, np.ndarray], jac: Mapping[str, np.ndarray],
                              goals: Mapping[str, np.ndarray], gain: float, angular_scale: float,
                              nv: int) -> tuple[np.ndarray, np.ndarray]:
    """组装末端跟踪等式行 `E u = desired`，每只手 6 行并挂 6 维松弛。

    输入: poses/jac 为当前末端位姿与雅可比；goals 为过滤后的目标；gain/angular_scale 见配置。
    输出: `(E, desired)`，形状分别为 `(nv - 21, nv)` 与 `(nv - 21,)`。
    """
    E = np.zeros((nv - 21, nv))
    desired = []
    for i, (arm, target) in enumerate(goals.items()):
        E[6 * i:6 * i + 6, :21] = jac[arm]
        E[6 * i:6 * i + 6, 21 + 6 * i:21 + 6 * i + 6] = np.eye(6)
        v = gain * end_effector_pose_error(poses[arm], target)
        v[3:] *= angular_scale
        desired.extend(v)
    return E, np.asarray(desired)


def _chest_pitch_spec(model: VelocityKinematicModel) -> tuple[list[int], np.ndarray]:
    """解析躯干俯仰关节列号与符号向量（前倾为正、后仰为负）。

    算法与依据:
      · 优先读取 URDF 躯干转动关节的旋转轴：仅保留沿 `±Y` 轴转动的俯仰关节，符号取 `sign(axis[1])`（R1Pro 为 `torso_joint1/2/3 -> [+1, +1, -1]`，自动排除 `torso_joint4` 偏航轴）。
      · 若运动学替身未暴露 `.axis` 属性，则回落到 `trunk_cols[:3]` 与标准符号 `[+1, +1, -1]`。
    输入: model 为运动学模型。
    输出: `(pitch_cols, signs)`，长度相同且非空。
    失败行为: 无法提取任何俯仰关节时抛 `ValueError`。
    """
    col_to_name = {int(col): name for name, col in model.col_index.items()}
    trunk_cols = [int(col) for col in model.trunk_cols]
    has_axis = any(
        getattr(model.joints.get(col_to_name.get(col, "")), "axis", None) is not None
        for col in trunk_cols
    )
    if has_axis:
        cols: list[int] = []
        signs: list[float] = []
        for col in trunk_cols:
            joint = model.joints.get(col_to_name.get(col, ""))
            axis = getattr(joint, "axis", None)
            if joint is None or getattr(joint, "type", None) != "revolute" or axis is None:
                continue
            vec = np.asarray(axis, dtype=float).reshape(-1)
            if vec.size == 3 and abs(vec[1]) > 0.9 and abs(vec[0]) < 0.1 and abs(vec[2]) < 0.1:
                cols.append(col)
                signs.append(float(np.sign(vec[1])))
        if cols:
            return cols, np.asarray(signs, dtype=float)
    elif len(trunk_cols) >= 3:
        return trunk_cols[:3], np.array([1.0, 1.0, -1.0], dtype=float)
    raise ValueError("Cannot determine chest pitch joints from kinematic model")


def _build_bounds_and_constraints(model: VelocityKinematicModel, cfg: WholeBodyQpConfig,
                                  q: np.ndarray, E: np.ndarray, desired: np.ndarray, nv: int,
                                  frozen: Sequence[int], extra_inequalities: Any
                                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                                             np.ndarray, np.ndarray, list[int], int]:
    """组装全部约束行与边界：跟踪等式、变量框、限位阻尼、冻结行与附加不等式。

    公式与依据:
      · 21 维速度上限按列号显式排序构造，关节限速取 `min(cap_joint_*, URDF velocity)`。
      · 位置限位换算为速度界 `[(eff_qmin - q)/dt, (eff_qmax - q)/dt]`；`inward` 模式下将有效限位扩至当前状态一侧，越界时只能朝可行域内侧回拉。
      · `elbow_min_bend_rad > 0` 时收窄 `left|right_arm_joint4` 上限；若比当前构型更紧则下限兜底为 `-cap`，保证以最大允许速度弯曲而不不可行。
      · 限位阻尼对列 3..20 离限位不足 `pi` 的侧追加 `±u_j <= (distance - ps) / (pi - ps)`；`inward` 下钳为非负以保证 `u=0` 恒可行。
      · 冻结列与 `lock_base` 追加零速度等式行；附加不等式列数为 21 时自动右侧补零到 `nv`。
    输入: model/cfg/q/E/desired/nv/frozen 及可选 `extra_inequalities`。
    输出: `(A, lo, hi, velocity_lo, velocity_hi, velocity_caps, frozen_columns, extra_row_count)`。
    失败行为: URDF 速度上限非正或附加不等式形状/有限性非法时抛 `ValueError`。
    """
    qmin, qmax, _ = model.joint_limits()
    inward = str(cfg.limit_recovery) == "inward"
    eff_qmin = np.minimum(q, qmin) if inward else np.array(qmin, dtype=float)
    eff_qmax = np.maximum(q, qmax) if inward else np.array(qmax, dtype=float)
    elbow_columns: list[int] = []
    if float(cfg.elbow_min_bend_rad) > 0.0:
        for name in ("left_arm_joint4", "right_arm_joint4"):
            col = model.col_index.get(name)
            if col is None:
                continue
            bound = -float(cfg.elbow_min_bend_rad)
            eff_qmax[col] = min(eff_qmax[col], max(bound, q[col])) if inward else min(eff_qmax[col], bound)
            elbow_columns.append(int(col))
    velocity_caps = np.r_[
        cfg.cap_base_linear, cfg.cap_base_linear, cfg.cap_base_yaw,
        [min(cfg.cap_joint_prismatic if model.joints[name].type == 'prismatic'
             else cfg.cap_joint_revolute, model.joints[name].velocity)
         for _, name in sorted((col, name) for name, col in model.col_index.items() if col >= 3)],
    ]
    if not np.all(velocity_caps > 0):
        raise ValueError('Missing positive URDF velocity limits')
    velocity_lo = np.maximum(-velocity_caps, (eff_qmin - q) / cfg.dt)
    velocity_hi = np.minimum(velocity_caps, (eff_qmax - q) / cfg.dt)
    # 肘部上限比当前构型更紧时将上界兜底至 -cap，允许以最大速度朝弯曲方向回拉而不制造不可行区间。
    for col in elbow_columns:
        velocity_hi[col] = max(velocity_hi[col], -velocity_caps[col])
    bound_lo = np.r_[velocity_lo, np.full(nv - 21, -cfg.slack_bound)]
    bound_hi = np.r_[velocity_hi, np.full(nv - 21, cfg.slack_bound)]
    rows = [E, np.eye(nv)]
    lows = [desired, bound_lo]
    highs = [desired, bound_hi]
    for j in range(3, 21):
        for direction, distance in ((-1., q[j] - eff_qmin[j]), (1., eff_qmax[j] - q[j])):
            if distance <= cfg.pi:
                row = np.zeros((1, nv))
                row[0, j] = direction
                residual = (distance - cfg.ps) / (cfg.pi - cfg.ps)
                rows.append(row)
                lows.append(np.array([-np.inf]))
                highs.append(np.array([max(0.0, residual) if inward else residual]))
    if cfg.chest_pitch_min_rad is not None or cfg.chest_pitch_max_rad is not None:
        pitch_cols, pitch_signs = _chest_pitch_spec(model)
        chest_pitch = float(np.dot(pitch_signs, q[pitch_cols]))
        pitch_row = np.zeros((1, nv))
        pitch_row[0, pitch_cols] = pitch_signs
        pitch_rate = float(cfg.chest_pitch_gain) / float(cfg.dt)
        if cfg.chest_pitch_min_rad is None:
            pitch_lo = -np.inf
        else:
            raw_lo = pitch_rate * (float(cfg.chest_pitch_min_rad) - chest_pitch)
            pitch_lo = min(raw_lo, 0.0) if inward else raw_lo
        if cfg.chest_pitch_max_rad is None:
            pitch_hi = np.inf
        else:
            raw_hi = pitch_rate * (float(cfg.chest_pitch_max_rad) - chest_pitch)
            pitch_hi = max(raw_hi, 0.0) if inward else raw_hi
        rows.append(pitch_row)
        lows.append(np.array([pitch_lo]))
        highs.append(np.array([pitch_hi]))
    frozen_columns = set(frozen)
    if cfg.lock_base:
        frozen_columns.update((0, 1, 2))
    frozen_columns = sorted(frozen_columns)
    if frozen_columns:
        rows.append(np.eye(nv)[frozen_columns])
        lows.append(np.zeros(len(frozen_columns)))
        highs.append(np.zeros(len(frozen_columns)))
    extra_row_count = 0
    if extra_inequalities is not None:
        extra_matrix, extra_lo, extra_hi = extra_inequalities
        extra_matrix = np.asarray(extra_matrix, dtype=float)
        extra_lo = np.asarray(extra_lo, dtype=float).reshape(-1)
        extra_hi = np.asarray(extra_hi, dtype=float).reshape(-1)
        if extra_matrix.ndim != 2 or extra_matrix.shape[1] not in (21, nv):
            raise ValueError(f'extra_inequalities columns must be 21 or {nv}')
        if extra_matrix.shape[0] != extra_lo.shape[0] or extra_lo.shape != extra_hi.shape:
            raise ValueError('extra_inequalities row/bound shape mismatch')
        if not np.isfinite(extra_matrix).all() or np.any(np.isnan(extra_lo)) or np.any(np.isnan(extra_hi)):
            raise ValueError('extra_inequalities contains NaN or non-finite coefficients')
        if extra_matrix.shape[1] == 21 and nv != 21:
            padded = np.zeros((extra_matrix.shape[0], nv))
            padded[:, :21] = extra_matrix
            extra_matrix = padded
        rows.append(extra_matrix)
        lows.append(extra_lo)
        highs.append(extra_hi)
        extra_row_count = int(extra_matrix.shape[0])
    return (np.vstack(rows), np.concatenate(lows), np.concatenate(highs),
            velocity_lo, velocity_hi, velocity_caps, frozen_columns, extra_row_count)


def build_whole_body_velocity_problem(model: VelocityKinematicModel, cfg: WholeBodyQpConfig,
                                      base: np.ndarray, q: Any,
                                      goals: Mapping[str, np.ndarray], frozen: Sequence[int] = (),
                                      base_weight_cap: float | None = None,
                                      extra_inequalities: Any = None,
                                      posture_reference: np.ndarray | None = None,
                                      base_face_target_world: Sequence[float] | None = None) -> dict[str, Any]:
    """由实测状态与末端目标组装速度级 QP 的矩阵与边界。

    过程:
      · 校验策略与目标 → 计算末端位姿/雅可比与平均位置误差 `et`。
      · 由 `et` 算松弛权重 `k` 与伺服增益，分别组装对角权重、线性项、姿态回归项、跟踪等式与全部约束边界。
      · 做全量有限性检查并返回问题字典（附带 `cfg.solver` 快照）。
    输入:
      · model/cfg/base/q/goals: 运动学模型、配置、底盘世界位姿、21 维实测状态与 `{left|right: 4x4}` 目标。
      · frozen: 额外冻结为零速度的列索引；`cfg.lock_base` 为真时自动并入 `(0, 1, 2)`。
      · base_weight_cap: 函数级底盘乘子上限覆盖，`None` 时沿用 `cfg.base_weight_cap`。
      · extra_inequalities: 可选附加不等式 `(A_extra, lo_extra, hi_extra)`，典型来源为底盘 2D 避障半空间。
      · posture_reference: 可选舒适姿态参考构型（形状 21），姿态成本全为 0 或传 `None` 时跳过。
      · base_face_target_world: 可选世界系 `(x, y)`/`(x, y, z)` 点；给定后底盘朝向项改为指向该点，
        `None` 时沿用「分别指向各跟踪手目标」的旧行为且结果逐位一致。
    输出: 含 `diag/c/A/lo/hi/E/desired`、`velocity_lo/velocity_hi/cap`、`solver` 及统计字段的字典；
          另带 `face_target_world`（`None` 或三维列表）便于回溯本次朝向来源。
    失败行为: 输入形状、策略字段、URDF 限速、附加不等式或矩阵有限性非法时抛 `ValueError`。
    """
    validate_strategy_config(cfg)
    face_target_world = _normalize_face_target(base_face_target_world)
    q, manipulability_weight, goals = _validate_and_filter_goals(cfg, q, goals)
    poses = model.compute_end_effector_poses_world(base, q)
    jac = model.compute_end_effector_jacobians(base, q)
    et = float(np.mean([np.abs(np.linalg.solve(poses[a], T)[:3, 3]).sum()
                        for a, T in goals.items()]))
    k = min(max(et, 1e-3) ** -4, cfg.slack_weight_cap)
    nv = 21 + 6 * len(goals)
    diag = _build_weight_diagonal(model, cfg, k, nv, base_weight_cap)
    c = _build_linear_cost(model, cfg, base, q, poses, goals, nv, manipulability_weight,
                           face_target_world)
    posture_diag, posture_linear = _posture_terms(cfg, model, q, posture_reference)
    diag[:21] += posture_diag
    c[:21] -= posture_linear
    gain = cfg.gain_near if et < cfg.gain_split_et else cfg.gain_far
    E, desired = _build_tracking_equations(poses, jac, goals, gain, cfg.angular_scale, nv)
    (A, lo, hi, velocity_lo, velocity_hi, velocity_caps,
     frozen_columns, extra_row_count) = _build_bounds_and_constraints(
        model, cfg, q, E, desired, nv, frozen, extra_inequalities)
    if not all(np.isfinite(v).all() for v in (diag, c, E, desired, base, q)):
        raise ValueError('Non-finite input/matrix')
    return dict(
        diag=diag, c=c, A=A, lo=lo, hi=hi, E=E, desired=desired,
        velocity_lo=velocity_lo, velocity_hi=velocity_hi, cap=velocity_caps,
        et=et, k=k, gain=gain, frozen=frozen_columns, nv=nv, goals=list(goals),
        solver=asdict(cfg.solver), extra_inequality_rows=extra_row_count,
        face_target_world=(None if face_target_world is None else face_target_world.tolist()),
    )


def solve_whole_body_velocity(model: VelocityKinematicModel, cfg: WholeBodyQpConfig,
                              base: np.ndarray, q: Any, goals: Mapping[str, np.ndarray],
                              frozen: Sequence[int] = (), backend: Any = None,
                              base_weight_cap: float | None = None,
                              extra_inequalities: Any = None,
                              posture_reference: np.ndarray | None = None,
                              base_face_target_world: Sequence[float] | None = None) -> dict[str, Any]:
    """组装并求解速度级全身 QP 的顶层入口。

    输入: 与 `build_whole_body_velocity_problem`、`solve_velocity_qp` 相同；`backend=None` 时按 `cfg.solver.backend` 分发。
          `base_face_target_world` 为可选世界系朝向点，`None` 时与旧逻辑逐位一致。
    输出: 求解结果字典；组装阶段只有显式输入校验失败（``ValueError``）会降级为 `status='INPUT_ERROR'`，
        编程类错误（TypeError/AttributeError/KeyError/IndexError 等）原样上抛以保留调用栈。
    """
    try:
        problem = build_whole_body_velocity_problem(
            model, cfg, base, q, goals, frozen,
            base_weight_cap, extra_inequalities, posture_reference,
            base_face_target_world=base_face_target_world,
        )
    except ValueError as exc:
        return dict(status='INPUT_ERROR', u=None, solver_calls=0, message=repr(exc))
    return solve_velocity_qp(problem, cfg, backend)


__all__ = [
    "QP_BACKENDS",
    "JointSafetyConfig",
    "JointWeightConfig",
    "PostureTaskConfig",
    "SolverConfig",
    "TrackingConfig",
    "VelocityKinematicModel",
    "WholeBodyQpConfig",
    "apply_qp_overrides",
    "build_whole_body_velocity_problem",
    "compute_manipulability_gradient",
    "end_effector_pose_error",
    "resolve_qp_backend",
    "resolve_qp_preset",
    "shared_daqp_backend",
    "shared_osqp_backend",
    "solve_velocity_qp",
    "solve_whole_body_velocity",
    "validate_strategy_config",
]
