"""适配到 R1Pro 的速度级全身二次规划，使用实际状态反馈。

方法来源（Apache-2.0，ByteDance 2025）：manip-as-in-sim-suite@757b2ea,
wbcmimic/.../utils/robots/wbc_controller_dual.py::step_robot。
RPY 伺服遵循 Robotics Toolbox 的 p_servo(method="rpy")。OSQP 是同一个凸 QP 的后端。

链路位置：build_whole_body_velocity_problem 由实测底盘位姿 base、21 维实测状态 q 与
左右末端目标 goals 组装二次规划；决策变量为 21 个速度加每个目标 6 个松弛，共
nv = 21 + 6*|goals|。solve_whole_body_velocity 求解后返回 status、u（前 21 维速度，
m/s 与 rad/s）与求解统计。目标位姿均为世界坐标系，误差在目标坐标系下以位置 + RPY 表达。
求解数学、权重、限位阻尼、有限重试与失败返回结构均与原 wbc_qp 一致。
"""
from dataclasses import asdict, dataclass, field
import numpy as np
import scipy.sparse as sp
from scipy.spatial.transform import Rotation
import osqp


@dataclass
class SolverConfig:
    """QP 后端的求解设置。默认值即当前已验证的 OSQP 配置；可随 config 覆盖并被记录。"""

    backend: str = "osqp"
    eps_abs: float = 1e-8
    eps_rel: float = 1e-8
    max_iter: int = 200000
    polishing: bool = True
    check_termination: int = 10


@dataclass
class WholeBodyQpConfig:
    """速度 QP 的全部权重、增益、限位与求解配置，字段与原 WbcConfig 完全一致。

    属性:
      · dt: 控制周期；y_weight: 速度正则权重；slack_weight_cap: 松弛权重上限。
      · yaw_extra_weight: 底盘偏航额外权重；gain_near/gain_far: 近远误差增益。
      · gain_split_et: 近远切换阈值；angular_scale: 角误差缩放；base_face_gain: 底盘朝向增益。
      · ps/pi: 限位阻尼区间；slack_bound: 松弛上下界；max_solver_calls: 最大重试次数。
      · cap_*: 底盘线速度/偏航与关节转动/移动的速度上限。
      · lock_base: 为真时把底盘三轴速度约束为 0（底盘锁死），仍求解手臂。
      · track_left/track_right: 对应手的目标是否作为跟踪约束进入 QP；为假时该手不分配
        任务行与松弛，只受速度/限位与正则支配（通常保持不动）。
      · base_weight_cap: 底盘三轴权重乘子上限；底盘实际乘子为 min(k, base_weight_cap)。
        默认 1000 与 slack_weight_cap 默认一致，等价于原始的 diag[:3] *= k；调低可让
        底盘在近目标时仍参与运动，而不放松跟踪松弛权重 k。
      · waist_weight: 腰部（躯干 4 轴，列 3..6）的独立速度正则权重；None 时沿用
        y_weight（与现有行为一致），用于单独调节躯干参与程度而不影响手臂。
      · manipulability_weight: 可操作度梯度线性项的缩放系数；默认 1.0 保持既有行为，
        设为 0.0 时整项消失并跳过逐列中心差分的雅可比求值。
      · solver: SolverConfig，后端求解设置（eps/max_iter/polishing 等），默认即已验证值。
    """

    dt: float = 1 / 30
    y_weight: float = .01
    slack_weight_cap: float = 1000.
    yaw_extra_weight: float = 200.
    gain_near: float = 7.
    gain_far: float = 3.
    gain_split_et: float = .1
    angular_scale: float = 1.3
    base_face_gain: float = .5
    ps: float = .01
    pi: float = .9
    slack_bound: float = 1e6
    max_solver_calls: int = 2
    cap_base_linear: float = .10
    cap_base_yaw: float = .20
    cap_joint_revolute: float = .30
    cap_joint_prismatic: float = .05
    lock_base: bool = False
    track_left: bool = True
    track_right: bool = True
    base_weight_cap: float = 1000.
    waist_weight: float | None = None
    manipulability_weight: float = 1.0
    solver: SolverConfig = field(default_factory=SolverConfig)


def end_effector_pose_error(T, target):
    """计算实际位姿到目标位姿的 6 维误差（位置 + xyz 欧拉角）。
    输入: T: 4x4 实际末端位姿；target: 4x4 目标末端位姿。
    输出: 返回 6 维数组，前 3 维为 rel[:3,3]，后 3 维为 rel 旋转的 xyz 欧拉角。
    失败行为:
      · T 奇异时 np.linalg.solve 抛 LinAlgError；旋转非正交时 as_euler 可能抛 ValueError。
    """
    rel = np.linalg.solve(T, target)
    return np.r_[rel[:3, 3], Rotation.from_matrix(rel[:3, :3]).as_euler('xyz')]


def measure_end_effector_pose_error(T, target):
    """测量实际与目标末端之间的位置误差（m）与旋转误差（rad）。
    输入: T: 4x4 实际末端位姿；target: 4x4 目标末端位姿。
    输出: 返回二元组 (位置欧氏距离 float, 旋转幅值 float)。
    失败行为: 旋转非正交时 Rotation.from_matrix 可能抛 ValueError。
    """
    return float(np.linalg.norm(target[:3, 3] - T[:3, 3])), float(
        Rotation.from_matrix(T[:3, :3].T @ target[:3, :3]).magnitude())


def compute_manipulability_gradient(model, base, q, arm):
    """用中心差分估计可操作度梯度，只覆盖躯干与指定手臂列，不含底盘三轴。
    输入:
      · model: 提供 trunk_cols/arm_cols 与 compute_end_effector_jacobians 的运动学模型。
      · base: 4x4 底盘世界变换；q: 形状 (21,) 状态；arm: 'left' 或 'right'。
    输出: 返回 21 维梯度数组；每列用 ±1e-5 扰动的雅可比奇异值乘积之差除以 2e-5。
    失败行为:
      · arm 不在 arm_cols 时抛 KeyError；雅可比计算失败时向上抛出。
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


def build_whole_body_velocity_problem(model, cfg, base, q, goals, frozen=(), base_weight_cap=None,
                                       extra_inequalities=None):
    """由实测状态与末端目标组装速度级 QP 的矩阵与边界。
    输入:
      · model: 提供 FK/雅可比/限位/列索引的运动学模型；cfg: WholeBodyQpConfig 配置。
      · base: 4x4 底盘世界变换；q: 形状 (21,) 实测状态；goals: {left|right: 4x4} 世界系目标字典。
      · frozen: 需要冻结为零速度的列索引序列。
      · cfg.track_left/track_right 为假时，对应手从 goals 中剔除：不分配任务行与松弛；
        cfg.lock_base 为真时把底盘三轴 (0,1,2) 并入 frozen。
      · base_weight_cap: 显式覆盖底盘权重乘子上限；None 时用 cfg.base_weight_cap。
      · extra_inequalities: 形如 ``(A_extra, lo_extra, hi_extra)`` 的附加线性不等式
        ``lo <= A_extra @ u <= hi``；列数可为 21（自动右侧补零到 nv）或 nv。
        典型来源是底盘二维避障半空间（见 ``wbog.core.geometry.planar_clearance``）。
        None 时与未增加该参数前的行为完全一致。
      · cfg.manipulability_weight 为 0.0 时完全跳过 compute_manipulability_gradient 调用，
        因此 c[:21] 只剩底盘朝向项 c[2]；非 0 时按该系数线性缩放梯度贡献。
    输出: 返回字典，含 diag/c/A/lo/hi/E/desired（P=diag(diag)）、velocity_lo/velocity_hi/cap、solver（cfg.solver 快照），以及 et/k/gain/frozen/nv/goals 等统计字段。
    失败行为:
      · q 形状非 (21,)、goals 为空或含非 left/right 键时抛 ValueError('Expected 21 actual state variables and left/right goals')；URDF 速度限位非正或输入含非有限值时抛 ValueError；manipulability_weight 非有限或为负时抛 ValueError。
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
    poses = model.compute_end_effector_poses_world(base, q)
    jac = model.compute_end_effector_jacobians(base, q)
    et = float(np.mean([np.abs(np.linalg.solve(poses[a], T)[:3, 3]).sum()
                        for a, T in goals.items()]))
    k = min(max(et, 1e-3) ** -4, cfg.slack_weight_cap)
    nv = 21 + 6 * len(goals)
    diag = np.r_[np.full(21, cfg.y_weight), np.full(nv - 21, k)]
    if cfg.waist_weight is not None:
        diag[3:7] = cfg.waist_weight
    cap = cfg.base_weight_cap if base_weight_cap is None else float(base_weight_cap)
    diag[:3] *= min(k, cap)
    diag[2] *= cfg.yaw_extra_weight
    c = np.zeros(nv)
    if manipulability_weight > 0.0:
        # 只在权重非零时做中心差分：0.0 相当于整项关闭，省掉每步 trunk+arm 列的雅可比求值。
        for a in goals:
            c[:21] -= manipulability_weight * compute_manipulability_gradient(model, base, q, a)
    c[2] = -cfg.base_face_gain * np.mean([np.arctan2(*np.linalg.solve(base, poses[a])[:2, 3][::-1]) for a in goals])
    E = np.zeros((nv - 21, nv))
    desired = []
    gain = cfg.gain_near if et < cfg.gain_split_et else cfg.gain_far
    for i, (a, T) in enumerate(goals.items()):
        E[6 * i:6 * i + 6, :21] = jac[a]
        E[6 * i:6 * i + 6, 21 + 6 * i:21 + 6 * i + 6] = np.eye(6)
        v = gain * end_effector_pose_error(poses[a], T)
        v[3:] *= cfg.angular_scale
        desired.extend(v)
    desired = np.asarray(desired)
    qmin, qmax, urdf_speed = model.joint_limits()
    cap = np.r_[cfg.cap_base_linear, cfg.cap_base_linear, cfg.cap_base_yaw,
                [min(cfg.cap_joint_prismatic if model.joints[n].type == 'prismatic' else cfg.cap_joint_revolute,
                     model.joints[n].velocity) for n in model.col_index if model.col_index[n] >= 3]]
    if not np.all(cap > 0):
        raise ValueError('Missing positive URDF velocity limits')
    vlo = np.maximum(-cap, (qmin - q) / cfg.dt)
    vhi = np.minimum(cap, (qmax - q) / cfg.dt)
    bound_lo = np.r_[vlo, np.full(nv - 21, -cfg.slack_bound)]
    bound_hi = np.r_[vhi, np.full(nv - 21, cfg.slack_bound)]
    rows = [E, np.eye(nv)]
    lows = [desired, bound_lo]
    highs = [desired, bound_hi]
    for j in range(3, 21):
        for direction, distance in ((-1., q[j] - qmin[j]), (1., qmax[j] - q[j])):
            if distance <= cfg.pi:
                row = np.zeros((1, nv))
                row[0, j] = direction
                rows.append(row)
                lows.append(np.array([-np.inf]))
                highs.append(np.array([(distance - cfg.ps) / (cfg.pi - cfg.ps)]))
    frozen = set(frozen)
    if cfg.lock_base:
        frozen.update((0, 1, 2))
    frozen = sorted(frozen)
    if frozen:
        rows.append(np.eye(nv)[frozen])
        lows.append(np.zeros(len(frozen)))
        highs.append(np.zeros(len(frozen)))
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
    A = np.vstack(rows)
    lo = np.concatenate(lows)
    hi = np.concatenate(highs)
    if not all(np.isfinite(v).all() for v in (diag, c, E, desired, base, q)):
        raise ValueError('Non-finite input/matrix')
    return dict(diag=diag, c=c, A=A, lo=lo, hi=hi, E=E, desired=desired,
                velocity_lo=vlo, velocity_hi=vhi, cap=cap, et=et, k=k, gain=gain,
                frozen=frozen, nv=nv, goals=list(goals), solver=asdict(cfg.solver),
                extra_inequality_rows=extra_row_count)


def shared_osqp_backend(problem):
    """用 OSQP 求解一个已经组装好的速度 QP 问题。
    输入: problem: build_whole_body_velocity_problem 返回的问题字典；其 ``solver`` 键提供
          OSQP 设置（eps_abs/eps_rel/max_iter/polishing/check_termination）。
    输出: 返回三元组 (status 字符串, x 解向量, iterations 迭代次数)。
    失败行为: OSQP setup/solve 抛异常时向上抛出，由 solve_velocity_qp 转成 ERROR 状态。
    """
    solver = osqp.OSQP()
    settings = problem["solver"]
    solver.setup(P=sp.diags(problem['diag'], format='csc'), q=problem['c'],
                 A=sp.csc_matrix(problem['A']), l=problem['lo'], u=problem['hi'],
                 verbose=False, eps_abs=settings["eps_abs"], eps_rel=settings["eps_rel"],
                 max_iter=settings["max_iter"], polishing=settings["polishing"],
                 check_termination=settings["check_termination"])
    result = solver.solve(raise_error=False)
    return result.info.status, result.x, result.info.iter


def shared_daqp_backend(problem):
    """用 DAQP（活动集法）求解同一个已组装好的速度 QP 问题。

    算法与依据:
      · DAQP 求解 min 0.5 x'Hx + f'x s.t. blower <= A x <= bupper，sense 逐行声明约束类型。
      · 本问题 H = diag(diag) 正定对角、f = c；约束行由等式行 E、变量上下界、限位阻尼行
        与冻结行拼成，故按上下界是否相等映射 sense：lo == hi（有限）视为等式，其余按双边/
        单边通用行处理。该映射已在真机上逐类核对（等式、box、仅上界、仅下界），并确认
        在 bupper = +inf 时不能标等式（会返回 NaN）。
    输入: problem: build_whole_body_velocity_problem 返回的问题字典；其 ``solver`` 键提供
          eps_abs/eps_rel/max_iter 作为 primal_tol/dual_tol/iter_limit。
    输出: 返回与 OSQP 后端一致的三元组 (status 字符串, x 解向量, iterations 迭代次数)。
    失败行为:
      · 未安装 daqp（未把 .deps 加入 PYTHONPATH）时 ImportError 向上抛，由 solve_velocity_qp
        转成 ERROR 状态；求解异常同样向上抛。
    """
    import daqp

    settings = problem["solver"]
    lo = np.asarray(problem["lo"], dtype=float)
    hi = np.asarray(problem["hi"], dtype=float)
    A = np.ascontiguousarray(np.asarray(problem["A"], dtype=float))
    H = np.diag(np.asarray(problem["diag"], dtype=float))
    f = np.ascontiguousarray(np.asarray(problem["c"], dtype=float))
    # 等式行（lo == hi 且有限）用 sense=5；其余行用 sense=0 让有限的一侧自动生效。
    sense = np.where(np.isfinite(lo) & np.isfinite(hi) & (lo == hi), 5, 0).astype(np.int32)
    x, _, flag, info = daqp.solve(H, f, A, hi, lo, sense,
                                  primal_tol=float(settings["eps_abs"]),
                                  dual_tol=float(settings["eps_rel"]),
                                  iter_limit=int(settings["max_iter"]))
    return _daqp_status(int(flag)), (None if x is None else np.asarray(x, dtype=float)), \
        int(info.get("iterations", 0))


def _daqp_status(flag):
    """把 DAQP 的 exitflag 映射成与 OSQP 同构的状态字符串。
    输入: flag: DAQP 返回的整数 exitflag（官方约定：1=OPTIMAL，-1=INFEASIBLE，-2=CYCLE，
          -3=UNBOUNDED，-4=ITERLIMIT，-5=NONCONVEX，-6=OVERDEFINED，2=SOFT_OPTIMAL）。
    输出: 返回状态字符串：1 -> 'solved'，不可行类 -> 含 'infeasible' 的串，其他为可读错误串。
    失败行为: 无；未知 flag 返回 'daqp_exitflag_<n>'。
    """
    mapping = {
        1: "solved",
        -1: "primal_infeasible",
        -3: "dual_infeasible",
        -2: "daqp_cycling",
        -4: "daqp_iterlimit",
        -5: "daqp_nonconvex",
        -6: "daqp_overdefined",
        2: "daqp_soft_optimal",
    }
    return mapping.get(flag, f"daqp_exitflag_{flag}")


# 后端名到求解函数的映射；默认仍是 osqp，daqp 需显式选择且需把 .deps 加入 PYTHONPATH。
QP_BACKENDS = {"osqp": shared_osqp_backend, "daqp": shared_daqp_backend}


def resolve_qp_backend(name):
    """按后端名取出共享求解函数。
    输入: name: 配置里的 backend 字符串，目前支持 'osqp' 与 'daqp'（大小写不敏感）。
    输出: 返回形如 (status, x, iters) 的求解函数。
    失败行为: 未知后端名抛 ValueError，并列出全部可用名称。
    """
    key = str(name).lower()
    if key not in QP_BACKENDS:
        raise ValueError(f"Unknown QP backend {name!r}; available: {sorted(QP_BACKENDS)}")
    return QP_BACKENDS[key]


def solve_velocity_qp(problem, cfg, backend=None):
    """求解速度 QP，带有限重试与等式/边界残差校验。
    输入: problem: 已组装的问题字典；cfg: 含 max_solver_calls 的配置；backend: 求解后端函数，
          None 时按 problem['solver']['backend'] 分发（默认 osqp，可显式选 daqp）。
    输出: 返回状态字典；成功时 status='SOLVED' 且 u 为前 21 维速度，失败时 status 取 ERROR/NUMERICAL_FAILURE/INFEASIBLE/NOT_SOLVED 且 u=None。
    失败行为:
      · 后端名未知或后端抛异常时第一次即返回 ERROR；重试耗尽后按末次状态给出 INFEASIBLE 或 NOT_SOLVED；返回结构与原实现逐字段一致。
    """
    if backend is None:
        try:
            backend = resolve_qp_backend(problem["solver"]["backend"])
        except Exception as exc:
            return dict(status='ERROR', solver_calls=0, message=repr(exc), u=None)
    for call in range(1, cfg.max_solver_calls + 1):
        try:
            status, x, iters = backend(problem)
        except Exception as exc:
            return dict(status='ERROR', solver_calls=call, message=repr(exc), u=None)
        if status.lower() == 'solved' and x is not None and np.isfinite(x).all():
            activity = problem['A'] @ x
            viol = float(max(0, np.max(problem['lo'] - activity), np.max(activity - problem['hi'])))
            eq = float(np.max(np.abs(problem['E'] @ x - problem['desired'])))
            if eq > 1e-5 or viol > 1e-6:
                return dict(status='NUMERICAL_FAILURE', u=None, solver_calls=call, eq_residual=eq, bound_violation=viol)
            return dict(status='SOLVED', u=x[:21], slack=x[21:], solver_calls=call,
                        eq_residual=eq, bound_violation=viol, iterations=int(iters),
                        et=problem['et'], gain=problem['gain'], k=problem['k'])
    return dict(status='INFEASIBLE' if 'infeasible' in status.lower() else 'NOT_SOLVED',
                u=None, solver_calls=call, message=status)


def solve_whole_body_velocity(model, cfg, base, q, goals, frozen=(), backend=None,
                              base_weight_cap=None, extra_inequalities=None):
    """组装并求解速度 QP 的顶层入口。
    输入: model/cfg/base/q/goals/frozen/backend 含义同 build_whole_body_velocity_problem 与 solve_velocity_qp；
          backend 为 None 时按 cfg.solver.backend 分发（默认 osqp）；
          base_weight_cap 显式覆盖底盘权重乘子上限（None 用 cfg.base_weight_cap）；
          extra_inequalities 为可选附加线性不等式，None 时行为不变。
    输出: 返回 solve_velocity_qp 的状态字典；组装阶段异常返回 status='INPUT_ERROR'、solver_calls=0。
    失败行为: 组装抛异常时返回 dict(status='INPUT_ERROR', u=None, solver_calls=0, message=repr(exc))，不向上抛出。
    """
    try:
        problem = build_whole_body_velocity_problem(model, cfg, base, q, goals, frozen,
                                                    base_weight_cap, extra_inequalities)
    except Exception as exc:
        return dict(status='INPUT_ERROR', u=None, solver_calls=0, message=repr(exc))
    return solve_velocity_qp(problem, cfg, backend)
