"""适配到 R1Pro 的速度级全身二次规划，使用实际状态反馈。

方法来源（Apache-2.0，ByteDance 2025）：manip-as-in-sim-suite@757b2ea,
wbcmimic/.../utils/robots/wbc_controller_dual.py::step_robot。
RPY 伺服遵循 Robotics Toolbox 的 p_servo(method="rpy")。

链路位置：build_whole_body_velocity_problem 由实测底盘位姿 base、21 维实测状态 q 与
左右末端目标 goals 组装二次规划；决策变量为 21 个速度加每个目标 6 个松弛，共
nv = 21 + 6*|goals|。solve_whole_body_velocity 求解后返回 status、u（前 21 维速度，
m/s 与 rad/s）与求解统计。目标位姿均为世界坐标系，误差在目标坐标系下以位置 + RPY 表达。

求解后端：OSQP（默认，ADMM 一阶法）与 DAQP（活动集法，可选，需把项目 .deps 加入
PYTHONPATH）求解同一个凸 QP；两者的全部设置都在 SolverConfig 里显式记录，并随问题快照
下发给后端，因此换后端不会改变问题定义。

附加约束：extra_inequalities 允许以 ``lo <= A_extra @ u <= hi`` 注入额外的线性不等式，
典型来源是底盘二维避障半空间（见 wbog.core.geometry.planar_clearance）；不传时组装结果
与未引入该参数之前完全一致。

配置视图：WholeBodyQpConfig 的 24 个字段保持原名与原默认值（dataclasses.asdict 兼容），
另提供 JointWeightConfig / JointSafetyConfig / TrackingConfig 三个语义分组，可用
to_groups() / from_groups() 无损互转，并用 wbcmimic_legacy() / wbcmimic_daqp() 取预设。

求解数学、权重、限位阻尼、有限重试与失败返回结构均与第一代 wbc_qp 位级一致；
本文件是纯内功整理，不改变任何默认数值。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.spatial.transform import Rotation
import osqp


class VelocityKinematicModel(Protocol):
    """速度级全身 QP 需要的最小运动学模型契约。

    这里只声明组装阶段真正用到的成员，任何结构相容的实现（例如
    ``wbog.runtime.robots.r1pro_kinematics.R1ProKinematicModel`` 以及单测里的极简替身）
    都可以直接传入，本模块不对模型做 isinstance 检查。
    """

    col_index: Mapping[str, int]
    joints: Mapping[str, Any]
    trunk_cols: Sequence[int]
    arm_cols: Mapping[str, Sequence[int]]

    def compute_end_effector_poses_world(self, base: np.ndarray, q: np.ndarray) -> dict[str, np.ndarray]:
        """返回左右末端的世界系 4x4 位姿。"""

    def compute_end_effector_jacobians(self, base: np.ndarray, q: np.ndarray) -> dict[str, np.ndarray]:
        """返回左右末端的 6x21 世界系几何雅可比。"""

    def joint_limits(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 (位置下限, 位置上限, URDF 速度上限)，均形状 (21,)。"""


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
class JointWeightConfig:
    """速度正则的语义分组：底盘与关节的二次项权重。

    单位均为“每单位速度平方”，只影响解的分布，不改变可行域。
    Step 1 仍与平铺字段 1:1 互转，因此 ``base_xy_weight`` 与 ``joint_weight`` 必须取同一
    数值（历史字段 ``y_weight`` 同时作用于底盘基础项与全部关节）；Step 2 放开分层权重后
    才会解除该限制。

    属性:
      · base_xy_weight: 底盘 x/y 平移速度的基础正则系数。
      · base_yaw_multiplier: 底盘偏航相对底盘平移的额外倍数（原 ``yaw_extra_weight``）。
      · base_weight_cap: 底盘三轴乘子上限，实际乘子为 ``min(k, cap)``。
      · joint_weight: 双臂与其余关节的速度正则系数。
      · waist_weight: 躯干 4 轴（列 3..6）的独立正则；``None`` 表示沿用 ``joint_weight``。
    """

    base_xy_weight: float = 0.01
    base_yaw_multiplier: float = 200.0
    base_weight_cap: float = 1000.0
    joint_weight: float = 0.01
    waist_weight: float | None = None


@dataclass
class JointSafetyConfig:
    """速度上限与关节限位阻尼的语义分组。

    速度上限单位为 m/s 或 rad/s，限位阻尼区间单位为 rad。

    属性:
      · cap_base_linear: 底盘平移速度上限（x、y 各一轴）。
      · cap_base_yaw: 底盘偏航角速度上限。
      · cap_joint_revolute: 关节转动（revolute）速度上限。
      · cap_joint_prismatic: 关节移动（prismatic）速度上限。
      · limit_damper_influence_rad: 限位阻尼起始距离（原字段 ``pi``）：离限位不足该距离
        时追加单边速度约束，把接近速度压到 ``(distance - security) / (influence - security)``。
      · limit_damper_security_rad: 保留安全距离（原字段 ``ps``），即阻尼区间内允许的最大
        残余接近速度出现在 ``distance`` 逼近该值处。
    """

    cap_base_linear: float = 0.10
    cap_base_yaw: float = 0.20
    cap_joint_revolute: float = 0.30
    cap_joint_prismatic: float = 0.05
    limit_damper_influence_rad: float = 0.90
    limit_damper_security_rad: float = 0.01


@dataclass
class TrackingConfig:
    """时间步长、跟踪增益、松弛与手部开关的语义分组。

    属性:
      · dt: 控制周期（s），用于把位置限位换算成速度边界 ``(q_limit - q) / dt``。
      · slack_weight_cap: 松弛二次权重 ``k`` 的上限；``k = min(max(et, 1e-3) ** -4, cap)``。
      · slack_bound: 每个松弛分量的对称上下界（m 与 rad）。
      · gain_near: 近目标增益（``et < gain_switch_error_m``）。
      · gain_far: 远目标增益。
      · gain_switch_error_m: 近/远增益切换的平均位置误差阈值（原字段 ``gain_split_et``）。
      · angular_scale: 角误差相对位置误差的缩放系数。
      · base_face_gain: 底盘朝向目标增益，进入线性项 ``c[2]``。
      · manipulability_weight: 可操作度梯度线性项缩放；``0.0`` 时整项关闭并跳过梯度求值。
      · track_left / track_right: 对应手的目标是否作为跟踪约束进入 QP。
      · lock_base: 为真时把底盘三轴并入冻结集合（速度恒为 0）。
      · max_solver_calls: 求解重试上限（保留既有重试结构以维持位级等价）。
    """

    dt: float = 1 / 30
    slack_weight_cap: float = 1000.0
    slack_bound: float = 1e6
    gain_near: float = 7.0
    gain_far: float = 3.0
    gain_switch_error_m: float = 0.1
    angular_scale: float = 1.3
    base_face_gain: float = 0.5
    manipulability_weight: float = 1.0
    track_left: bool = True
    track_right: bool = True
    lock_base: bool = False
    max_solver_calls: int = 2


@dataclass
class WholeBodyQpConfig:
    """速度 QP 的全部权重、增益、限位与求解配置。

    字段名与默认值同第一代 WbcConfig 完全一致（``dataclasses.asdict`` 直接可用）；
    下面的排列只按语义分五段方便阅读，不改变任何数值。需要结构化视角时用
    ``to_groups()`` 拆成四个分组，或直接取 ``wbcmimic_legacy()`` / ``wbcmimic_daqp()`` 预设。

    一、时间与跟踪（dt 秒；位置误差 m；角误差 rad）
      · dt: 控制周期；位置限位被换算为速度边界 ``(q_limit - q) / dt``。
      · gain_near / gain_far: 末端伺服增益；``et < gain_split_et`` 时用近增益，否则用远增益。
        其中 ``et`` 是各手在目标坐标系下的位置偏差绝对值之和的平均（m）。
      · gain_split_et: 近/远增益切换阈值（m）。
      · angular_scale: 角误差（rad）在期望速度里的相对缩放。
      · base_face_gain: 底盘朝向增益，写进线性项 ``c[2] = -gain * mean(yaw_error)``。

    二、权重与正则（二次项系数，单位“每单位速度平方”）
      · y_weight: 底盘三轴基础正则 + 全部关节正则的公共系数；
        底盘实际系数再乘 ``min(k, base_weight_cap)``，偏航再乘 ``yaw_extra_weight``。
      · slack_weight_cap: 松弛权重 ``k = min(max(et, 1e-3) ** -4, cap)`` 的上限，
        即误差越小越不信任松弛（越贴近硬跟踪）。
      · yaw_extra_weight: 底盘偏航相对底盘平移的额外倍数（抑制原地乱转）。
      · base_weight_cap: 底盘三轴乘子上限 ``min(k, cap)``；低于 ``slack_weight_cap`` 时
        底盘在近目标阶段仍参与运动，而不放松跟踪松弛权重。默认与 cap 一致等价于旧行为。
      · waist_weight: 躯干 4 轴（列 3..6）的独立正则；``None`` 沿用 ``y_weight``。
      · manipulability_weight: 可操作度梯度线性项缩放；默认 1.0 保持既有行为，
        设 0.0 时整项消失并跳过逐列中心差分的雅可比求值。

    三、速度与限位安全（速度单位 m/s 或 rad/s，距离单位 rad）
      · cap_base_linear / cap_base_yaw: 底盘平移与偏航速度上限。
      · cap_joint_revolute / cap_joint_prismatic: 关节转动/移动速度上限
        （实际取 ``min(该值, URDF velocity)``）。
      · pi: 限位阻尼起始距离；距离 ``distance <= pi`` 时追加单边速度行
        ``±u_j <= (distance - ps) / (pi - ps)``。
      · ps: 预留安全距离，阻尼区间内的残余接近速度在此处降为零。
      · slack_bound: 每个松弛分量的对称上下界（m 与 rad）。

    四、自由度与手部开关
      · lock_base: 为真时把底盘三轴（列 0、1、2）并入冻结集合，只求解手臂与躯干。
      · track_left / track_right: 为假时该手不分配任务行与松弛，只受速度/限位/正则支配
        （通常保持不动）。
      · max_solver_calls: 求解重试上限；保留既有重试与冻结行结构以维持 Step 1 位级等价，
        后续按需演进。

    五、求解后端
      · solver: SolverConfig，后端名与收敛设置（eps/max_iter/polishing 等），默认即已验证值。
    """

    # —— 一、时间与跟踪 ——
    dt: float = 1 / 30
    gain_near: float = 7.
    gain_far: float = 3.
    gain_split_et: float = .1
    angular_scale: float = 1.3
    base_face_gain: float = .5
    # —— 二、权重与正则 ——
    y_weight: float = .01
    slack_weight_cap: float = 1000.
    yaw_extra_weight: float = 200.
    base_weight_cap: float = 1000.
    waist_weight: float | None = None
    manipulability_weight: float = 1.0
    # —— 三、速度与限位安全 ——
    cap_base_linear: float = .10
    cap_base_yaw: float = .20
    cap_joint_revolute: float = .30
    cap_joint_prismatic: float = .05
    ps: float = .01
    pi: float = .9
    slack_bound: float = 1e6
    # —— 四、自由度与手部开关 ——
    lock_base: bool = False
    track_left: bool = True
    track_right: bool = True
    max_solver_calls: int = 2
    # —— 五、求解后端 ——
    solver: SolverConfig = field(default_factory=SolverConfig)

    def to_groups(self) -> tuple[TrackingConfig, JointWeightConfig, JointSafetyConfig, SolverConfig]:
        """把平铺配置拆成四个语义分组，信息无损。

        输出: 返回 ``(tracking, weights, safety, solver)``；``solver`` 是副本，改它不影响原配置。
        """
        tracking = TrackingConfig(
            dt=self.dt,
            slack_weight_cap=self.slack_weight_cap,
            slack_bound=self.slack_bound,
            gain_near=self.gain_near,
            gain_far=self.gain_far,
            gain_switch_error_m=self.gain_split_et,
            angular_scale=self.angular_scale,
            base_face_gain=self.base_face_gain,
            manipulability_weight=self.manipulability_weight,
            track_left=self.track_left,
            track_right=self.track_right,
            lock_base=self.lock_base,
            max_solver_calls=self.max_solver_calls,
        )
        weights = JointWeightConfig(
            base_xy_weight=self.y_weight,
            base_yaw_multiplier=self.yaw_extra_weight,
            base_weight_cap=self.base_weight_cap,
            joint_weight=self.y_weight,
            waist_weight=self.waist_weight,
        )
        safety = JointSafetyConfig(
            cap_base_linear=self.cap_base_linear,
            cap_base_yaw=self.cap_base_yaw,
            cap_joint_revolute=self.cap_joint_revolute,
            cap_joint_prismatic=self.cap_joint_prismatic,
            limit_damper_influence_rad=self.pi,
            limit_damper_security_rad=self.ps,
        )
        return tracking, weights, safety, SolverConfig(**asdict(self.solver))

    @classmethod
    def from_groups(
        cls,
        *,
        tracking: TrackingConfig | None = None,
        weights: JointWeightConfig | None = None,
        safety: JointSafetyConfig | None = None,
        solver: SolverConfig | None = None,
    ) -> WholeBodyQpConfig:
        """按语义分组重建平铺配置；未给出的分组取该类默认值。

        输入: tracking/weights/safety/solver 为对应分组对象，全部关键字传入。
        输出: 与分组内容逐字段等价的新 WholeBodyQpConfig。
        失败行为: ``base_xy_weight != joint_weight`` 时抛 ValueError —— 平铺模型只有一个
          ``y_weight``，Step 1 不做静默取舍；底盘与关节的独立正则留待 Step 2 放开。
        """
        tracking = TrackingConfig() if tracking is None else tracking
        weights = JointWeightConfig() if weights is None else weights
        safety = JointSafetyConfig() if safety is None else safety
        solver = SolverConfig() if solver is None else solver
        if weights.base_xy_weight != weights.joint_weight:
            raise ValueError(
                'JointWeightConfig 在 Step 1 只支持 base_xy_weight == joint_weight'
                '（历史字段 y_weight 同时作用于底盘与关节）；分层正则留待 Step 2 放开')
        return cls(
            dt=tracking.dt,
            gain_near=tracking.gain_near,
            gain_far=tracking.gain_far,
            gain_split_et=tracking.gain_switch_error_m,
            angular_scale=tracking.angular_scale,
            base_face_gain=tracking.base_face_gain,
            y_weight=weights.joint_weight,
            slack_weight_cap=tracking.slack_weight_cap,
            yaw_extra_weight=weights.base_yaw_multiplier,
            base_weight_cap=weights.base_weight_cap,
            waist_weight=weights.waist_weight,
            manipulability_weight=tracking.manipulability_weight,
            cap_base_linear=safety.cap_base_linear,
            cap_base_yaw=safety.cap_base_yaw,
            cap_joint_revolute=safety.cap_joint_revolute,
            cap_joint_prismatic=safety.cap_joint_prismatic,
            ps=safety.limit_damper_security_rad,
            pi=safety.limit_damper_influence_rad,
            slack_bound=tracking.slack_bound,
            lock_base=tracking.lock_base,
            track_left=tracking.track_left,
            track_right=tracking.track_right,
            max_solver_calls=tracking.max_solver_calls,
            solver=solver,
        )

    @classmethod
    def wbcmimic_legacy(cls) -> WholeBodyQpConfig:
        """WBCMimic 第一代基线：默认 OSQP 后端、可操作度项开启（1.0）、其余取默认值。"""
        return cls()

    @classmethod
    def wbcmimic_daqp(cls, *, base_weight_cap: float = 1000.0) -> WholeBodyQpConfig:
        """DAQP 清洁基线：活动集法后端 + 关闭可操作度项。

        输入: base_weight_cap: 底盘三轴乘子上限，默认与 ``slack_weight_cap`` 一致。
        输出: SolverConfig.backend="daqp"、manipulability_weight=0.0 的配置。
        """
        return cls(base_weight_cap=base_weight_cap,
                   manipulability_weight=0.0,
                   solver=SolverConfig(backend="daqp"))


def end_effector_pose_error(actual: np.ndarray, target: np.ndarray) -> np.ndarray:
    """计算末端到目标的 6 维误差（目标系位置 + xyz 欧拉角），供期望速度使用。

    输入: actual: 4x4 实测末端位姿；target: 4x4 目标末端位姿（世界系）。
    输出: 6 维数组，前 3 维为 ``solve(actual, target)[:3, 3]``（目标系平移误差），
      后 3 维为相对旋转的 xyz 欧拉角。
    失败行为:
      · actual 奇异时 np.linalg.solve 抛 LinAlgError；旋转非正交时 as_euler 可能抛 ValueError。
    """
    rel = np.linalg.solve(actual, target)
    return np.r_[rel[:3, 3], Rotation.from_matrix(rel[:3, :3]).as_euler('xyz')]


def compute_manipulability_gradient(model: VelocityKinematicModel, base: np.ndarray, q: np.ndarray,
                                    arm: str) -> np.ndarray:
    """用中心差分估计可操作度梯度，只覆盖躯干与指定手臂列，不含底盘三轴。

    算法与依据:
      · 可操作度取雅可比奇异值乘积 ∏σ(J)；对每列 j 用 ±1e-5 扰动的状态求差商，
        即 ``(m(q + h e_j) - m(q - h e_j)) / 2h``，是二阶精度的中心差分。
    输入:
      · model: 提供 trunk_cols/arm_cols 与 compute_end_effector_jacobians 的运动学模型。
      · base: 4x4 底盘世界变换；q: 形状 (21,) 状态；arm: 'left' 或 'right'。
    输出: 返回 21 维梯度数组，非躯干/手臂列为 0。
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


def _validate_and_filter_goals(cfg: WholeBodyQpConfig, q: Any,
                               goals: Mapping[str, np.ndarray]
                               ) -> tuple[np.ndarray, float, dict[str, np.ndarray]]:
    """校验实测状态与目标字典，并按 track_left/track_right 过滤掉不跟踪的手。

    输入: cfg: 配置；q: 形状 (21,) 实测状态；goals: {left|right: 4x4 世界系目标}。
    输出: 返回 ``(q, manipulability_weight, goals)``，goals 为过滤后的普通字典。
    失败行为:
      · q 形状非 (21,)、goals 为空或含非 left/right 键时抛
        ValueError('Expected 21 actual state variables and left/right goals')。
      · manipulability_weight 非有限或为负时抛 ValueError。
      · 过滤后没有任何目标时抛 ValueError。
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


def _build_weight_diagonal(cfg: WholeBodyQpConfig, k: float, nv: int,
                           base_weight_cap: float | None) -> np.ndarray:
    """组装决策变量的二次项对角（速度正则 + 松弛正则）。

    公式与依据:
      · diag[0:21] 初始为 ``y_weight``，diag[21:] 为松弛权重 ``k``；
      · 若有腰部独立权重则覆盖 diag[3:7]；
      · 底盘三轴再乘 ``min(k, base_weight_cap)``，偏航轴再乘 ``yaw_extra_weight``；
        因此底盘在近目标阶段（k 大）比手臂“更黏”，避免底盘跟着抖。
    输入: cfg: 配置；k: 松驰权重；nv: 决策变量维数；base_weight_cap: 函数级覆盖值或 None。
    输出: 形状 (nv,) 的正对角向量。
    """
    diag = np.r_[np.full(21, cfg.y_weight), np.full(nv - 21, k)]
    if cfg.waist_weight is not None:
        diag[3:7] = cfg.waist_weight
    effective_base_cap = cfg.base_weight_cap if base_weight_cap is None else float(base_weight_cap)
    diag[:3] *= min(k, effective_base_cap)
    diag[2] *= cfg.yaw_extra_weight
    return diag


def _build_linear_cost(model: VelocityKinematicModel, cfg: WholeBodyQpConfig, base: np.ndarray,
                       q: np.ndarray, poses: Mapping[str, np.ndarray], goals: Mapping[str, np.ndarray],
                       nv: int, manipulability_weight: float) -> np.ndarray:
    """组装线性项：可操作度梯度（可关）与底盘朝向项。

    公式与依据:
      · ``c[0:21] -= manipulability_weight * ∇m``，各手梯度相加；
      · ``c[2] = -base_face_gain * mean(yaw_error)``，yaw_error 是各手在底盘系下的
        ``atan2(y, x)``，即“让底盘转向目标”的一项；该赋值覆盖 c[2] 上的梯度贡献，
        与第一代实现一致（梯度在 index 2 处被丢弃）。
    输入: model/base/q/poses/goals 为当前步的运动学与目标；nv 为维数。
    输出: 形状 (nv,) 的线性项。
    """
    c = np.zeros(nv)
    if manipulability_weight > 0.0:
        # 只在权重非零时做中心差分：0.0 相当于整项关闭，省掉每步 trunk+arm 列的雅可比求值。
        for arm in goals:
            c[:21] -= manipulability_weight * compute_manipulability_gradient(model, base, q, arm)
    c[2] = -cfg.base_face_gain * float(np.mean(
        [np.arctan2(*np.linalg.solve(base, poses[a])[:2, 3][::-1]) for a in goals]))
    return c


def _build_tracking_equations(poses: Mapping[str, np.ndarray], jac: Mapping[str, np.ndarray],
                              goals: Mapping[str, np.ndarray], gain: float, angular_scale: float,
                              nv: int) -> tuple[np.ndarray, np.ndarray]:
    """组装跟踪等式行 ``E u = desired``，每个手 6 行并挂一份松弛。

    公式与依据:
      · ``E[6i:6i+6, :21] = J_hand``，``E[6i:6i+6, 21+6i : 27+6i] = I_6``；
      · ``desired = gain * [位置误差, angular_scale * 角误差]``，误差取目标系表达
        （见 ``end_effector_pose_error``）。
    输入: poses/jac 为当前步末端位姿与雅可比；goals 为过滤后的目标；gain/angular_scale 见配置。
    输出: 返回 ``(E, desired)``，形状 (nv-21, nv) 与 (nv-21,)。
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


def _build_bounds_and_constraints(model: VelocityKinematicModel, cfg: WholeBodyQpConfig,
                                  q: np.ndarray, E: np.ndarray, desired: np.ndarray, nv: int,
                                  frozen: Sequence[int], extra_inequalities: Any
                                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                                             np.ndarray, np.ndarray, list[int], int]:
    """组装全部约束行与边界：跟踪等式、变量框、限位阻尼、冻结行与附加不等式。

    公式与依据:
      · 速度上限 21 维按列号显式排序构造，底盘取 ``(cap_base_linear, cap_base_linear,
        cap_base_yaw)``，关节取 ``min(cap_joint_prismatic|revolute, URDF velocity)``；
      · 位置限位换算为速度边界 ``vlo = max(-cap, (qmin - q) / dt)``、
        ``vhi = min(cap, (qmax - q) / dt)``；松弛用 ±slack_bound；
      · 限位阻尼：对列 3..20，若离下限或上限不足 ``pi``，追加单边行
        ``±u_j <= (distance - ps) / (pi - ps)``；
      · 冻结列与 ``lock_base`` 追加 ``E_frozen u = 0`` 行。
    输入: model/cfg/q 为当前步状态；E/desired 为跟踪行；nv 为维数；frozen 为待冻结列；
      extra_inequalities 为 ``(A_extra, lo_extra, hi_extra)`` 或 None（列数 21 时右侧补零）。
    输出: 返回 ``(A, lo, hi, velocity_lo, velocity_hi, velocity_caps, frozen_columns,
      extra_row_count)``。
    失败行为: URDF 速度上限非正时抛 ValueError('Missing positive URDF velocity limits')；
      附加不等式的列数/行数/有限性不合法时抛 ValueError。
    """
    qmin, qmax, _ = model.joint_limits()
    velocity_caps = np.r_[
        cfg.cap_base_linear, cfg.cap_base_linear, cfg.cap_base_yaw,
        [min(cfg.cap_joint_prismatic if model.joints[name].type == 'prismatic'
             else cfg.cap_joint_revolute, model.joints[name].velocity)
         for _, name in sorted((col, name) for name, col in model.col_index.items() if col >= 3)],
    ]
    if not np.all(velocity_caps > 0):
        raise ValueError('Missing positive URDF velocity limits')
    velocity_lo = np.maximum(-velocity_caps, (qmin - q) / cfg.dt)
    velocity_hi = np.minimum(velocity_caps, (qmax - q) / cfg.dt)
    bound_lo = np.r_[velocity_lo, np.full(nv - 21, -cfg.slack_bound)]
    bound_hi = np.r_[velocity_hi, np.full(nv - 21, cfg.slack_bound)]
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
                                      extra_inequalities: Any = None) -> dict[str, Any]:
    """由实测状态与末端目标组装速度级 QP 的矩阵与边界。

    过程:
      · 校验并过滤目标 → 计算末端位姿/雅可比与平均位置误差 et；
      · 由 et 得松弛权重 ``k`` 与近/远增益，再分别组装对角、线性项、跟踪等式、约束与边界；
      · 最后做一次全量有限性检查，返回问题字典（含 solver 快照）。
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
    输出: 返回字典，含 diag/c/A/lo/hi/E/desired（P=diag(diag)）、velocity_lo/velocity_hi/cap、
      solver（cfg.solver 快照），以及 et/k/gain/frozen/nv/goals/extra_inequality_rows 等统计字段。
    失败行为:
      · q 形状非 (21,)、goals 为空或含非 left/right 键时抛 ValueError；URDF 速度限位非正、
        manipulability_weight 非有限或为负、附加不等式形状/有限性不合法、或最终矩阵含非有限值时抛 ValueError。
    """
    q, manipulability_weight, goals = _validate_and_filter_goals(cfg, q, goals)
    poses = model.compute_end_effector_poses_world(base, q)
    jac = model.compute_end_effector_jacobians(base, q)
    et = float(np.mean([np.abs(np.linalg.solve(poses[a], T)[:3, 3]).sum()
                        for a, T in goals.items()]))
    k = min(max(et, 1e-3) ** -4, cfg.slack_weight_cap)
    nv = 21 + 6 * len(goals)
    diag = _build_weight_diagonal(cfg, k, nv, base_weight_cap)
    c = _build_linear_cost(model, cfg, base, q, poses, goals, nv, manipulability_weight)
    gain = cfg.gain_near if et < cfg.gain_split_et else cfg.gain_far
    E, desired = _build_tracking_equations(poses, jac, goals, gain, cfg.angular_scale, nv)
    (A, lo, hi, velocity_lo, velocity_hi, velocity_caps,
     frozen_columns, extra_row_count) = _build_bounds_and_constraints(
        model, cfg, q, E, desired, nv, frozen, extra_inequalities)
    if not all(np.isfinite(v).all() for v in (diag, c, E, desired, base, q)):
        raise ValueError('Non-finite input/matrix')
    return dict(diag=diag, c=c, A=A, lo=lo, hi=hi, E=E, desired=desired,
                velocity_lo=velocity_lo, velocity_hi=velocity_hi, cap=velocity_caps,
                et=et, k=k, gain=gain, frozen=frozen_columns, nv=nv, goals=list(goals),
                solver=asdict(cfg.solver), extra_inequality_rows=extra_row_count)


def shared_osqp_backend(problem: dict[str, Any]) -> tuple[str, np.ndarray | None, int]:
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


def shared_daqp_backend(problem: dict[str, Any]) -> tuple[str, np.ndarray | None, int]:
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


def _daqp_status(flag: int) -> str:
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


def resolve_qp_backend(name: str):
    """按后端名取出共享求解函数。

    输入: name: 配置里的 backend 字符串，目前支持 'osqp' 与 'daqp'（大小写不敏感）。
    输出: 返回形如 (status, x, iters) 的求解函数。
    失败行为: 未知后端名抛 ValueError，并列出全部可用名称。
    """
    key = str(name).lower()
    if key not in QP_BACKENDS:
        raise ValueError(f"Unknown QP backend {name!r}; available: {sorted(QP_BACKENDS)}")
    return QP_BACKENDS[key]


def solve_velocity_qp(problem: dict[str, Any], cfg: WholeBodyQpConfig,
                      backend: Any = None) -> dict[str, Any]:
    """求解速度 QP，带有限重试与等式/边界残差校验。

    输入: problem: 已组装的问题字典；cfg: 含 max_solver_calls 的配置；backend: 求解后端函数，
          None 时按 problem['solver']['backend'] 分发（默认 osqp，可显式选 daqp）。
    输出: 返回状态字典；成功时 status='SOLVED' 且 u 为前 21 维速度，失败时 status 取
      ERROR/NUMERICAL_FAILURE/INFEASIBLE/NOT_SOLVED 且 u=None。
    失败行为:
      · 后端名未知或后端抛异常时第一次即返回 ERROR；重试耗尽后按末次状态给出 INFEASIBLE 或
        NOT_SOLVED；返回结构与原实现逐字段一致。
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


def solve_whole_body_velocity(model: VelocityKinematicModel, cfg: WholeBodyQpConfig,
                              base: np.ndarray, q: Any, goals: Mapping[str, np.ndarray],
                              frozen: Sequence[int] = (), backend: Any = None,
                              base_weight_cap: float | None = None,
                              extra_inequalities: Any = None) -> dict[str, Any]:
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
