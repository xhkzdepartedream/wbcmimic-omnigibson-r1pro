"""速度级全身 QP 的运动学契约、配置分组、预设工厂与策略校验。

链路位置：本模块为 `wbog.core.control` 的纯配置层，不依赖具体求解器后端（不导入 osqp/daqp），只声明运动学协议、平铺与分组配置视图、三个内置预设以及配置合法性校验。
配置兼容：`WholeBodyQpConfig` 保持第一代全部字段名与默认值（`dataclasses.asdict` 直接兼容），并通过 `to_groups()` / `from_groups()` 与四个语义分组无损互转。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

VELOCITY_DIM = 21
"""速度 QP 的受控轴维度：0..20 列（底盘 0..2、躯干 3..6、双臂各 4 轴与双爪）。

同时也是 `col_index` 的合法列号上界与 `frozen` 列索引的合法范围，凡出现 `0..20`
或裸 `21` 的契约校验都应引用本常量，不再各处重写。
"""


class VelocityKinematicModel(Protocol):
    """速度级全身 QP 需要的最小运动学模型契约。

    只声明组装阶段真正用到的成员，任何结构相容的实现（如 `R1ProKinematicModel` 或单测替身）均可直接传入，不做 `isinstance` 检查。
    """

    col_index: Mapping[str, int]
    joints: Mapping[str, Any]
    trunk_cols: Sequence[int]
    arm_cols: Mapping[str, Sequence[int]]

    def compute_end_effector_poses_world(self, base: np.ndarray, q: np.ndarray) -> dict[str, np.ndarray]:
        """返回左右末端的世界系 4x4 位姿。"""

    def compute_end_effector_jacobians(self, base: np.ndarray, q: np.ndarray) -> dict[str, np.ndarray]:
        """返回左右末端的 6x21 末端系几何雅可比。"""

    def joint_limits(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 `(位置下限, 位置上限, URDF 速度上限)`，均形状为 (21,)。"""


@dataclass
class SolverConfig:
    """QP 后端的求解设置；默认使用精度更高、对条件数更稳健的 DAQP，可按需切回 OSQP 并记录到问题快照。"""

    backend: str = "daqp"
    eps_abs: float = 1e-8
    eps_rel: float = 1e-8
    max_iter: int = 200000
    polishing: bool = True
    check_termination: int = 10


@dataclass
class JointWeightConfig:
    """速度正则的语义分组：底盘、躯干与双手的分层二次项权重（单位“每单位速度平方”）。

    只影响解的分布、不改变可行域；分层权重与平铺字段双向无损互转，未显式给出的层级沿用公共回落值，全取默认时与第一代等价。

    属性:
      · base_xy_weight: 底盘 x/y 平移速度的基础正则系数。
      · base_yaw_multiplier: 底盘偏航相对底盘平移的额外倍数（原 `yaw_extra_weight`）。
      · base_weight_cap: 底盘三轴乘子上限，实际乘子为 `min(k, cap)`。
      · joint_weight: 双臂与其余关节的速度正则系数，同时是各分层项的回落值。
      · waist_weight: 躯干 4 轴（列 3..6）的独立正则；`None` 沿用 `joint_weight`。
      · trunk_yaw_weight: 躯干偏航单轴（列 6）的独立正则；`None` 沿用 `waist_weight`，再回落到 `joint_weight`。
      · arm_proximal_weight: 双臂大臂四轴（`arm_cols[arm][:4]`）的正则；`None` 回落到 `joint_weight`。
      · arm_wrist_weight: 双臂手腕三轴（`arm_cols[arm][4:]`）的正则；`None` 回落到 `joint_weight`。
    """

    base_xy_weight: float = 0.01
    base_yaw_multiplier: float = 200.0
    base_weight_cap: float = 1000.0
    joint_weight: float = 0.01
    waist_weight: float | None = None
    trunk_yaw_weight: float | None = None
    arm_proximal_weight: float | None = None
    arm_wrist_weight: float | None = None


@dataclass
class JointSafetyConfig:
    """速度上限、关节限位阻尼与越限恢复的语义分组（速度单位 m/s 或 rad/s，距离单位 rad）。

    属性:
      · cap_base_linear / cap_base_yaw: 底盘平移与偏航速度上限。
      · cap_joint_revolute / cap_joint_prismatic: 转动与移动关节速度上限（实际与 URDF 速度上限取较小值）。
      · limit_damper_influence_rad: 限位阻尼起始距离（原 `pi`），离限位不足该距离时追加单边速度约束。
      · limit_damper_security_rad: 预留安全距离（原 `ps`），阻尼区间内的残余接近速度在此处降为零。
      · limit_recovery: 越限恢复策略；`"strict"` 按真实限位算边界（越限即不可行），`"inward"` 扩至实测状态一侧并钳非负阻尼上界以保证 `u=0` 恒可行。
      · elbow_min_bend_rad: 肘关节最小弯曲角；大于 0 时收窄 `left_arm_joint4` / `right_arm_joint4` 上限至 `-elbow_min_bend_rad` 以防伸直锁死。
      · chest_pitch_min_rad / chest_pitch_max_rad: 胸俯仰角（`torso_joint1 + torso_joint2 - torso_joint3`，前倾为正、后仰为负）上下限（rad）；`None` 表示关闭该侧约束。
      · chest_pitch_gain: 胸俯仰角速度屏障增益（无量纲，乘 `1 / dt` 转为角速度界，默认 `0.5`）。
    """

    cap_base_linear: float = 0.10
    cap_base_yaw: float = 0.20
    cap_joint_revolute: float = 0.30
    cap_joint_prismatic: float = 0.05
    limit_damper_influence_rad: float = 0.90
    limit_damper_security_rad: float = 0.01
    limit_recovery: str = "strict"
    elbow_min_bend_rad: float = 0.0
    chest_pitch_min_rad: float | None = None
    chest_pitch_max_rad: float | None = None
    chest_pitch_gain: float = 0.5


@dataclass
class PostureTaskConfig:
    """舒适姿态回归任务的语义分组（默认关闭）。

    以目标速度 `v_post[j] = posture_gain / dt * (reference[j] - q[j])` 进入二次目标，对角加 `w_j`、线性项减 `w_j * v_post[j]`；两项成本全为 0 时整项跳过。

    属性:
      · trunk_posture_cost: 躯干 4 轴（列 3..6）的姿态回归权重。
      · arm_posture_cost: 双臂关节（列 7..20）的姿态回归权重。
      · posture_gain: 姿态回拉比例增益（无量纲），乘 `1 / dt` 得到速度单位。
    """

    trunk_posture_cost: float = 0.0
    arm_posture_cost: float = 0.0
    posture_gain: float = 0.3


@dataclass
class TrackingConfig:
    """时间步长、末端跟踪增益、松弛与手部开关的语义分组。

    属性:
      · dt: 控制周期（s），用于将位置限位换算为速度边界 `(q_limit - q) / dt`。
      · slack_weight_cap: 松弛二次权重 `k = min(max(et, 1e-3) ** -4, cap)` 的上限。
      · slack_bound: 每个松弛分量的对称上下界（m 与 rad）。
      · gain_near / gain_far: 近目标（`et < gain_switch_error_m`）与远目标伺服增益。
      · gain_switch_error_m: 近/远增益切换的平均位置误差阈值（原 `gain_split_et`）。
      · angular_scale: 角误差相对位置误差的缩放系数。
      · base_face_gain: 底盘朝向目标增益，进入线性项 `c[2]`。
      · manipulability_weight: 可操作度梯度线性项缩放；`0.0` 时整项关闭并跳过梯度求值。
      · track_left / track_right: 对应手是否作为跟踪等式进入 QP。
      · lock_base: 为真时冻结底盘三轴（速度恒为 0）。
      · max_solver_calls: 求解重试上限。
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

    字段名与默认值同第一代 WbcConfig 完全一致（`dataclasses.asdict` 直接兼容）；按六段语义排列方便阅读。
    需要分组视角时用 `to_groups()` / `from_groups()` 无损互转，常用基线直接取 `wbcmimic_legacy()` / `wbcmimic_daqp()` / `pink_t11_inspired()`。

    一、时间与跟踪
      · dt: 控制周期（s），用于把位置限位换算为速度边界 `(q_limit - q) / dt`。
      · gain_near / gain_far / gain_split_et: 末端伺服近/远增益及切换阈值（m，按各手位置误差 L1 平均 `et` 判定）。
      · angular_scale: 角误差（rad）在期望速度中的相对缩放。
      · base_face_gain: 底盘朝向增益，写入 `c[2] = -gain * mean(yaw_error)`。

    二、权重与正则（二次项系数，单位“每单位速度平方”）
      · y_weight: 全部关节及未显式覆盖底盘平移项的公共正则系数。
      · slack_weight_cap: 松弛权重 `k = min(max(et, 1e-3) ** -4, cap)` 的上限；误差越小越贴近硬跟踪。
      · yaw_extra_weight: 底盘偏航相对底盘平移的额外倍数，用于抑制原地乱转。
      · base_weight_cap: 底盘三轴乘子上限 `min(k, cap)`；低于 `slack_weight_cap` 时近目标阶段仍允许底盘参与而不放松跟踪。
      · waist_weight / base_xy_weight / trunk_yaw_weight / arm_proximal_weight / arm_wrist_weight: 各部位独立分层正则，`None` 时逐级回落到 `y_weight`。
      · manipulability_weight: 可操作度梯度线性项缩放；默认 1.0，设为 0.0 时跳过中心差分雅可比求值。

    三、速度与限位安全
      · cap_base_linear / cap_base_yaw / cap_joint_revolute / cap_joint_prismatic: 底盘与关节速度上限（关节与 URDF 限速取较小值）。
      · pi / ps: 限位阻尼起始距离与安全距离（rad）；`distance <= pi` 时追加单边行 `±u_j <= (distance - ps) / (pi - ps)`。
      · slack_bound: 松弛分量对称上下界（m 与 rad）。
      · limit_recovery: `"strict"`（默认）或 `"inward"`（越界侧速度界归零且阻尼上界非负）。
      · elbow_min_bend_rad: 肘关节最小弯曲余量（rad）；大于 0 时收窄 `*_arm_joint4` 上限防伸直锁死。

    四、舒适姿态回归（默认关闭）
      · trunk_posture_cost / arm_posture_cost / posture_gain: 躯干与双臂软回归参考姿态的权重与比例增益。

    五、自由度与手部开关
      · lock_base / track_left / track_right / max_solver_calls: 底盘冻结、双臂跟踪开关与求解重试上限。

    六、求解后端
      · solver: `SolverConfig`，记录后端名及收敛参数。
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
    base_xy_weight: float | None = None
    trunk_yaw_weight: float | None = None
    arm_proximal_weight: float | None = None
    arm_wrist_weight: float | None = None
    manipulability_weight: float = 1.0
    # —— 三、速度与限位安全 ——
    cap_base_linear: float = .10
    cap_base_yaw: float = .20
    cap_joint_revolute: float = .30
    cap_joint_prismatic: float = .05
    ps: float = .01
    pi: float = .9
    slack_bound: float = 1e6
    limit_recovery: str = "strict"
    elbow_min_bend_rad: float = 0.0
    chest_pitch_min_rad: float | None = None
    chest_pitch_max_rad: float | None = None
    chest_pitch_gain: float = 0.5
    # —— 四、舒适姿态回归（默认关闭）——
    trunk_posture_cost: float = 0.0
    arm_posture_cost: float = 0.0
    posture_gain: float = 0.3
    # —— 五、自由度与手部开关 ——
    lock_base: bool = False
    track_left: bool = True
    track_right: bool = True
    max_solver_calls: int = 2
    # —— 六、求解后端 ——
    solver: SolverConfig = field(default_factory=SolverConfig)

    def to_groups(
        self,
    ) -> tuple[TrackingConfig, JointWeightConfig, JointSafetyConfig, PostureTaskConfig, SolverConfig]:
        """把平铺配置无损拆成五个语义分组。

        输出: 返回 `(tracking, weights, safety, posture, solver)`；`solver` 为独立副本。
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
            base_xy_weight=self.y_weight if self.base_xy_weight is None else self.base_xy_weight,
            base_yaw_multiplier=self.yaw_extra_weight,
            base_weight_cap=self.base_weight_cap,
            joint_weight=self.y_weight,
            waist_weight=self.waist_weight,
            trunk_yaw_weight=self.trunk_yaw_weight,
            arm_proximal_weight=self.arm_proximal_weight,
            arm_wrist_weight=self.arm_wrist_weight,
        )
        safety = JointSafetyConfig(
            cap_base_linear=self.cap_base_linear,
            cap_base_yaw=self.cap_base_yaw,
            cap_joint_revolute=self.cap_joint_revolute,
            cap_joint_prismatic=self.cap_joint_prismatic,
            limit_damper_influence_rad=self.pi,
            limit_damper_security_rad=self.ps,
            limit_recovery=self.limit_recovery,
            elbow_min_bend_rad=self.elbow_min_bend_rad,
            chest_pitch_min_rad=self.chest_pitch_min_rad,
            chest_pitch_max_rad=self.chest_pitch_max_rad,
            chest_pitch_gain=self.chest_pitch_gain,
        )
        posture = PostureTaskConfig(
            trunk_posture_cost=self.trunk_posture_cost,
            arm_posture_cost=self.arm_posture_cost,
            posture_gain=self.posture_gain,
        )
        return tracking, weights, safety, posture, SolverConfig(**asdict(self.solver))

    @classmethod
    def from_groups(
        cls,
        *,
        tracking: TrackingConfig | None = None,
        weights: JointWeightConfig | None = None,
        safety: JointSafetyConfig | None = None,
        posture: PostureTaskConfig | None = None,
        solver: SolverConfig | None = None,
    ) -> WholeBodyQpConfig:
        """按语义分组重建平铺配置；未给出的分组取默认对象。

        输入: tracking/weights/safety/posture/solver 为对应分组对象，全部关键字传入。
        输出: 新的 `WholeBodyQpConfig`；`base_xy_weight == joint_weight` 时折叠为 `None`，否则保留独立覆盖值。
        失败行为: 任一分层权重非有限或非正时抛 `ValueError`。
        """
        tracking = TrackingConfig() if tracking is None else tracking
        weights = JointWeightConfig() if weights is None else weights
        safety = JointSafetyConfig() if safety is None else safety
        posture = PostureTaskConfig() if posture is None else posture
        solver = SolverConfig() if solver is None else solver
        layered = {
            'base_xy_weight': weights.base_xy_weight,
            'joint_weight': weights.joint_weight,
            'waist_weight': weights.waist_weight,
            'trunk_yaw_weight': weights.trunk_yaw_weight,
            'arm_proximal_weight': weights.arm_proximal_weight,
            'arm_wrist_weight': weights.arm_wrist_weight,
        }
        for name, value in layered.items():
            if value is None:
                continue
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f'{name} must be finite and positive, got {value!r}')
        base_xy_weight = None if weights.base_xy_weight == weights.joint_weight else weights.base_xy_weight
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
            base_xy_weight=base_xy_weight,
            trunk_yaw_weight=weights.trunk_yaw_weight,
            arm_proximal_weight=weights.arm_proximal_weight,
            arm_wrist_weight=weights.arm_wrist_weight,
            manipulability_weight=tracking.manipulability_weight,
            cap_base_linear=safety.cap_base_linear,
            cap_base_yaw=safety.cap_base_yaw,
            cap_joint_revolute=safety.cap_joint_revolute,
            cap_joint_prismatic=safety.cap_joint_prismatic,
            ps=safety.limit_damper_security_rad,
            pi=safety.limit_damper_influence_rad,
            slack_bound=tracking.slack_bound,
            limit_recovery=safety.limit_recovery,
            elbow_min_bend_rad=safety.elbow_min_bend_rad,
            chest_pitch_min_rad=safety.chest_pitch_min_rad,
            chest_pitch_max_rad=safety.chest_pitch_max_rad,
            chest_pitch_gain=safety.chest_pitch_gain,
            trunk_posture_cost=posture.trunk_posture_cost,
            arm_posture_cost=posture.arm_posture_cost,
            posture_gain=posture.posture_gain,
            lock_base=tracking.lock_base,
            track_left=tracking.track_left,
            track_right=tracking.track_right,
            max_solver_calls=tracking.max_solver_calls,
            solver=solver,
        )

    @classmethod
    def wbcmimic_legacy(cls) -> WholeBodyQpConfig:
        """WBCMimic 第一代基线：OSQP 后端、可操作度项开启（1.0）、其余取默认值。"""
        return cls()

    @classmethod
    def wbcmimic_daqp(cls, *, base_weight_cap: float = 1000.0) -> WholeBodyQpConfig:
        """DAQP 清洁基线：活动集法后端 + 关闭可操作度项。

        输入: base_weight_cap: 底盘三轴乘子上限，默认与 `slack_weight_cap` 一致。
        输出: `SolverConfig(backend="daqp")` 且 `manipulability_weight=0.0` 的配置。
        """
        return cls(
            base_weight_cap=base_weight_cap,
            manipulability_weight=0.0,
            solver=SolverConfig(backend="daqp"),
        )

    @classmethod
    def pink_t11_inspired(cls, *, lock_base: bool = False,
                          base_weight_cap: float = 1000.0) -> WholeBodyQpConfig:
        """Pink T11 风格预设：分层阻尼 + 越限回拉 + 肘部余量 + 舒适姿态回归。

        算法与依据:
          · 分层阻尼把运动代价按“躯干 0.10（偏航 0.015）> 大臂 0.08 > 底盘 0.01 > 手腕 0.002”分级，优先由手腕微调末端。
          · 越限恢复取 `"inward"`，越界关节只能朝可行域内侧回拉，避免直接不可行。
          · 肘部余量 `0.10 rad` 防止手臂伸直锁死。
          · 姿态回归成本 0.003（躯干）/ 0.001（双臂）配合增益 0.3 将构型软约束回参考姿态。
          · 后端使用 DAQP 且关闭可操作度项。
        输入: lock_base: 是否冻结底盘三轴；base_weight_cap: 底盘乘子上限。
        输出: 新的 `WholeBodyQpConfig`。
        """
        return cls(
            y_weight=0.01,
            waist_weight=0.10,
            trunk_yaw_weight=0.015,
            arm_proximal_weight=0.08,
            arm_wrist_weight=0.002,
            manipulability_weight=0.0,
            limit_recovery="inward",
            elbow_min_bend_rad=0.10,
            trunk_posture_cost=0.003,
            arm_posture_cost=0.001,
            posture_gain=0.3,
            base_weight_cap=base_weight_cap,
            lock_base=lock_base,
            solver=SolverConfig(backend="daqp"),
        )


def resolve_qp_preset(name: str) -> WholeBodyQpConfig:
    """按预设名构造速度 QP 配置。

    输入: name: 预设名，支持 `legacy` / `daqp` / `pink_t11`（忽略大小写、`-` 与 `_`）。
    输出: 对应预设的新配置对象。
    失败行为: 未知名称抛 `ValueError`，并列出全部可用预设。
    """
    key = str(name).strip().lower().replace('-', '_')
    presets = {
        'legacy': WholeBodyQpConfig.wbcmimic_legacy,
        'wbcmimic_legacy': WholeBodyQpConfig.wbcmimic_legacy,
        'daqp': WholeBodyQpConfig.wbcmimic_daqp,
        'wbcmimic_daqp': WholeBodyQpConfig.wbcmimic_daqp,
        'pink_t11': WholeBodyQpConfig.pink_t11_inspired,
        'pink_t11_inspired': WholeBodyQpConfig.pink_t11_inspired,
    }
    if key not in presets:
        available = sorted(set(presets) - {'wbcmimic_legacy', 'wbcmimic_daqp', 'pink_t11_inspired'})
        raise ValueError(f"Unknown QP preset {name!r}; available: {available}")
    return presets[key]()


def validate_strategy_config(cfg: WholeBodyQpConfig) -> None:
    """校验策略相关配置字段的取值，避免非法开关静默生效。

    输入: cfg: 待校验配置。
    失败行为: 限位恢复策略非法、肘部角/姿态成本为负或非有限、姿态增益或分层权重非正时抛 `ValueError`。
    """
    if str(cfg.limit_recovery) not in ("strict", "inward"):
        raise ValueError(f'limit_recovery must be "strict" or "inward", got {cfg.limit_recovery!r}')
    for name in ("elbow_min_bend_rad", "trunk_posture_cost", "arm_posture_cost"):
        value = float(getattr(cfg, name))
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f'{name} must be finite and non-negative, got {value!r}')
    if not np.isfinite(float(cfg.posture_gain)) or float(cfg.posture_gain) <= 0.0:
        raise ValueError(f'posture_gain must be finite and positive, got {cfg.posture_gain!r}')
    if not np.isfinite(float(cfg.chest_pitch_gain)) or float(cfg.chest_pitch_gain) <= 0.0:
        raise ValueError(f'chest_pitch_gain must be finite and positive, got {cfg.chest_pitch_gain!r}')
    for name in ("chest_pitch_min_rad", "chest_pitch_max_rad"):
        value = getattr(cfg, name)
        if value is not None and not np.isfinite(float(value)):
            raise ValueError(f'{name} must be finite or None, got {value!r}')
    if (cfg.chest_pitch_min_rad is not None
            and cfg.chest_pitch_max_rad is not None
            and float(cfg.chest_pitch_min_rad) > float(cfg.chest_pitch_max_rad)):
        raise ValueError(
            f'chest_pitch_min_rad ({cfg.chest_pitch_min_rad}) must be <= '
            f'chest_pitch_max_rad ({cfg.chest_pitch_max_rad})'
        )
    for name in ("y_weight", "waist_weight", "base_xy_weight", "trunk_yaw_weight",
                 "arm_proximal_weight", "arm_wrist_weight"):
        value = getattr(cfg, name)
        if value is None:
            continue
        if not np.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f'{name} must be finite and positive, got {value!r}')


#: 顶层覆盖项的兼容别名：历史名 → `WholeBodyQpConfig` 正式字段名。
QP_OVERRIDE_ALIASES: dict[str, str] = {"base_yaw_multiplier": "yaw_extra_weight"}

#: 顶层覆盖项允许出现的键名集合：正式字段名 ∪ 兼容别名。
QP_OVERRIDE_FIELD_NAMES: frozenset[str] = frozenset(
    {item.name for item in fields(WholeBodyQpConfig)} | set(QP_OVERRIDE_ALIASES)
)


def normalize_qp_override_keys(overrides: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """把顶层覆盖项的兼容别名规整为正式字段名。

    算法与依据:
      · 只做键名到正式名的映射（如 `base_yaw_multiplier` → `yaw_extra_weight`），值不变，便于 YAML 沿用历史写法。
      · 同一字段同时以别名与正式名给出时无法判断优先级，直接报错而不是默默覆盖。
    输入: overrides: 覆盖映射或 `None`。
    输出: 键名已规整的新字典；入参为 `None` 时返回 `None`。
    失败行为: 入参非映射或同一字段重复给出时抛 `ValueError`。
    """
    if overrides is None:
        return None
    if not isinstance(overrides, Mapping):
        raise ValueError(f"QP overrides must be a mapping, got {type(overrides).__name__}")
    normalized: dict[str, Any] = {}
    for key, value in overrides.items():
        name = str(key)
        canonical = QP_OVERRIDE_ALIASES.get(name, name)
        if canonical in normalized:
            raise ValueError(
                f"QP overrides 同时给出 {canonical!r} 与其别名 {name!r}，请只保留一个")
        normalized[canonical] = value
    return normalized


def validate_qp_override_keys(
    overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """归一化兼容别名并校验顶层白名单，返回键名为正式字段名的覆盖映射。

    算法与依据:
      · 别名归一化复用 `normalize_qp_override_keys`（同一字段以别名与正式名重复给出时报错）。
      · 顶层键严格限定在 `QP_OVERRIDE_FIELD_NAMES`；`solver` 子映射的子键校验由
        `apply_qp_overrides` 负责，因为那里才知道 `SolverConfig` 的形状。
    输入: overrides: 覆盖映射或 `None`。
    输出: 键名为正式字段名的新字典；入参为 `None` 时返回空字典。
    失败行为: 入参非映射、含未知顶层字段或同一字段重复给出时抛 `ValueError`
      （未知键错误文案与 `apply_qp_overrides` 完全一致，YAML 与显式覆盖共用同一条通路）。
    """
    normalized = normalize_qp_override_keys(overrides) or {}
    unknown = sorted(set(normalized) - QP_OVERRIDE_FIELD_NAMES)
    if unknown:
        raise ValueError(f"Unknown WholeBodyQpConfig override keys: {unknown}")
    return normalized


def apply_qp_overrides(
    cfg: WholeBodyQpConfig,
    overrides: Mapping[str, Any] | None,
) -> WholeBodyQpConfig:
    """按白名单把映射中的覆盖项叠加到速度 QP 配置，并校验全部策略字段。

    算法与依据:
      · 顶层键严格限定在 `WholeBodyQpConfig` 既有字段；`solver` 可传 `SolverConfig` 或子映射，其子键严格限定在 `SolverConfig` 既有字段。
      · 别名归一化与顶层白名单由 `validate_qp_override_keys` 统一完成（YAML 与显式覆盖共用同一通路）。
      · 任何未知字段立即抛 `ValueError`，避免 YAML 拼错键名时静默失效。
      · 覆盖后立即调用 `validate_strategy_config` 做数值合法性校验。
    输入: cfg 为基础配置；overrides 为覆盖键值映射或 `None`。
    输出: 新的 `WholeBodyQpConfig`（原配置不被原地修改）。
    失败行为: `overrides` 非映射、包含未知字段、同一字段同时以别名与正式名给出、或覆盖后字段数值非法时抛 `ValueError`。
    """
    if overrides is None:
        return replace(cfg, solver=SolverConfig(**asdict(cfg.solver)))
    overrides = validate_qp_override_keys(overrides)
    valid_solver = {item.name for item in fields(SolverConfig)}
    updates: dict[str, Any] = {}
    solver_cfg = SolverConfig(**asdict(cfg.solver))
    for key, value in overrides.items():
        if key == "solver":
            if isinstance(value, SolverConfig):
                solver_cfg = SolverConfig(**asdict(value))
            elif isinstance(value, Mapping):
                unknown_solver = sorted(set(value) - valid_solver)
                if unknown_solver:
                    raise ValueError(f"Unknown SolverConfig override keys: {unknown_solver}")
                solver_updates = {**asdict(solver_cfg), **dict(value)}
                solver_cfg = SolverConfig(**solver_updates)
            else:
                raise ValueError(f"solver override must be mapping or SolverConfig, got {type(value).__name__}")
            continue
        updates[key] = value
    updated = replace(cfg, solver=solver_cfg, **updates)
    validate_strategy_config(updated)
    return updated
