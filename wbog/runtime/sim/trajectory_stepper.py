"""通用速度伺服轨迹执行器：逐帧目标跟踪、门控伺服与产物落盘。

本模块把原先写在任务层的 ``run_controller_trajectory`` 执行内核抽到通用层：
``ExecutionConfig`` 集中声明执行/伺服/避障开关，``TrajectoryStepper`` 持有整条轨迹的
运行状态（执行步数、失败信息、抓取边沿、缓冲与门控统计）并按帧推进。

不导入任何 ``wbog.tasks`` 模块，也不在导入期依赖 omnigibson：机器人、场景与求解器都由
调用方以对象形式传入，因此可用假对象脱离仿真做离线单测。QP 配置包由调用方装配好后传入
（任务层可继续沿用自己含历史默认值的构造逻辑），本模块只消费不推断。
"""
from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from wbog.core.control.qp_config import VELOCITY_DIM
from wbog.core.control.whole_body_velocity_qp import solve_whole_body_velocity
from wbog.core.geometry.end_effector_targets import (
    base_local_hold_reference,
    project_base_local,
)
from wbog.core.geometry.planar_clearance import build_base_obstacle_inequalities
from wbog.core.geometry.rigid_transforms import end_effector_error, pose_to_matrix_xyzw
from wbog.core.geometry.spatial_clearance import build_spatial_clearance_inequalities
from wbog.data.config.qp_config_loader import (
    QpConfigBundle,
    build_qp_bundle,
    qp_bundle_snapshot,
)
from wbog.data.media.rgb_video_export import AsyncFrameSink, save_camera_frames_async
from wbog.runtime.robots.r1pro_action_mapping import map_body_velocity_to_environment_action
from wbog.runtime.robots.r1pro_kinematics import (
    Q21_NAMES,
    default_guard_spheres,
    resolve_guard_spheres,
)
from wbog.runtime.robots.r1pro_state import capture_robot_state
from wbog.runtime.sim.scene_probe import (
    extract_planar_obstacles,
    extract_spatial_obstacles,
    link_object_map,
    sample_body_contacts,
)
from wbog.runtime.sim.trajectory_source import (
    ARMS,
    GraspEdgeTracker,
    arm_targets,
    gate_steps_for,
    to_numpy,
)

DEFAULT_POSITION_TOL_M = 0.02
"""活动臂伺服收敛的位置容差（米），与旧任务层常量一致。"""

DEFAULT_ROTATION_TOL_RAD = 0.03
"""活动臂伺服收敛的转角容差（弧度），与旧任务层常量一致。"""

_WAIST_COLS = (3, 4, 5, 6)
_ARM_COLS = {"left": tuple(range(7, 14)), "right": tuple(range(14, 21))}

_CONTACT_FLAGS = (
    "contact_robot_box",
    "contact_robot_object",
    "contact_object_box",
    "contact_probe_available",
)


class BaseVelocitySmoother:
    """两级 S 曲线底盘速度平滑器（各向同性加减速限幅 + 转角圆滑低通）。

    算法与依据:
      · 一级梯形限幅分别约束 2D 线速度增量（``accel`` / ``decel``，按向量范数各向同性限幅）
        与偏航角速度增量（``turn_accel`` / ``turn_decel``），消除 R1Pro 高重心全向底盘在
        低底盘权重下的 1G 阶跃加减速启停与共振翻覆；
      · 二级一阶低通（``tau_s``）对梯形输出做凸组合圆角平滑，零超调并在收敛后贴合稳态速度；
      · 任一上限设为 ``None`` 时该轴直通，不强加额外约束。
    输入: accel/decel（m/s²）、turn_accel/turn_decel（rad/s²）、tau_s（s）。
    输出: ``step(desired, dt)`` 返回平滑后的 3 维底盘速度 ``(vx, vy, wz)``。
    失败行为: 负上限或负 ``tau_s`` 在构造期抛 ``ValueError``。
    """

    def __init__(
        self,
        *,
        accel_mps2: float | None = 0.36,
        decel_mps2: float | None = None,
        yaw_accel_rps2: float | None = 0.70,
        yaw_decel_rps2: float | None = None,
        tau_s: float = 0.08,
    ) -> None:
        if accel_mps2 is not None and float(accel_mps2) <= 0.0:
            raise ValueError(f"accel_mps2 需为正数或 None，收到 {accel_mps2}")
        if decel_mps2 is not None and float(decel_mps2) <= 0.0:
            raise ValueError(f"decel_mps2 需为正数或 None，收到 {decel_mps2}")
        if yaw_accel_rps2 is not None and float(yaw_accel_rps2) <= 0.0:
            raise ValueError(f"yaw_accel_rps2 需为正数或 None，收到 {yaw_accel_rps2}")
        if yaw_decel_rps2 is not None and float(yaw_decel_rps2) <= 0.0:
            raise ValueError(f"yaw_decel_rps2 需为正数或 None，收到 {yaw_decel_rps2}")
        if float(tau_s) < 0.0:
            raise ValueError(f"tau_s 需为非负数，收到 {tau_s}")
        self.accel = None if accel_mps2 is None else float(accel_mps2)
        self.decel = (
            None if self.accel is None
            else (1.25 * self.accel if decel_mps2 is None else float(decel_mps2))
        )
        self.yaw_accel = None if yaw_accel_rps2 is None else float(yaw_accel_rps2)
        self.yaw_decel = (
            None if self.yaw_accel is None
            else (1.25 * self.yaw_accel if yaw_decel_rps2 is None else float(yaw_decel_rps2))
        )
        self.tau_s = float(tau_s)
        self.trap = [0.0, 0.0, 0.0]
        self.out = [0.0, 0.0, 0.0]

    def reset(self) -> None:
        """清空平滑器内部梯形与输出状态。"""
        self.trap = [0.0, 0.0, 0.0]
        self.out = [0.0, 0.0, 0.0]

    def clamp_planar(self, velocity_xy: Sequence[float]) -> None:
        """把平滑器内部平面速度状态对齐到已投影速度，避免下一步积分饱和。"""
        self.trap[0] = float(velocity_xy[0])
        self.trap[1] = float(velocity_xy[1])
        self.out[0] = float(velocity_xy[0])
        self.out[1] = float(velocity_xy[1])

    def step(self, desired: Sequence[float], dt: float) -> tuple[float, float, float]:
        """推进单步平滑，返回 ``(vx, vy, wz)``。"""
        step_dt = max(0.0, min(float(dt), 0.1))
        if step_dt <= 0.0:
            return (self.out[0], self.out[1], self.out[2])
        dx, dy, dw = float(desired[0]), float(desired[1]), float(desired[2])
        tx, ty, tw = self.trap
        if self.accel is None:
            tx, ty = dx, dy
        else:
            cur_lin = math.hypot(tx, ty)
            des_lin = math.hypot(dx, dy)
            braking_lin = (des_lin < cur_lin - 1e-9) or ((tx * dx + ty * dy) < -1e-9)
            lim_lin = (self.decel if braking_lin else self.accel) * step_dt
            ex, ey = dx - tx, dy - ty
            err_lin = math.hypot(ex, ey)
            if err_lin <= lim_lin:
                tx, ty = dx, dy
            else:
                scale = lim_lin / err_lin
                tx += ex * scale
                ty += ey * scale
        if self.yaw_accel is None:
            tw = dw
        else:
            braking_w = (abs(dw) < abs(tw) - 1e-9) or ((tw * dw) < -1e-9)
            lim_w = (self.yaw_decel if braking_w else self.yaw_accel) * step_dt
            ew = dw - tw
            if abs(ew) <= lim_w:
                tw = dw
            else:
                tw += math.copysign(lim_w, ew)
        self.trap = [tx, ty, tw]
        alpha = 1.0 if self.tau_s <= 1e-6 else (1.0 - math.exp(-step_dt / self.tau_s))
        des = (dx, dy, dw)
        for idx in range(3):
            val = self.out[idx] + alpha * (self.trap[idx] - self.out[idx])
            if abs(self.trap[idx] - des[idx]) < 1e-9 and abs(val - des[idx]) < 1e-3:
                val = des[idx]
            self.out[idx] = val
        return (self.out[0], self.out[1], self.out[2])


def project_base_velocity_onto_halfspaces(velocity_xy: Sequence[float],
                                          matrix: np.ndarray,
                                          lows: np.ndarray,
                                          highs: np.ndarray,
                                          *,
                                          iterations: int = 4) -> tuple[np.ndarray, float]:
    """把底盘平面速度正交投影回本步激活的障碍半空间交集。

    算法与依据:
      · 底盘障碍行形如 ``lows <= A @ u <= highs``，且 ``A`` 只有前两列（底盘局部 ``vx/vy``）非零；
        平滑器跑在 QP 之后，其减速惯性会让已满足约束的速度继续朝障碍滑行 1～2 cm/步，
        所以对平滑后的平面速度再做一次循环正交投影（每次沿违反行的法向修正，2～4 轮可处理
        双障碍转角），把速度严格拉回可行域；
      · 只在确实违反时返回非零 violation，调用方据此回写平滑器状态，防止下一步积分饱和；
      · 投影只沿行法向，切向分量不被改动，平滑带来的速度连续性得以保留。
    输入:
      · velocity_xy: 待投影的底盘平面速度 2 维。
      · matrix/lows/highs: ``build_base_obstacle_inequalities`` 的返回行（允许含全零列）。
      · iterations: 循环投影轮数。
    输出: ``(projected_xy, max_violation)``；无约束或无违反时原样返回且 violation 为 0。
    失败行为: 形状不一致时由 numpy 广播抛错，不做静默降级。
    """
    velocity = np.asarray(velocity_xy, dtype=np.float64).reshape(-1)[:2].copy()
    rows = np.atleast_2d(np.asarray(matrix, dtype=np.float64))
    if rows.size == 0 or rows.shape[0] == 0:
        return velocity, 0.0
    rows = rows[:, :2]
    lower = np.asarray(lows, dtype=np.float64).reshape(-1)
    upper = np.asarray(highs, dtype=np.float64).reshape(-1)
    norms2 = np.einsum("ij,ij->i", rows, rows)
    keep = norms2 > 1e-12
    if not np.any(keep):
        return velocity, 0.0
    rows, lower, upper, norms2 = rows[keep], lower[keep], upper[keep], norms2[keep]
    aligned = rows @ velocity
    violation = float(np.max(np.maximum(aligned - upper, lower - aligned)))
    if violation <= 1e-12:
        return velocity, 0.0
    for _ in range(max(1, int(iterations))):
        for row, low, high, norm2 in zip(rows, lower, upper, norms2):
            along = float(row @ velocity)
            if along > high:
                velocity -= row * ((along - high) / norm2)
            elif along < low:
                velocity += row * ((low - along) / norm2)
    return velocity, violation


def _require_finite_number(
    name: str,
    value: Any,
    *,
    positive: bool = False,
) -> float:
    """校验配置标量为有限非负数，``positive=True`` 时要求严格大于 0。

    分条:
      · 拒绝 bool 与非实数类型，避免把开关注入数值字段。
      · ``positive=False`` 时要求 ``>= 0``，拦截负容差、负增益与负平滑时间常数。
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} 必须是有限数值，实际 {value!r}")
    number = float(value)
    if not math.isfinite(number) or (positive and number <= 0.0) or (not positive and number < 0.0):
        requirement = "有限且 > 0" if positive else "有限且 >= 0"
        raise ValueError(f"{name} 必须{requirement}，实际 {value!r}")
    return number


def _require_nonnegative_int(name: str, value: Any) -> int:
    """校验步数/索引字段为非负整数。"""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} 必须是非负整数，实际 {value!r}")
    number = int(value)
    if number < 0:
        raise ValueError(f"{name} 必须 >= 0，实际 {value!r}")
    return number


@dataclass
class ExecutionConfig:
    """一次轨迹执行的开关集合；默认值与旧 ``run_controller_trajectory`` 逐项一致。

    输入: 各字段可在构造时覆盖；``qp_bundle`` 为可选已装配配置包（本类不构建）。
    输出: 不可变语义的普通数据容器（可直接 ``dataclasses.replace`` 派生变体）。
    失败行为: 构造阶段即校验活动臂名、步数/索引与数值字段；非法值直接 ``ValueError``。
    """

    control_dt: float = 1.0 / 30.0
    wait_steps: int = 500
    start_index: int = 0
    save_all_frames: bool = False
    record_sim_states: bool = False
    approach_replay: bool = False
    active_arm: str = "right"
    decouple_idle_arm: bool = False
    idle_arm_reference: Mapping[str, Any] | None = None
    base_obstacles: Sequence[Any] | None = None
    base_radius_m: float = 0.40
    base_obstacle_margin_m: float = 0.03
    base_obstacle_influence_m: float = 0.25
    base_obstacle_gain: float = 3.0
    arm_obstacles: Sequence[Any] | None = None
    arm_guard_spheres: Sequence[Mapping[str, Any]] | None = None
    arm_obstacle_influence_m: float = 0.12
    arm_obstacle_gain: float = 1.0
    arm_obstacle_exempt: Mapping[str, Sequence[str]] | None = None
    posture_reference: Sequence[float] | np.ndarray | None = None
    gate_steps: Sequence[int] = ()
    gate_wait_steps: int = 0
    position_tol_m: float = DEFAULT_POSITION_TOL_M
    rotation_tol_rad: float = DEFAULT_ROTATION_TOL_RAD
    base_accel_limit_mps2: float | None = None
    base_decel_limit_mps2: float | None = None
    base_yaw_accel_limit_rps2: float | None = None
    base_yaw_decel_limit_rps2: float | None = None
    base_smooth_tau_s: float = 0.0
    max_base_tilt_abort_deg: float | None = None
    abort_if_ungrasped_after_steps: int | None = None
    qp_bundle: QpConfigBundle | None = None

    def __post_init__(self) -> None:
        """在构造阶段收口配置错误，避免拼错臂名或负半径静默跑完整条轨迹。

        分条:
          · 活动臂只接受 ``left`` / ``right`` / ``both``，并统一回写规范小写值。
          · 步数、索引与非负量在入口校验；半径、影响范围、时间步与限速必须严格为正。
          · ``arm_obstacle_exempt`` 只接受物体名到非空球体名序列的静态映射，拒绝旧窗口字典。
          · ``posture_reference`` 非 ``None`` 时必须是一维 21 维有限向量；默认 ``None`` 沿用首帧实测。
          · 可选限速/倾角上限仅在显式给值时校验，``None`` 仍表示不启用。
        """
        mode = str(self.active_arm).strip().lower()
        if mode not in {"left", "right", "both"}:
            raise ValueError("active_arm 只能是 left/right/both，实际 "
                             f"{self.active_arm!r}")
        self.active_arm = mode

        self.control_dt = _require_finite_number(
            "control_dt", self.control_dt, positive=True)
        self.wait_steps = _require_nonnegative_int("wait_steps", self.wait_steps)
        self.start_index = _require_nonnegative_int("start_index", self.start_index)
        self.gate_wait_steps = _require_nonnegative_int(
            "gate_wait_steps", self.gate_wait_steps)

        for name in ("base_radius_m", "base_obstacle_influence_m",
                     "arm_obstacle_influence_m"):
            setattr(self, name, _require_finite_number(name, getattr(self, name),
                                                        positive=True))
        for name in ("base_obstacle_margin_m", "base_obstacle_gain",
                     "arm_obstacle_gain", "position_tol_m", "rotation_tol_rad",
                     "base_smooth_tau_s"):
            setattr(self, name, _require_finite_number(name, getattr(self, name)))
        if self.abort_if_ungrasped_after_steps is not None:
            self.abort_if_ungrasped_after_steps = _require_nonnegative_int(
                "abort_if_ungrasped_after_steps", self.abort_if_ungrasped_after_steps)
        for name in ("base_accel_limit_mps2", "base_decel_limit_mps2",
                     "base_yaw_accel_limit_rps2", "base_yaw_decel_limit_rps2",
                     "max_base_tilt_abort_deg"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, _require_finite_number(name, value, positive=True))

        if self.arm_obstacle_exempt is not None:
            if not isinstance(self.arm_obstacle_exempt, Mapping):
                raise ValueError(
                    "arm_obstacle_exempt 必须是物体名到球体名序列的映射")
            checked: dict[str, tuple[str, ...]] = {}
            for name, spheres in self.arm_obstacle_exempt.items():
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(
                        f"arm_obstacle_exempt 的物体名必须是非空字符串，实际 {name!r}")
                if (isinstance(spheres, (str, bytes, bytearray, Mapping))
                        or not isinstance(spheres, Collection)):
                    raise ValueError(
                        f"arm_obstacle_exempt[{name!r}] 必须是球体名序列，实际 {spheres!r}")
                names = tuple(spheres)
                if not names:
                    raise ValueError(
                        f"arm_obstacle_exempt[{name!r}] 不能为空，避免关闭该物体全部球体保护")
                if any(not isinstance(item, str) or not item.strip() for item in names):
                    raise ValueError(
                        f"arm_obstacle_exempt[{name!r}] 的球体名必须是非空字符串")
                checked[name] = tuple(str(item).strip() for item in names)
            self.arm_obstacle_exempt = checked

        if self.posture_reference is not None:
            reference = np.asarray(self.posture_reference, dtype=float)
            if reference.ndim != 1 or reference.shape[0] != VELOCITY_DIM:
                raise ValueError(
                    f"posture_reference 必须是长度 {VELOCITY_DIM} 的一维向量，实际形状 {reference.shape}")
            if not np.all(np.isfinite(reference)):
                raise ValueError("posture_reference 必须全部为有限数值")
            self.posture_reference = reference.astype(np.float64, copy=True)

    @property
    def active_indices(self) -> tuple[int, ...]:
        """活动臂在 ``ARMS`` 中的列号元组：左 ``(0,)``、右 ``(1,)``、双臂 ``(0, 1)``。"""
        if self.active_arm == "both":
            return (0, 1)
        if self.active_arm == "left":
            return (0,)
        return (1,)

    @property
    def active_index(self) -> int:
        """兼容单臂调用方的活动臂主列号：左 0，其余（右/双臂）返回 1。"""
        return 0 if self.active_arm == "left" else 1


def build_safe_stack_execution_config(
    env: Any,
    runtime: Any,
    source: Any,
    *,
    qp_bundle: Any,
    active_arm: str = "right",
    planar_exclude: Sequence[str] = (),
    spatial_exclude: Sequence[str] = (),
    active_arm_exempt_names: Sequence[str] = (),
    save_all_frames: bool = False,
    record_sim_states: bool = False,
    gate_wait_steps: int = 30,
    base_radius_m: float = 0.4,
    base_obstacle_margin_m: float = 0.03,
    planar_height_band_m: Sequence[float] | None = None,
    base_accel_limit_mps2: float | None = None,
    base_decel_limit_mps2: float | None = None,
    base_yaw_accel_limit_rps2: float | None = None,
    base_yaw_decel_limit_rps2: float | None = None,
    base_smooth_tau_s: float = 0.0,
    max_base_tilt_abort_deg: float | None = None,
    abort_if_ungrasped_after_steps: int | None = None,
    posture_reference: Sequence[float] | np.ndarray | None = None,
    qp_config_label: str | None = None,
    min_top_z_m: float | None = 0.05,
) -> tuple[ExecutionConfig, dict[str, Any]]:
    """按实测安全栈口径装配执行配置与避障几何（任务层只传实体名与配置包）。

    收口旧任务层两份逐字重复的硬编码：底盘/手臂避障权重与影响半径、豁免窗、门控等待步
    都固定在本函数内，任务层无法隐式改默认值。活动臂自身的避障球体全窗豁免三个指定物体，
    避免手臂贴靠台面/橱柜/搁架时被自己的球体判成碰。

    输入:
      · env/runtime/source: 已就绪会话、机器人运行时与已解码源路径（取门控帧）。
      · qp_bundle: 调用方装配好的 QP 配置包（本函数不构建，也不推断）。
      · active_arm: 活动臂名，同时决定豁免球体的前缀。
      · planar_exclude/spatial_exclude: 不参与底盘层/手臂层避障的操作对象名。
      · active_arm_exempt_names: 对活动臂球体静态豁免的实体名。
      · posture_reference: 可选 21 维参考构型；``None`` 仍取第 1 步实测 ``q21``。
      · save_all_frames: 是否逐帧存图；record_sim_states: 是否逐帧落序列化仿真状态；
        gate_wait_steps: 门控等待步。
      · qp_config_label: 仅用于汇总字段回写（不参与装配）。
      · min_top_z_m: 丢弃顶面低于该高度的 3D 盒子（纯地面碰撞块）。
    输出: ``(ExecutionConfig, 障碍摘要)``；摘要含障碍计数、球体与豁免表、门控帧与配置名。
    失败行为: 障碍提取失败或球体规格缺字段时异常原样抛出。
    """
    robot = env.scene.robots[0]
    planar_kwargs: dict[str, Any] = {
        "robot": robot,
        "exclude_names": tuple(planar_exclude),
    }
    if planar_height_band_m is not None:
        planar_kwargs["height_band_m"] = tuple(float(v) for v in planar_height_band_m)
    planar = extract_planar_obstacles(env, **planar_kwargs)
    spatial = extract_spatial_obstacles(
        env, robot=robot, exclude_names=tuple(spatial_exclude),
        fixed_only=False, min_top_z_m=min_top_z_m)
    spheres, skipped = resolve_guard_spheres(
        runtime.kinematic_model, default_guard_spheres(), radius_scale=1.0)
    arm_mode = str(active_arm).strip().lower()
    if arm_mode == "both":
        active_spheres = tuple(str(spec["name"]) for spec in spheres)
        decouple = False
    else:
        arm_prefix = f"{arm_mode}_"
        active_spheres = tuple(
            str(spec["name"]) for spec in spheres if str(spec["name"]).startswith(arm_prefix))
        decouple = True
    exempt = {
        name: active_spheres
        for name in tuple(active_arm_exempt_names)
        if name and active_spheres
    }
    config = ExecutionConfig(
        wait_steps=0,
        approach_replay=True,
        active_arm=str(active_arm),
        decouple_idle_arm=decouple,
        save_all_frames=bool(save_all_frames),
        record_sim_states=bool(record_sim_states),
        base_obstacles=planar["obstacles"],
        base_radius_m=float(base_radius_m),
        base_obstacle_margin_m=float(base_obstacle_margin_m),
        base_obstacle_influence_m=0.25,
        base_obstacle_gain=3.0,
        arm_obstacles=spatial["obstacles"],
        arm_guard_spheres=spheres,
        arm_obstacle_influence_m=0.12,
        arm_obstacle_gain=1.0,
        arm_obstacle_exempt=exempt,
        gate_steps=gate_steps_for(source),
        gate_wait_steps=int(gate_wait_steps),
        base_accel_limit_mps2=base_accel_limit_mps2,
        base_decel_limit_mps2=base_decel_limit_mps2,
        base_yaw_accel_limit_rps2=base_yaw_accel_limit_rps2,
        base_yaw_decel_limit_rps2=base_yaw_decel_limit_rps2,
        base_smooth_tau_s=float(base_smooth_tau_s),
        max_base_tilt_abort_deg=max_base_tilt_abort_deg,
        abort_if_ungrasped_after_steps=abort_if_ungrasped_after_steps,
        posture_reference=posture_reference,
        qp_bundle=qp_bundle,
    )
    summary = {
        "planar_count": len(planar["obstacles"]),
        "planar_height_band_m": list(planar["height_band_m"]),
        "spatial_count": len(spatial["obstacles"]),
        "spheres": [str(spec["name"]) for spec in spheres],
        "skipped_links": sorted(set(skipped)),
        "exempt": {name: list(spheres) for name, spheres in exempt.items()},
        "gate_steps": list(config.gate_steps),
        "record_sim_states": bool(config.record_sim_states),
        "qp_config": qp_config_label,
    }
    return config, summary


def _joint_block_summary(q: np.ndarray, cols: tuple[int, ...]) -> dict[str, dict[str, float]]:
    """对一组列统计关节角：start/min/max/峰峰值/相对起点的最大绝对偏移。"""
    block = q[:, list(cols)]
    out: dict[str, dict[str, float]] = {}
    for j, col in enumerate(cols):
        series = block[:, j]
        start = float(series[0])
        out[Q21_NAMES[col]] = {
            "start": start,
            "min": float(series.min()),
            "max": float(series.max()),
            "peak_to_peak": float(series.max() - series.min()),
            "max_abs_from_start": float(np.abs(series - start).max()),
        }
    return out


def _peak_to_peak(q: np.ndarray, cols: tuple[int, ...]) -> float:
    """返回各关节列峰峰值之和（每列先各自求最大值减最小值，再逐列累加）。

    逐列求和而非跨列取全局极差：全局极差会被“某个关节恰好覆盖整组最大/最小角”放大，
    使 ``wrist_share`` 失真。输入 ``q`` 为 (T, 21) 关节角，``cols`` 为列号；列集合为空返回 0.0。
    """
    if not cols:
        return 0.0
    block = q[:, list(cols)]
    return float(np.sum(block.max(axis=0) - block.min(axis=0)))


def write_sim_states_artifacts(
    run_dir: str,
    states: Sequence[np.ndarray],
    actions: Any,
    q21: Any,
    source_index: Any,
) -> str | None:
    """把逐帧序列化仿真状态落盘成 ``sim_states.npz``（离线分视角重渲染的唯一输入）。

    算法与依据:
      · 序列化状态是**变长**的一维 float32 向量（录制里 1930/1949 两种维度都出现过），
        因此按本轮最大长度右侧补零成一个二维数组，真实长度另存 ``state_size``；
      · 逐帧动作与关节角一并落盘，导出端无需再回读 ``trajectory.npz``/``posture.npz``；
      · 零帧时不写文件，避免把空数组当成「已渲染完毕」的合法输入。
    输入:
      · run_dir: 本轨输出目录。
      · states: 逐帧序列化状态（一维数组，长度可不同）。
      · actions: ``(T, action_dim)`` 逐帧动文（与状态逐帧对齐）。
      · q21: ``(T, 21)`` 关节角。
      · source_index: ``(T,)`` 源帧号。
    输出: 写出的文件路径；零帧时返回 ``None`` 且不落盘。
    失败行为: 状态不是一维或动作帧数与状态帧数不等时抛 ``ValueError``。
    """
    frames = len(states)
    if frames == 0:
        return None
    sizes = np.asarray([int(np.asarray(item).reshape(-1).size) for item in states], dtype=np.int64)
    width = int(sizes.max())
    padded = np.zeros((frames, width), dtype=np.float32)
    for row, item in enumerate(states):
        vector = np.asarray(item, dtype=np.float32).reshape(-1)
        padded[row, :vector.size] = vector
    action_array = np.asarray(actions, dtype=np.float32)
    if action_array.ndim == 1:
        action_array = action_array.reshape(frames, -1)
    if action_array.shape[0] != frames:
        raise ValueError(
            f"动作帧数 {action_array.shape[0]} 与状态帧数 {frames} 不一致")
    path = os.path.join(run_dir, "sim_states.npz")
    np.savez_compressed(
        path,
        state=padded,
        state_size=sizes,
        action=action_array,
        q21=np.asarray(q21, dtype=np.float64),
        source_index=np.asarray(source_index, dtype=np.int64),
    )
    return path


def write_posture_artifacts(run_dir: str, q21: Any, base_pose: Any, source_index: Any) -> None:
    """逐帧关节角与姿势汇总落盘：``posture.npz``（q21/tilt/source_index）+ ``posture.json``。

    记录腰部（躯干 4 轴）、左右臂（各 7 轴，并拆成大臂 4 轴与手腕 3 轴）与底盘倾角的
    起止/极值/峰峰值，用于客观比较不同 QP 权重下的姿势。执行步为 0 时不写文件。
    """
    q = np.asarray(q21, dtype=np.float64)
    if q.size == 0:
        return
    base = np.asarray(base_pose, dtype=np.float64)
    tilt_deg = np.degrees(np.arccos(np.clip(base[:, 2, 2], -1.0, 1.0)))
    chest_pitch_deg = np.degrees(q[:, 3] + q[:, 4] - q[:, 5])
    groups = {
        "waist": _WAIST_COLS,
        "arm_left": _ARM_COLS["left"],
        "arm_right": _ARM_COLS["right"],
        "arm_left_proximal": _ARM_COLS["left"][:4],
        "arm_left_wrist": _ARM_COLS["left"][4:],
        "arm_right_proximal": _ARM_COLS["right"][:4],
        "arm_right_wrist": _ARM_COLS["right"][4:],
    }
    wrist_share = {}
    for side in ("left", "right"):
        whole = _peak_to_peak(q, _ARM_COLS[side])
        wrist = _peak_to_peak(q, _ARM_COLS[side][4:])
        wrist_share[side] = float(wrist / whole) if whole > 0.0 else 0.0
    min_pitch_step = int(np.argmin(chest_pitch_deg))
    max_pitch_step = int(np.argmax(chest_pitch_deg))
    summary = {
        "steps": int(q.shape[0]),
        "joint_names": list(Q21_NAMES),
        "groups": {
            name: {"indices": list(cols), "joints": _joint_block_summary(q, cols)}
            for name, cols in groups.items()
        },
        "wrist_share": wrist_share,
        "chest_pitch_deg": {
            "start": float(chest_pitch_deg[0]),
            "min": float(chest_pitch_deg[min_pitch_step]),
            "max": float(chest_pitch_deg[max_pitch_step]),
            "end": float(chest_pitch_deg[-1]),
            "min_step": min_pitch_step,
            "max_step": max_pitch_step,
        },
        "base": {
            "tilt_max_deg": float(tilt_deg.max()),
            "tilt_mean_deg": float(tilt_deg.mean()),
            "z_min": float(base[:, 2, 3].min()),
            "z_max": float(base[:, 2, 3].max()),
        },
    }
    np.savez_compressed(
        os.path.join(run_dir, "posture.npz"), q21=q,
        source_index=np.asarray(source_index, dtype=np.int64),
        base_tilt_deg=tilt_deg, chest_pitch_deg=chest_pitch_deg)
    with open(os.path.join(run_dir, "posture.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


class TrajectoryStepper:
    """把一条逐帧目标轨迹推进到底，并落盘 ``trajectory.npz``/``contacts.json``/``posture.*``。

    输入: ``env`` 只用于取场景物体与机器人（可传假对象）；``runtime`` 需提供
    ``read/q21/act/kinematic_model/controller_contract``；``source`` 需提供 ``gripper``、
    可选 ``release_step``；``qp_bundle`` 为已装配的 ``QpConfigBundle``；``config`` 为
    ``ExecutionConfig``；``solve_fn``/``action_fn``/``contact_probe`` 可注入，``frame_sink``
    为帧写入端（缺省用 ``AsyncFrameSink``，可传纯内存假 sink 离线验帧序），
    既方便离线单测，也让任务层保留自己名字下的打桩点。
    输出: ``run_sequence()`` 返回与旧 ``run_controller_trajectory`` 逐项一致的 record 字典。
    失败行为: 求解未 ``SOLVED`` 时早停并把 ``failure``/``failure_message`` 写进 record；
    帧写入线程异常时先 ``flush()`` 再把原异常抛出。
    """

    def __init__(
        self,
        *,
        env: Any,
        runtime: Any,
        source: Any,
        command_targets: np.ndarray,
        run_dir: str,
        object_name: str,
        box_name: str,
        qp_bundle: QpConfigBundle,
        config: ExecutionConfig | None = None,
        cameras: dict[str, Any] | None = None,
        contact_probe: Callable[[], Mapping[str, Any]] | None = None,
        solve_fn: Callable[..., dict[str, Any]] | None = None,
        action_fn: Callable[..., np.ndarray] | None = None,
        frame_fn: Callable[..., list[str]] | None = None,
        frame_sink: Any | None = None,
        step_observer: Callable[[int, Any], None] | None = None,
        state_dumper: Callable[[], np.ndarray] | None = None,
    ) -> None:
        self.config = config or ExecutionConfig()
        by_name = {obj.name: obj for obj in env.scene.objects}
        self.env = env
        self.runtime = runtime
        self.source = source
        self.command_targets = np.asarray(command_targets)
        self.run_dir = run_dir
        self.object_name = object_name
        self.box_name = box_name
        self.bundle = qp_bundle
        self.qp = qp_bundle.config
        self.effective_frozen = qp_bundle.frozen
        self.target_object = by_name[object_name]
        self.support_object = by_name.get(box_name)
        self.robot = env.scene.robots[0]
        raw_grasping_mode = getattr(self.robot, "grasping_mode", None)
        self.grasping_mode = (
            None if raw_grasping_mode is None
            else (str(raw_grasping_mode).strip().lower() or None))
        self.solve_fn = solve_fn or solve_whole_body_velocity
        self.action_fn = action_fn or map_body_velocity_to_environment_action
        self.frame_fn = frame_fn or save_camera_frames_async
        self.count = len(self.command_targets)
        if not 0 <= int(self.config.start_index) < self.count:
            raise ValueError("start_index 越界")
        self.cameras = cameras
        # 每步观测回调（执行步号, runtime.read() 结果）：调用方可据此采集机器人相机，
        # 执行内核不感知采集逻辑；默认 None 时零开销。
        self.step_observer = step_observer
        # 序列化状态取样器：``record_sim_states`` 为真时每步在 ``act`` 之前调用一次。
        # 缺省从 ``runtime.og.sim.dump_state(serialized=True)`` 取；离线单测可注入假函数。
        self.state_dumper = state_dumper
        self.sim_states: list[np.ndarray] = []
        # 帧写入端可整体注入（sink 只需 submit/finish 两个动作）：执行内核不再关心
        # PNG 编码与写盘线程的生命周期，离线测试可用纯内存假 sink 验证帧序。
        if frame_sink is not None:
            self.frame_sink: Any | None = frame_sink
        elif cameras:
            self.frame_sink = AsyncFrameSink(self.frame_fn)
        else:
            self.frame_sink = None
        self.buffers: dict[str, list[Any]] = {
            "targets": [], "measured_eef": [], "object_pose": [], "box_pose": [],
            "base_pose": [], "position_error_m": [], "rotation_error_rad": [],
            "gripper": [], "source_index": [], "q21": [],
            "contact_robot_box": [], "contact_robot_object": [], "contact_object_box": [],
            "contact_probe_available": [],
            "base_obstacle_active": [],
            "arm_obstacle_active": [],
            "action": [],
        }
        self.contact_events: list[dict[str, Any]] = []
        self.capture_errors: list[str] = []
        self.last_saved_step: int | None = None
        self.guard_spheres = [dict(item) for item in (self.config.arm_guard_spheres or [])]
        self.guard_links = sorted({str(item["link"]) for item in self.guard_spheres})
        self.idle_reference: dict[str, np.ndarray] = {
            str(arm): np.asarray(value, dtype=np.float64)
            for arm, value in (self.config.idle_arm_reference or {}).items()
        }
        self.idle_active = bool(self.config.decouple_idle_arm)
        self.gate_set = {int(step) for step in (self.config.gate_steps or ())}
        self.gate_waits: list[dict[str, Any]] = []
        self.exempt_spec: dict[str, tuple[str, ...]] = {
            str(name): tuple(str(item) for item in spheres)
            for name, spheres in (self.config.arm_obstacle_exempt or {}).items()
        }
        self.posture_reference: np.ndarray | None = (
            self.config.posture_reference.copy()
            if self.config.posture_reference is not None else None)
        smoother_on = (
            self.config.base_accel_limit_mps2 is not None
            or self.config.base_yaw_accel_limit_rps2 is not None
            or float(self.config.base_smooth_tau_s) > 0.0
        )
        self.base_smoother: BaseVelocitySmoother | None = (
            BaseVelocitySmoother(
                accel_mps2=self.config.base_accel_limit_mps2,
                decel_mps2=self.config.base_decel_limit_mps2,
                yaw_accel_rps2=self.config.base_yaw_accel_limit_rps2,
                yaw_decel_rps2=self.config.base_yaw_decel_limit_rps2,
                tau_s=self.config.base_smooth_tau_s,
            )
            if smoother_on else None
        )
        self.executed = 0
        self.smoother_projection_steps = 0
        self.smoother_projection_violation = 0.0
        self.failure: str | None = None
        self.failure_message: str | None = None
        self.tracker = GraspEdgeTracker()
        self.first_wait: dict[str, Any] | None = None
        self.pre_release_wait: dict[str, Any] | None = None
        if contact_probe is None:
            mapping = link_object_map(env)

            def _default_probe() -> Mapping[str, Any]:
                """默认探针：复用单次构建的场景 link 映射采样当前步接触对。"""
                return sample_body_contacts(
                    env, self.robot, self.target_object, self.support_object,
                    link_map=mapping)

            self.probe: Callable[[], Mapping[str, Any]] = _default_probe
        else:
            self.probe = contact_probe

    # ------------------------------------------------------------------ 帧写入
    def submit_frame(self, step: int) -> None:
        """按步号去重提交帧，避免末帧在循环收尾时重复入队。"""
        if self.frame_sink is None:
            return
        if self.last_saved_step is not None and step <= self.last_saved_step:
            return
        self.capture_errors.extend(
            self.frame_sink.submit(self.run_dir, step, self.cameras))
        self.last_saved_step = step

    # ------------------------------------------------------------------ 目标处理
    def hold_idle_arms(self, state: Any, goals: dict[str, np.ndarray],
                       reading: Any = None) -> dict[str, np.ndarray]:
        """把闲置臂目标换到底盘局部系保持位姿（按当前实测底盘位姿实时投影）。

        首帧参考取当前 reading 的实测闲置末端位姿（不依赖上一帧缓冲，否则第 0 步会漏锁、
        开局把闲置手甩出一米多）；之后每步投影，所以底盘大位移时闲置手随车体走。
        """
        arm_mode = str(self.config.active_arm).strip().lower()
        if arm_mode == "both":
            return goals
        for arm in list(goals):
            if arm == arm_mode:
                continue
            if arm not in self.idle_reference:
                measured = None
                if reading is not None:
                    eef = reading.get("eef") if hasattr(reading, "get") else None
                    if eef is not None and arm in eef:
                        measured = np.asarray(eef[arm], dtype=np.float64)
                if measured is None:
                    buffered = self.buffers["measured_eef"]
                    if not buffered:
                        continue
                    measured = buffered[-1][0 if arm == "left" else 1]
                self.idle_reference[arm] = base_local_hold_reference(
                    state.base_pose_world, measured)
            goals[arm] = project_base_local(self.idle_reference[arm], state.base_pose_world)
        return goals

    def exempt_mask(self, names: Sequence[str], boxes: Sequence[Any]) -> np.ndarray | None:
        """构造 (球体, 障碍) 静态豁免掩码，只豁免指定球体，其它球体始终受保护。"""
        if not self.exempt_spec:
            return None
        mask = np.zeros((len(names), len(boxes)), dtype=bool)
        for col, item in enumerate(boxes):
            spheres = self.exempt_spec.get(str(item.name), ())
            for row, sphere_name in enumerate(names):
                if sphere_name in spheres:
                    mask[row, col] = True
        return mask if mask.any() else None

    def guard_inequalities(self, state: Any, q21: np.ndarray) -> tuple[Any, int]:
        """构造当前步的球体避障不等式；无激活对时返回 ``(None, 0)``。"""
        if not self.guard_spheres or not self.config.arm_obstacles:
            return None, 0
        boxes = list(self.config.arm_obstacles)
        if not boxes:
            return None, 0
        poses = self.runtime.kinematic_model.compute_link_poses_world(
            state.base_pose_world, q21, self.guard_links)
        jacobians = self.runtime.kinematic_model.compute_link_linear_jacobians_world(
            state.base_pose_world, q21, self.guard_links)
        centers = []
        jacs = []
        radii = []
        names = []
        for spec in self.guard_spheres:
            link = str(spec["link"])
            offset = np.asarray(spec.get("offset", (0.0, 0.0, 0.0)),
                                dtype=np.float64).reshape(-1)[:3]
            pose = poses[link]
            centers.append(pose[:3, :3] @ offset + pose[:3, 3])
            jacs.append(jacobians[link])
            radii.append(float(spec.get("radius", 0.04)))
            names.append(str(spec.get("name", link)))
        matrix, lows, highs, _debug = build_spatial_clearance_inequalities(
            np.asarray(centers, dtype=np.float64), jacs, boxes, radii,
            influence_distance_m=self.config.arm_obstacle_influence_m,
            gain=self.config.arm_obstacle_gain, sphere_names=names,
            exempt=self.exempt_mask(names, boxes))
        if not matrix.shape[0]:
            return None, 0
        return (matrix, lows, highs), int(matrix.shape[0])

    # ------------------------------------------------------------------ 单步推进
    def capture_sim_state(self) -> np.ndarray:
        """取一次序列化仿真状态（一维 float32）。

        输入: 无（取样器来自构造参数 ``state_dumper``，缺省读 OmniGibson 序列化状态）。
        输出: 一维 float32 数组，长度等于本轮环境状态维度。
        失败行为: 环境不接受 ``dump_state(serialized=True)`` 且未注入取样器时抛 ``ValueError``。
        """
        if self.state_dumper is not None:
            return np.asarray(self.state_dumper(), dtype=np.float32).reshape(-1)
        sim = getattr(getattr(self.runtime, "og", None), "sim", None)
        if sim is None or not hasattr(sim, "dump_state"):
            raise ValueError(
                "record_sim_states=True 需要 runtime.og.sim.dump_state 或显式传入 state_dumper")
        return np.asarray(to_numpy(sim.dump_state(serialized=True)), dtype=np.float32).reshape(-1)

    def step_once(self, left_target: np.ndarray, right_target: np.ndarray,
                  gripper_values: Sequence[float],
                  source_index: int) -> tuple[float, float] | None:
        """执行一个 QP 控制步；返回活动臂 ``(位置误差, 转角误差)``，失败/终止返回 None。"""
        config = self.config
        reading = self.runtime.read()
        if self.step_observer is not None:
            self.step_observer(len(self.buffers["source_index"]), reading)
        state = capture_robot_state(runtime=self.runtime, reading=reading,
                                    include_relative_eef=False)
        if config.max_base_tilt_abort_deg is not None:
            tilt_deg = float(np.rad2deg(np.arccos(
                np.clip(float(state.base_pose_world[2, 2]), -1.0, 1.0))))
            if tilt_deg > float(config.max_base_tilt_abort_deg):
                self.failure = "BASE_TILT_EXCEEDED"
                self.failure_message = (
                    f"base_tilt_deg={tilt_deg:.2f} > {float(config.max_base_tilt_abort_deg):.2f} "
                    f"at step={self.executed} source_index={source_index}"
                )
                return None
        q21 = self.runtime.q21(reading)
        if self.posture_reference is None:
            self.posture_reference = np.asarray(q21, dtype=float).copy()
        goals = {"left": left_target, "right": right_target}
        if self.idle_active:
            goals = self.hold_idle_arms(state, goals, reading)
        extra = None
        base_block: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        active_obstacles = 0
        if config.base_obstacles:
            matrix, lows, highs, debug = build_base_obstacle_inequalities(
                state.base_pose_world, config.base_obstacles,
                base_radius_m=config.base_radius_m,
                margin_m=config.base_obstacle_margin_m,
                influence_distance_m=config.base_obstacle_influence_m,
                approach_gain=config.base_obstacle_gain)
            if matrix.shape[0]:
                extra = (matrix, lows, highs)
                base_block = (matrix, lows, highs)
                active_obstacles = int(sum(1 for item in debug if item.get("active")))
        spatial_extra, spatial_rows = self.guard_inequalities(state, q21)
        if spatial_extra is not None:
            if extra is None:
                extra = spatial_extra
            else:
                extra = (
                    np.vstack([extra[0], spatial_extra[0]]),
                    np.concatenate([extra[1], spatial_extra[1]]),
                    np.concatenate([extra[2], spatial_extra[2]]),
                )
        solution = self.solve_fn(
            self.runtime.kinematic_model, self.qp, state.base_pose_world, q21, goals,
            frozen=self.effective_frozen,
            base_weight_cap=self.qp.base_weight_cap, extra_inequalities=extra,
            posture_reference=self.posture_reference)
        if solution.get("status") != "SOLVED" or solution.get("u") is None:
            self.failure = f"SOLVER_{solution.get('status')}"
            self.failure_message = solution.get("message")
            return None
        self.buffers["base_obstacle_active"].append(active_obstacles)
        self.buffers["arm_obstacle_active"].append(spatial_rows)
        self.buffers["q21"].append(q21)
        commands = {arm: float(gripper_values[i]) for i, arm in enumerate(ARMS)}
        u_cmd = solution["u"]
        if self.base_smoother is not None:
            u_cmd = np.asarray(u_cmd, dtype=np.float64).copy()
            u_cmd[:3] = self.base_smoother.step(u_cmd[:3], config.control_dt)
            if base_block is not None:
                # 平滑器在 QP 之后，若只靠 QP 的半空间约束，减速惯性仍会推着底盘蹭进障碍；
                # 这里把平滑后的平面速度投影回可行域并回写平滑器状态。
                projected, violation = project_base_velocity_onto_halfspaces(
                    u_cmd[:2], base_block[0], base_block[1], base_block[2])
                if violation > 0.0:
                    u_cmd[:2] = projected
                    self.base_smoother.clamp_planar(projected)
                    self.smoother_projection_steps += 1
                    self.smoother_projection_violation = max(
                        self.smoother_projection_violation, float(violation))
        action = self.action_fn(
            state, u_cmd, self.runtime.controller_contract, config.control_dt,
            commands)
        self.buffers["action"].append(np.asarray(action, dtype=np.float32).reshape(-1))
        # 状态必须在 ``act`` 之前取样：写盘的是「本步动作施加时的状态」，
        # 离线重渲染按帧号回灌即可逐帧复现该步画面。
        if config.record_sim_states:
            self.sim_states.append(self.capture_sim_state())
        goals_array = arm_targets(goals)
        self.buffers["targets"].append(goals_array)
        self.buffers["base_pose"].append(state.base_pose_world)
        self.buffers["object_pose"].append(pose_to_matrix_xyzw(
            to_numpy(self.target_object.get_position()),
            to_numpy(self.target_object.get_orientation())))
        if self.support_object is not None:
            self.buffers["box_pose"].append(pose_to_matrix_xyzw(
                to_numpy(self.support_object.get_position()),
                to_numpy(self.support_object.get_orientation())))
        else:
            self.buffers["box_pose"].append(np.eye(4))
        self.buffers["gripper"].append([commands[arm] for arm in ARMS])
        self.buffers["source_index"].append(int(source_index))
        terminated, truncated = self.runtime.act(action)
        after = self.runtime.read()
        contacts = self.probe()
        self.buffers["contact_robot_box"].append(bool(contacts.get("robot_box", False)))
        self.buffers["contact_robot_object"].append(bool(contacts.get("robot_object", False)))
        self.buffers["contact_object_box"].append(bool(contacts.get("object_box", False)))
        available = bool(contacts.get("available", False))
        self.buffers["contact_probe_available"].append(available)
        if (self.buffers["contact_robot_box"][-1] or self.buffers["contact_robot_object"][-1]
                or self.buffers["contact_object_box"][-1]):
            event = {"step": self.executed, "source_index": int(source_index)}
            event.update(contacts)
            self.contact_events.append(event)
        measured = arm_targets({arm: after["eef"][arm] for arm in ARMS})
        self.buffers["measured_eef"].append(measured)
        positions = []
        rotations = []
        for arm in range(2):
            position_error, rotation_error = end_effector_error(
                measured[arm], goals_array[arm])
            positions.append(position_error)
            rotations.append(rotation_error)
        self.buffers["position_error_m"].append(positions)
        self.buffers["rotation_error_rad"].append(rotations)
        if self.grasping_mode != "physical":
            held = self.target_object in (
                getattr(self.robot, "_ag_obj_in_hand", {}) or {}).values()
            self.tracker.update(held, self.executed, source_index)
        self.executed += 1
        if self.frame_sink is not None and (
                config.save_all_frames or self.executed == 1
                or (self.tracker.grasp_step is not None
                    and self.executed == self.tracker.grasp_step + 1)):
            self.submit_frame(self.executed - 1)
        if terminated or truncated:
            self.failure = "ENVIRONMENT_TERMINATED"
            return None
        indices = config.active_indices
        return (
            float(max(positions[idx] for idx in indices)),
            float(max(rotations[idx] for idx in indices)),
        )

    def converge(self, left_target: np.ndarray, right_target: np.ndarray,
                 gripper_values: Sequence[float], source_index: int,
                 budget: int | None = None,
                 allow_zero: bool = False) -> dict[str, Any]:
        """在给定路点上重走 QP 步，直到活动臂到位或达到步数预算。

        ``budget=None`` 时沿用旧行为（预算取 ``wait_steps`` 且至少走一步）；
        ``allow_zero=True`` 时先用上一步实测末端与目标算误差，已达标则 0 额外步放行。
        """
        config = self.config
        limit = max(0, int(config.wait_steps if budget is None else budget))
        stats: dict[str, Any] = {
            "requested_steps": int(limit), "executed_steps": 0,
            "converged": False, "final_error": None, "source_index": int(source_index),
        }
        if allow_zero and self.buffers["measured_eef"]:
            targets = (left_target, right_target)
            pos_errs = []
            rot_errs = []
            for index in config.active_indices:
                pos_e, rot_e = end_effector_error(
                    self.buffers["measured_eef"][-1][index],
                    np.asarray(targets[index], dtype=np.float64))
                pos_errs.append(float(pos_e))
                rot_errs.append(float(rot_e))
            position_error = max(pos_errs)
            rotation_error = max(rot_errs)
            stats["final_error"] = [float(position_error), float(rotation_error)]
            if (position_error <= config.position_tol_m
                    and rotation_error <= config.rotation_tol_rad):
                stats["converged"] = True
                return stats
        for _ in range(limit):
            result = self.step_once(left_target, right_target, gripper_values, source_index)
            stats["executed_steps"] += 1
            if result is None:
                break
            stats["final_error"] = [result[0], result[1]]
            if (result[0] <= config.position_tol_m
                    and result[1] <= config.rotation_tol_rad):
                stats["converged"] = True
                break
        return stats

    # ------------------------------------------------------------------ 主循环
    def run_sequence(self) -> dict[str, Any]:
        """按配置推进整条轨迹、落盘全部产物并返回 record 字典。"""
        config = self.config
        started_at = time.perf_counter()
        elapsed_s = 0.0
        try:
            if config.approach_replay:
                # 逐帧重放接近段：不做单目标伺服，从帧 0 起按源目标逐帧跟踪。
                start = 0
            else:
                if config.wait_steps > 0 and self.count:
                    self.first_wait = self.converge(
                        self.command_targets[config.start_index, 0],
                        self.command_targets[config.start_index, 1],
                        self.source.gripper[config.start_index], config.start_index)
                start = (config.start_index + 1
                         if (config.wait_steps > 0 and self.count) else config.start_index)
            for index in range(start, self.count):
                if self.failure is not None:
                    break
                abort_after = config.abort_if_ungrasped_after_steps
                if (abort_after is not None and self.grasping_mode != "physical"
                        and self.tracker.grasp_step is None):
                    grasp_at = getattr(self.source, "grasp_step", None)
                    if grasp_at is not None and int(index) >= int(grasp_at) + int(abort_after):
                        self.failure = "UNGRASPED_EARLY_ABORT"
                        self.failure_message = (
                            f"源帧 {int(index)} 已超过抓取帧 {int(grasp_at)} + {int(abort_after)} 步，"
                            "抓取始终未触发，提前终止以省算力")
                        break
                gate_hit = (config.gate_wait_steps > 0 and index in self.gate_set
                            and self.executed > 0)
                if gate_hit:
                    # 门控只做「闭爪/开爪前的原地伺服」，伺服完仍执行当前帧；
                    # 若在此直接 continue，整条轨迹会平移一帧。
                    pre_value = (self.source.gripper[index - 1] if index > 0
                                 else self.source.gripper[index])
                    stats = self.converge(
                        self.command_targets[index, 0], self.command_targets[index, 1],
                        pre_value, index, budget=int(config.gate_wait_steps),
                        allow_zero=True)
                    stats["step"] = int(index)
                    self.gate_waits.append(stats)
                elif (config.wait_steps > 0 and self.source.release_step is not None
                      and index == self.source.release_step - 1):
                    self.pre_release_wait = self.converge(
                        self.command_targets[index, 0], self.command_targets[index, 1],
                        self.source.gripper[index], index)
                    continue
                self.step_once(self.command_targets[index, 0],
                               self.command_targets[index, 1],
                               self.source.gripper[index], index)
            if self.executed:
                self.submit_frame(self.executed - 1)
        except BaseException:
            # 中途异常也要 flush 后台写盘线程，写盘失败作为后续异常显式抛出。
            if self.frame_sink is not None:
                self.frame_sink.finish()
            raise
        else:
            if self.frame_sink is not None:
                self.frame_sink.finish()
        finally:
            elapsed_s = time.perf_counter() - started_at
        return self.finalize(elapsed_s)

    # ------------------------------------------------------------------ 产物落盘
    def arrays(self) -> dict[str, np.ndarray]:
        """把逐帧缓冲整理成等长数组；未执行任何步时返回等价的空数组。"""
        executed = self.executed
        generated: dict[str, np.ndarray] = {}
        specs = {
            "targets": ((0, 2, 4, 4), np.float64),
            "measured_eef": ((0, 2, 4, 4), np.float64),
            "object_pose": ((0, 4, 4), np.float64),
            "box_pose": ((0, 4, 4), np.float64),
            "base_pose": ((0, 4, 4), np.float64),
            "position_error_m": ((0, 2), np.float64),
            "rotation_error_rad": ((0, 2), np.float64),
            "gripper": ((0, 2), np.float64),
            "source_index": ((0,), np.int64),
            "q21": ((0, 21), np.float64),
            "action": ((0,), np.float32),
            "base_obstacle_active": ((0,), np.int64),
            "arm_obstacle_active": ((0,), np.int64),
        }
        for key, (shape, dtype) in specs.items():
            if executed:
                generated[key] = np.asarray(self.buffers[key], dtype=dtype)
            else:
                generated[key] = np.zeros(shape, dtype=dtype)
        for key in _CONTACT_FLAGS:
            if executed:
                generated[key] = np.asarray(self.buffers[key], dtype=bool)
            else:
                generated[key] = np.zeros(0, dtype=bool)
        return generated

    def finalize(self, elapsed_s: float) -> dict[str, Any]:
        """组装 record 字典并写出 ``trajectory.npz``/``contacts.json``/``posture.*``。"""
        config = self.config
        executed = self.executed
        arrays = self.arrays()
        object_pose = arrays["object_pose"]
        box_pose = arrays["box_pose"]
        base_pose = arrays["base_pose"]
        positions = arrays["position_error_m"]
        rotations = arrays["rotation_error_rad"]
        q21 = arrays["q21"]
        contact_flags = {key: arrays[key] for key in _CONTACT_FLAGS}
        if executed:
            final_object = object_pose[executed - 1]
        else:
            final_object = pose_to_matrix_xyzw(
                to_numpy(self.target_object.get_position()),
                to_numpy(self.target_object.get_orientation()))
        final_position = final_object[:3, 3]
        box_position = (to_numpy(self.support_object.get_position())
                        if self.support_object is not None else None)
        qp_config = qp_bundle_snapshot(self.bundle)
        qp_config.update({
            "control_dt": float(config.control_dt),
            "approach_replay": bool(config.approach_replay),
            "cap_base_linear": float(self.qp.cap_base_linear),
            "base_weight_cap": float(self.qp.base_weight_cap),
        })
        avoidance = {
            "enabled": bool(config.base_obstacles),
            "obstacle_names": [str(item.name) for item in (config.base_obstacles or [])],
            "base_radius_m": float(config.base_radius_m),
            "margin_m": float(config.base_obstacle_margin_m),
            "influence_distance_m": float(config.base_obstacle_influence_m),
            "approach_gain": float(config.base_obstacle_gain),
            "smoother_projection": {
                "steps": int(self.smoother_projection_steps),
                "max_violation_mps": float(self.smoother_projection_violation),
            },
        }
        arm_avoidance = {
            "enabled": bool(self.guard_spheres) and bool(config.arm_obstacles),
            "obstacle_names": [str(item.name) for item in (config.arm_obstacles or [])],
            "spheres": [
                {
                    "name": str(item.get("name", item.get("link"))),
                    "link": str(item["link"]),
                    "radius_m": float(item.get("radius", 0.0)),
                    "offset": [float(v) for v in np.asarray(
                        item.get("offset", (0.0, 0.0, 0.0)),
                        dtype=np.float64).reshape(-1)[:3]],
                }
                for item in self.guard_spheres
            ],
            "influence_distance_m": float(config.arm_obstacle_influence_m),
            "gain": float(config.arm_obstacle_gain),
            "exempt_spec": {name: list(spheres)
                            for name, spheres in self.exempt_spec.items()},
        }
        record = {
            "executed_actions": executed,
            "planned_actions": self.count,
            "start_index": int(config.start_index),
            "failure": self.failure,
            "failure_message": self.failure_message,
            "grasping_mode": self.grasping_mode,
            "grasp_step": (None if self.grasping_mode == "physical"
                            else self.tracker.grasp_step),
            "grasp_source_index": (None if self.grasping_mode == "physical"
                                    else self.tracker.grasp_source),
            "release_step": (None if self.grasping_mode == "physical"
                              else self.tracker.release_step),
            "release_source_index": (None if self.grasping_mode == "physical"
                                      else self.tracker.release_source),
            "grasp_triggered": (None if self.grasping_mode == "physical"
                                 else self.tracker.grasp_step is not None),
            "held_at_end": (None if self.grasping_mode == "physical"
                             else bool(self.tracker.held_before)),
            "first_wait": self.first_wait,
            "pre_release_wait": self.pre_release_wait,
            "qp_config": qp_config,
            "max_left_position_error_m": float(np.max(positions[:, 0])) if executed else None,
            "max_left_rotation_error_rad": (float(np.max(rotations[:, 0]))
                                            if executed else None),
            "max_right_position_error_m": float(np.max(positions[:, 1])) if executed else None,
            "max_right_rotation_error_rad": (float(np.max(rotations[:, 1]))
                                             if executed else None),
            "final_object_pos": final_position.tolist(),
            "final_distance_to_box_m": (float(np.linalg.norm(final_position - box_position))
                                        if box_position is not None else None),
            "final_distance_to_original_box_m": (float(np.linalg.norm(
                final_position - box_pose[0][:3, 3])) if executed else None),
            "box_displacement_m": (float(np.linalg.norm(
                box_pose[executed - 1][:3, 3] - box_pose[0][:3, 3])) if executed else 0.0),
            "object_displacement_m": float(np.linalg.norm(
                final_position - object_pose[0][:3, 3])) if executed else 0.0,
            "base_displacement_m": float(np.linalg.norm(
                base_pose[executed - 1][:3, 3] - base_pose[0][:3, 3])) if executed else 0.0,
            "contact_probe_available": bool(np.any(contact_flags["contact_probe_available"])),
            "base_obstacle_avoidance": avoidance,
            "base_obstacle_active_steps": int(np.count_nonzero(arrays["base_obstacle_active"])),
            "arm_obstacle_avoidance": arm_avoidance,
            "arm_obstacle_active_steps": int(np.count_nonzero(arrays["arm_obstacle_active"])),
            "idle_arm_decoupled": bool(self.idle_active),
            "gate_waits": self.gate_waits,
            "capture_errors": self.capture_errors,
            "elapsed_s": float(elapsed_s),
        }
        np.savez_compressed(
            os.path.join(self.run_dir, "trajectory.npz"),
            targets=arrays["targets"], measured_eef=arrays["measured_eef"],
            object_pose=object_pose, box_pose=box_pose,
            base_pose=base_pose,
            position_error_m=positions, rotation_error_rad=rotations,
            gripper=arrays["gripper"], source_index=arrays["source_index"],
            action=arrays["action"],
            base_obstacle_active=arrays["base_obstacle_active"],
            arm_obstacle_active=arrays["arm_obstacle_active"],
            **contact_flags,
        )
        with open(os.path.join(self.run_dir, "contacts.json"), "w", encoding="utf-8") as handle:
            json.dump({
                "contact_probe_available": bool(np.any(contact_flags["contact_probe_available"])),
                "executed_actions": executed,
                "events": self.contact_events,
            }, handle, ensure_ascii=False, indent=2)
        write_posture_artifacts(self.run_dir, q21, base_pose, arrays["source_index"])
        if config.record_sim_states:
            record["sim_states_path"] = write_sim_states_artifacts(
                self.run_dir, self.sim_states, arrays["action"], q21,
                arrays["source_index"])
            record["sim_states_frames"] = len(self.sim_states)
        return record


@dataclass(frozen=True)
class QpRequest:
    """速度 QP 的显式覆盖项集合（命令行与任务层到 ``QpConfigBundle`` 的唯一入口）。

    输入: 各字段与 ``build_qp_bundle`` 的同名关键字一一对应，``None`` 表示“沿用预设/YAML/默认”。
    输出: ``bundle(control_dt)`` 返回装好的 ``QpConfigBundle``；``record()`` 返回写进
          ``comparison.json`` 的 ``control`` 段所需的 QP 字段。
    失败行为: 值非法时由 ``build_qp_bundle`` 抛 ``ValueError`` / ``FileNotFoundError``。
    """

    config_path: str | None = None
    preset: str | None = None
    overrides: Mapping[str, Any] | None = None
    frozen: Sequence[int] | None = None
    cap_base_linear: float | None = None
    base_weight: float | None = None
    base_weight_cap: float | None = None
    waist_weight: float | None = None
    manipulability_weight: float | None = None
    backend: str | None = None
    track_left: bool = True
    track_right: bool = True
    lock_base: bool = False

    def bundle(self, control_dt: float = 1.0 / 30.0) -> QpConfigBundle:
        """按控制周期装配 QP 配置包（缺项自动回落历史 PnP 值）。"""
        return build_qp_bundle(
            control_dt,
            qp_config_path=self.config_path,
            qp_preset=self.preset,
            qp_overrides=self.overrides,
            frozen=self.frozen,
            cap_base_linear=self.cap_base_linear,
            base_weight=self.base_weight,
            base_weight_cap=self.base_weight_cap,
            waist_weight=self.waist_weight,
            manipulability_weight=self.manipulability_weight,
            qp_backend=self.backend,
            track_left=self.track_left,
            track_right=self.track_right,
            lock_base=self.lock_base,
        )

    def record(self) -> dict[str, Any]:
        """返回 ``control`` 段的 QP 字段快照（字段名与旧实现逐字一致）。"""
        return {
            "cap_base_linear": (None if self.cap_base_linear is None
                                else float(self.cap_base_linear)),
            "base_weight": None if self.base_weight is None else float(self.base_weight),
            "track_left": bool(self.track_left),
            "track_right": bool(self.track_right),
            "lock_base": bool(self.lock_base),
            "base_weight_cap": (None if self.base_weight_cap is None
                                else float(self.base_weight_cap)),
            "waist_weight": None if self.waist_weight is None else float(self.waist_weight),
            "manipulability_weight": (None if self.manipulability_weight is None
                                      else float(self.manipulability_weight)),
            "qp_backend": None if self.backend is None else str(self.backend),
            "qp_preset": self.preset,
            "qp_config_path": self.config_path,
        }


def run_controller_trajectory(
    env: Any,
    runtime: Any,
    source: Any,
    command_targets: np.ndarray,
    run_dir: str,
    object_name: str,
    box_name: str,
    cameras: dict[str, Any] | None = None,
    *,
    execution_config: ExecutionConfig,
    contact_probe: Any = None,
) -> dict[str, Any]:
    """从当前机器人状态出发用 QP 跟踪双手世界目标，从 ``config.start_index`` 开始执行。

    ``execution_config`` 是**唯一**执行策略载体：``start_index`` 为 0 时逐帧跟源，候选运行
    传入 ``source.close_start``，从预抓取帧开始，避免把源第 0 帧手位当作可达路点；
    ``base_obstacles`` 非空时每步以实测底盘位姿重建底盘避障半空间并作为 ``extra_inequalities``
    注入 QP（``u_base = 0`` 恒可行）；``decouple_idle_arm`` 为真时闲置臂目标改为底盘局部系
    保持（首帧实测锁定，之后按当前底盘位姿投影）；``arm_obstacles`` 与 ``arm_guard_spheres``
    同时非空时按关键连杆 FK/雅可比构造球体避障半空间，``arm_obstacle_exempt`` 按障碍物名给
    指定球体静态豁免；``gate_wait_steps`` 大于 0 时对 ``gate_steps`` 里的关键步先就地伺服补足
    到位，随后**仍执行该帧**（伺服不替代该帧，否则整条轨迹会平移一帧）。
    QP 侧配置取自 ``execution_config.qp_bundle``；未给出时按 ``control_dt`` 装配历史回落
    （cap 0.35 m/s、y 权重 0.01、可操作度 1.0、osqp），与旧调用约定逐位一致。
    ``contact_probe`` 为可注入的接触采样回调，缺省用场景 link 映射的实测采样。
    输入: env/runtime/source/command_targets/run_dir 与产物命名参数；execution_config 见上。
    输出: 与旧 ``run_controller_trajectory`` 逐项一致的 record 字典。
    失败行为: 求解未 ``SOLVED`` 时早停并写 ``failure``；``start_index`` 越界抛 ``ValueError``。
    """
    bundle = execution_config.qp_bundle
    if bundle is None:
        bundle = build_qp_bundle(execution_config.control_dt)
    stepper = TrajectoryStepper(
        env=env, runtime=runtime, source=source, command_targets=command_targets,
        run_dir=run_dir, object_name=object_name, box_name=box_name,
        qp_bundle=bundle, config=execution_config, cameras=cameras,
        contact_probe=contact_probe,
        # 显式传本模块的符号：既有单测与调用方仍按 controller.<符号> 打桩，行为不变。
        solve_fn=solve_whole_body_velocity,
        action_fn=map_body_velocity_to_environment_action,
        frame_fn=save_camera_frames_async)
    return stepper.run_sequence()


__all__ = [
    "BaseVelocitySmoother",
    "DEFAULT_POSITION_TOL_M",
    "DEFAULT_ROTATION_TOL_RAD",
    "ExecutionConfig",
    "QpRequest",
    "TrajectoryStepper",
    "project_base_velocity_onto_halfspaces",
    "run_controller_trajectory",
    "write_posture_artifacts",
    "write_sim_states_artifacts",
]
