"""PnP 午餐盒的轨迹执行外壳：D(k) 位移剖面与速度 QP 配置装配。

逐帧推进、门控伺服与产物落盘已下沉到 ``wbog.runtime.sim.trajectory_stepper``；本模块只
保留任务侧认定：历史 QP 回落值（cap 0.35 m/s、y 权重 0.01、可操作度 1.0、osqp）、候选的
D(k) 剖面构造，以及把命令行开关收敛成两个入参的转换层——执行策略走 ``ExecutionConfig``，
QP 覆盖项走 ``QpRequest``。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np

from wbog.core.control.qp_config import WholeBodyQpConfig
from wbog.core.control.whole_body_velocity_qp import solve_whole_body_velocity
from wbog.data.media.rgb_video_export import save_camera_frames_async
from wbog.runtime.robots.r1pro_action_mapping import map_body_velocity_to_environment_action
from wbog.core.geometry.end_effector_targets import horizontal_offset_ramp
from wbog.data.config.qp_config_loader import QpConfigBundle, resolve_qp_config_bundle
from wbog.runtime.sim.trajectory_stepper import (
    DEFAULT_POSITION_TOL_M,
    DEFAULT_ROTATION_TOL_RAD,
    ExecutionConfig,
    TrajectoryStepper,
    _joint_block_summary,
    _peak_to_peak,
    write_posture_artifacts,
)

POSITION_TOL_M = DEFAULT_POSITION_TOL_M
ROTATION_TOL_RAD = DEFAULT_ROTATION_TOL_RAD


def build_delta_profile(
    source_pose: np.ndarray,
    candidate_pose: np.ndarray,
    grasp_step: int,
    release_step: int | None,
    count: int,
    *,
    place_delta: Any = None,
    clearance_z_m: float | None = None,
    source_eef_z: Any = None,
    clearance_ramp_m: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """构造纯平移逐帧左乘变换 D(k)：抓取段对齐新起点，搬运段平滑过渡到目标终点偏移。

    算法与依据:
      · 起点平移增量直接取 ``candidate_pose[:3, 3] - source_pose[:3, 3]``（纯平移差），
        不取 SE(3) 刚体差 ``T_cand @ inv(T_src)`` 的平移列，避免沉降微小倾角乘世界原点杠杆引入厘米级伪平移。
      · 默认 ``place_delta=None`` 时终点偏移为零向量（与旧单端偏移位级一致）；传入 3 维平移向量或 4x4 位姿矩阵时，
        搬运段 ``(grasp_step, release_step]`` 按三次 Hermite 曲线 ``3t² - 2t³`` 从起点增量平滑过渡到 ``place_delta``，
        释放后保持 ``place_delta`` 以便在新落点撤手。
    输入:
      · source_pose / candidate_pose: 形状为 (4, 4) 的源与候选物体世界位姿。
      · grasp_step: 抓取步；release_step: 释放步（None 时回落末帧）；count: 总帧数。
      · place_delta: 可选终点平移偏移（长度 3 向量或 4x4 矩阵的平移列），单位 m。
      · clearance_z_m 与 source_eef_z：同时给出时按源末端高度曲线把**水平分量**乘上 0..1 引入系数
        （低于安全高度线为 0，越线后 0.05 m 内平滑到 1 并单调保持），抬升段仍走原示范安全区，
        避免低空切角碍到碍面/桌沿；垂直分量始终照旧相加。默认 None 时与旧行为位级一致。
    输出:
      · ``(transforms, delta)``：``transforms`` 形状为 (count, 4, 4)，``delta`` 为起点纯平移刚体变换矩阵。
    失败行为: 位姿或 ``place_delta`` 形状/有限性非法、或阶段步号越界时抛 ValueError。
    """
    src = np.asarray(source_pose, dtype=np.float64)
    cand = np.asarray(candidate_pose, dtype=np.float64)
    if src.shape != (4, 4) or cand.shape != (4, 4) or not (np.all(np.isfinite(src)) and np.all(np.isfinite(cand))):
        raise ValueError("source_pose 与 candidate_pose 必须是有限的 (4, 4) 矩阵")
    translation = cand[:3, 3] - src[:3, 3]
    if place_delta is None:
        end_translation = np.zeros(3, dtype=np.float64)
    else:
        raw_end = np.asarray(place_delta, dtype=np.float64)
        if raw_end.shape == (4, 4):
            end_translation = raw_end[:3, 3].copy()
        elif raw_end.shape == (3,):
            end_translation = raw_end.copy()
        else:
            raise ValueError("place_delta 必须是形状 (3,) 的平移向量或 (4, 4) 矩阵")
        if not np.all(np.isfinite(end_translation)):
            raise ValueError("place_delta 必须为有限值")
    delta = np.eye(4, dtype=np.float64)
    delta[:3, 3] = translation
    if not 0 <= grasp_step < count:
        raise ValueError("grasp_step 越界")
    release = count - 1 if release_step is None else int(release_step)
    if not grasp_step < release < count:
        raise ValueError("release_step 必须晚于 grasp_step 且不越界")
    transforms = np.repeat(np.eye(4)[None], count, axis=0)
    transforms[:grasp_step + 1, :3, 3] = translation
    span = release - grasp_step
    for index in range(grasp_step + 1, release + 1):
        t = (index - grasp_step) / span
        smooth = t * t * (3.0 - 2.0 * t)
        transforms[index, :3, 3] = (1.0 - smooth) * translation + smooth * end_translation
    if release + 1 < count:
        transforms[release + 1:, :3, 3] = end_translation
    if clearance_z_m is not None:
        if source_eef_z is None:
            raise ValueError("给出 clearance_z_m 时必须同时给出 source_eef_z")
        heights = np.asarray(source_eef_z, dtype=np.float64).reshape(-1)
        if heights.shape[0] != count:
            raise ValueError("source_eef_z 长度必须等于 count")
        ramp = horizontal_offset_ramp(heights, clearance_z_m, ramp_m=clearance_ramp_m)
        transforms[:, :2, 3] *= ramp[:, None]
    return transforms, delta


def build_qp_bundle(
    control_dt: float = 1.0 / 30.0,
    *,
    qp_config_path: str | None = None,
    qp_preset: str | None = None,
    qp_overrides: Mapping[str, Any] | None = None,
    frozen: Sequence[int] | None = None,
    cap_base_linear: float | None = None,
    base_weight: float | None = None,
    base_weight_cap: float | None = None,
    waist_weight: float | None = None,
    manipulability_weight: float | None = None,
    qp_backend: str | None = None,
    track_left: bool = True,
    track_right: bool = True,
    lock_base: bool = False,
) -> QpConfigBundle:
    """按固定优先级构造速度 QP 配置包（含生效配置、冻结列与显式差异快照）。

    优先级（由低到高）:
      1. ``WholeBodyQpConfig()`` 默认值；
      2. 预设（显式 ``qp_preset`` 优先于 YAML 的 ``preset``）；
      3. ``--qp-config`` YAML 中的覆盖字段与 ``frozen``；
      4. 显式 CLI/函数参数覆盖（未给预设且未给 YAML 时，沿用旧 PnP 历史回落值 0.35 / 0.01 / 1000 / 1.0 / osqp）。
    输入: control_dt 为控制周期；其余均为可选覆盖项。
    输出: 校验通过的 ``QpConfigBundle``。
    失败行为: YAML 非法、预设未知或任一字段值非法时抛 ``ValueError`` / ``FileNotFoundError``。
    """
    legacy = qp_preset is None and qp_config_path is None and not qp_overrides
    cli_map: dict[str, Any] = dict(qp_overrides or {})
    resolved_cli = {
        "cap_base_linear": 0.35 if (legacy and cap_base_linear is None) else cap_base_linear,
        "y_weight": 0.01 if (legacy and base_weight is None) else base_weight,
        "base_weight_cap": 1000.0 if (legacy and base_weight_cap is None) else base_weight_cap,
        "manipulability_weight": (1.0 if (legacy and manipulability_weight is None)
                                  else manipulability_weight),
        "waist_weight": waist_weight,
    }
    for key, value in resolved_cli.items():
        if value is not None:
            cli_map[key] = value
    cli_map.update({
        "dt": float(control_dt),
        "track_left": bool(track_left),
        "track_right": bool(track_right),
        "lock_base": bool(lock_base),
    })
    backend = "osqp" if (legacy and qp_backend is None) else qp_backend
    if backend is not None:
        solver_override = dict(cli_map.get("solver") or {})
        solver_override["backend"] = str(backend)
        cli_map["solver"] = solver_override

    bundle = resolve_qp_config_bundle(
        qp_config_path=qp_config_path,
        qp_preset=qp_preset,
        cli_overrides=cli_map,
        frozen=frozen,
    )
    # 若使用预设（且 YAML/CLI 都未显式改过 cap_base_linear），沿用 PnP 历史 0.35 m/s。
    if (not legacy
            and cap_base_linear is None
            and "cap_base_linear" not in bundle.overrides
            and bundle.config.cap_base_linear == WholeBodyQpConfig().cap_base_linear):
        updated_cfg = replace(bundle.config, cap_base_linear=0.35)
        bundle = QpConfigBundle(
            config=updated_cfg,
            preset=bundle.preset,
            frozen=bundle.frozen,
            overrides={**dict(bundle.overrides), "cap_base_linear": 0.35},
            source_path=bundle.source_path,
        )
    return bundle


def build_qp_config(control_dt: float = 1.0 / 30.0, *, qp_config_path: str | None = None,
                    qp_preset: str | None = None, qp_overrides: Mapping[str, Any] | None = None,
                    cap_base_linear: float | None = None, base_weight: float | None = None,
                    base_weight_cap: float | None = None, waist_weight: float | None = None,
                    manipulability_weight: float | None = None, qp_backend: str | None = None,
                    track_left: bool = True, track_right: bool = True,
                    lock_base: bool = False) -> WholeBodyQpConfig:
    """按预设、YAML 与显式覆盖构造速度 QP 配置，未传的项不覆盖预设。

    输入: control_dt 为控制周期；其余参数为任务层可覆盖的 QP 字段，None 表示“用 YAML/预设/默认”。
    输出: 新的 WholeBodyQpConfig，不修改任何全局状态。
    失败行为: 预设名未知、YAML 非法或覆盖后数值非法时抛 ValueError / FileNotFoundError。
    """
    return build_qp_bundle(
        control_dt,
        qp_config_path=qp_config_path,
        qp_preset=qp_preset,
        qp_overrides=qp_overrides,
        cap_base_linear=cap_base_linear,
        base_weight=base_weight,
        base_weight_cap=base_weight_cap,
        waist_weight=waist_weight,
        manipulability_weight=manipulability_weight,
        qp_backend=qp_backend,
        track_left=track_left,
        track_right=track_right,
        lock_base=lock_base,
    ).config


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
    抓/放窗口豁免；``gate_wait_steps`` 大于 0 时对 ``gate_steps`` 里的关键步先就地伺服补足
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
