"""PnP QP 轨迹跟踪与 D(k) 位移剖面。"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, replace
from typing import Any, Mapping, Sequence

import numpy as np

from wbog.core.control.whole_body_velocity_qp import (
    WholeBodyQpConfig,
    SolverConfig,
    resolve_qp_preset,
    solve_whole_body_velocity,
)
from wbog.data.config.qp_config_loader import (
    QpConfigBundle,
    qp_bundle_snapshot,
    resolve_qp_config_bundle,
)
from wbog.core.geometry.planar_clearance import (
    PlanarObstacle2D,
    build_base_obstacle_inequalities,
)
from wbog.core.geometry.spatial_clearance import (
    BoxObstacle3D,
    build_spatial_clearance_inequalities,
)
from wbog.core.geometry.end_effector_targets import (
    base_local_hold_reference,
    project_base_local,
)
from wbog.core.geometry.rigid_transforms import end_effector_error, pose_to_matrix_xyzw
from wbog.data.media.rgb_video_export import (
    AsyncFrameWriter,
    save_camera_frames_async,
)
from wbog.runtime.robots.r1pro_action_mapping import map_body_velocity_to_environment_action
from wbog.runtime.robots.r1pro_kinematics import Q21_NAMES
from wbog.runtime.robots.r1pro_state import capture_robot_state
from .._common import ARMS, _arm_targets, _numpy, link_object_map
from ..assessment.collision import sample_pnp_contacts

POSITION_TOL_M = 0.02
ROTATION_TOL_RAD = 0.03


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
        from wbog.core.geometry.end_effector_targets import horizontal_offset_ramp
        heights = np.asarray(source_eef_z, dtype=np.float64).reshape(-1)
        if heights.shape[0] != count:
            raise ValueError("source_eef_z 长度必须等于 count")
        ramp = horizontal_offset_ramp(heights, clearance_z_m, ramp_m=clearance_ramp_m)
        transforms[:, :2, 3] *= ramp[:, None]
    return transforms, delta


_WAIST_COLS = (3, 4, 5, 6)
_ARM_COLS = {"left": tuple(range(7, 14)), "right": tuple(range(14, 21))}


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
    """返回各关节列峰峰值之和（每列先各自求 最大值 - 最小值，再逐列累加）。

    按列求极差而不是跨列取全局极差：跨列全局极差会被“某个关节恰好覆盖整组最大/最小角”放大，
    例如手腕某个关节角度整体偏移到大臂区间之外时，全局极差会把偏移量算成手腕运动量，
    使 ``wrist_share`` 失真到 1.0；逐列求和只保留每个关节自身的运动幅度。

    输入: q 为 (T, 21) 关节角；cols 为要统计的列号。
    输出: 各列峰峰值之和（float）；列集合为空时返回 0.0。
    """
    if not cols:
        return 0.0
    block = q[:, list(cols)]
    return float(np.sum(block.max(axis=0) - block.min(axis=0)))


def write_posture_artifacts(run_dir: str, q21: Any, base_pose: Any, source_index: Any) -> None:
    """逐帧关节角与姿势汇总落盘：``posture.npz``（q21/tilt/source_index）+ ``posture.json``。

    记录腰部（躯干 4 轴）、左右臂（各 7 轴，并拆成大臂 4 轴与手腕 3 轴）与底盘倾角的
    起止/极值/峰峰值，用于客观比较不同 QP 权重（含 Pink T11 分层阻尼）下的姿势，而不是
    只看视频。分组细分与 ``wrist_share`` 只增不改：原有 ``waist``/``arm_left``/``arm_right``
    字段保持原样，旧消费者不受影响。执行步为 0 时不写文件。
    """
    q = np.asarray(q21, dtype=np.float64)
    if q.size == 0:
        return
    base = np.asarray(base_pose, dtype=np.float64)
    tilt_deg = np.degrees(np.arccos(np.clip(base[:, 2, 2], -1.0, 1.0)))
    chest_pitch_deg = np.degrees(q[:, 3] + q[:, 4] - q[:, 5])
    groups = {"waist": _WAIST_COLS, "arm_left": _ARM_COLS["left"],
              "arm_right": _ARM_COLS["right"],
              "arm_left_proximal": _ARM_COLS["left"][:4],
              "arm_left_wrist": _ARM_COLS["left"][4:],
              "arm_right_proximal": _ARM_COLS["right"][:4],
              "arm_right_wrist": _ARM_COLS["right"][4:]}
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


def run_controller_trajectory(
    env: Any,
    runtime: Any,
    source: Any,
    command_targets: np.ndarray,
    run_dir: str,
    object_name: str,
    box_name: str,
    cameras: dict[str, Any] | None = None,
    control_dt: float = 1.0 / 30.0,
    wait_steps: int = 500,
    cap_base_linear: float | None = None,
    base_weight: float | None = None,
    start_index: int = 0,
    save_all_frames: bool = False,
    approach_replay: bool = False,
    track_left: bool = True,
    track_right: bool = True,
    lock_base: bool = False,
    base_weight_cap: float | None = None,
    waist_weight: float | None = None,
    manipulability_weight: float | None = None,
    qp_backend: str | None = None,
    qp_preset: str | None = None,
    qp_config_path: str | None = None,
    frozen: Sequence[int] | None = None,
    active_arm: str = "right",
    contact_probe: Any = None,
    base_obstacles: Sequence[PlanarObstacle2D] | None = None,
    base_radius_m: float = 0.40,
    base_obstacle_margin_m: float = 0.03,
    base_obstacle_influence_m: float = 0.25,
    base_obstacle_gain: float = 3.0,
    decouple_idle_arm: bool = False,
    idle_arm_reference: Mapping[str, Any] | None = None,
    arm_obstacles: Sequence[BoxObstacle3D] | None = None,
    arm_guard_spheres: Sequence[Mapping[str, Any]] | None = None,
    arm_obstacle_influence_m: float = 0.12,
    arm_obstacle_gain: float = 1.0,
    arm_obstacle_exempt: Mapping[str, Any] | None = None,
    gate_steps: Sequence[int] = (),
    gate_wait_steps: int = 0,
) -> dict[str, Any]:
    """从当前机器人状态出发用 QP 跟踪双手世界目标，从 ``start_index`` 开始执行。

    ``start_index`` 为 0 时保持逐帧源跟踪；候选运行传入 ``source.close_start``，
    从预抓取帧开始，避免把源第 0 帧手位当作可达路点。
    base_obstacles 非空时，每步用实测底盘位姿与场景二维障碍重建底盘避障半空间，
    以 ``extra_inequalities`` 注入 QP；约束取 ``n_b^T u_base >= -gain * max(0, clearance)``，
    因此 ``u_base = 0`` 恒可行，关掉开关时与原有行为位级一致。

    ``qp_preset`` 非空时先取该预设（legacy/daqp/pink_t11），再只叠加显式非 None 的覆盖项；
    不传预设时回落旧调用约定（cap 0.35、y_weight 0.01、可操作度 1.0、osqp）。
    启用姿态回归时，以回合第 0 步的 ``q21`` 作为 ``posture_reference``；两个姿态成本都为 0
    时整项跳过，行为与旧版逐位一致。

    ``decouple_idle_arm`` 为真时，闲置臂目标改为**底盘局部系保持**：首帧用实测闲置末端位姿算出
    ``T_base_idle = inv(T_base_world) @ T_idle_world``，之后每步按当前实测底盘位姿投影回世界系
    ``T_idle_goal = T_base_world @ T_base_idle``，于是底盘平移时闲置手随车体走，而活动臂的旋转增量
    不再以大杠杆甩到闲置臂上（旧 ``follow_active_delta`` 语义已删除）。显式传入的 ``idle_arm_reference``
    必须已是底盘局部系参考位姿；缺省时首帧自动取实测闲置末端。仅对非 ``active_arm`` 生效。

    ``arm_obstacles`` 与 ``arm_guard_spheres`` 同时非空时，每步用任意关键连杆的 FK 与 3x21 线速度雅可比
    构造球体避障半空间（``n^T J u >= -gain*max(0, clearance)``），并与底盘 2D 避障一起拼接到``extra``；
    ``arm_obstacle_exempt`` 按障碍物名给抓/放窗口：值为 ``[(lo, hi)]`` 时窗口内整盒豁免，值为
    ``{"windows": [...], "spheres": (...)}`` 时只豁免列出的球体（肘/腕与闲置臂球体始终受保护）。

    ``gate_wait_steps`` 大于 0 时，对 ``gate_steps`` 中的每个关键步先检查活动臂到位情况，
    已达标 0 额外步放行，未达标就地伺服至多该步数，随后**仍正常执行该帧**（伺服只用于补足到位，
    不替代该帧），统计写入 ``gate_waits``。
    """
    by_name = {obj.name: obj for obj in env.scene.objects}
    sand, box = by_name[object_name], by_name.get(box_name)
    robot = env.scene.robots[0]
    count = len(command_targets)
    if not 0 <= start_index < count:
        raise ValueError("start_index 越界")
    bundle = build_qp_bundle(
        control_dt, qp_config_path=qp_config_path, qp_preset=qp_preset, frozen=frozen,
        cap_base_linear=cap_base_linear, base_weight=base_weight,
        base_weight_cap=base_weight_cap, waist_weight=waist_weight,
        manipulability_weight=manipulability_weight, qp_backend=qp_backend,
        track_left=track_left, track_right=track_right, lock_base=lock_base)
    qp = bundle.config
    effective_frozen = bundle.frozen
    posture_reference: np.ndarray | None = None
    buffers: dict[str, list[Any]] = {
        "targets": [], "measured_eef": [], "object_pose": [], "box_pose": [],
        "base_pose": [], "position_error_m": [], "rotation_error_rad": [],
        "gripper": [], "source_index": [], "q21": [],
        "contact_robot_box": [], "contact_robot_object": [], "contact_object_box": [],
        "contact_probe_available": [],
        "base_obstacle_active": [],
        "arm_obstacle_active": [],
    }
    contact_events: list[dict[str, Any]] = []
    capture_errors: list[str] = []
    frame_writer = AsyncFrameWriter() if cameras else None
    last_saved_step: int | None = None

    def submit_frame(step: int) -> None:
        """按步号去重提交帧，避免末帧在循环收尾时重复入队。"""
        nonlocal last_saved_step
        if frame_writer is None or (last_saved_step is not None and step <= last_saved_step):
            return
        capture_errors.extend(save_camera_frames_async(run_dir, step, cameras, frame_writer))
        last_saved_step = step

    guard_spheres = [dict(item) for item in (arm_guard_spheres or [])]
    guard_links = sorted({str(item["link"]) for item in guard_spheres})
    idle_reference: dict[str, np.ndarray] = {
        str(arm): np.asarray(value, dtype=np.float64)
        for arm, value in (idle_arm_reference or {}).items()
    }
    idle_active = bool(decouple_idle_arm)
    active_key = str(active_arm).strip().lower()
    gate_set = {int(step) for step in (gate_steps or ())}
    gate_waits: list[dict[str, Any]] = []
    exempt_spec: dict[str, tuple[list[tuple[int, int]], tuple[str, ...]]] = {}
    for name, spec in (arm_obstacle_exempt or {}).items():
        if isinstance(spec, Mapping):
            windows = [(int(lo), int(hi)) for lo, hi in spec.get("windows", ())]
            spheres = tuple(str(item) for item in spec.get("spheres", ()))
        else:
            windows = [(int(lo), int(hi)) for lo, hi in spec]
            spheres = ()
        exempt_spec[str(name)] = (windows, spheres)

    def hold_idle_arms(state, goals, reading=None):
        """把闲置臂目标换到底盘局部系保持位姿（按当前实测底盘位姿实时投影）。

        首帧参考取**当前 reading 的实测**闲置末端位姿（不依赖上一帧缓冲，否则第 0 步会漏锁、
        开局把闲置手甩出一米多）；之后每步投影，所以底盘大位移时闲置手随车体平移，
        而活动臂的旋转增量不再以大杠杆甩到闲置臂上。
        """
        for arm in list(goals):
            if arm == active_key:
                continue
            if arm not in idle_reference:
                measured = None
                if reading is not None:
                    eef = reading.get("eef") if hasattr(reading, "get") else None
                    if eef is not None and arm in eef:
                        measured = np.asarray(eef[arm], dtype=np.float64)
                if measured is None:
                    buffered = buffers["measured_eef"]
                    if not buffered:
                        continue
                    measured = buffered[-1][0 if arm == "left" else 1]
                idle_reference[arm] = base_local_hold_reference(
                    state.base_pose_world, measured)
            goals[arm] = project_base_local(idle_reference[arm], state.base_pose_world)
        return goals

    def exempt_mask(names, boxes, source_index):
        """构造 (球体, 障碍) 豁免掩码，只豁免指定球体，肘/腕与闲置臂始终受保护。"""
        if not exempt_spec:
            return None
        mask = np.zeros((len(names), len(boxes)), dtype=bool)
        for col, item in enumerate(boxes):
            windows, spheres = exempt_spec.get(str(item.name), ((), ()))
            if not any(lo <= source_index <= hi for lo, hi in windows):
                continue
            for row, sphere_name in enumerate(names):
                if not spheres or sphere_name in spheres:
                    mask[row, col] = True
        return mask if mask.any() else None

    def guard_inequalities(state, q21, source_index):
        """构造当前步的球体避障不等式；无激活对时返回 None。"""
        if not guard_spheres or not arm_obstacles:
            return None, 0
        boxes = list(arm_obstacles)
        if not boxes:
            return None, 0
        poses = runtime.kinematic_model.compute_link_poses_world(
            state.base_pose_world, q21, guard_links)
        jacobians = runtime.kinematic_model.compute_link_linear_jacobians_world(
            state.base_pose_world, q21, guard_links)
        centers = []
        jacs = []
        radii = []
        names = []
        for spec in guard_spheres:
            link = str(spec["link"])
            offset = np.asarray(spec.get("offset", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(-1)[:3]
            pose = poses[link]
            centers.append(pose[:3, :3] @ offset + pose[:3, 3])
            jacs.append(jacobians[link])
            radii.append(float(spec.get("radius", 0.04)))
            names.append(str(spec.get("name", link)))
        matrix, lows, highs, _debug = build_spatial_clearance_inequalities(
            np.asarray(centers, dtype=np.float64), jacs, boxes, radii,
            influence_distance_m=arm_obstacle_influence_m,
            gain=arm_obstacle_gain, sphere_names=names,
            exempt=exempt_mask(names, boxes, int(source_index)))
        if not matrix.shape[0]:
            return None, 0
        return (matrix, lows, highs), int(matrix.shape[0])
    if contact_probe is None:
        mapping = link_object_map(env)

        def probe():
            """默认探针：复用单次构建的场景 link 映射采样当前步接触对。"""
            return sample_pnp_contacts(env, robot, sand, box, link_map=mapping)
    else:
        probe = contact_probe
    executed = 0
    failure = None
    failure_message = None
    grasp_step = release_step = None
    grasp_source = release_source = None
    held_before = False
    first_wait = pre_release_wait = None

    def step_once(left_target, right_target, gripper_values, source_index):
        """执行一个 QP 控制步；返回右臂 ``(位置误差, 转角误差)`` 或 None。"""
        nonlocal executed, failure, failure_message, grasp_step, release_step, grasp_source, release_source, held_before
        reading = runtime.read()
        state = capture_robot_state(runtime, reading=reading, include_relative_eef=False)
        q21 = runtime.q21(reading)
        nonlocal posture_reference
        if posture_reference is None:
            posture_reference = np.asarray(q21, dtype=float).copy()
        goals = {"left": left_target, "right": right_target}
        if idle_active:
            goals = hold_idle_arms(state, goals, reading)
        extra = None
        active_obstacles = 0
        if base_obstacles:
            matrix, lows, highs, debug = build_base_obstacle_inequalities(
                state.base_pose_world, base_obstacles,
                base_radius_m=base_radius_m, margin_m=base_obstacle_margin_m,
                influence_distance_m=base_obstacle_influence_m,
                approach_gain=base_obstacle_gain)
            if matrix.shape[0]:
                extra = (matrix, lows, highs)
                active_obstacles = int(sum(1 for item in debug if item.get("active")))
        spatial_extra, spatial_rows = guard_inequalities(state, q21, source_index)
        if spatial_extra is not None:
            if extra is None:
                extra = spatial_extra
            else:
                extra = (
                    np.vstack([extra[0], spatial_extra[0]]),
                    np.concatenate([extra[1], spatial_extra[1]]),
                    np.concatenate([extra[2], spatial_extra[2]]),
                )
        solution = solve_whole_body_velocity(
            runtime.kinematic_model, qp, state.base_pose_world, q21, goals,
            frozen=effective_frozen,
            base_weight_cap=qp.base_weight_cap, extra_inequalities=extra,
            posture_reference=posture_reference)
        if solution.get("status") != "SOLVED" or solution.get("u") is None:
            failure = f"SOLVER_{solution.get('status')}"
            failure_message = solution.get("message")
            return None
        buffers["base_obstacle_active"].append(active_obstacles)
        buffers["arm_obstacle_active"].append(spatial_rows)
        buffers["q21"].append(q21)
        commands = {arm: float(gripper_values[i]) for i, arm in enumerate(ARMS)}
        action = map_body_velocity_to_environment_action(
            state, solution["u"], runtime.controller_contract, control_dt, commands)
        goals_array = _arm_targets(goals)
        buffers["targets"].append(goals_array)
        buffers["base_pose"].append(state.base_pose_world)
        buffers["object_pose"].append(pose_to_matrix_xyzw(
            _numpy(sand.get_position()), _numpy(sand.get_orientation())))
        if box is not None:
            buffers["box_pose"].append(pose_to_matrix_xyzw(
                _numpy(box.get_position()), _numpy(box.get_orientation())))
        else:
            buffers["box_pose"].append(np.eye(4))
        buffers["gripper"].append([commands[arm] for arm in ARMS])
        buffers["source_index"].append(int(source_index))
        terminated, truncated = runtime.act(action)
        after = runtime.read()
        contacts = probe()
        buffers["contact_robot_box"].append(bool(contacts.get("robot_box", False)))
        buffers["contact_robot_object"].append(bool(contacts.get("robot_object", False)))
        buffers["contact_object_box"].append(bool(contacts.get("object_box", False)))
        available = bool(contacts.get("available", False))
        buffers["contact_probe_available"].append(available)
        if (buffers["contact_robot_box"][-1] or buffers["contact_robot_object"][-1]
                or buffers["contact_object_box"][-1]):
            event = {"step": executed, "source_index": int(source_index)}
            event.update(contacts)
            contact_events.append(event)
        measured = _arm_targets({arm: after["eef"][arm] for arm in ARMS})
        buffers["measured_eef"].append(measured)
        positions = []
        rotations = []
        for arm in range(2):
            position_error, rotation_error = end_effector_error(
                measured[arm], goals_array[arm])
            positions.append(position_error)
            rotations.append(rotation_error)
        buffers["position_error_m"].append(positions)
        buffers["rotation_error_rad"].append(rotations)
        held = sand in (getattr(robot, "_ag_obj_in_hand", {}) or {}).values()
        if held and not held_before:
            grasp_step = executed
            grasp_source = int(source_index)
        if held_before and not held and grasp_step is not None and release_step is None:
            release_step = executed
            release_source = int(source_index)
        held_before = held
        executed += 1
        active_arm_index = 0 if str(active_arm).strip().lower() == "left" else 1
        if frame_writer is not None and (save_all_frames or executed == 1
                                         or (grasp_step is not None and executed == grasp_step + 1)):
            submit_frame(executed - 1)
        if terminated or truncated:
            failure = "ENVIRONMENT_TERMINATED"
            return None
        return float(positions[active_arm_index]), float(rotations[active_arm_index])

    def converge(left_target, right_target, gripper_values, source_index, budget=None, allow_zero=False):
        """在给定路点上重夂 QP 步，直到活动臂到位或达到步数预算。

        ``budget=None`` 时沿用旧行为（预算取 ``wait_steps`` 且至少走一步）；
        ``allow_zero=True`` 时先用上一步实测末端与目标算误差，已达标则 0 额外步放行。
        """
        limit = max(0, int(wait_steps if budget is None else budget))
        stats = {"requested_steps": int(limit), "executed_steps": 0,
                 "converged": False, "final_error": None, "source_index": int(source_index)}
        if allow_zero and buffers["measured_eef"]:
            active_index = 0 if str(active_arm).strip().lower() == "left" else 1
            target = left_target if active_index == 0 else right_target
            position_error, rotation_error = end_effector_error(
                buffers["measured_eef"][-1][active_index], np.asarray(target, dtype=np.float64))
            stats["final_error"] = [float(position_error), float(rotation_error)]
            if position_error <= POSITION_TOL_M and rotation_error <= ROTATION_TOL_RAD:
                stats["converged"] = True
                return stats
        for _ in range(limit):
            result = step_once(left_target, right_target, gripper_values, source_index)
            stats["executed_steps"] += 1
            if result is None:
                break
            stats["final_error"] = [result[0], result[1]]
            if result[0] <= POSITION_TOL_M and result[1] <= ROTATION_TOL_RAD:
                stats["converged"] = True
                break
        return stats

    started_at = time.perf_counter()
    elapsed_s = 0.0
    try:
        if approach_replay:
            # 逐帧重放接近段：不做单目标伺服，从帧 0 起按源目标逐帧跟踪（0..start_index 全走）。
            start = 0
        else:
            if wait_steps > 0 and count:
                first_wait = converge(command_targets[start_index, 0], command_targets[start_index, 1],
                                      source.gripper[start_index], start_index)
            start = start_index + 1 if (wait_steps > 0 and count) else start_index
        for index in range(start, count):
            if failure is not None:
                break
            gate_hit = gate_wait_steps > 0 and index in gate_set and executed > 0
            if gate_hit:
                # 门控只做「闭爪/开爪前的原地伺服」，伺服完仍执行当前帧；
                # 若在此直接 continue，整条轨迹会平移一帧（实测 grasp/release 从 328/662 变 327/660）。
                pre_value = source.gripper[index - 1] if index > 0 else source.gripper[index]
                stats = converge(command_targets[index, 0], command_targets[index, 1],
                                 pre_value, index, budget=int(gate_wait_steps), allow_zero=True)
                stats["step"] = int(index)
                gate_waits.append(stats)
            elif (wait_steps > 0 and source.release_step is not None
                    and index == source.release_step - 1):
                pre_release_wait = converge(
                    command_targets[index, 0], command_targets[index, 1], source.gripper[index], index)
                continue
            step_once(command_targets[index, 0], command_targets[index, 1], source.gripper[index], index)
        if executed:
            submit_frame(executed - 1)
    except BaseException:
        # 中途异常也要 flush 后台写盘线程，写盘失败作为后续异常显式抛出。
        if frame_writer is not None:
            frame_writer.flush()
        raise
    else:
        if frame_writer is not None:
            frame_writer.flush()
    finally:
        elapsed_s = time.perf_counter() - started_at

    targets = np.asarray(buffers["targets"], dtype=np.float64) if executed else np.zeros((0, 2, 4, 4))
    measured = np.asarray(buffers["measured_eef"], dtype=np.float64) if executed else np.zeros((0, 2, 4, 4))
    object_pose = np.asarray(buffers["object_pose"], dtype=np.float64) if executed else np.zeros((0, 4, 4))
    box_pose = np.asarray(buffers["box_pose"], dtype=np.float64) if executed else np.zeros((0, 4, 4))
    base_pose = np.asarray(buffers["base_pose"], dtype=np.float64) if executed else np.zeros((0, 4, 4))
    positions = np.asarray(buffers["position_error_m"], dtype=np.float64) if executed else np.zeros((0, 2))
    rotations = np.asarray(buffers["rotation_error_rad"], dtype=np.float64) if executed else np.zeros((0, 2))
    grippers = np.asarray(buffers["gripper"], dtype=np.float64) if executed else np.zeros((0, 2))
    source_indices = np.asarray(buffers["source_index"], dtype=np.int64) if executed else np.zeros((0,), dtype=np.int64)
    q21 = np.asarray(buffers["q21"], dtype=np.float64) if executed else np.zeros((0, 21))
    contact_flags = {
        key: (np.asarray(buffers[key], dtype=bool) if executed else np.zeros(0, dtype=bool))
        for key in ("contact_robot_box", "contact_robot_object",
                    "contact_object_box", "contact_probe_available")
    }
    base_obstacle_active = (np.asarray(buffers["base_obstacle_active"], dtype=np.int64)
                            if executed else np.zeros(0, dtype=np.int64))
    arm_obstacle_active = (np.asarray(buffers["arm_obstacle_active"], dtype=np.int64)
                           if executed else np.zeros(0, dtype=np.int64))

    if executed:
        final_object = object_pose[executed - 1]
    else:
        final_object = pose_to_matrix_xyzw(_numpy(sand.get_position()),
                                           _numpy(sand.get_orientation()))
    final_position = final_object[:3, 3]
    box_position = _numpy(box.get_position()) if box is not None else None
    # 自描述：config 全字段 + 实际生效的 cap/后端/预设/YAML 来源与冻结列，避免以后加字段漏记。
    qp_config = qp_bundle_snapshot(bundle)
    qp_config.update({
        "control_dt": float(control_dt),
        "approach_replay": bool(approach_replay),
        "cap_base_linear": float(qp.cap_base_linear),
        "base_weight_cap": float(qp.base_weight_cap),
    })
    avoidance = {
        "enabled": bool(base_obstacles),
        "obstacle_names": [str(item.name) for item in (base_obstacles or [])],
        "base_radius_m": float(base_radius_m),
        "margin_m": float(base_obstacle_margin_m),
        "influence_distance_m": float(base_obstacle_influence_m),
        "approach_gain": float(base_obstacle_gain),
    }
    arm_avoidance = {
        "enabled": bool(guard_spheres) and bool(arm_obstacles),
        "obstacle_names": [str(item.name) for item in (arm_obstacles or [])],
        "spheres": [
            {
                "name": str(item.get("name", item.get("link"))),
                "link": str(item["link"]),
                "radius_m": float(item.get("radius", 0.0)),
                "offset": [float(v) for v in np.asarray(
                    item.get("offset", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(-1)[:3]],
            }
            for item in guard_spheres
        ],
        "influence_distance_m": float(arm_obstacle_influence_m),
        "gain": float(arm_obstacle_gain),
        "exempt_spec": {name: {"windows": [[lo, hi] for lo, hi in windows],
                                 "spheres": list(spheres)}
                        for name, (windows, spheres) in exempt_spec.items()},
    }
    record = {
        "executed_actions": executed,
        "planned_actions": count,
        "start_index": int(start_index),
        "failure": failure,
        "failure_message": failure_message,
        "grasp_step": grasp_step,
        "grasp_source_index": grasp_source,
        "release_step": release_step,
        "release_source_index": release_source,
        "grasp_triggered": grasp_step is not None,
        "held_at_end": bool(held_before),
        "first_wait": first_wait,
        "pre_release_wait": pre_release_wait,
        "qp_config": qp_config,
        "max_left_position_error_m": float(np.max(positions[:, 0])) if executed else None,
        "max_left_rotation_error_rad": float(np.max(rotations[:, 0])) if executed else None,
        "max_right_position_error_m": float(np.max(positions[:, 1])) if executed else None,
        "max_right_rotation_error_rad": float(np.max(rotations[:, 1])) if executed else None,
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
        "base_obstacle_active_steps": int(np.count_nonzero(base_obstacle_active)),
        "arm_obstacle_avoidance": arm_avoidance,
        "arm_obstacle_active_steps": int(np.count_nonzero(arm_obstacle_active)),
        "idle_arm_decoupled": bool(idle_active),
        "gate_waits": gate_waits,
        "capture_errors": capture_errors,
        "elapsed_s": float(elapsed_s),
    }
    np.savez_compressed(
        os.path.join(run_dir, "trajectory.npz"),
        targets=targets, measured_eef=measured,
        object_pose=object_pose, box_pose=box_pose,
        base_pose=base_pose,
        position_error_m=positions, rotation_error_rad=rotations,
        gripper=grippers, source_index=source_indices,
        base_obstacle_active=base_obstacle_active,
        arm_obstacle_active=arm_obstacle_active,
        **contact_flags,
    )
    with open(os.path.join(run_dir, "contacts.json"), "w", encoding="utf-8") as handle:
        json.dump({
            "contact_probe_available": bool(np.any(contact_flags["contact_probe_available"])),
            "executed_actions": executed,
            "events": contact_events,
        }, handle, ensure_ascii=False, indent=2)
    write_posture_artifacts(run_dir, q21, base_pose, source_indices)
    return record
