"""R06 双杯托盘左手装杯增广：零漂移真值源路径 + 起点/落点/底盘组合扰动套件。

本模块单文件极薄接入组内真实 L3 任务 ``r06-tray_000008_run``（``Merom_1_int``，93 物体），
聚焦厨房备餐台左手抓第一只水杯 ``carry_cup_1`` 放入托盘 ``carry_tray`` 的 800 帧窗口
（录制帧 ``1820..2620``，跳过 ``1788..1804`` 空抓并避开后段人手碰倒杯子区间），
首次验证全栈在 ``active_arm="left"`` + 零漂移 HDF5 真值解码 + 三维（起点/落点/底盘）
组合扰动下的端到端闭环。

独有逻辑仅三块，其余能力全部复用通用深模块：
  1. 变长状态零漂移源路径解码：录制 ``state_size`` 在未吸附（1968）与吸附（1987）间切换，
     按逐帧真实长度切片喂入 ``record_source_path_from_hdf5_states`` 消除开环底盘积分漂移；
  2. 12 轨确定性三维扰动套件：``pick_only``（杯子在备餐台偏移）/ ``place_only``（托盘内
     目标落点偏移）/ ``combo``（起落点 + 机器人底盘初态安全偏移）各 4 条；
  3. 杯子直立倾角、托盘足迹余量与旁侧水杯（``carry_cup_0``）扰动指标采集，并在
     ``safe_simulation_shutdown`` 退出前落盘完整汇总。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from wbog.core.geometry.rigid_transforms import (
    pose_to_matrix_xyzw,
    quaternion_wxyz_to_matrix,
    quaternion_xyzw_to_wxyz,
    rotation_angle_between,
)
from wbog.data.storage.json_files import write_json
from wbog.runtime.robots.r1pro_kinematics import default_guard_spheres, resolve_guard_spheres
from wbog.runtime.sim.environment import (
    build_l3_environment_config,
    create_omnigibson_session,
    missing_object_classes,
    read_l3_recording_scene,
    safe_simulation_shutdown,
)
from wbog.runtime.sim.r1pro_robot_runtime import R1ProRobotRuntime
from wbog.runtime.sim.scene_probe import (
    aabb_min_max,
    extract_planar_obstacles,
    extract_spatial_obstacles,
)
from wbog.runtime.sim.trajectory_source import (
    DecodedSourcePath,
    load_source_path_npz,
    record_source_path_from_hdf5_states,
    to_numpy,
)

if TYPE_CHECKING:
    from wbog.runtime.sim.trajectory_stepper import ExecutionConfig

DEFAULT_RECORDING = "data/behavior/l3_recordings/r06-tray_000008_run/recording.hdf5"
DEFAULT_QP_CONFIG = "configs/control/pink_t11_upright.yaml"
CUP_NAME = "carry_cup_1"
OTHER_CUP_NAME = "carry_cup_0"
TRAY_NAME = "carry_tray"
CUP_COUNTER_NAME = "bottom_cabinet_slgzfc_0"
TRAY_COUNTER_NAME = "bottom_cabinet_slgzfc_1"

DEFAULT_START_FRAME = 1820
DEFAULT_END_FRAME = 2620
CUP_HALF_EXTENTS_M = (0.04, 0.04, 0.05)
TRAY_MARGIN_M = 0.05
CUP_SETTLE_STEPS = 30
CUP_TILT_PASS_DEG = 20.0
MAX_PICK_SHIFT_M = 0.14
MAX_PLACE_SHIFT_M = 0.22
MAX_BASE_SHIFT_M = 0.08
MAX_BASE_YAW_DEG = 6.0
BASE_INIT_TOL_M = 0.05
BASE_INIT_TOL_DEG = 2.0
FULL_WINDOW = ((0, 10**6),)

#: 备餐台 ``bottom_cabinet_slgzfc_0`` 安全区内杯子起点偏移（避开旁侧 ``carry_cup_0`` 与台面边缘）。
PICK_DELTAS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("deep", (-0.05, 0.0, 0.0)),
    ("near", (0.04, 0.0, 0.0)),
    ("outer", (0.0, -0.08, 0.0)),
    ("diag", (-0.04, -0.06, 0.0)),
)
#: 托盘 ``carry_tray`` 内部安全区落点偏移（源落点位于托盘偏 -Y 侧，向 +Y 与 -X 均有充裕空间）。
PLACE_DELTAS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("center", (0.0, 0.08, 0.0)),
    ("far_y", (0.0, 0.14, 0.0)),
    ("deep_x", (-0.05, 0.04, 0.0)),
    ("deep_y", (-0.04, 0.11, 0.0)),
)
#: 机器人底盘安全区初态扰动（仅向台面外 +X 或沿台面 ±Y，严禁朝 -X 挤撞橱柜）。
BASE_DELTAS: tuple[tuple[float, float, float], ...] = (
    (0.05, 0.0, 0.0),
    (0.0, -0.05, 4.0),
    (0.04, 0.04, -4.0),
    (0.06, -0.04, 0.0),
)


@dataclass(frozen=True)
class R06Perturbation:
    """一条 R06 扰动方案：杯子起点偏移 + 托盘内落点偏移 + 底盘初态偏移。"""

    tag: str
    group: str
    pick_delta_m: tuple[float, float, float]
    place_delta_m: tuple[float, float, float]
    base_delta_xy_yaw: tuple[float, float, float]

    def summary(self) -> dict[str, Any]:
        """返回可直接写盘 JSON 的扰动摘要。"""
        return {
            "tag": self.tag,
            "group": self.group,
            "pick_delta_m": [float(v) for v in self.pick_delta_m],
            "place_delta_m": [float(v) for v in self.place_delta_m],
            "base_delta_xy_yaw": [float(v) for v in self.base_delta_xy_yaw],
        }


def build_r06_perturbation_suite(seed: int = 0) -> list[R06Perturbation]:
    """构造 12 条确定性三维扰动套件（``pick_only`` / ``place_only`` / ``combo`` 各 4 条）。

    输入: seed: 控制打乱配对的随机种子，相同种子恒得同一套方案。
    输出: 长度为 12 的 ``R06Perturbation`` 列表。
    失败行为: seed 非整数时由 ``random.Random`` 抛 ``TypeError``。
    """
    rng = random.Random(seed)
    picks = list(PICK_DELTAS)
    places = list(PLACE_DELTAS)
    bases = list(BASE_DELTAS)
    rng.shuffle(picks)
    rng.shuffle(places)
    rng.shuffle(bases)
    suite: list[R06Perturbation] = []
    for index, (name, delta) in enumerate(picks):
        suite.append(R06Perturbation(
            f"r06_pick_{name}_{index:02d}", "pick_only",
            tuple(float(v) for v in delta), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    for index, (name, delta) in enumerate(places):
        suite.append(R06Perturbation(
            f"r06_place_{name}_{index:02d}", "place_only",
            (0.0, 0.0, 0.0), tuple(float(v) for v in delta), (0.0, 0.0, 0.0)))
    for index, (place_name, place_delta) in enumerate(places):
        _, pick_delta = picks[index]
        base_delta = bases[index]
        suite.append(R06Perturbation(
            f"r06_combo_{place_name}_{index:02d}", "combo",
            tuple(float(v) for v in pick_delta),
            tuple(float(v) for v in place_delta),
            tuple(float(v) for v in base_delta)))
    validate_r06_perturbation_suite(suite)
    return suite


def validate_r06_perturbation_suite(suite: Sequence[R06Perturbation]) -> None:
    """校验 R06 扰动套件的条数、分组、唯一性与幅值红线。"""
    if len(suite) != 12:
        raise ValueError(f"R06 扰动套件必须为 12 条，实际 {len(suite)}")
    tags = [item.tag for item in suite]
    if len(set(tags)) != len(tags):
        raise ValueError("R06 扰动标签重复")
    counts = {"pick_only": 0, "place_only": 0, "combo": 0}
    for item in suite:
        if item.group not in counts:
            raise ValueError(f"未知 R06 扰动分组: {item.group}")
        counts[item.group] += 1
        pick_norm = float(np.linalg.norm(item.pick_delta_m))
        place_norm = float(np.linalg.norm(item.place_delta_m))
        dx, dy, dyaw = item.base_delta_xy_yaw
        if pick_norm > MAX_PICK_SHIFT_M:
            raise ValueError(f"{item.tag} 起点偏移过大: {pick_norm:.3f} m")
        if place_norm > MAX_PLACE_SHIFT_M:
            raise ValueError(f"{item.tag} 落点偏移过大: {place_norm:.3f} m")
        if max(abs(dx), abs(dy)) > MAX_BASE_SHIFT_M or abs(dyaw) > MAX_BASE_YAW_DEG:
            raise ValueError(f"{item.tag} 底盘扰动越界: {(dx, dy, dyaw)}")
        if dx < -1e-6:
            raise ValueError(f"{item.tag} 禁止朝 -X 橱柜方向负向偏移底盘: dx={dx}")
        if item.group == "pick_only" and (pick_norm == 0.0 or place_norm != 0.0 or any((dx, dy, dyaw))):
            raise ValueError(f"{item.tag} 应仅扰动起点")
        if item.group == "place_only" and (place_norm == 0.0 or pick_norm != 0.0 or any((dx, dy, dyaw))):
            raise ValueError(f"{item.tag} 应仅扰动落点")
        if item.group == "combo" and (place_norm == 0.0 or not any((dx, dy, dyaw))):
            raise ValueError(f"{item.tag} 应叠加落点与底盘扰动")
    for group, count in counts.items():
        if count != 4:
            raise ValueError(f"分组 {group} 应为 4 条，实际 {count}")


def rotation_z(degrees: float) -> np.ndarray:
    """返回绕世界 z 轴旋转的 3x3 矩阵。"""
    angle = float(np.deg2rad(degrees))
    if not np.isfinite(angle):
        raise ValueError("旋转角必须有限")
    cos, sin = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def perturbed_base_pose(source_base_pose: np.ndarray, delta: Sequence[float]) -> np.ndarray:
    """把底盘初态按 (dx, dy, dyaw_deg) 平移并绕世界 z 轴旋转。"""
    pose = np.asarray(source_base_pose, dtype=np.float64)
    if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
        raise ValueError("底盘位姿必须是有限 (4, 4) 矩阵")
    dx, dy, dyaw = (float(v) for v in delta)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rotation_z(dyaw) @ pose[:3, :3]
    out[:3, 3] = pose[:3, 3] + np.array([dx, dy, 0.0], dtype=np.float64)
    return out


def upright_tilt_deg(quat_xyzw: Sequence[float]) -> float:
    """由物体世界系 xyzw 四元数计算相对世界 +Z 轴的直立倾角（度，0° 为完全正立）。"""
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(-1)[:4]
    norm = float(np.linalg.norm(q))
    if not np.all(np.isfinite(q)) or norm < 1e-12:
        raise ValueError(f"非法四元数: {quat_xyzw!r}")
    rot = quaternion_wxyz_to_matrix(quaternion_xyzw_to_wxyz(q / norm))
    return float(np.degrees(np.arccos(np.clip(rot[2, 2], -1.0, 1.0))))


def tray_footprint_margin(point_xy: Sequence[float], tray_low_xy: Sequence[float],
                          tray_high_xy: Sequence[float]) -> float:
    """计算二维点到托盘 XY 包围盒边界的最小有向余量（正值表示落在托盘内）。"""
    pt = np.asarray(point_xy, dtype=np.float64)[:2]
    lo = np.asarray(tray_low_xy, dtype=np.float64)[:2]
    hi = np.asarray(tray_high_xy, dtype=np.float64)[:2]
    return float(np.min(np.concatenate([pt - lo, hi - pt])))


def fit_delta_in_box(
    delta: Sequence[float],
    reference_xy: Sequence[float],
    low_xy: Sequence[float],
    high_xy: Sequence[float],
    *,
    keep_margin_m: float = TRAY_MARGIN_M,
) -> tuple[np.ndarray, float]:
    """把三维偏移按目标区域 XY 边界等比收缩，保证目标中心留足边距。"""
    vec = np.asarray(delta, dtype=np.float64)
    if vec.shape != (3,):
        raise ValueError("delta 必须是形状 (3,) 的平移向量")
    ref = np.asarray(reference_xy, dtype=np.float64)[:2]
    lo = np.asarray(low_xy, dtype=np.float64)[:2]
    hi = np.asarray(high_xy, dtype=np.float64)[:2]
    scale = 1.0
    for axis in range(2):
        want = float(vec[axis])
        if want == 0.0:
            continue
        room = (hi[axis] - ref[axis] - keep_margin_m) if want > 0 else (ref[axis] - lo[axis] - keep_margin_m)
        room = max(0.0, float(room))
        if abs(want) > room:
            scale = min(scale, room / abs(want))
    applied = vec.copy()
    applied[:2] *= scale
    return applied, float(scale)


def slice_recording_states(
    raw_states: np.ndarray,
    state_sizes: Sequence[int] | None,
    *,
    scene_len: int | None = None,
) -> list[np.ndarray]:
    """按逐帧 ``state_size``（与可选场景长度上限）把 HDF5 变长状态切成逐帧 1D 数组列表。

    R06 录制在未吸附（1968 维）与 assisted 吸附（1987 维）之间切换，直接传整个二维块会带入尾部
    填充零；按 ``min(state_size[i], scene_len)`` 切片后可逐帧精确灌入 ``og.sim.load_state``。
    """
    arr = np.asarray(raw_states, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"raw_states 必须是二维数组，实际 {arr.shape}")
    out: list[np.ndarray] = []
    for idx in range(arr.shape[0]):
        length = int(state_sizes[idx]) if state_sizes is not None else int(arr.shape[1])
        length = min(length, int(arr.shape[1]))
        if scene_len is not None:
            length = min(length, int(scene_len))
        out.append(arr[idx, :length].copy())
    return out


def gate_steps_for(source: DecodedSourcePath) -> tuple[int, ...]:
    """给出左臂闭爪前与释放前的两个空间到位门控帧。"""
    candidates = [
        (source.close_start or 0) - 1,
        (source.release_step if source.release_step is not None else 0) - 1,
    ]
    return tuple(sorted({int(step) for step in candidates if step > 0}))


def _object(env: Any, name: str) -> Any:
    for obj in env.scene.objects:
        if obj.name == name:
            return obj
    raise ValueError(f"场景缺少物体 {name}")


def _load_window_arrays(recording: str, start: int, end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从 R06 HDF5 读出指定窗口的 ``(actions, states, state_size)``。"""
    import h5py

    with h5py.File(recording, "r") as handle:
        group = handle["data/demo_0"]
        actions = np.asarray(group["action"][int(start):int(end)], dtype=np.float64)
        states = np.asarray(group["state"][int(start):int(end)], dtype=np.float32)
        sizes = (np.asarray(group["state_size"][int(start):int(end)], dtype=np.int64)
                 if "state_size" in group else np.full(len(actions), states.shape[1], dtype=np.int64))
    return actions, states, sizes


def _apply_cup_pick_perturbation(
    og: Any,
    env: Any,
    cup: Any,
    source_pose: np.ndarray,
    pick_delta: Sequence[float],
    *,
    settle_steps: int = CUP_SETTLE_STEPS,
) -> dict[str, Any]:
    """把 ``carry_cup_1`` 平移到扰动起点并做短沉降，同时锁住机器人状态与校验直立稳定。"""
    import torch

    delta = np.asarray(pick_delta, dtype=np.float64)
    if not np.any(delta):
        pos = to_numpy(cup.get_position())
        orn = to_numpy(cup.get_orientation())
        return {
            "applied": False,
            "pose": pose_to_matrix_xyzw(pos, orn),
            "settled_pos": pos.tolist(),
            "tilt_deg": upright_tilt_deg(orn),
            "slide_m": 0.0,
            "passed": True,
        }
    robot = env.scene.robots[0]
    robot_state = robot.dump_state(serialized=False)
    target_pos = np.asarray(source_pose[:3, 3], dtype=np.float64) + delta
    source_orn = to_numpy(cup.get_orientation())
    device = cup.get_position().device
    cup.set_position_orientation(
        torch.tensor(target_pos, dtype=torch.float32, device=device),
        torch.tensor(source_orn, dtype=torch.float32, device=device),
    )
    try:
        cup.set_linear_velocity(torch.zeros(3, device=device))
        cup.set_angular_velocity(torch.zeros(3, device=device))
        cup.wake()
    except Exception:  # noqa: BLE001
        pass
    for _ in range(int(settle_steps)):
        og.sim.step_physics()
    robot.load_state(robot_state, serialized=False)
    settled_pos = to_numpy(cup.get_position())
    settled_orn = to_numpy(cup.get_orientation())
    tilt = upright_tilt_deg(settled_orn)
    slide = float(np.linalg.norm(settled_pos - target_pos))
    return {
        "applied": True,
        "pose": pose_to_matrix_xyzw(settled_pos, settled_orn),
        "target_pos": target_pos.tolist(),
        "settled_pos": settled_pos.tolist(),
        "tilt_deg": tilt,
        "slide_m": slide,
        "passed": bool(tilt <= 15.0 and slide <= 0.05),
    }


def _apply_base_perturbation(runtime: Any, source: DecodedSourcePath,
                             delta: Sequence[float]) -> dict[str, Any]:
    """把机器人底盘初态写到扰动位姿并核对实际偏差。"""
    target = perturbed_base_pose(np.asarray(source.base_pose, dtype=np.float64)[0], delta)
    if not np.any(np.asarray(delta, dtype=np.float64)):
        return {"applied": False, "target_pos": target[:3, 3].tolist(),
                "deviation_m": 0.0, "deviation_deg": 0.0, "passed": True}
    runtime.set_base_pose_world(target)
    position, quat = runtime.robot.get_position_orientation()
    achieved = np.asarray(position, dtype=np.float64).reshape(-1)[:3]
    deviation_m = float(np.linalg.norm(achieved - target[:3, 3]))
    achieved_rot = quaternion_wxyz_to_matrix(
        quaternion_xyzw_to_wxyz(np.asarray(quat, dtype=np.float64).reshape(-1)[:4]))
    deviation_deg = float(np.rad2deg(rotation_angle_between(target[:3, :3], achieved_rot)))
    return {
        "applied": True,
        "target_pos": target[:3, 3].tolist(),
        "achieved_pos": achieved.tolist(),
        "deviation_m": deviation_m,
        "deviation_deg": deviation_deg,
        "passed": bool(deviation_m <= BASE_INIT_TOL_M and deviation_deg <= BASE_INIT_TOL_DEG),
    }


def build_execution_config(
    env: Any,
    runtime: Any,
    source: DecodedSourcePath,
    *,
    qp_config: str = DEFAULT_QP_CONFIG,
    active_arm: str = "left",
    save_all_frames: bool = False,
) -> tuple[ExecutionConfig, dict[str, Any]]:
    """按实证安全栈口径装配 R06 左臂执行配置与避障几何。"""
    robot = env.scene.robots[0]
    from wbog.runtime.sim.trajectory_stepper import ExecutionConfig
    from wbog.tasks.pnp_lunchbox.controller import build_qp_bundle

    planar = extract_planar_obstacles(
        env, robot=robot, exclude_names=(CUP_NAME, OTHER_CUP_NAME, TRAY_NAME))
    spatial = extract_spatial_obstacles(
        env, robot=robot, exclude_names=(CUP_NAME, TRAY_NAME),
        fixed_only=False, min_top_z_m=0.05)
    spheres, skipped = resolve_guard_spheres(
        runtime.kinematic_model, default_guard_spheres(), radius_scale=1.0)
    arm_prefix = f"{str(active_arm).strip().lower()}_"
    active_spheres = tuple(
        str(spec["name"]) for spec in spheres if str(spec["name"]).startswith(arm_prefix))
    exempt = {
        name: {"windows": FULL_WINDOW, "spheres": active_spheres}
        for name in (CUP_COUNTER_NAME, TRAY_COUNTER_NAME, TRAY_NAME)
        if name and active_spheres
    }
    config = ExecutionConfig(
        wait_steps=0,
        approach_replay=True,
        active_arm=str(active_arm),
        decouple_idle_arm=True,
        save_all_frames=bool(save_all_frames),
        base_obstacles=planar["obstacles"],
        base_radius_m=0.40,
        base_obstacle_margin_m=0.03,
        base_obstacle_influence_m=0.25,
        base_obstacle_gain=3.0,
        arm_obstacles=spatial["obstacles"],
        arm_guard_spheres=spheres,
        arm_obstacle_influence_m=0.12,
        arm_obstacle_gain=1.0,
        arm_obstacle_exempt=exempt,
        gate_steps=gate_steps_for(source),
        gate_wait_steps=30,
        qp_bundle=build_qp_bundle(1.0 / 30.0, qp_config_path=qp_config),
    )
    summary = {
        "planar_count": len(planar["obstacles"]),
        "spatial_count": len(spatial["obstacles"]),
        "spheres": [str(spec["name"]) for spec in spheres],
        "skipped_links": sorted(set(skipped)),
        "exempt": {name: list(spec["spheres"]) for name, spec in exempt.items()},
        "gate_steps": list(config.gate_steps),
        "qp_config": qp_config,
    }
    return config, summary


def _measure_post_run_metrics(
    cup: Any,
    tray: Any,
    other_cup: Any,
    *,
    tray_start_pos: np.ndarray,
    tray_start_rot: np.ndarray,
    tray_low_xy: np.ndarray,
    tray_high_xy: np.ndarray,
    other_cup_start_pos: np.ndarray,
) -> dict[str, Any]:
    """采集成轨末帧杯子倾角、托盘足迹余量、托盘移位与旁侧杯子扰动。"""
    cup_pos = to_numpy(cup.get_position())
    cup_orn = to_numpy(cup.get_orientation())
    tray_pos = to_numpy(tray.get_position())
    tray_orn = to_numpy(tray.get_orientation())
    tray_rot = quaternion_wxyz_to_matrix(quaternion_xyzw_to_wxyz(tray_orn))
    other_pos = to_numpy(other_cup.get_position())
    other_orn = to_numpy(other_cup.get_orientation())
    margin = tray_footprint_margin(cup_pos[:2], tray_low_xy, tray_high_xy)
    return {
        "cup_final_pos": cup_pos.tolist(),
        "cup_tilt_deg": upright_tilt_deg(cup_orn),
        "cup_in_tray_xy": bool(margin >= 0.0),
        "cup_tray_margin_m": float(margin),
        "tray_displacement_m": float(np.linalg.norm(tray_pos - tray_start_pos)),
        "tray_yaw_delta_deg": float(np.rad2deg(rotation_angle_between(tray_start_rot, tray_rot))),
        "other_cup_displacement_m": float(np.linalg.norm(other_pos - other_cup_start_pos)),
        "other_cup_tilt_deg": upright_tilt_deg(other_orn),
    }


def _candidate_targets(source: DecodedSourcePath, candidate_pick_pose: np.ndarray,
                       place_delta: Sequence[float]) -> np.ndarray:
    """按起点与落点双端偏移构造 R06 双臂世界目标。"""
    from wbog.tasks.pnp_lunchbox.controller import build_delta_profile
    from wbog.tasks.pnp_lunchbox.orchestration import build_candidate_targets

    if source.grasp_step is None:
        raise ValueError("源路径缺少抓取步，无法构造增量剖面")
    delta_place = np.asarray(place_delta, dtype=np.float64)
    pick_diff = float(np.linalg.norm(candidate_pick_pose[:3, 3] - source.object_pose[0, :3, 3]))
    if pick_diff < 1e-7 and not np.any(delta_place):
        return np.asarray(source.targets, dtype=np.float64).copy()
    transforms, _ = build_delta_profile(
        source.object_pose[0], candidate_pick_pose, int(source.grasp_step),
        source.release_step, len(source.actions), place_delta=delta_place)
    return build_candidate_targets(np.asarray(source.targets, dtype=np.float64), transforms)


def run_suite(
    suite: Sequence[R06Perturbation],
    *,
    out_dir: str,
    recording: str = DEFAULT_RECORDING,
    source_npz: str | None = None,
    start_frame: int = DEFAULT_START_FRAME,
    end_frame: int = DEFAULT_END_FRAME,
    qp_config: str = DEFAULT_QP_CONFIG,
    active_arm: str = "left",
    with_baseline: bool = True,
    camera: str = "none",
    save_all_frames: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """在 R06 场景中执行零漂移解码、可选基线与三维扰动套件并落盘汇总。"""
    if dry_run:
        return {
            "dry_run": True,
            "window": [int(start_frame), int(end_frame)],
            "with_baseline": bool(with_baseline),
            "tracks": [item.summary() for item in suite],
        }
    if str(active_arm) not in ("left", "right"):
        raise ValueError("active_arm 只能是 left 或 right")
    if not os.path.exists(recording):
        raise FileNotFoundError(recording)
    if source_npz is not None and not os.path.exists(source_npz):
        raise FileNotFoundError(source_npz)

    os.makedirs(out_dir, exist_ok=True)
    from wbog.tasks.pnp_lunchbox.controller import run_controller_trajectory
    import omnigibson as og

    recording_scene = read_l3_recording_scene(recording)
    missing = missing_object_classes(recording_scene.scene)
    camera_specs: list[dict[str, Any]] = []
    if camera != "none":
        from wbog.runtime.sim.camera_specs import resolve_camera_from_task_config

        cam_spec, _key, _mode = resolve_camera_from_task_config(
            "configs/tasks/pnp_lunchbox_v1.yaml",
            selection=camera,
            robot_configs=list(recording_scene.config.get("robots") or []),
        )
        camera_specs = [cam_spec]
    config = build_l3_environment_config(
        recording_scene, keep_scene_robots=True, camera_specs=camera_specs,
        substitute_missing_classes=bool(missing))

    summary: dict[str, Any] = {
        "task": "r06_tray",
        "recording": recording,
        "window": [int(start_frame), int(end_frame)],
        "active_arm": str(active_arm),
        "missing_object_classes": dict(missing),
        "baseline_wbc": None,
        "tracks": [],
    }
    with safe_simulation_shutdown(og):
        session = create_omnigibson_session(config)
        env = session.env
        runtime = R1ProRobotRuntime(session.og, env, session.robot, session.torch)
        cameras = None
        if camera_specs:
            from wbog.runtime.sim.environment import external_cameras, flush_render_pipeline

            cameras = external_cameras(env)
        scene_len = int(np.asarray(
            session.og.sim.dump_state(serialized=True).tolist()).reshape(-1).size)
        actions, raw_states, state_sizes = _load_window_arrays(recording, start_frame, end_frame)
        sliced_states = slice_recording_states(raw_states, state_sizes, scene_len=scene_len)
        summary["scene_state_len"] = scene_len
        summary["state_size_unique"] = sorted({int(v) for v in state_sizes})

        # 恢复洁净首帧并快照作为全部轨迹的统一起点。
        session.og.sim.load_state(
            session.torch.tensor(sliced_states[0], dtype=session.torch.float32), serialized=True)
        clean_state = copy.deepcopy(session.og.sim.dump_state(serialized=False))

        if source_npz is not None:
            source = load_source_path_npz(source_npz)
            summary["source_mode"] = "loaded_npz"
            summary["source_npz"] = source_npz
        else:
            source = record_source_path_from_hdf5_states(
                env, runtime, actions, sliced_states, CUP_NAME, TRAY_NAME, out_dir,
                cameras=None, active_arm=active_arm)
            summary["source_mode"] = "hdf5_states"
            summary["source_npz"] = os.path.join(out_dir, "source_path.npz")
        summary["source"] = {
            "frames": len(source.actions),
            "close_start": source.close_start,
            "grasp_step": source.grasp_step,
            "release_step": source.release_step,
            "release_start": source.release_start,
            "decode_errors": source.decode_errors,
            "start_cup_pos": source.object_pose[0, :3, 3].tolist(),
            "end_cup_pos": source.object_pose[-1, :3, 3].tolist(),
        }

        # 回到洁净首帧采样障碍与边界真值。
        session.og.sim.load_state(copy.deepcopy(clean_state), serialized=False)
        cup = _object(env, CUP_NAME)
        other_cup = _object(env, OTHER_CUP_NAME)
        tray = _object(env, TRAY_NAME)
        cup_counter_box = aabb_min_max(_object(env, CUP_COUNTER_NAME).aabb)
        tray_box = aabb_min_max(tray.aabb)
        if cup_counter_box is None or tray_box is None:
            raise RuntimeError("无法读取备餐台或托盘包围盒")
        cup_counter_low, cup_counter_high = cup_counter_box
        tray_low, tray_high = tray_box
        tray_start_pos = to_numpy(tray.get_position()).copy()
        tray_start_rot = quaternion_wxyz_to_matrix(
            quaternion_xyzw_to_wxyz(to_numpy(tray.get_orientation())))
        other_cup_start_pos = to_numpy(other_cup.get_position()).copy()
        source_start_pose = np.asarray(source.object_pose[0], dtype=np.float64)
        source_end_pos = np.asarray(source.object_pose[-1, :3, 3], dtype=np.float64)

        execution, obstacles = build_execution_config(
            env, runtime, source, qp_config=qp_config, active_arm=active_arm,
            save_all_frames=save_all_frames)
        summary["obstacles"] = obstacles
        summary["tray_box_xy"] = [[float(tray_low[0]), float(tray_low[1])],
                                  [float(tray_high[0]), float(tray_high[1])]]

        def _execute_one(tag: str, pick_delta: Sequence[float], place_delta: Sequence[float],
                         base_delta: Sequence[float], meta: dict[str, Any]) -> dict[str, Any]:
            track_dir = os.path.join(out_dir, tag)
            os.makedirs(track_dir, exist_ok=True)
            session.og.sim.load_state(copy.deepcopy(clean_state), serialized=False)
            applied_pick, pick_scale = fit_delta_in_box(
                pick_delta, source_start_pose[:2, 3], cup_counter_low, cup_counter_high,
                keep_margin_m=0.05)
            applied_place, place_scale = fit_delta_in_box(
                place_delta, source_end_pos[:2], tray_low, tray_high, keep_margin_m=TRAY_MARGIN_M)
            pick_init = _apply_cup_pick_perturbation(
                session.og, env, cup, source_start_pose, applied_pick)
            base_init = _apply_base_perturbation(runtime, source, base_delta)
            if cameras:
                flush_render_pipeline(session.og)
            record: dict[str, Any] = {
                "tag": tag,
                "active_arm": str(active_arm),
                "close_start": (None if source.close_start is None else int(source.close_start)),
                "track": meta,
                "pick_delta_applied_m": applied_pick.tolist(),
                "pick_delta_scale": pick_scale,
                "place_delta_applied_m": applied_place.tolist(),
                "place_delta_scale": place_scale,
                "pick_init": {k: v for k, v in pick_init.items() if k != "pose"},
                "base_init": base_init,
                "initial_state_legal": bool(pick_init["passed"] and base_init["passed"]),
            }
            if not record["initial_state_legal"]:
                record.update(status="INITIAL_STATE_ILLEGAL", wbc=None)
                write_json(os.path.join(track_dir, "record.json"), record)
                return record
            targets = _candidate_targets(source, pick_init["pose"], applied_place)
            goal_pos = source_end_pos + applied_place
            record["goal_object_pos"] = goal_pos.tolist()
            wbc = run_controller_trajectory(
                env, runtime, source, targets, track_dir, CUP_NAME, TRAY_NAME,
                cameras, execution_config=execution)
            record["wbc"] = wbc
            if wbc.get("final_object_pos") is not None:
                final_pos = np.asarray(wbc["final_object_pos"], dtype=np.float64)
                record["final_error_vs_goal_m"] = float(np.linalg.norm(final_pos - goal_pos))
                record["final_xy_error_vs_goal_m"] = float(np.linalg.norm(final_pos[:2] - goal_pos[:2]))
            record["r06_metrics"] = _measure_post_run_metrics(
                cup, tray, other_cup,
                tray_start_pos=tray_start_pos,
                tray_start_rot=tray_start_rot,
                tray_low_xy=tray_low,
                tray_high_xy=tray_high,
                other_cup_start_pos=other_cup_start_pos,
            )
            record["status"] = "BASELINE" if tag == "baseline_wbc" else "EXECUTED"
            write_json(os.path.join(track_dir, "record.json"), record)
            return record

        if with_baseline:
            summary["baseline_wbc"] = _execute_one(
                "baseline_wbc", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                {"tag": "baseline_wbc", "group": "baseline"})
        for item in suite:
            rec = _execute_one(
                item.tag, item.pick_delta_m, item.place_delta_m, item.base_delta_xy_yaw,
                item.summary())
            summary["tracks"].append(rec)

        # 在 safe_simulation_shutdown 退出前落盘汇总，避免 Kit 关停截断。
        write_json(os.path.join(out_dir, "r06_suite.json"), summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """构造 R06 双杯托盘增广入口的参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="r06_tray", description="R06 双杯托盘左手装杯：零漂移真值解码 + 三维扰动增广")
    parser.add_argument("--out", default="outputs/runs/r06_suite", help="输出目录")
    parser.add_argument("--tags", default=None, help="逗号分隔的扰动标签")
    parser.add_argument("--all", action="store_true", help="执行整套 12 条扰动")
    parser.add_argument("--baseline-only", action="store_true", help="仅跑零扰动左臂 WBC 基线")
    parser.add_argument("--skip-baseline", action="store_true", help="跳过零扰动基线，直接跑扰动套件")
    parser.add_argument("--seed", type=int, default=0, help="扰动套件随机种子")
    parser.add_argument("--recording", default=DEFAULT_RECORDING, help="L3 录制 HDF5 路径")
    parser.add_argument("--source-npz", default=None, help="可选已解码源路径 npz；缺省现场零漂移解码")
    parser.add_argument("--start-frame", type=int, default=DEFAULT_START_FRAME)
    parser.add_argument("--end-frame", type=int, default=DEFAULT_END_FRAME)
    parser.add_argument("--qp-config", default=DEFAULT_QP_CONFIG, help="QP 覆盖 YAML 路径")
    parser.add_argument("--active-arm", default="left", choices=("left", "right"))
    parser.add_argument("--camera", default="none", help="回放相机：none / base / center / world")
    parser.add_argument("--dry-run", action="store_true", help="只打印扰动套件不建仿真")
    from wbog.tasks.task_registry import add_shared_execution_arguments

    add_shared_execution_arguments(parser, task_side=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：解析参数、筛选扰动套件并执行。"""
    args, _extra = build_parser().parse_known_args(list(argv or []))
    suite = build_r06_perturbation_suite(args.seed)
    if args.baseline_only:
        suite = []
    elif args.tags:
        wanted = [tag.strip() for tag in str(args.tags).split(",") if tag.strip()]
        suite = [item for item in suite if item.tag in wanted]
        if not suite:
            raise SystemExit(f"没有匹配的 R06 扰动标签: {args.tags}")
    elif not args.all:
        suite = suite[:1]
    result = run_suite(
        suite,
        out_dir=args.out,
        recording=args.recording,
        source_npz=args.source_npz,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        qp_config=args.qp_config,
        active_arm=args.active_arm,
        with_baseline=not args.skip_baseline,
        camera=args.camera,
        save_all_frames=bool(args.save_all_frames),
        dry_run=args.dry_run,
    )
    print(json.dumps({
        "out": args.out,
        "tracks": len(result["tracks"]),
        "with_baseline": not args.skip_baseline,
        "dry_run": bool(result.get("dry_run")),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
