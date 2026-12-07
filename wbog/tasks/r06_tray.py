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

from wbog.tasks.task_registry import (
    add_shared_execution_arguments,
    warn_unknown_arguments,
)
from wbog.core.geometry.rigid_transforms import (
    aabb_xy_margin,
    fit_delta_in_box as fit_delta_in_box_common,
    perturbed_base_pose,
    pose_to_matrix_xyzw,
    quaternion_wxyz_to_matrix,
    quaternion_xyzw_to_wxyz,
    rotation_angle_between,
    rotation_z,
    upright_tilt_deg,
)
from wbog.core.geometry.random_init import (
    BaseSamplingSpec,
    ObjectSamplingSpec,
    SurfaceRegion,
    rotated_yaw_quaternion_xyzw,
    sample_random_init_suite,
)
from wbog.data.storage.json_files import is_completed_track_dir, read_json, write_json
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
    apply_base_perturbation as _apply_base_perturbation_common,
    scene_object_by_name,
    settle_object_pose,
)
from wbog.runtime.sim.trajectory_source import (
    DecodedSourcePath,
    gate_steps_for,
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
DEFAULT_RANDOM_COUNT = 12
"""``--mode random`` 默认样本数。"""
DEFAULT_PICK_YAW_DEG = 30.0
"""物体偏航采样上界（度）：0 到该值的连续均匀区间。"""
DEFAULT_BASE_DX_MAX = 0.06
"""底盘 x 向采样半幅（米）。"""
DEFAULT_BASE_DY_MAX = 0.06
"""底盘 y 向采样半幅（米）。"""
DEFAULT_BASE_DYAW_DEG = 5.0
"""底盘偏航采样半幅（度）。"""
DRY_RUN_CUP_SURFACE = SurfaceRegion(CUP_COUNTER_NAME, (-2.40, 5.45), (-2.00, 5.95), 0.8922)
"""``--dry-run`` 自检用近似备餐台顶面：高度取自实测 ``top_z = 0.8922 m``，
xy 范围为离线占位近似（真跑一律从场景 AABB 读取，不参与任何落盘结论）。"""
DRY_RUN_TRAY_SURFACE = SurfaceRegion(TRAY_NAME, (-2.336, 5.792), (-2.029, 6.229), 0.9074, TRAY_MARGIN_M)
"""``--dry-run`` 自检用托盘顶面：xy 取自既有单测里锁定的实测托盘 AABB。"""
DRY_RUN_SOURCE_START_XY = (-2.20, 5.60)
"""``--dry-run`` 自检用杯子起点参考点（离线占位近似，真跑用源路径第 0 帧）。"""
DRY_RUN_PLACE_REFERENCE_XY = (-2.15, 5.95)
"""``--dry-run`` 自检用落点位移参考原点（离线占位近似，真跑用源路径终态）。"""
DRY_RUN_BASE_POSE = np.array([[1.0, 0.0, 0.0, -1.50],
                              [0.0, 1.0, 0.0, 5.70],
                              [0.0, 0.0, 1.0, 0.0],
                              [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
"""``--dry-run`` 自检用底盘参考位姿：x 取自实测「底盘紧贴橱柜前缘 ``x ≈ -1.50 m``」。"""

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


def tray_footprint_margin(point_xy: Sequence[float], tray_low_xy: Sequence[float],
                          tray_high_xy: Sequence[float]) -> float:
    """计算二维点到托盘 XY 包围盒边界的最小有向余量（正值表示落在托盘内）。"""
    return aabb_xy_margin(point_xy, tray_low_xy, tray_high_xy)


def fit_delta_in_box(
    delta: Sequence[float],
    reference_xy: Sequence[float],
    low_xy: Sequence[float],
    high_xy: Sequence[float],
    *,
    keep_margin_m: float = TRAY_MARGIN_M,
) -> tuple[np.ndarray, float]:
    """把三维偏移按目标区域 XY 边界等比收缩（薄转发到 rigid_transforms）。"""
    return fit_delta_in_box_common(
        delta, reference_xy, low_xy, high_xy, keep_margin_m=keep_margin_m)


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


def apply_base_perturbation(
    runtime: Any,
    source: DecodedSourcePath,
    delta: Sequence[float],
    *,
    tol_m: float = BASE_INIT_TOL_M,
    tol_deg: float = BASE_INIT_TOL_DEG,
) -> dict[str, Any]:
    """把机器人底盘初态写到扰动位姿并核对实际偏差（薄转发到 scene_probe）。"""
    return _apply_base_perturbation_common(
        runtime, np.asarray(source.base_pose, dtype=np.float64)[0], delta,
        tol_m=tol_m, tol_deg=tol_deg)


#: 旧私有名保留，避免既有调用点失效。
_apply_base_perturbation = apply_base_perturbation


def build_execution_config(
    env: Any,
    runtime: Any,
    source: DecodedSourcePath,
    *,
    qp_config: str = DEFAULT_QP_CONFIG,
    active_arm: str = "left",
    save_all_frames: bool = False,
    record_sim_states: bool = False,
) -> tuple[ExecutionConfig, dict[str, Any]]:
    """按实证安全栈口径装配 R06 左臂执行配置与避障几何（薄转发到 trajectory_stepper）。"""
    from wbog.runtime.sim.trajectory_stepper import build_safe_stack_execution_config
    from wbog.data.config.qp_config_loader import build_qp_bundle

    return build_safe_stack_execution_config(
        env, runtime, source,
        qp_bundle=build_qp_bundle(1.0 / 30.0, qp_config_path=qp_config),
        active_arm=str(active_arm),
        planar_exclude=(CUP_NAME, OTHER_CUP_NAME, TRAY_NAME),
        spatial_exclude=(CUP_NAME, TRAY_NAME),
        active_arm_exempt_names=(CUP_COUNTER_NAME, TRAY_COUNTER_NAME, TRAY_NAME),
        save_all_frames=bool(save_all_frames),
        record_sim_states=bool(record_sim_states),
        qp_config_label=qp_config,
    )


def _random_specs(
    *,
    cup_surface: SurfaceRegion,
    tray_surface: SurfaceRegion,
    keep_out_boxes: Sequence[Any],
    source_start_xy: Sequence[float],
    source_base_pose: Sequence[Sequence[float]],
    pick_yaw_deg: float = DEFAULT_PICK_YAW_DEG,
    base_dx_max: float = DEFAULT_BASE_DX_MAX,
    base_dy_max: float = DEFAULT_BASE_DY_MAX,
    base_dyaw_deg: float = DEFAULT_BASE_DYAW_DEG,
) -> dict[str, Any]:
    """把实测几何装配成随机初态采样规格（起点/落点/底盘三组）。

    输入: cup_surface 备餐台顶面、tray_surface 托盘顶面、keep_out_boxes 需避开的相邻物体
        二维 AABB、source_start_xy 源起点平面坐标、source_base_pose 源底盘位姿 (4,4)、
        pick_yaw_deg 偏航采样上界、base_dx_max/base_dy_max/base_dyaw_deg 底盘采样半幅。
    输出: ``{"pick"/"place"/"base"}`` 三份采样规格字典。
    失败行为: 区间非法时由采样层抛 ``ValueError``。
    """
    half_xy = tuple(float(item) for item in CUP_HALF_EXTENTS_M)
    pick_spec = ObjectSamplingSpec(
        name=CUP_NAME,
        surfaces=(cup_surface,),
        half_xy=half_xy,
        yaw_range_deg=(0.0, float(pick_yaw_deg)),
        keep_out_boxes=tuple(keep_out_boxes),
        reference_xy=(float(source_start_xy[0]), float(source_start_xy[1])),
        min_shift_m=0.0,
        max_shift_m=MAX_PICK_SHIFT_M,
        required_supports=(cup_surface.name,),
    )
    place_spec = ObjectSamplingSpec(
        name=f"{TRAY_NAME}_place",
        surfaces=(tray_surface,),
        half_xy=(half_xy[0], half_xy[1]),
        required_supports=(tray_surface.name,),
    )
    base_spec = BaseSamplingSpec(
        reference_pose=np.asarray(source_base_pose, dtype=np.float64),
        dx_range=(-abs(float(base_dx_max)), abs(float(base_dx_max))),
        dy_range=(-abs(float(base_dy_max)), abs(float(base_dy_max))),
        dyaw_deg_range=(-abs(float(base_dyaw_deg)), abs(float(base_dyaw_deg))),
        base_radius_m=0.40,
        clearance_m=0.03,
        face_tol_deg=abs(float(base_dyaw_deg)),
    )
    return {"pick": pick_spec, "place": place_spec, "base": base_spec}


def _dry_run_specs(
    *,
    pick_yaw_deg: float = DEFAULT_PICK_YAW_DEG,
    base_dx_max: float = DEFAULT_BASE_DX_MAX,
    base_dy_max: float = DEFAULT_BASE_DY_MAX,
    base_dyaw_deg: float = DEFAULT_BASE_DYAW_DEG,
) -> dict[str, Any]:
    """用 ``DRY_RUN_*`` 近似几何装配离线自检采样规格（不建仿真、不读录制）。"""
    return _random_specs(
        cup_surface=DRY_RUN_CUP_SURFACE,
        tray_surface=DRY_RUN_TRAY_SURFACE,
        keep_out_boxes=(),
        source_start_xy=DRY_RUN_SOURCE_START_XY,
        source_base_pose=DRY_RUN_BASE_POSE,
        pick_yaw_deg=pick_yaw_deg,
        base_dx_max=base_dx_max,
        base_dy_max=base_dy_max,
        base_dyaw_deg=base_dyaw_deg,
    )


def _cup_keep_out_boxes(other_cup_box: tuple[np.ndarray, np.ndarray] | None) -> tuple[Any, ...]:
    """把旁侧水杯的 AABB 按杯子半宽加余量膨胀成落点避让框。

    输入: other_cup_box: ``(min_xyz, max_xyz)`` 或 ``None``。
    输出: 单元素元组（元素为 ``(min_xy, max_xy)``）或空元组。
    """
    if other_cup_box is None:
        return ()
    low, high = other_cup_box
    pad = np.asarray(CUP_HALF_EXTENTS_M[:2], dtype=np.float64) + 0.02
    return ((tuple(float(v) for v in low[:2] - pad),
             tuple(float(v) for v in high[:2] + pad)),)


def _dry_run_random_proposals(
    *,
    seed: int = 0,
    count: int = DEFAULT_RANDOM_COUNT,
    pick_yaw_deg: float = DEFAULT_PICK_YAW_DEG,
    base_dx_max: float = DEFAULT_BASE_DX_MAX,
    base_dy_max: float = DEFAULT_BASE_DY_MAX,
    base_dyaw_deg: float = DEFAULT_BASE_DYAW_DEG,
) -> list[Any]:
    """纯离线生成随机样本（不建仿真、不读录制），供 ``--mode random --dry-run`` 自检。"""
    specs = _dry_run_specs(
        pick_yaw_deg=pick_yaw_deg, base_dx_max=base_dx_max,
        base_dy_max=base_dy_max, base_dyaw_deg=base_dyaw_deg)
    return sample_random_init_suite(
        np.random.default_rng(int(seed)),
        count=int(count),
        pick_spec=specs["pick"],
        place_spec=specs["place"],
        place_reference_xy=DRY_RUN_PLACE_REFERENCE_XY,
        base_spec=specs["base"],
        tag_prefix="rand",
    )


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
    from wbog.core.geometry.end_effector_targets import (
        build_candidate_targets,
        build_delta_profile,
    )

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
    record_sim_states: bool = False,
    resume: bool = False,
    dry_run: bool = False,
    mode: str = "suite",
    count: int = DEFAULT_RANDOM_COUNT,
    seed: int = 0,
    pick_yaw_deg: float = DEFAULT_PICK_YAW_DEG,
    base_dx_max: float = DEFAULT_BASE_DX_MAX,
    base_dy_max: float = DEFAULT_BASE_DY_MAX,
    base_dyaw_deg: float = DEFAULT_BASE_DYAW_DEG,
) -> dict[str, Any]:
    """在 R06 场景中执行零漂移解码、可选基线与扰动套件（``suite``）或连续随机初态（``random``）。"""
    if str(mode) not in ("suite", "random"):
        raise ValueError("mode 只能是 suite 或 random")
    if dry_run:
        if str(mode) == "random":
            proposals = _dry_run_random_proposals(
                seed=seed, count=count, pick_yaw_deg=pick_yaw_deg,
                base_dx_max=base_dx_max, base_dy_max=base_dy_max, base_dyaw_deg=base_dyaw_deg)
            return {
                "mode": "random",
                "dry_run": True,
                "count": int(count),
                "window": [int(start_frame), int(end_frame)],
                "with_baseline": bool(with_baseline),
                "samples": [item.summary() for item in proposals],
                "tracks": [],
            }
        return {
            "mode": "suite",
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
    from wbog.runtime.sim.trajectory_stepper import run_controller_trajectory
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
        cup = scene_object_by_name(env, CUP_NAME)
        other_cup = scene_object_by_name(env, OTHER_CUP_NAME)
        tray = scene_object_by_name(env, TRAY_NAME)
        cup_counter_box = aabb_min_max(scene_object_by_name(env, CUP_COUNTER_NAME).aabb)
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
            save_all_frames=save_all_frames, record_sim_states=record_sim_states)
        summary["obstacles"] = obstacles
        summary["tray_box_xy"] = [[float(tray_low[0]), float(tray_low[1])],
                                  [float(tray_high[0]), float(tray_high[1])]]
        summary_path = os.path.join(out_dir, "r06_suite.json")

        def _resumed_record(tag: str) -> dict[str, Any] | None:
            """断点续跑：已有完整记录时直接复用，不再重跑物理仿真（默认关闭）。"""
            if not resume:
                return None
            track_dir = os.path.join(out_dir, tag)
            if not is_completed_track_dir(track_dir, require_sim_states=record_sim_states):
                return None
            existing = read_json(os.path.join(track_dir, "record.json"))
            record = dict(existing) if isinstance(existing, dict) else {}
            record["resumed"] = True
            return record

        def _execute_track(tag: str, pick_init: dict[str, Any], place_delta: Sequence[float],
                           base_delta: Sequence[float], meta: dict[str, Any]) -> dict[str, Any]:
            """在已就位的物体初态上施加底盘扰动、执行 WBC 并落盘单轨记录。"""
            track_dir = os.path.join(out_dir, tag)
            os.makedirs(track_dir, exist_ok=True)
            base_init = _apply_base_perturbation(runtime, source, base_delta)
            if cameras:
                flush_render_pipeline(session.og)
            applied_place, place_scale = fit_delta_in_box(
                place_delta, source_end_pos[:2], tray_low, tray_high, keep_margin_m=TRAY_MARGIN_M)
            record: dict[str, Any] = {
                "tag": tag,
                "active_arm": str(active_arm),
                "close_start": (None if source.close_start is None else int(source.close_start)),
                "track": meta,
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

        def _execute_one(tag: str, pick_delta: Sequence[float], place_delta: Sequence[float],
                         base_delta: Sequence[float], meta: dict[str, Any]) -> dict[str, Any]:
            """套装模式单轨：先把杯子按 ``pick_delta`` 平移沉降，再交给 ``_execute_track``。"""
            cached = _resumed_record(tag)
            if cached is not None:
                return cached
            session.og.sim.load_state(copy.deepcopy(clean_state), serialized=False)
            applied_pick, pick_scale = fit_delta_in_box(
                pick_delta, source_start_pose[:2, 3], cup_counter_low, cup_counter_high,
                keep_margin_m=0.05)
            pick_init = _apply_cup_pick_perturbation(
                session.og, env, cup, source_start_pose, applied_pick)
            record = _execute_track(tag, pick_init, place_delta, base_delta, meta)
            record.update(pick_delta_applied_m=applied_pick.tolist(), pick_delta_scale=pick_scale)
            return record

        def _execute_random(proposal: Any) -> dict[str, Any]:
            """随机模式单轨：按样本瞬移+旋转杯子、四阶段落定校验，再交给 ``_execute_track``。"""
            cached = _resumed_record(proposal.tag)
            if cached is not None:
                return cached
            session.og.sim.load_state(copy.deepcopy(clean_state), serialized=False)
            base_orn = to_numpy(cup.get_orientation())
            target_orn = rotated_yaw_quaternion_xyzw(proposal.pick_yaw_deg, base_orn)
            pick_init = settle_object_pose(
                session.og, env, cup,
                np.array([float(proposal.pick_xy[0]), float(proposal.pick_xy[1]),
                          float(proposal.pick_z)], dtype=np.float64),
                target_orn,
                settle_steps=CUP_SETTLE_STEPS,
                allowed_supports=(CUP_COUNTER_NAME,),
                required_supports=tuple(proposal.required_supports),
                max_tilt_deg=CUP_TILT_PASS_DEG,
                max_slide_m=0.05,
            )
            return _execute_track(
                proposal.tag, pick_init, proposal.place_delta_m, proposal.base_delta_xy_yaw,
                proposal.summary())

        if str(mode) == "random":
            specs = _random_specs(
                cup_surface=SurfaceRegion(CUP_COUNTER_NAME, tuple(float(v) for v in cup_counter_low[:2]),
                                          tuple(float(v) for v in cup_counter_high[:2]),
                                          float(cup_counter_high[2])),
                tray_surface=SurfaceRegion(TRAY_NAME, tuple(float(v) for v in tray_low[:2]),
                                            tuple(float(v) for v in tray_high[:2]),
                                            float(tray_high[2]), TRAY_MARGIN_M),
                keep_out_boxes=_cup_keep_out_boxes(aabb_min_max(other_cup.aabb)),
                source_start_xy=source_start_pose[:2, 3],
                source_base_pose=np.asarray(source.base_pose, dtype=np.float64)[0],
                pick_yaw_deg=pick_yaw_deg,
                base_dx_max=base_dx_max,
                base_dy_max=base_dy_max,
                base_dyaw_deg=base_dyaw_deg,
            )
            proposals = sample_random_init_suite(
                np.random.default_rng(int(seed)),
                count=int(count),
                pick_spec=specs["pick"],
                place_spec=specs["place"],
                place_reference_xy=source_end_pos[:2],
                base_spec=specs["base"],
                obstacles_2d=list(execution.base_obstacles or ()),
                tag_prefix="rand",
            )
            summary["mode"] = "random"
            summary["random"] = {
                "count": int(count),
                "seed": int(seed),
                "pick_yaw_deg_max": float(pick_yaw_deg),
                "samples": [item.summary() for item in proposals],
            }
            for proposal in proposals:
                summary["tracks"].append(_execute_random(proposal))
                # 每完成一轨就刷新汇总：进程被杀时已跑的轨不会丢。
                write_json(summary_path, summary)
            write_json(summary_path, summary)
            return summary

        summary["mode"] = "suite"
        if with_baseline:
            summary["baseline_wbc"] = _execute_one(
                "baseline_wbc", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                {"tag": "baseline_wbc", "group": "baseline"})
            write_json(summary_path, summary)
        for item in suite:
            rec = _execute_one(
                item.tag, item.pick_delta_m, item.place_delta_m, item.base_delta_xy_yaw,
                item.summary())
            summary["tracks"].append(rec)
            write_json(summary_path, summary)

        # 在 safe_simulation_shutdown 退出前落盘汇总，避免 Kit 关停截断。
        write_json(summary_path, summary)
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
    parser.add_argument("--dry-run", action="store_true", help="只打印扰动套件或随机样本不建仿真")
    parser.add_argument("--resume", action="store_true",
                        help="跳过已有完整 record.json 的轨（断点续跑，默认关闭）")
    parser.add_argument("--mode", default="suite", choices=("suite", "random"),
                        help="suite=确定性扰动套件（默认，旧用法逐位一致）；random=连续随机初态")
    parser.add_argument("--count", type=int, default=DEFAULT_RANDOM_COUNT,
                        help=f"--mode random 的样本数（默认 {DEFAULT_RANDOM_COUNT}）")
    parser.add_argument("--pick-yaw-deg", type=float, default=DEFAULT_PICK_YAW_DEG,
                        help=f"物体偏航采样上界（度，默认 {DEFAULT_PICK_YAW_DEG}）")
    parser.add_argument("--base-dx-max", type=float, default=DEFAULT_BASE_DX_MAX,
                        help=f"底盘 x 向采样半幅（米，默认 {DEFAULT_BASE_DX_MAX}）")
    parser.add_argument("--base-dy-max", type=float, default=DEFAULT_BASE_DY_MAX,
                        help=f"底盘 y 向采样半幅（米，默认 {DEFAULT_BASE_DY_MAX}）")
    parser.add_argument("--base-dyaw-deg", type=float, default=DEFAULT_BASE_DYAW_DEG,
                        help=f"底盘偏航采样半幅（度，默认 {DEFAULT_BASE_DYAW_DEG}）")

    add_shared_execution_arguments(parser, task_side=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：解析参数、筛选扰动套件（或随机样本）并执行。

    输入: argv: 命令行参数序列；``None`` 时取 ``sys.argv[1:]``。
    输出: 成功返回 0。
    失败行为: 参数非法时 ``argparse`` 退出；标签不存在时抛 ``SystemExit``。
    """
    # argv 为 None 时必须让 argparse 自己读 sys.argv[1:]，否则 python -m 调用会静默丢参。
    args, unknown = build_parser().parse_known_args(None if argv is None else list(argv))
    warn_unknown_arguments(unknown, task_id="r06_tray")
    mode = str(args.mode)
    suite = build_r06_perturbation_suite(args.seed)
    if mode == "random":
        suite = []
    elif args.baseline_only:
        suite = []
    elif args.tags:
        wanted = [tag.strip() for tag in str(args.tags).split(",") if tag.strip()]
        suite = [item for item in suite if item.tag in wanted]
        if not suite:
            raise SystemExit(f"没有匹配的 R06 扰动标签: {args.tags}")
    elif not args.all:
        suite = suite[:1]
    with_baseline = bool(not args.skip_baseline and mode == "suite")
    result = run_suite(
        suite,
        out_dir=args.out,
        recording=args.recording,
        source_npz=args.source_npz,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        qp_config=args.qp_config,
        active_arm=args.active_arm,
        with_baseline=with_baseline,
        camera=args.camera,
        save_all_frames=bool(args.save_all_frames),
        record_sim_states=bool(args.record_sim_states),
        resume=bool(args.resume),
        dry_run=args.dry_run,
        mode=mode,
        count=int(args.count),
        seed=int(args.seed),
        pick_yaw_deg=float(args.pick_yaw_deg),
        base_dx_max=float(args.base_dx_max),
        base_dy_max=float(args.base_dy_max),
        base_dyaw_deg=float(args.base_dyaw_deg),
    )
    payload: dict[str, Any] = {
        "out": args.out,
        "mode": mode,
        "tracks": len(result["tracks"]),
        "with_baseline": with_baseline,
        "dry_run": bool(result.get("dry_run")),
    }
    if result.get("samples") is not None:
        payload["samples"] = len(result["samples"])
        if result.get("dry_run"):
            payload["sample_summaries"] = list(result["samples"])
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
