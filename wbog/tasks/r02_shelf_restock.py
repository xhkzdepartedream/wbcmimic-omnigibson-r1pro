"""R02 超市窄过道纯物理双臂整箱补货上架与增广模块。

本模块单文件接入组内真实 L3 任务 ``r02-shelf-restock_000003``（``grocery_store_cafe``，
38 物体），聚焦 ``f=312..2500`` 干净单次上架窗（2,188 帧：双手纯物理夹紧 1.6 kg 纸箱 →
5 m 窄过道绕购物车 → 90° 转向放入货架绿槽 → 张手撤离），全面复用通用深模块：
  · 场景平地回退、物理夹爪高摩擦/驱动、物体质量/锁盖、双臂零漂移 HDF5 解码、
    两段式走廊保护偏移、S 曲线底盘速度平滑与翻覆早停、落地沉降门与连续随机初始化。

任务层仅持有 R02 实体名、已实证物理/控制常数、三维扰动套件/随机采样规格与
货架全脚印 + 1 秒静置验收逻辑。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from wbog.core.geometry.end_effector_targets import (
    build_candidate_targets,
    build_delta_profile,
)
from wbog.core.geometry.random_init import (
    BaseSamplingSpec,
    ObjectSamplingSpec,
    SurfaceRegion,
    rotated_yaw_quaternion_xyzw,
    sample_random_init_suite,
)
from wbog.core.geometry.rigid_transforms import (
    matrix_to_quaternion_wxyz,
    pose_to_matrix_xyzw,
    quaternion_wxyz_to_xyzw,
    upright_tilt_deg,
)
from wbog.data.storage.json_files import is_completed_track_dir, read_json, write_json
from wbog.runtime.sim.environment import open_l3_task_session
from wbog.runtime.sim.r1pro_robot_runtime import (
    apply_physical_gripper,
    scale_robot_joint_drives,
)
from wbog.runtime.sim.scene_probe import (
    aabb_min_max,
    apply_base_perturbation,
    lock_object_joints,
    scale_object_mass,
    scene_object_by_name,
    settle_object_pose,
)
from wbog.runtime.sim.trajectory_source import (
    DecodedSourcePath,
    load_source_path_npz,
    record_source_path_from_hdf5_states,
    to_numpy,
)
from wbog.tasks.task_registry import (
    add_shared_execution_arguments,
    warn_unknown_arguments,
)

DEFAULT_RECORDING = "data/behavior/l3_recordings/r02-shelf-restock_000003/recording.hdf5"
DEFAULT_QP_CONFIG = "configs/control/pink_t11_turn.yaml"
DEFAULT_QP_OVERRIDES: dict[str, float] = {
    "base_weight_cap": 10.0,
    "chest_pitch_max_rad": 0.45,
}

CARTON_NAME = "r02_target_carton"
RACK_NAME = "r02_target_rack"
STAGING_TABLE_NAME = "r02_staging_table"
STAGING_PEDESTAL_NAME = "r02_staging_pedestal"
NEIGHBOR_LEFT_NAME = "r02_neighbor_left"
NEIGHBOR_RIGHT_NAME = "r02_neighbor_right"
SLOT_MARKER_NAME = "r02_slot_marker"
AISLE_OBSTACLE_NAME = "r02_aisle_obstacle"

DEFAULT_START_FRAME = 312
DEFAULT_END_FRAME = 2500
GRASP_STEP = 665
PICK_END_STEP = 1050
PLACE_START_STEP = 1660
RELEASE_STEP = 1940
PHASE_OVERRIDE = (GRASP_STEP, RELEASE_STEP)

# 纯水平推深 0.24 m：消除释放前把双手向上拉离箱体的 +6 cm 过抬，把箱心稳定推进绿槽全脚印区。
BASE_PLACE_ALIGNMENT_M = (0.0, 0.24, 0.0)

# 竖直"越架沿前移抬手-与人类抬手对消-轻柔落槽"曲线（叠加在走廊偏移之上，纯竖直）。
# 实测依据：3B 默认柔顺臂驱下主箱全程只有 17..21° 后仰，但 f=1593 已抵架沿而人类要到
# f=1645..1665 才抬 +10 cm，箱底 0.683 m < 0.780 m 前沿被卡住；故在 1500..1580 先行抬 +10 cm
# 越过前沿，再在 1645..1665 与人类 source_z 的 +10 cm 精确对消（零双抬），末段微降 4 cm 落槽。
R02_GRASP_SETTLE_KEYFRAMES: tuple[tuple[int, tuple[float, float, float]], ...] = (
    (0, (0.0, 0.0, 0.0)),
    (1500, (0.0, 0.0, 0.0)),
    (1580, (0.0, 0.0, 0.10)),
    (1645, (0.0, 0.0, 0.10)),
    (1665, (0.0, 0.0, 0.0)),
    (RELEASE_STEP, (0.0, 0.0, -0.04)),
)
"""前段与 3B 逐位一致（保留 17..21° 直态），只在触架沿前抬 10 cm 并在人类抬手后归零。"""

CARTON_MASS_KG = 1.6
NEIGHBOR_MASS_KG = 3.2
GRIPPER_STATIC_FRICTION = 10.0
GRIPPER_DYNAMIC_FRICTION = 8.0
GRIPPER_MAX_EFFORT_N = 240.0
TORSO_DRIVE_JOINTS = ("torso_joint1",)
TORSO_STIFFNESS_SCALE = 4.0
TORSO_DAMPING_SCALE = 4.0
TORSO_MAX_FORCE_SCALE = 2.0

ARM_DRIVE_JOINTS = tuple(
    f"{side}_arm_joint{index}" for side in ("left", "right") for index in range(1, 8))
"""R1Pro 双臂 14 个关节名（``left_arm_joint1..7`` 与 ``right_arm_joint1..7``）。"""
"""仅登记在案，不再缩放臂驱：3D/3E 证明加强臂驱会把左右手不对称硬灌进箱体（倾角 17..21° → 43..66°），
默认柔顺臂驱才是被动缓冲。"""

def _keyframe_summary() -> list[list[float]]:
    """把关键帧曲线压成 ``[[step, dx, dy, dz], ...]``，供 summary/dry-run 回读。"""
    return [[float(step), float(delta[0]), float(delta[1]), float(delta[2])]
            for step, delta in R02_GRASP_SETTLE_KEYFRAMES]

BASE_RADIUS_M = 0.40
"""R1Pro 底盘等效圆盘半径（实测外缘半宽 0.40 m）；窄门净宽 0.862 m 仍容得下 ``0.40 + 0.02`` 的安全半径。"""
BASE_OBSTACLE_MARGIN_M = 0.02
PLANAR_HEIGHT_BAND_M = (0.05, 0.45)
BASE_ACCEL_LIMIT_MPS2 = 0.36
BASE_DECEL_LIMIT_MPS2 = 0.45
BASE_YAW_ACCEL_LIMIT_RPS2 = 0.70
BASE_YAW_DECEL_LIMIT_RPS2 = 0.90
BASE_SMOOTH_TAU_S = 0.08
MAX_BASE_TILT_ABORT_DEG = 35.0

POST_SETTLE_STEPS = 35
INIT_SETTLE_STEPS = 30
CARTON_TILT_PASS_DEG = 15.0
NEIGHBOR_TILT_PASS_DEG = 15.0
BASE_TILT_PASS_DEG = 20.0
SETTLE_DISP_PASS_M = 0.02
FOOTPRINT_INSIDE_PASS = 0.90
SLOT_CENTER_XY = (8.40, 6.72)
EVENTS_CENTER_XY = (8.4228, 6.6564)

DEFAULT_RANDOM_COUNT = 8
DEFAULT_PICK_YAW_DEG = 0.0
DEFAULT_BASE_DX_MAX = 0.12
DEFAULT_BASE_DY_MAX = 0.09
DEFAULT_BASE_DYAW_DEG = 6.0

# 仅 --dry-run 离线预览用，真跑一律从场景实时 AABB 读取。
DRY_RUN_STAGING_SURFACE = SurfaceRegion(
    STAGING_TABLE_NAME, (4.410, 5.470), (4.890, 5.790), 0.580)
DRY_RUN_SLOT_SURFACE = SurfaceRegion(
    SLOT_MARKER_NAME, (8.116, 6.360), (8.683, 7.080), 0.780)
DRY_RUN_CARTON_START_XY = (4.649, 5.627)
DRY_RUN_PLACE_REF_XY = (8.470, 6.633)
DRY_RUN_BASE_POSE = np.array([
    [1.0, 0.0, 0.0, 3.85],
    [0.0, 1.0, 0.0, 5.63],
    [0.0, 0.0, 1.0, 0.005],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)

PICK_DELTAS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("back", (-0.05, 0.0, 0.0)),
    ("left", (0.0, 0.05, 0.0)),
    ("right", (0.0, -0.03, 0.0)),
)
BASE_DELTAS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("back", (-0.12, 0.0, 0.0)),
    ("left", (-0.06, 0.08, -5.0)),
    ("right", (-0.06, -0.08, 5.0)),
)
PLACE_DELTAS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("center", (-0.06, 0.08, 0.0)),
    ("deep", (-0.03, 0.11, 0.0)),
)
COMBO_SPECS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float],
                         tuple[float, float, float]], ...] = (
    ("a", (-0.04, 0.04, 0.0), (-0.06, 0.08, 0.0), (-0.08, 0.06, -4.0)),
    ("b", (0.03, -0.04, 0.0), (-0.04, 0.06, 0.0), (-0.10, -0.06, 4.0)),
)


@dataclass(frozen=True)
class R02Perturbation:
    """一条 R02 三维扰动方案（纸箱起点偏移 + 绿槽落点附加偏移 + 底盘初态偏移）。"""

    tag: str
    group: str
    pick_delta_m: tuple[float, float, float]
    place_delta_m: tuple[float, float, float]
    base_delta_xy_yaw: tuple[float, float, float]

    def summary(self) -> dict[str, Any]:
        """返回可写盘 JSON 的扰动摘要。"""
        return {
            "tag": self.tag,
            "group": self.group,
            "pick_delta_m": [float(v) for v in self.pick_delta_m],
            "place_delta_m": [float(v) for v in self.place_delta_m],
            "base_delta_xy_yaw": [float(v) for v in self.base_delta_xy_yaw],
        }


def build_r02_perturbation_suite(seed: int = 0) -> list[R02Perturbation]:
    """构造 10 条物理安全区内确定性三维扰动套件（pick 3 / base 3 / place 2 / combo 2）。

    输入: seed: 预留随机种子（保持与其它任务套件工厂同签名，同种子结果确定）。
    输出: 长度为 10 的 ``R02Perturbation`` 列表。
    失败行为: seed 非整数时抛 ``TypeError``。
    """
    if not isinstance(seed, int):
        raise TypeError(f"seed 必须为整数，收到 {type(seed).__name__}")
    rng = random.Random(seed)
    suite: list[R02Perturbation] = []
    for idx, (name, delta) in enumerate(PICK_DELTAS):
        suite.append(R02Perturbation(
            f"r02_pick_{name}_{idx:02d}", "pick_only",
            tuple(float(v) for v in delta), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    for idx, (name, delta) in enumerate(BASE_DELTAS):
        suite.append(R02Perturbation(
            f"r02_base_{name}_{idx:02d}", "base_only",
            (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), tuple(float(v) for v in delta)))
    for idx, (name, delta) in enumerate(PLACE_DELTAS):
        suite.append(R02Perturbation(
            f"r02_place_{name}_{idx:02d}", "place_only",
            (0.0, 0.0, 0.0), tuple(float(v) for v in delta), (0.0, 0.0, 0.0)))
    for idx, (name, pick_d, place_d, base_d) in enumerate(COMBO_SPECS):
        suite.append(R02Perturbation(
            f"r02_combo_{name}_{idx:02d}", "combo",
            tuple(float(v) for v in pick_d),
            tuple(float(v) for v in place_d),
            tuple(float(v) for v in base_d)))
    if seed != 0:
        rng.shuffle(suite)
    return suite


def build_r02_random_sampling_specs(
    staging_surface: SurfaceRegion,
    slot_surface: SurfaceRegion,
    *,
    source_start_xy: Sequence[float],
    source_base_pose: np.ndarray,
    pick_yaw_deg: float = DEFAULT_PICK_YAW_DEG,
    base_dx_max: float = DEFAULT_BASE_DX_MAX,
    base_dy_max: float = DEFAULT_BASE_DY_MAX,
    base_dyaw_deg: float = DEFAULT_BASE_DYAW_DEG,
) -> dict[str, Any]:
    """装配 R02 连续随机初始化的三项规格（复用 ``wbog.core.geometry.random_init``）。

    输入: 备货台面与绿槽顶面区域、主箱起点 XY、底盘参考位姿及采样幅值。
    输出: 含 ``pick`` / ``place`` / ``base`` 三项规格的字典。
    失败行为: 负幅值由下层规格校验抛 ``ValueError``。
    """
    # 主箱宽 0.54 m 略大于备货台 0.48×0.32 m，按安全质心可落区采样（half_xy=(0,0), margin_m=0）。
    cx_min = max(float(staging_surface.min_xy[0]) + 0.17, float(source_start_xy[0]) - 0.06)
    cx_max = min(float(staging_surface.max_xy[0]) - 0.17, float(source_start_xy[0]) + 0.06)
    cy_min = max(float(staging_surface.min_xy[1]) + 0.10, float(source_start_xy[1]) - 0.03)
    cy_max = min(float(staging_surface.max_xy[1]) - 0.10, float(source_start_xy[1]) + 0.05)
    pick_region = SurfaceRegion(
        staging_surface.name,
        (cx_min, cy_min),
        (cx_max, cy_max),
        float(staging_surface.rest_z),
        margin_m=0.0,
    )
    # 落点窗口收紧到已验证包络（fp=1.0 且无顶架/无撞邻箱）：x ∈ [8.42, 8.48]、y ∈ [6.63, 6.70]。
    # 实测放宽到 x 8.38 / y 6.76 时，place_delta 的横向偏心会把箱推向左邻再弹到右架外（随机批 4/4 失败）。
    place_region = SurfaceRegion(
        slot_surface.name,
        (max(float(slot_surface.min_xy[0]) + 0.26, 8.42),
         max(float(slot_surface.min_xy[1]) + 0.27, 6.63)),
        (min(float(slot_surface.max_xy[0]) - 0.20, 8.48),
         min(float(slot_surface.max_xy[1]) - 0.32, 6.70)),
        float(slot_surface.rest_z),
        margin_m=0.0,
    )
    pick_spec = ObjectSamplingSpec(
        name=CARTON_NAME,
        surfaces=(pick_region,),
        half_xy=(0.0, 0.0),
        yaw_range_deg=(0.0, max(0.0, float(pick_yaw_deg))),
        reference_xy=(float(source_start_xy[0]), float(source_start_xy[1])),
        min_shift_m=0.0,
        max_shift_m=0.07,
        required_supports=(staging_surface.name,),
    )
    place_spec = ObjectSamplingSpec(
        name=f"{SLOT_MARKER_NAME}_place",
        surfaces=(place_region,),
        half_xy=(0.0, 0.0),
        yaw_range_deg=(0.0, 0.0),
        required_supports=(slot_surface.name,),
    )
    base_spec = BaseSamplingSpec(
        reference_pose=np.asarray(source_base_pose, dtype=np.float64),
        dx_range=(-abs(float(base_dx_max)), min(0.05, abs(float(base_dx_max)) * 0.5)),
        dy_range=(-abs(float(base_dy_max)), abs(float(base_dy_max))),
        dyaw_deg_range=(-abs(float(base_dyaw_deg)), abs(float(base_dyaw_deg))),
        base_radius_m=BASE_RADIUS_M,
        clearance_m=BASE_OBSTACLE_MARGIN_M,
    )
    return {"pick": pick_spec, "place": place_spec, "base": base_spec}


def rect_overlap_fraction(
    inner_low_xy: Sequence[float],
    inner_high_xy: Sequence[float],
    outer_low_xy: Sequence[float],
    outer_high_xy: Sequence[float],
) -> float:
    """计算二维矩形 ``inner`` 落在 ``outer`` 内的面积占比（0..1）。"""
    ix0, iy0 = float(inner_low_xy[0]), float(inner_low_xy[1])
    ix1, iy1 = float(inner_high_xy[0]), float(inner_high_xy[1])
    ox0, oy0 = float(outer_low_xy[0]), float(outer_low_xy[1])
    ox1, oy1 = float(outer_high_xy[0]), float(outer_high_xy[1])
    area = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if area <= 1e-12:
        return 0.0
    ov_x = max(0.0, min(ix1, ox1) - max(ix0, ox0))
    ov_y = max(0.0, min(iy1, oy1) - max(iy0, oy0))
    return float((ov_x * ov_y) / area)


def evaluate_r02_placement(
    *,
    carton_pos: Sequence[float],
    carton_quat_xyzw: Sequence[float],
    carton_aabb: tuple[np.ndarray, np.ndarray],
    rack_aabb: tuple[np.ndarray, np.ndarray],
    slot_aabb: tuple[np.ndarray, np.ndarray],
    post_settle_pos: Sequence[float],
    post_settle_quat_xyzw: Sequence[float],
    neighbor_end: Mapping[str, Mapping[str, Any]],
    initial_neighbor_xy: Mapping[str, Sequence[float]],
    base_max_tilt_deg: float,
    failure: str | None,
    initial_state_legal: bool,
) -> dict[str, Any]:
    """纯数值评估单条 R02 轨迹的货架全脚印、槽位、直立、邻箱与静置验收指标。

    输入: 末态与静置后主箱位姿/AABB、货架与绿槽 AABB、邻箱末态与初态、底盘最大倾角与执行状态。
    输出: 含各项实测指标及 ``passed`` 布尔判定的字典。
    失败行为: 仅做数值计算，不抛仿真异常。
    """
    c_pos = np.asarray(carton_pos, dtype=np.float64).reshape(-1)[:3]
    s_pos = np.asarray(post_settle_pos, dtype=np.float64).reshape(-1)[:3]
    c_low, c_high = carton_aabb
    r_low, r_high = rack_aabb
    sl_low, sl_high = slot_aabb
    end_tilt = float(upright_tilt_deg(np.asarray(carton_quat_xyzw, dtype=np.float64)))
    settle_tilt = float(upright_tilt_deg(np.asarray(post_settle_quat_xyzw, dtype=np.float64)))
    settle_disp = float(np.linalg.norm(s_pos - c_pos))

    footprint_frac = rect_overlap_fraction(c_low[:2], c_high[:2], r_low[:2], r_high[:2])
    full_footprint = bool(
        c_low[0] >= r_low[0] - 1e-3 and c_high[0] <= r_high[0] + 1e-3
        and c_low[1] >= r_low[1] - 1e-3 and c_high[1] <= r_high[1] + 1e-3
    )
    rack_top_z = float(r_high[2])
    on_shelf = bool(
        c_low[2] >= rack_top_z - 0.02
        and c_low[2] <= rack_top_z + 0.05
        and footprint_frac >= FOOTPRINT_INSIDE_PASS
    )
    in_green_slot = bool(
        sl_low[0] <= c_pos[0] <= sl_high[0]
        and sl_low[1] <= c_pos[1] <= sl_high[1]
        and on_shelf
    )
    slot_xy_err = float(np.linalg.norm(c_pos[:2] - np.asarray(SLOT_CENTER_XY, dtype=np.float64)))
    events_xy_err = float(np.linalg.norm(c_pos[:2] - np.asarray(EVENTS_CENTER_XY, dtype=np.float64)))

    neighbor_disp: dict[str, float] = {}
    neighbor_tilt: dict[str, float] = {}
    neighbors_ok = True
    for name, init_xy in initial_neighbor_xy.items():
        info = neighbor_end.get(name, {})
        npos = np.asarray(info.get("pos", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(-1)[:3]
        ntilt = float(info.get("tilt_deg", 180.0))
        neighbor_disp[name] = float(np.linalg.norm(npos[:2] - np.asarray(init_xy, dtype=np.float64)))
        neighbor_tilt[name] = ntilt
        if ntilt > NEIGHBOR_TILT_PASS_DEG or npos[2] < rack_top_z:
            neighbors_ok = False

    passed = bool(
        failure is None
        and initial_state_legal
        and on_shelf
        and in_green_slot
        and end_tilt <= CARTON_TILT_PASS_DEG
        and settle_tilt <= CARTON_TILT_PASS_DEG
        and settle_disp <= SETTLE_DISP_PASS_M
        and float(base_max_tilt_deg) <= BASE_TILT_PASS_DEG
        and neighbors_ok
    )
    return {
        "carton_final_xyz": [float(v) for v in c_pos],
        "carton_final_tilt_deg": end_tilt,
        "carton_post_settle_xyz": [float(v) for v in s_pos],
        "carton_post_settle_tilt_deg": settle_tilt,
        "carton_settle_disp_m": settle_disp,
        "carton_aabb_low": [float(v) for v in c_low],
        "carton_aabb_high": [float(v) for v in c_high],
        "footprint_inside_frac": footprint_frac,
        "full_footprint_on_shelf": full_footprint,
        "on_shelf": on_shelf,
        "in_green_slot": in_green_slot,
        "slot_xy_err_m": slot_xy_err,
        "events_xy_err_m": events_xy_err,
        "neighbor_disp_m": neighbor_disp,
        "neighbor_tilt_deg": neighbor_tilt,
        "neighbors_ok": neighbors_ok,
        "base_max_tilt_deg": float(base_max_tilt_deg),
        "passed": passed,
    }


def apply_r02_physics(og: Any, env: Any, robot: Any) -> dict[str, Any]:
    """对已建会话注入全部 R02 已验证物理参数（质量、锁盖、物理夹爪高摩擦、躯干与双臂加强驱动）。"""
    carton = scene_object_by_name(env, CARTON_NAME)
    n_left = scene_object_by_name(env, NEIGHBOR_LEFT_NAME)
    n_right = scene_object_by_name(env, NEIGHBOR_RIGHT_NAME)
    report: dict[str, Any] = {}
    for obj, mass_kg in ((carton, CARTON_MASS_KG), (n_left, NEIGHBOR_MASS_KG),
                         (n_right, NEIGHBOR_MASS_KG)):
        report[f"mass_{obj.name}"] = scale_object_mass(og, obj, mass_kg)
    for obj in (carton, n_left, n_right):
        report[f"lock_{obj.name}"] = lock_object_joints(og, obj, 0.0)
    report["gripper"] = apply_physical_gripper(
        og, robot,
        static_friction=GRIPPER_STATIC_FRICTION,
        dynamic_friction=GRIPPER_DYNAMIC_FRICTION,
        max_effort_n=GRIPPER_MAX_EFFORT_N,
        include_palms=True,
    )
    report["torso_drive"] = scale_robot_joint_drives(
        robot, TORSO_DRIVE_JOINTS,
        stiffness_scale=TORSO_STIFFNESS_SCALE,
        damping_scale=TORSO_DAMPING_SCALE,
        max_force_scale=TORSO_MAX_FORCE_SCALE,
    )
    # 臂驱刻意保持默认 1.0（被动柔顺）：3B 实测搬运倾角仅 17..21°，加强臂驱反把不对称灌进箱体。
    report["arm_drive"] = {"applied": False, "reason": "default compliant drives kept"}
    return report


def _slice_r02_hdf5(
    recording: str, start_frame: int, end_frame: int,
) -> tuple[np.ndarray, np.ndarray]:
    """按窗口切片读取 R02 录制的 ``action`` 与 ``state`` 数组。"""
    import h5py

    with h5py.File(recording, "r") as handle:
        states = np.asarray(handle["data/demo_0/state"][start_frame:end_frame], dtype=np.float32)
        actions = np.asarray(handle["data/demo_0/action"][start_frame:end_frame], dtype=np.float32)
    if len(states) == 0 or len(states) != len(actions):
        raise ValueError(
            f"R02 切片非法: start={start_frame} end={end_frame} "
            f"state={states.shape} action={actions.shape}")
    return actions, states


def _hold_post_settle(
    runtime: Any, steps: int = POST_SETTLE_STEPS, dt: float = 1.0 / 30.0,
) -> None:
    """在轨迹结束后以零底盘/零关节速度保持夹爪原状静置 ``steps`` 步。"""
    from wbog.runtime.robots.r1pro_action_mapping import map_body_velocity_to_environment_action
    from wbog.runtime.robots.r1pro_state import capture_robot_state

    zero_u = np.zeros(21, dtype=np.float64)
    open_cmd = {"left": 1.0, "right": 1.0}
    for _ in range(int(steps)):
        reading = runtime.read()
        state = capture_robot_state(runtime=runtime, reading=reading, include_relative_eef=False)
        action = map_body_velocity_to_environment_action(
            state, zero_u, runtime.controller_contract, dt, open_cmd)
        runtime.act(action)


def _snapshot_obj(obj: Any) -> dict[str, Any]:
    """读取场景物体的位置、xyzw 四元数与直立倾角。"""
    pos = to_numpy(obj.get_position()).reshape(-1)[:3]
    orn = to_numpy(obj.get_orientation()).reshape(-1)[:4]
    return {
        "pos": [float(v) for v in pos],
        "quat_xyzw": [float(v) for v in orn],
        "tilt_deg": float(upright_tilt_deg(orn)),
    }


def _surface_from_obj(obj: Any) -> SurfaceRegion:
    """从场景对象实时 AABB 构造 ``SurfaceRegion``。"""
    bounds = aabb_min_max(getattr(obj, "aabb", None))
    if bounds is None:
        raise ValueError(f"物体 {getattr(obj, 'name', '?')} 缺少可解析 AABB")
    low, high = bounds
    return SurfaceRegion(
        str(obj.name),
        (float(low[0]), float(low[1])),
        (float(high[0]), float(high[1])),
        float(high[2]),
    )


def resolve_r02_camera_specs(camera: str) -> list[dict[str, Any]]:
    """把 ``--camera`` 选择解析成相机规格列表。

    输入:
      · camera: 命令行机位选择；``none`` 表示完全不开相机（离线批量跑物理的最快路径）。
    输出: ``none`` 返回空列表，其余返回单个随车审阅机位规格。
    失败行为: 机位名未知时由 ``default_follow_camera_spec`` 抛 ``ValueError``。
    """
    if str(camera).strip().lower() == "none":
        return []
    from wbog.runtime.sim.camera_specs import default_follow_camera_spec

    return [default_follow_camera_spec(camera)]


def run_suite(
    suite: Sequence[R02Perturbation],
    *,
    out_dir: str,
    recording: str = DEFAULT_RECORDING,
    source_npz: str | None = None,
    start_frame: int = DEFAULT_START_FRAME,
    end_frame: int = DEFAULT_END_FRAME,
    qp_config: str = DEFAULT_QP_CONFIG,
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
    """单会话执行 R02 纯物理双臂上架基线与三维扰动套件（或连续随机初始化）。

    输入: 套件方案列表、输出目录、录制路径、切片窗口、控制配置、相机/录状态/断点续跑及随机采样参数。
    输出: 含全部轨道实测结果与通过统计的汇总字典，并逐轨刷新写入 ``<out_dir>/summary.json``。
    失败行为: 参数或场景物体缺失时抛 ``ValueError``，仿真异常经 ``open_l3_task_session`` 安全关停。
    """
    if mode not in ("suite", "random"):
        raise ValueError(f"不支持的 mode: {mode}，仅支持 suite / random")
    if dry_run:
        payload: dict[str, Any] = {
            "dry_run": True,
            "task": "r02_shelf_restock",
            "mode": mode,
            "out_dir": out_dir,
            "recording": recording,
            "window": [int(start_frame), int(end_frame)],
            "qp_config": qp_config,
            "qp_overrides": dict(DEFAULT_QP_OVERRIDES),
            "base_place_alignment_m": list(BASE_PLACE_ALIGNMENT_M),
            "place_start_step": PLACE_START_STEP,
            "grasp_settle_keyframes": _keyframe_summary(),
            "with_baseline": bool(with_baseline),
            "tracks": [item.summary() for item in suite],
        }
        if mode == "random":
            specs = build_r02_random_sampling_specs(
                DRY_RUN_STAGING_SURFACE, DRY_RUN_SLOT_SURFACE,
                source_start_xy=DRY_RUN_CARTON_START_XY,
                source_base_pose=DRY_RUN_BASE_POSE,
                pick_yaw_deg=pick_yaw_deg,
                base_dx_max=base_dx_max,
                base_dy_max=base_dy_max,
                base_dyaw_deg=base_dyaw_deg,
            )
            samples = sample_random_init_suite(
                np.random.default_rng(int(seed)),
                count=int(count),
                pick_spec=specs["pick"], place_spec=specs["place"],
                place_reference_xy=DRY_RUN_PLACE_REF_XY,
                base_spec=specs["base"], obstacles_2d=[],
                min_spacing_m=0.015, tag_prefix="r02_rand",
            )
            payload["samples"] = [item.summary() for item in samples]
        return payload

    from wbog.runtime.sim.trajectory_stepper import (
        QpRequest,
        build_safe_stack_execution_config,
        run_controller_trajectory,
    )

    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "summary.json")
    actions, states = _slice_r02_hdf5(recording, int(start_frame), int(end_frame))
    camera_specs = resolve_r02_camera_specs(camera)

    summary: dict[str, Any] = {
        "task": "r02_shelf_restock",
        "mode": mode,
        "recording": recording,
        "window": [int(start_frame), int(end_frame)],
        "frames": int(len(actions)),
        "qp_config": qp_config,
        "qp_overrides": dict(DEFAULT_QP_OVERRIDES),
        "base_place_alignment_m": list(BASE_PLACE_ALIGNMENT_M),
        "place_start_step": PLACE_START_STEP,
        "grasp_settle_keyframes": _keyframe_summary(),
        "tracks": [],
    }

    with open_l3_task_session(recording, camera_specs=camera_specs) as session:
        og, env, robot, runtime = session.og, session.env, session.robot, session.runtime
        summary["scene_object_count"] = len(env.scene.objects)
        summary["physics"] = apply_r02_physics(og, env, robot)

        carton = scene_object_by_name(env, CARTON_NAME)
        rack = scene_object_by_name(env, RACK_NAME)
        staging_table = scene_object_by_name(env, STAGING_TABLE_NAME)
        slot_marker = scene_object_by_name(env, SLOT_MARKER_NAME)
        n_left = scene_object_by_name(env, NEIGHBOR_LEFT_NAME)
        n_right = scene_object_by_name(env, NEIGHBOR_RIGHT_NAME)

        # 解码或加载零漂移双臂源路径。
        if source_npz and os.path.isfile(source_npz):
            source: DecodedSourcePath = load_source_path_npz(source_npz)
            summary["source_cache"] = source_npz
        else:
            source = record_source_path_from_hdf5_states(
                env, runtime, actions, states, CARTON_NAME, RACK_NAME, out_dir,
                active_arm="both", phase_override=PHASE_OVERRIDE,
            )
            summary["source_decode_errors"] = source.decode_errors

        # 重置至窗口起点并采样真值几何与安全栈配置。
        og.sim.load_state(session.torch.tensor(states[0], dtype=session.torch.float32),
                          serialized=True)
        rack_aabb = aabb_min_max(rack.aabb)
        slot_aabb = aabb_min_max(slot_marker.aabb)
        if rack_aabb is None or slot_aabb is None:
            raise ValueError("R02 货架或绿槽标记缺少可解析 AABB")
        initial_neighbor_xy = {
            NEIGHBOR_LEFT_NAME: to_numpy(n_left.get_position()).reshape(-1)[:2].tolist(),
            NEIGHBOR_RIGHT_NAME: to_numpy(n_right.get_position()).reshape(-1)[:2].tolist(),
        }
        source_carton_pose = np.asarray(source.object_pose[0], dtype=np.float64)
        source_base_pose = np.asarray(source.base_pose[0], dtype=np.float64)

        qp_bundle = QpRequest(
            config_path=qp_config, overrides=dict(DEFAULT_QP_OVERRIDES),
        ).bundle(1.0 / 30.0)
        execution_config, obs_summary = build_safe_stack_execution_config(
            env, runtime, source,
            qp_bundle=qp_bundle,
            active_arm="both",
            planar_exclude=(CARTON_NAME, SLOT_MARKER_NAME),
            spatial_exclude=(CARTON_NAME, SLOT_MARKER_NAME),
            active_arm_exempt_names=(
                STAGING_TABLE_NAME, RACK_NAME, NEIGHBOR_LEFT_NAME, NEIGHBOR_RIGHT_NAME),
            save_all_frames=bool(save_all_frames),
            record_sim_states=bool(record_sim_states),
            gate_wait_steps=0,
            base_radius_m=BASE_RADIUS_M,
            base_obstacle_margin_m=BASE_OBSTACLE_MARGIN_M,
            planar_height_band_m=PLANAR_HEIGHT_BAND_M,
            base_accel_limit_mps2=BASE_ACCEL_LIMIT_MPS2,
            base_decel_limit_mps2=BASE_DECEL_LIMIT_MPS2,
            base_yaw_accel_limit_rps2=BASE_YAW_ACCEL_LIMIT_RPS2,
            base_yaw_decel_limit_rps2=BASE_YAW_DECEL_LIMIT_RPS2,
            base_smooth_tau_s=BASE_SMOOTH_TAU_S,
            max_base_tilt_abort_deg=MAX_BASE_TILT_ABORT_DEG,
            qp_config_label=f"{os.path.basename(qp_config)}+bcap10+cp045",
        )
        summary["obs_summary"] = obs_summary
        cameras = getattr(session.simulation, "cameras", None) or {}

        def _execute_one(
            tag: str,
            pick_delta: Sequence[float],
            place_delta: Sequence[float],
            base_delta: Sequence[float],
            meta: Mapping[str, Any],
            *,
            pick_yaw_offset_deg: float = 0.0,
        ) -> dict[str, Any]:
            track_dir = os.path.join(out_dir, tag)
            rec_path = os.path.join(track_dir, "record.json")
            if resume and is_completed_track_dir(
                track_dir, require_sim_states=bool(record_sim_states)
            ):
                cached = read_json(rec_path)
                cached["resumed"] = True
                return cached

            os.makedirs(track_dir, exist_ok=True)
            og.sim.load_state(
                session.torch.tensor(states[0], dtype=session.torch.float32),
                serialized=True,
            )

            # 1) 物体起点偏移 + 物理沉降门。
            cand_carton_pose = copy.deepcopy(source_carton_pose)
            pick_vec = np.asarray(pick_delta, dtype=np.float64).reshape(-1)[:3]
            initial_state_legal = True
            settle_report: dict[str, Any] = {"applied": False, "passed": True}
            if np.any(pick_vec) or abs(float(pick_yaw_offset_deg)) > 1e-6:
                target_pos = source_carton_pose[:3, 3] + pick_vec
                target_quat = quaternion_wxyz_to_xyzw(
                    matrix_to_quaternion_wxyz(source_carton_pose[:3, :3]))
                if abs(float(pick_yaw_offset_deg)) > 1e-6:
                    target_quat = rotated_yaw_quaternion_xyzw(
                        float(pick_yaw_offset_deg), target_quat)
                settle_report = settle_object_pose(
                    og, env, carton, target_pos, target_quat,
                    settle_steps=INIT_SETTLE_STEPS,
                    allowed_supports=(STAGING_TABLE_NAME,),
                    required_supports=(STAGING_TABLE_NAME,),
                    max_tilt_deg=10.0,
                    max_slide_m=0.05,
                    pre_overlap_check=False,
                )
                initial_state_legal = bool(settle_report.get("passed", False))
                cand_carton_pose = pose_to_matrix_xyzw(
                    to_numpy(carton.get_position()), to_numpy(carton.get_orientation()))

            # 2) 底盘初态偏移。
            base_report = apply_base_perturbation(runtime, source_base_pose, base_delta)
            initial_state_legal = bool(initial_state_legal and base_report.get("passed", False))

            # 3) 两段式走廊保护目标变换（过道零横向漂移，转向入槽段叠加基线对齐 + 增广偏移）。
            eff_place = (
                np.asarray(BASE_PLACE_ALIGNMENT_M, dtype=np.float64)
                + np.asarray(place_delta, dtype=np.float64).reshape(-1)[:3]
            )
            transforms, _ = build_delta_profile(
                source_carton_pose, cand_carton_pose,
                grasp_step=GRASP_STEP,
                release_step=RELEASE_STEP,
                count=len(actions),
                place_delta=eff_place,
                pick_end_step=PICK_END_STEP,
                place_start_step=PLACE_START_STEP,
                offset_keyframes=R02_GRASP_SETTLE_KEYFRAMES,
            )
            command_targets = build_candidate_targets(source.targets, transforms)

            # 4) 执行闭环双臂 WBC + 末帧 1.17 s 零速静置验收。
            wbc_record = run_controller_trajectory(
                env, runtime, source, command_targets, track_dir,
                CARTON_NAME, RACK_NAME, cameras=cameras or None,
                execution_config=execution_config,
            )
            end_carton = _snapshot_obj(carton)
            end_carton_aabb = aabb_min_max(carton.aabb)
            if end_carton_aabb is None:
                raise ValueError("执行后无法读取主箱 AABB")
            _hold_post_settle(runtime, steps=POST_SETTLE_STEPS)
            post_carton = _snapshot_obj(carton)
            post_neighbors = {
                NEIGHBOR_LEFT_NAME: _snapshot_obj(n_left),
                NEIGHBOR_RIGHT_NAME: _snapshot_obj(n_right),
            }

            posture_json_path = os.path.join(track_dir, "posture.json")
            base_max_tilt = 0.0
            if os.path.isfile(posture_json_path):
                posture_data = read_json(posture_json_path)
                base_max_tilt = float(
                    ((posture_data.get("base") or {}).get("tilt_max_deg"))
                    or posture_data.get("base_max_tilt_deg") or 0.0
                )

            metrics = evaluate_r02_placement(
                carton_pos=end_carton["pos"],
                carton_quat_xyzw=end_carton["quat_xyzw"],
                carton_aabb=end_carton_aabb,
                rack_aabb=rack_aabb,
                slot_aabb=slot_aabb,
                post_settle_pos=post_carton["pos"],
                post_settle_quat_xyzw=post_carton["quat_xyzw"],
                neighbor_end=post_neighbors,
                initial_neighbor_xy=initial_neighbor_xy,
                base_max_tilt_deg=base_max_tilt,
                failure=wbc_record.get("failure"),
                initial_state_legal=initial_state_legal,
            )
            track_record: dict[str, Any] = {
                "tag": tag,
                "task": "r02_shelf_restock",
                "active_arm": "both",
                "run_dir": track_dir,
                "scene_object_count": len(env.scene.objects),
                "perturbation": dict(meta),
                "effective_place_delta_m": [float(v) for v in eff_place],
                "initial_state_legal": initial_state_legal,
                "init_settle": settle_report,
                "base_init": base_report,
                "wbc": wbc_record,
                "metrics": metrics,
                "passed": bool(metrics["passed"]),
            }
            write_json(rec_path, track_record)
            return track_record

        if mode == "random":
            specs = build_r02_random_sampling_specs(
                _surface_from_obj(staging_table),
                _surface_from_obj(slot_marker),
                source_start_xy=source_carton_pose[:2, 3],
                source_base_pose=source_base_pose,
                pick_yaw_deg=pick_yaw_deg,
                base_dx_max=base_dx_max,
                base_dy_max=base_dy_max,
                base_dyaw_deg=base_dyaw_deg,
            )
            proposals = sample_random_init_suite(
                np.random.default_rng(int(seed)),
                count=int(count),
                pick_spec=specs["pick"], place_spec=specs["place"],
                place_reference_xy=DRY_RUN_PLACE_REF_XY,
                base_spec=specs["base"],
                obstacles_2d=list(execution_config.base_obstacles or ()),
                min_spacing_m=0.015,
                tag_prefix="r02_rand",
            )
            summary["random"] = {
                "count": int(count),
                "seed": int(seed),
                "samples": [item.summary() for item in proposals],
            }
            for proposal in proposals:
                pick_d = (
                    float(proposal.pick_xy[0] - source_carton_pose[0, 3]),
                    float(proposal.pick_xy[1] - source_carton_pose[1, 3]),
                    0.0,
                )
                place_d = tuple(float(v) for v in proposal.place_delta_m)
                base_d = tuple(float(v) for v in proposal.base_delta_xy_yaw)
                rec = _execute_one(
                    proposal.tag, pick_d, place_d, base_d, proposal.summary(),
                    pick_yaw_offset_deg=float(proposal.pick_yaw_deg),
                )
                summary["tracks"].append(rec)
                write_json(summary_path, summary)
        else:
            if with_baseline:
                summary["baseline_wbc"] = _execute_one(
                    "baseline_wbc", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                    {"tag": "baseline_wbc", "group": "baseline"},
                )
                write_json(summary_path, summary)
            for item in suite:
                rec = _execute_one(
                    item.tag, item.pick_delta_m, item.place_delta_m,
                    item.base_delta_xy_yaw, item.summary(),
                )
                summary["tracks"].append(rec)
                write_json(summary_path, summary)

        passed_tracks = sum(1 for item in summary["tracks"] if item.get("passed"))
        summary["pass_summary"] = {
            "passed": passed_tracks,
            "total": len(summary["tracks"]),
            "baseline_passed": (
                None if "baseline_wbc" not in summary
                else bool(summary["baseline_wbc"].get("passed"))
            ),
        }
        write_json(summary_path, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    """构造 R02 超市双臂补货上架增广入口的参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="r02_shelf_restock",
        description="R02 纯物理双臂补货上架：零漂移真值解码 + 走廊保护三维扰动增广",
    )
    parser.add_argument("--out", default="outputs/runs/r02_suite", help="输出目录")
    parser.add_argument("--tags", default=None, help="逗号分隔的扰动标签")
    parser.add_argument("--all", action="store_true", help="执行整套 10 条确定性扰动")
    parser.add_argument("--baseline-only", action="store_true", help="仅跑零扰动基线")
    parser.add_argument("--skip-baseline", action="store_true", help="跳过基线，直接跑扰动套件")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--recording", default=DEFAULT_RECORDING, help="L3 录制 HDF5 路径")
    parser.add_argument("--source-npz", default=None, help="可选已解码源路径 npz 缓存")
    parser.add_argument("--start-frame", type=int, default=DEFAULT_START_FRAME)
    parser.add_argument("--end-frame", type=int, default=DEFAULT_END_FRAME)
    parser.add_argument("--qp-config", default=DEFAULT_QP_CONFIG, help="QP 覆盖 YAML 路径")
    parser.add_argument("--camera", default="none", help="回放相机：none / base / world")
    parser.add_argument("--dry-run", action="store_true", help="仅打印扰动计划，不启动仿真")
    parser.add_argument("--resume", action="store_true", help="跳过已有完整 record.json 的轨")
    parser.add_argument("--mode", default="suite", choices=("suite", "random"),
                        help="suite=确定性三维套件（默认）；random=连续随机初始化")
    parser.add_argument("--count", type=int, default=DEFAULT_RANDOM_COUNT,
                        help=f"--mode random 样本数（默认 {DEFAULT_RANDOM_COUNT}）")
    parser.add_argument("--pick-yaw-deg", type=float, default=DEFAULT_PICK_YAW_DEG)
    parser.add_argument("--base-dx-max", type=float, default=DEFAULT_BASE_DX_MAX)
    parser.add_argument("--base-dy-max", type=float, default=DEFAULT_BASE_DY_MAX)
    parser.add_argument("--base-dyaw-deg", type=float, default=DEFAULT_BASE_DYAW_DEG)
    add_shared_execution_arguments(parser, task_side=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：解析参数并执行 R02 基线与三维增广套件。"""
    args, unknown = build_parser().parse_known_args(None if argv is None else list(argv))
    warn_unknown_arguments(unknown, task_id="r02_shelf_restock")
    mode = str(args.mode)
    suite = build_r02_perturbation_suite(int(args.seed))
    if mode == "random" or args.baseline_only:
        suite = []
    elif args.tags:
        wanted = [tag.strip() for tag in str(args.tags).split(",") if tag.strip()]
        suite = [item for item in suite if item.tag in wanted]
        if not suite:
            raise SystemExit(f"没有匹配的 R02 扰动标签: {args.tags}")
    elif not args.all:
        suite = suite[:1]
    with_baseline = bool(not args.skip_baseline and mode == "suite")
    result = run_suite(
        suite,
        out_dir=args.out,
        recording=args.recording,
        source_npz=args.source_npz,
        start_frame=int(args.start_frame),
        end_frame=int(args.end_frame),
        qp_config=args.qp_config,
        with_baseline=with_baseline,
        camera=args.camera,
        save_all_frames=bool(args.save_all_frames),
        record_sim_states=bool(args.record_sim_states),
        resume=bool(args.resume),
        dry_run=bool(args.dry_run),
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
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
