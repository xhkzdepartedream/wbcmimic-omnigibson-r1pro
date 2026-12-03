"""R05 洗碗机取盘增广：静态薄搁架 + 组合扰动套件。

本模块只承载 R05 真正独有的三块薄逻辑，其余能力一律复用通用深模块：
``wbog.runtime.sim.environment`` 负责 L3 场景装配与会话，``scene_probe`` 负责障碍提取，
``trajectory_source`` 负责源路径读写，``trajectory_stepper`` 负责 QP 步进，
PnP 包的 ``controller``/``orchestration`` 提供纯几何的增量剖面与 QP 装配。

三块独有逻辑：
  1. 方案 B 静态薄搁架：``R05XlmierDishwasher`` 内部没有物理支撑面，盘子会下坠，故在盘底
     下方贴 1 cm 厚 ``PrimitiveObject("Cube", fixed_base=True)`` 并在 10 步空推里测量盘高变化；
  2. 确定性组合扰动套件：``place_only``（只改落点）/``base_only``（只扰底盘初态）/
     ``combo``（两者叠加）各 4 条，共 12 条；
  3. 极薄命令行入口：``python -m scripts.pipeline.run_task --task r05_dishwasher`` 可直接分派。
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
from wbog.runtime.sim.trajectory_source import DecodedSourcePath, load_source_path_npz

if TYPE_CHECKING:  # 仅作类型注解：导入它会拉 osqp，离线环境不能承担。
    from wbog.runtime.sim.trajectory_stepper import ExecutionConfig

DEFAULT_RECORDING = "data/behavior/l3_recordings/r05-dishwasher_000002/recording.hdf5"
DEFAULT_SOURCE_NPZ = "outputs/runs/r05_c2_baseline_upright_c2step3/source_path.npz"
DEFAULT_QP_CONFIG = "configs/control/pink_t11_turn.yaml"
PLATE_NAME = "task_plate"
RACK_NAME = "r05_rack_support"
DISHWASHER_NAME = "dishwasher_xlmier_0"
COUNTER_NAME = "countertop_tpuwys_5"
# R05 源示范里盘子的真实落点（台面内 xy）。
# 出处: C2-4 基线 run outputs/runs/arch_deepening_verify_20261203_r05 的 final_object_pos
# [5.2873, 10.5351] 减去它施加的 place_delta [0.08, -0.30] —— 即未扰动的源落点。
# 之所以用常量: 复用的 C2 源路径 npz 里 object_pose 全为零，录制末帧状态与替身化场景的长度
# 不一致（1948 vs 1930）无法稳定装载，故不在此处从数据反推。
SOURCE_LANDING_XY = (5.2073, 10.8351)
CLEAN_STATE_INDEX = 3800
RACK_THICKNESS_M = 0.01
RACK_XY_M = (0.22, 0.22)
RACK_GAP_M = 0.0005
RACK_CHECK_LIMIT_M = 0.005
RACK_CHECK_STEPS = 10
MAX_BASE_SHIFT_M = 0.06
MAX_BASE_YAW_DEG = 8.0
MAX_PLACE_SHIFT_M = 0.45
BASE_INIT_TOL_M = 0.05
BASE_INIT_TOL_DEG = 2.0
FULL_WINDOW = ((0, 10**6),)

PLACE_DIRECTIONS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("near", (0.0, -0.15, 0.0)),
    ("deep", (0.08, -0.30, 0.0)),
    ("inner", (0.24, -0.10, 0.0)),
    ("outer", (-0.24, -0.10, 0.0)),
)
BASE_DELTAS: tuple[tuple[float, float, float], ...] = (
    (0.05, 0.0, 0.0),
    (-0.05, 0.0, 0.0),
    (0.0, 0.05, 6.0),
    (0.0, -0.05, -6.0),
)


@dataclass(frozen=True)
class Perturbation:
    """一条组合扰动：落点偏移 + 底盘初态偏移。"""

    tag: str
    group: str
    place_delta_m: tuple[float, float, float]
    base_delta_xy_yaw: tuple[float, float, float]

    def summary(self) -> dict[str, Any]:
        """给出可直接落盘 JSON 的扰动描述。"""
        return {
            "tag": self.tag,
            "group": self.group,
            "place_delta_m": [float(v) for v in self.place_delta_m],
            "base_delta_xy_yaw": [float(v) for v in self.base_delta_xy_yaw],
        }


def build_r05_perturbation_suite(seed: int = 0) -> list[Perturbation]:
    """构造 12 条确定性组合扰动（落点 4 向 × 底盘 4 扰 × 组合）。

    输入: seed: 打乱方向与底盘扰动配对的随机种子，同一个种子恒得同一套方案。
    输出: 长度为 12 的扰动列表，``place_only``/``base_only``/``combo`` 各 4 条。
    失败行为: seed 非整数时由 ``random.Random`` 抛 ``TypeError``。
    """
    rng = random.Random(seed)
    directions = list(PLACE_DIRECTIONS)
    bases = list(BASE_DELTAS)
    rng.shuffle(directions)
    rng.shuffle(bases)
    suite: list[Perturbation] = []
    for index, (name, delta) in enumerate(directions):
        suite.append(Perturbation(f"r05_place_{name}_{index:02d}", "place_only",
                                  tuple(float(v) for v in delta), (0.0, 0.0, 0.0)))
    for index, base in enumerate(bases):
        suite.append(Perturbation(f"r05_base_{index:02d}", "base_only",
                                  (0.0, 0.0, 0.0), tuple(float(v) for v in base)))
    for index, (name, delta) in enumerate(directions):
        base = bases[index]
        suite.append(Perturbation(f"r05_combo_{name}_{index:02d}", "combo",
                                  tuple(float(v) for v in delta),
                                  (float(base[0]), float(base[1]), float(base[2]))))
    validate_perturbation_suite(suite)
    return suite


def validate_perturbation_suite(suite: Sequence[Perturbation]) -> None:
    """校验扰动套件的形状、分组与幅值上限。

    输入: suite: 待校验的扰动序列。
    输出: 校验通过时返回 ``None``。
    失败行为: 条数不对、标签重复、分组缺失或幅值越界时抛 ``ValueError``。
    """
    if len(suite) != 12:
        raise ValueError(f"扰动套件必须是 12 条，实际 {len(suite)}")
    tags = [item.tag for item in suite]
    if len(set(tags)) != len(tags):
        raise ValueError("扰动标签重复")
    groups = {item.group: 0 for item in suite}
    for item in suite:
        if item.group not in ("place_only", "base_only", "combo"):
            raise ValueError(f"未知扰动分组: {item.group}")
        groups[item.group] += 1
        place_norm = float(np.linalg.norm(item.place_delta_m))
        dx, dy, dyaw = item.base_delta_xy_yaw
        if place_norm > MAX_PLACE_SHIFT_M:
            raise ValueError(f"{item.tag} 落点偏移过大: {place_norm:.3f} m")
        if max(abs(dx), abs(dy)) > MAX_BASE_SHIFT_M:
            raise ValueError(f"{item.tag} 底盘平移过大: {dx}, {dy}")
        if abs(dyaw) > MAX_BASE_YAW_DEG:
            raise ValueError(f"{item.tag} 底盘偏航过大: {dyaw}")
        if item.group == "place_only" and (place_norm == 0.0 or any((dx, dy, dyaw))):
            raise ValueError(f"{item.tag} 应只改落点")
        if item.group == "base_only" and (place_norm != 0.0 or not any((dx, dy, dyaw))):
            raise ValueError(f"{item.tag} 应只扰底盘")
        if item.group == "combo" and (place_norm == 0.0 or not any((dx, dy, dyaw))):
            raise ValueError(f"{item.tag} 应同时扰落点与底盘")
    for group, count in groups.items():
        if count != 4:
            raise ValueError(f"分组 {group} 应为 4 条，实际 {count}")


def rotation_z(degrees: float) -> np.ndarray:
    """返回绕世界 z 轴旋转的 3x3 矩阵。

    输入: degrees: 旋转角，单位度。
    输出: 形状 (3, 3) 的正交旋转矩阵。
    失败行为: 非有限角度抛 ``ValueError``。
    """
    angle = float(np.deg2rad(degrees))
    if not np.isfinite(angle):
        raise ValueError("旋转角必须有限")
    cos, sin = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def perturbed_base_pose(source_base_pose: np.ndarray, delta: Sequence[float]) -> np.ndarray:
    """把底盘初态按 (dx, dy, dyaw) 平移并绕世界 z 轴旋转。

    输入: source_base_pose: 源第 0 帧底盘位姿 (4, 4)；delta: ``(dx, dy, dyaw_deg)``。
    输出: 形状 (4, 4) 的扰动后世界位姿。
    失败行为: 位姿形状非法或含非有限值时抛 ``ValueError``。
    """
    pose = np.array(source_base_pose, dtype=np.float64)
    if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
        raise ValueError("底盘位姿必须是有限的 (4, 4) 矩阵")
    dx, dy, dyaw = (float(v) for v in delta)
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rotation_z(dyaw) @ pose[:3, :3]
    out[:3, 3] = pose[:3, 3] + np.array([dx, dy, 0.0], dtype=np.float64)
    return out


def candidate_targets(source: DecodedSourcePath, place_delta: Sequence[float]) -> np.ndarray:
    """按落点偏移叠加增量剖面，构造本轨的双臂世界目标。

    输入: source: 已解码源路径；place_delta: 相对源落点的世界系平移。
    输出: 形状 (count, 2, 4, 4) 的目标位姿序列，未给偏移时与源目标逐位相同。
    失败行为: 源路径缺阶段步或偏移形状非法时抛 ``ValueError``。
    """
    if source.grasp_step is None:
        raise ValueError("源路径缺少抓取步，无法构造增量剖面")
    delta = np.asarray(place_delta, dtype=np.float64)
    if delta.shape != (3,):
        raise ValueError("place_delta 必须是形状 (3,) 的平移向量")
    if not np.any(delta):
        return np.asarray(source.targets, dtype=np.float64).copy()
    # PnP 包的增量剖面与 QP 装配只在真正执行时需要（本机离线环境没装 osqp）。
    from wbog.tasks.pnp_lunchbox.controller import build_delta_profile
    from wbog.tasks.pnp_lunchbox.orchestration import build_candidate_targets

    transforms, _ = build_delta_profile(
        source.object_pose[0], source.object_pose[0], int(source.grasp_step),
        source.release_step, len(source.actions), place_delta=delta)
    return build_candidate_targets(np.asarray(source.targets, dtype=np.float64), transforms)


def gate_steps_for(source: DecodedSourcePath) -> tuple[int, ...]:
    """给出闭爪前与开爪前的两个门控帧。

    输入: source: 已解码源路径。
    输出: 去重排序后的门控帧号元组（阶段步缺失时自动跳过）。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    candidates = [
        (source.close_start or 0) - 1,
        (source.release_step if source.release_step is not None else 0) - 1,
    ]
    return tuple(sorted({int(step) for step in candidates if step > 0}))


def _object(env: Any, name: str) -> Any:
    """按名字取场景物体，缺失时抛出可操作的错误。"""
    for obj in env.scene.objects:
        if obj.name == name:
            return obj
    raise ValueError(f"场景缺少物体 {name}")


def _object_z(obj: Any) -> float:
    """返回物体世界坐标的 z 分量。"""
    return float(np.asarray(obj.get_position(), dtype=np.float64).reshape(-1)[2])


def install_rack(og: Any, env: Any, plate: Any) -> dict[str, Any]:
    """在盘底下方贴 1 cm 静态薄搁架，恢复 R05 内部支撑面。

    输入: og: 仿真句柄；env: 环境；plate: 被托举的盘子对象。
    输出: 搁架几何描述字典（世界位姿、尺寸、盘底高度）。
    失败行为: 盘子包围盒不可读时异常原样抛出。
    """
    from omnigibson.objects.primitive_object import PrimitiveObject

    box = aabb_min_max(plate.aabb)
    if box is None:
        raise ValueError("盘子包围盒不可读，无法定位搁架")
    low, _high = box
    plate_min_z = float(low[2])
    center = np.asarray(plate.get_position(), dtype=np.float64).reshape(-1)[:2]
    top_z = plate_min_z - RACK_GAP_M
    half = RACK_THICKNESS_M / 2.0
    rack = PrimitiveObject(
        name=RACK_NAME,
        primitive_type="Cube",
        scale=[RACK_XY_M[0], RACK_XY_M[1], RACK_THICKNESS_M],
        fixed_base=True,
        visual_only=False,
    )
    # OmniGibson 1.x 没有 og.sim.add_object：物体统一由场景装载与登记。
    env.scene.add_object(rack)
    rack.set_position_orientation(
        position=np.array([center[0], center[1], top_z - half]),
        orientation=np.array([0.0, 0.0, 0.0, 1.0]),
    )
    return {
        "name": RACK_NAME,
        "scale_m": [RACK_XY_M[0], RACK_XY_M[1], RACK_THICKNESS_M],
        "center_xy": [float(center[0]), float(center[1])],
        "top_z": float(top_z),
        "plate_min_z": float(plate_min_z),
        "gap_m": RACK_GAP_M,
    }


def check_rack(og: Any, plate: Any, *, steps: int = RACK_CHECK_STEPS) -> dict[str, Any]:
    """空推若干物理步，测量盘高变化以确认搁架真的托住了盘子。

    输入: og: 仿真句柄；plate: 被托举的盘子；steps: 空推步数。
    输出: 含初始/结束高度、位移与是否通过的字典。
    失败行为: 步数小于 1 时抛 ``ValueError``。
    """
    if steps < 1:
        raise ValueError("检查步数必须为正")
    start_z = _object_z(plate)
    for _ in range(int(steps)):
        og.sim.step()
    end_z = _object_z(plate)
    dz = abs(end_z - start_z)
    return {
        "steps": int(steps),
        "start_z": start_z,
        "end_z": end_z,
        "dz_m": float(dz),
        "limit_m": RACK_CHECK_LIMIT_M,
        "passed": bool(dz < RACK_CHECK_LIMIT_M),
    }


def build_execution_config(
    env: Any,
    runtime: Any,
    source: DecodedSourcePath,
    *,
    qp_config: str = DEFAULT_QP_CONFIG,
    active_arm: str = "right",
) -> tuple[ExecutionConfig, dict[str, Any]]:
    """按 E-2B 实证口径装配执行配置与避障几何。

    输入: env/runtime/source 为已就绪的会话与被解码的源路径；qp_config 为 QP YAML；
        active_arm: 活动臂（默认右臂）。
    输出: ``(ExecutionConfig, 障碍摘要)``；摘要含平面/空间障碍数量、球体与豁免表。
    失败行为: 障碍提取失败或球体规格缺字段时异常原样抛出。
    """
    robot = env.scene.robots[0]
    from wbog.runtime.sim.trajectory_stepper import ExecutionConfig
    from wbog.tasks.pnp_lunchbox.controller import build_qp_bundle

    planar = extract_planar_obstacles(
        env, robot=robot, exclude_names=(PLATE_NAME, RACK_NAME))
    spatial = extract_spatial_obstacles(
        env, robot=robot, exclude_names=(PLATE_NAME, RACK_NAME),
        fixed_only=False, min_top_z_m=0.05)
    spheres, skipped = resolve_guard_spheres(
        runtime.kinematic_model, default_guard_spheres(), radius_scale=1.0)
    arm_prefix = f"{str(active_arm).strip().lower()}_"
    active_spheres = tuple(
        str(spec["name"]) for spec in spheres if str(spec["name"]).startswith(arm_prefix))
    exempt = {
        name: {"windows": FULL_WINDOW, "spheres": active_spheres}
        for name in (DISHWASHER_NAME, COUNTER_NAME, RACK_NAME)
        if name and active_spheres
    }
    config = ExecutionConfig(
        wait_steps=0,
        approach_replay=True,
        active_arm=str(active_arm),
        decouple_idle_arm=True,
        base_obstacles=planar["obstacles"],
        base_radius_m=0.4,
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


def apply_base_perturbation(runtime: Any, source: DecodedSourcePath, delta: Sequence[float]) -> dict[str, Any]:
    """把底盘初态写到扰动后的位姿并核对实际落点。

    输入: runtime: 机器人运行时；source: 已解码源路径（取第 0 帧底盘位姿）；delta: 偏移。
    输出: 含目标位姿、实测偏差与是否通过的字典。
    失败行为: 位姿非法时 ``perturbed_base_pose`` 抛 ``ValueError``。
    """
    target = perturbed_base_pose(np.asarray(source.base_pose, dtype=np.float64)[0], delta)
    if not np.any(np.asarray(delta, dtype=np.float64)):
        return {"applied": False, "target_pos": target[:3, 3].tolist(),
                "deviation_m": 0.0, "deviation_deg": 0.0, "passed": True}
    runtime.set_base_pose_world(target)
    position, quat = runtime.robot.get_position_orientation()
    achieved = np.asarray(position, dtype=np.float64).reshape(-1)[:3]
    deviation_m = float(np.linalg.norm(achieved - target[:3, 3]))
    # 偏差是“目标姿态与实测姿态之间”的夹角，不是目标姿态相对世界原点的绝对角。
    # OmniGibson 的 get_position_orientation 给的是 xyzw，内部工具用 wxyz，必须先换序。
    achieved_wxyz = quaternion_xyzw_to_wxyz(np.asarray(quat, dtype=np.float64).reshape(-1)[:4])
    achieved_rotation = quaternion_wxyz_to_matrix(achieved_wxyz)
    deviation_deg = float(np.rad2deg(rotation_angle_between(target[:3, :3], achieved_rotation)))
    return {
        "applied": True,
        "target_pos": target[:3, 3].tolist(),
        "achieved_pos": achieved.tolist(),
        "achieved_quat_xyzw": [float(v) for v in np.asarray(quat, dtype=np.float64).reshape(-1)[:4]],
        "deviation_m": deviation_m,
        "deviation_deg": deviation_deg,
        "passed": bool(deviation_m <= BASE_INIT_TOL_M and deviation_deg <= BASE_INIT_TOL_DEG),
    }


def place_target_margin(env: Any, goal_xy: Sequence[float], counter_name: str = COUNTER_NAME) -> float:
    """给出落点目标到支撑台面 XY 边界的余量。

    输入: env: 环境；goal_xy: 目标落点世界 xy；counter_name: 支撑台面物体名。
    输出: 余量，单位 m；落点在台面内时为正值。
    失败行为: 台面缺失时抛 ``ValueError``。
    """
    box = aabb_min_max(_object(env, counter_name).aabb)
    if box is None:
        raise ValueError(f"{counter_name} 包围盒不可读")
    low, high = box
    point = np.asarray(goal_xy, dtype=np.float64)[:2]
    return float(np.min(np.concatenate([point - low[:2], high[:2] - point])))


def fit_place_delta(
    delta: Sequence[float],
    reference_xy: Sequence[float],
    low_xy: Sequence[float],
    high_xy: Sequence[float],
    *,
    keep_margin_m: float = 0.05,
) -> tuple[np.ndarray, float]:
    """把期望落点偏移按台面余量等比收缩，保证落点留在台面内并留足边距。

    录制里的 ``object_pose`` 在该资产上是全零（C2 流水线未记录物体位姿），因此“落点”只能以
    场景里盘子的实数位置为参照；台面尺寸又随家具变化，故不硬编码偏移量，而是按可用余量缩放。

    输入: delta: 期望偏移 (dx, dy, dz)；reference_xy: 参照点（盘子实测 xy）；
        low_xy/high_xy: 台面 AABB 的 xy 边界；keep_margin_m: 收缩后要保留的最小边距。
    输出: ``(applied_delta, scale)``，``scale`` 为实际缩放比例（1.0 表示未收缩）。
    失败行为: delta 形状非法时抛 ``ValueError``。
    """
    vector = np.asarray(delta, dtype=np.float64)
    if vector.shape != (3,):
        raise ValueError("place_delta 必须是形状 (3,) 的平移向量")
    ref = np.asarray(reference_xy, dtype=np.float64)[:2]
    low = np.asarray(low_xy, dtype=np.float64)[:2]
    high = np.asarray(high_xy, dtype=np.float64)[:2]
    scale = 1.0
    for axis in range(2):
        want = float(vector[axis])
        if want == 0.0:
            continue
        room = (high[axis] - ref[axis] - keep_margin_m) if want > 0 else \
            (ref[axis] - low[axis] - keep_margin_m)
        room = max(0.0, float(room))
        if abs(want) > room:
            scale = min(scale, room / abs(want))
    applied = vector.copy()
    applied[:2] *= scale
    return applied, scale


def run_suite(
    suite: Sequence[Perturbation],
    *,
    out_dir: str,
    recording: str = DEFAULT_RECORDING,
    source_npz: str = DEFAULT_SOURCE_NPZ,
    qp_config: str = DEFAULT_QP_CONFIG,
    active_arm: str = "right",
    dry_run: bool = False,
) -> dict[str, Any]:
    """在 L3 场景里逐条执行扰动方案并落盘每轨 ``record.json``。

    输入: suite: 扰动套件；out_dir: 本批输出目录；recording/source_npz/qp_config 为资产路径；
        active_arm: 活动臂；dry_run 为真时只回放方案不建仿真。
    输出: 含搁架检查、障碍摘要与逐轨结果的汇总字典。
    失败行为: 资产缺失或臂名非法时抛 ``FileNotFoundError`` / ``ValueError``。
    """
    if dry_run:
        return {"dry_run": True, "tracks": [item.summary() for item in suite]}
    if str(active_arm) not in ("left", "right"):
        raise ValueError("active_arm 只能是 left 或 right")
    for path in (recording, source_npz):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    os.makedirs(out_dir, exist_ok=True)
    from wbog.tasks.pnp_lunchbox.controller import run_controller_trajectory

    source = load_source_path_npz(source_npz)
    import omnigibson as og

    recording_scene = read_l3_recording_scene(recording)
    # 录制里的洗碗机类是采集端自定义类（mmb_sim.*），本机不存在：按缺失清单做替身替换。
    missing = missing_object_classes(recording_scene.scene)
    config = build_l3_environment_config(
        recording_scene, keep_scene_robots=True, camera_specs=[],
        substitute_missing_classes=bool(missing))
    summary: dict[str, Any] = {
        "recording": recording, "source_npz": source_npz,
        "missing_object_classes": dict(missing), "tracks": []}
    with safe_simulation_shutdown(og):
        session = create_omnigibson_session(config)
        env = session.env
        runtime = R1ProRobotRuntime(session.og, env, session.robot, session.torch)
        load_info = load_recording_frame(session, recording, CLEAN_STATE_INDEX)
        summary["state_load"] = load_info
        clean_state = session.og.sim.dump_state(serialized=False)
        plate = _object(env, PLATE_NAME)
        rack = install_rack(session.og, env, plate)
        rack_check = check_rack(session.og, plate)
        summary["rack"] = {**rack, "check": rack_check}
        if not rack_check["passed"]:
            raise RuntimeError(f"搁架校验失败: dz={rack_check['dz_m']:.5f} m")
        session.og.sim.load_state(copy.deepcopy(clean_state), serialized=False)
        counter_box = aabb_min_max(_object(env, COUNTER_NAME).aabb)
        if counter_box is None:
            raise ValueError(f"{COUNTER_NAME} 包围盒不可读")
        counter_low, counter_high = counter_box
        reference_xy = np.asarray(SOURCE_LANDING_XY, dtype=np.float64)
        if not (counter_low[0] < reference_xy[0] < counter_high[0]
                and counter_low[1] < reference_xy[1] < counter_high[1]):
            raise RuntimeError(
                f"源落点 {reference_xy.tolist()} 不在 {COUNTER_NAME} 台面内，"
                "该资产换了录制或台面，需要重新实测 SOURCE_LANDING_XY")
        summary["reference_object_xy"] = [float(v) for v in reference_xy]
        # 落点高度取目标台面顶端加半个盘厚（1.2 cm）：源落点 z 无法从全零 object_pose 反推，
        # 台面顶端是唯一可实测的落点高度来源，误差指标因此三维可比。
        goal_z = float(counter_high[2]) + 0.012
        summary["goal_z_m"] = goal_z
        summary["counter_box_xy"] = [[float(counter_low[0]), float(counter_low[1])],
                                     [float(counter_high[0]), float(counter_high[1])]]
        execution, obstacles = build_execution_config(
            env, runtime, source, qp_config=qp_config, active_arm=active_arm)
        summary["obstacles"] = obstacles
        for item in suite:
            track_dir = os.path.join(out_dir, item.tag)
            os.makedirs(track_dir, exist_ok=True)
            session.og.sim.load_state(copy.deepcopy(clean_state), serialized=False)
            base_init = apply_base_perturbation(runtime, source, item.base_delta_xy_yaw)
            record: dict[str, Any] = {"track": item.summary(), "base_init": base_init}
            if not base_init["passed"]:
                record.update(status="BASE_INIT_UNSTABLE", wbc=None)
                write_json(os.path.join(track_dir, "record.json"), record)
                summary["tracks"].append(record)
                continue
            applied_delta, scale = fit_place_delta(
                item.place_delta_m, reference_xy, counter_low, counter_high)
            record["place_delta_requested_m"] = [float(v) for v in item.place_delta_m]
            record["place_delta_applied_m"] = applied_delta.tolist()
            record["place_delta_scale"] = float(scale)
            record["reference_object_xy"] = [float(v) for v in reference_xy]
            targets = candidate_targets(source, applied_delta)
            goal_xy = np.asarray([reference_xy[0], reference_xy[1], goal_z]) + applied_delta
            record["goal_object_pos"] = goal_xy.tolist()
            record["place_target_margin_m"] = place_target_margin(env, goal_xy[:2])
            # base_only 组的意图就是“不挪落点”，零增量合法；只有请求了偏移却收成零才算无空间。
            requested = float(np.linalg.norm(np.asarray(item.place_delta_m, dtype=np.float64)[:2]))
            if requested > 1e-6 and float(np.linalg.norm(applied_delta[:2])) <= 1e-6:
                record.update(status="NO_ROOM_FOR_PLACE_DELTA", wbc=None)
                write_json(os.path.join(track_dir, "record.json"), record)
                summary["tracks"].append(record)
                continue
            record["wbc"] = run_controller_trajectory(
                env, runtime, source, targets, track_dir, PLATE_NAME, COUNTER_NAME,
                None, execution_config=execution)
            wbc = record["wbc"]
            if wbc.get("final_object_pos") is not None:
                final_pos = np.asarray(wbc["final_object_pos"], dtype=np.float64)
                record["final_error_vs_goal_m"] = float(np.linalg.norm(final_pos - goal_xy))
                record["final_xy_error_vs_goal_m"] = float(
                    np.linalg.norm(final_pos[:2] - goal_xy[:2]))
            record["status"] = "EXECUTED"
            write_json(os.path.join(track_dir, "record.json"), record)
            summary["tracks"].append(record)
    write_json(os.path.join(out_dir, "r05_suite.json"), summary)
    return summary


def load_recording_frame(session: Any, recording: str, index: int) -> dict[str, Any]:
    """把录制文件第 ``index`` 帧状态灌进仿真（按当前场景的序列化长度对齐）。

    录制是在**原场景**下采的（含采集端自定义的洗碗机类），本机把缺失类替身化后，场景的
    序列化长度会比录制短（实测 1949 → 1930），直接整帧灌入会被 OmniGibson 的长度断言拒掉。
    这里按当前场景实测长度截断/补齐，并把三个长度记进汇总，便于事后核验对齐假设。

    输入: session: 已建会话；recording: 录制 hdf5；index: 原录制帧号。
    输出: 含录制长度、场景长度与对齐方式的字典。
    失败行为: 帧号越界抛 ``IndexError``，文件缺失抛 ``OSError``。
    """
    import h5py

    with h5py.File(recording, "r") as handle:
        group = handle["data/demo_0"]
        row = np.asarray(group["state"][int(index)], dtype=np.float32)
        state_size = int(np.asarray(group["state_size"][int(index)]).reshape(-1)[0])
    recorded = int(row.size)
    # 场景实测的序列化总长度（与录制帧的扁平长度同量纲）。
    target = int(np.asarray(
        session.og.sim.dump_state(serialized=True).tolist()).reshape(-1).size)
    how = "exact"
    if recorded > target:
        row = row[:target]
        how = "truncated"
    elif recorded < target:
        row = np.pad(row, (0, target - recorded))
        how = "padded"
    tensor = session.torch.tensor(row, dtype=session.torch.float32)
    session.og.sim.load_state(tensor, serialized=True)
    return {"frame": int(index), "recorded_len": recorded, "state_size": state_size,
            "scene_len": target, "alignment": how}


def build_parser() -> argparse.ArgumentParser:
    """构造 R05 增广入口的参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="r05_dishwasher", description="R05 洗碗机取盘：搁架 + 组合扰动增广")
    parser.add_argument("--out", default="outputs/runs/r05_suite", help="输出目录")
    parser.add_argument("--tags", default=None, help="逗号分隔的扰动标签")
    parser.add_argument("--all", action="store_true", help="执行整套 12 条")
    parser.add_argument("--seed", type=int, default=0, help="扰动套件随机种子")
    parser.add_argument("--recording", default=DEFAULT_RECORDING, help="L3 录制文件")
    parser.add_argument("--source-npz", default=DEFAULT_SOURCE_NPZ, help="源路径 npz")
    parser.add_argument("--qp-config", default=DEFAULT_QP_CONFIG, help="QP 配置文件")
    parser.add_argument("--active-arm", default="right", choices=("left", "right"))
    parser.add_argument("--camera", default="none", choices=("none", "base"))
    parser.add_argument("--dry-run", action="store_true", help="只打印方案不建仿真")
    # 通用入口会把跨任务执行开关一并透传过来，任务侧按共享表声明以维持参数契约。
    from wbog.tasks.task_registry import add_shared_execution_arguments

    add_shared_execution_arguments(parser, task_side=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：解析参数、挑选扰动并执行。

    输入: argv: 命令行参数序列；``None`` 时取 ``sys.argv[1:]``。
    输出: 成功返回 0。
    失败行为: 参数非法时 ``argparse`` 退出；标签不存在时抛 ``SystemExit``。
    """
    args, _extra = build_parser().parse_known_args(list(argv or []))
    suite = build_r05_perturbation_suite(args.seed)
    if args.tags:
        wanted = [tag.strip() for tag in str(args.tags).split(",") if tag.strip()]
        suite = [item for item in suite if item.tag in wanted]
        if not suite:
            raise SystemExit(f"没有匹配的扰动标签: {args.tags}")
    elif not args.all:
        suite = suite[:1]
    result = run_suite(
        suite, out_dir=args.out, recording=args.recording, source_npz=args.source_npz,
        qp_config=args.qp_config, active_arm=args.active_arm, dry_run=args.dry_run)
    print(json.dumps({"out": args.out, "tracks": len(result["tracks"]),
                      "dry_run": bool(result.get("dry_run"))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
