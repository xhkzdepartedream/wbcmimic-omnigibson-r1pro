"""R05 洗碗机取盘增广：静态薄搁架 + 组合扰动套件。

本模块只承载 R05 真正独有的三块薄逻辑，其余能力一律复用通用深模块：
``wbog.runtime.sim.environment`` 负责 L3 场景装配与会话，``scene_probe`` 负责障碍提取，
``trajectory_source`` 负责源路径读写，``trajectory_stepper`` 负责 QP 步进，
底盘扰动/倾角/余量缩放等纯几何下沉在 ``wbog.core.geometry.rigid_transforms`` 与
``wbog.runtime.sim.scene_probe``，本模块只保留实体名与套件定义。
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
import math
import os
import random
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from wbog.tasks.task_registry import (
    add_shared_execution_arguments,
    warn_unknown_arguments,
)
from wbog.core.geometry.end_effector_targets import (
    build_candidate_targets,
    build_delta_profile,
)
from wbog.core.geometry.random_init import (
    ObjectSamplingSpec,
    SurfaceRegion,
    rotated_yaw_quaternion_xyzw,
    sample_random_init_suite,
)
from wbog.core.geometry.rigid_transforms import (
    aabb_xy_margin,
    fit_delta_in_box,
    perturbed_base_pose,
    pose_to_matrix_xyzw,
    rotation_z,
)
from wbog.data.storage.json_files import is_completed_track_dir, read_json, write_json
from wbog.runtime.sim.environment import open_l3_task_session
from wbog.runtime.sim.scene_probe import (
    aabb_min_max,
    apply_base_perturbation as _apply_base_perturbation_common,
    scene_object_by_name,
    settle_object_pose,
)
from wbog.runtime.sim.trajectory_source import to_numpy
from wbog.runtime.sim.trajectory_source import (
    DecodedSourcePath,
    gate_steps_for,
    load_source_path_npz,
)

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
BASELINE_TAG = "baseline"
DOOR_LIMIT_CHECK_STEPS = 10
DOOR_LIMIT_TOL_DEG = 1.5

# ---- random 模式几何常量：来自 2026-12-13 单次只读 GPU 探针实测（/tmp/r05_probe.json）----
# 盘子 f=3800 真实 AABB 半宽 (0.0853, 0.0852, 0.00975) m，直径 0.17 m。
PLATE_HALF_XY_M = (0.0853, 0.0852)
PLATE_HALF_Z_M = 0.0098
# 洗碗机 base_link（腔体主体）实测 AABB：xy ∈ [5.792,6.317] x [12.172,12.554]。
# 门板 link_1 在前方 y[11.64,12.176]，不占腔内。
DISHWASHER_CAVITY_XY = ((5.792, 12.172), (6.317, 12.554))
# 薄搁架随机模式尺寸：铺满腔体（不穿左右侧壁），中心取腔体中心。
RACK_RANDOM_SCALE_XY_M = (0.50, 0.36)
RACK_RANDOM_CENTER_XY_M = (6.0545, 12.363)
# 搁架顶面 z = 盘子原底 z 0.5986 - gap 0.0005；盘子质心 z = 顶面 + 半厚。
RACK_TOP_Z_M = 0.5981
# 源示范里盘子起点质心（f=3800 探针实测，洗碗机内原位）；源 npz 的 object_pose 全零，
# random 模式构造增量剖面必须以这个真实起点为基准，不能用全零数组。
SOURCE_START_POS = (6.0528, 12.2900, 0.6070)
# 落点台面 countertop_tpuwys_5 实测 AABB：xy ∈ [5.061,5.639] x [10.142,11.057]，top_z=0.9196。
COUNTERTOP_XY = ((5.061, 10.142), (5.639, 11.057))
COUNTERTOP_TOP_Z_M = 0.9196
# 整张台面可用区：扣 5 cm 边距 + 盘半宽后约 0.31 x 0.65 m，不设死圈。
PLACE_EDGE_MARGIN_M = 0.05
DEFAULT_RANDOM_COUNT = 20
DEFAULT_PICK_YAW_DEG = 0.0
PICK_SETTLE_STEPS = 30
PICK_TILT_PASS_DEG = 10.0
# 盘子直径 17cm、搁架仅 1cm 厚，落到薄架上滑移几厘米属正常物理（实测约 5.7cm）；
# 仍要求必含 rack 支撑且无意外穿模，掉架由支撑门禁兜底。
PICK_MAX_SLIDE_M = 0.15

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


def candidate_targets(
    source: DecodedSourcePath,
    place_delta: Sequence[float],
    *,
    plate_arm: str | None = None,
) -> np.ndarray:
    """按落点偏移叠加增量剖面，构造本轨的双臂世界目标。

    输入: source: 已解码源路径；place_delta: 相对源落点的世界系平移；
        plate_arm: 可选指定仅对该臂（如双臂异步模式下的 ``"right"``）施加盘子变换，
        其余臂保持原位；``None`` 时双臂共享同一变换（旧单臂逐位兼容）。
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
    # 通用层的增量剖面与 QP 装配只在真正执行时需要（本机离线环境没装 osqp）。
    from wbog.core.geometry.end_effector_targets import (
        build_candidate_targets,
        build_delta_profile,
    )

    transforms, _ = build_delta_profile(
        source.object_pose[0], source.object_pose[0], int(source.grasp_step),
        source.release_step, len(source.actions), place_delta=delta)
    if plate_arm is not None:
        return build_candidate_targets(
            np.asarray(source.targets, dtype=np.float64),
            arm_transforms={plate_arm: transforms},
        )
    return build_candidate_targets(np.asarray(source.targets, dtype=np.float64), transforms)


def _object_z(obj: Any) -> float:
    """返回物体世界坐标的 z 分量。"""
    return float(np.asarray(obj.get_position(), dtype=np.float64).reshape(-1)[2])


def install_rack(
    og: Any, env: Any, plate: Any,
    *, scale_xy: Sequence[float] | None = None,
    center_xy: Sequence[float] | None = None,
) -> dict[str, Any]:
    """在盘底下方贴 1 cm 静态薄搁架，恢复 R05 内部支撑面。

    输入:
      · og: 仿真句柄；env: 环境；plate: 被托举的盘子对象。
      · scale_xy: 可选搁架 xy 尺寸；None 用 suite 的 0.22x0.22（逐位兼容）。
        random 模式传铺满腔体的实测尺寸，保证腔内任意起点都有支撑。
      · center_xy: 可选搁架中心 xy；None 用盘子当前中心。
    输出: 搁架几何描述字典（世界位姿、尺寸、盘底高度）。
    失败行为: 盘子包围盒不可读时异常原样抛出。
    """
    from omnigibson.objects.primitive_object import PrimitiveObject

    box = aabb_min_max(plate.aabb)
    if box is None:
        raise ValueError("盘子包围盒不可读，无法定位搁架")
    low, _high = box
    plate_min_z = float(low[2])
    plate_center = np.asarray(plate.get_position(), dtype=np.float64).reshape(-1)[:2]
    center = (np.asarray(center_xy, dtype=np.float64).reshape(-1)[:2]
              if center_xy is not None else plate_center)
    scale_xy_pair = (tuple(float(v) for v in scale_xy)
                     if scale_xy is not None else RACK_XY_M)
    top_z = plate_min_z - RACK_GAP_M
    half = RACK_THICKNESS_M / 2.0
    rack = PrimitiveObject(
        name=RACK_NAME,
        primitive_type="Cube",
        scale=[scale_xy_pair[0], scale_xy_pair[1], RACK_THICKNESS_M],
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
        "scale_m": [scale_xy_pair[0], scale_xy_pair[1], RACK_THICKNESS_M],
        "center_xy": [float(center[0]), float(center[1])],
        "top_z": float(top_z),
        "plate_min_z": float(plate_min_z),
        "gap_m": RACK_GAP_M,
    }


def filter_rack_robot_collision(og: Any, rack: Any, robot: Any) -> dict[str, Any]:
    """用 USD FilteredPairsAPI 过滤薄搁架与机器人间的碰撞，同时保留搁架对盘子的物理支撑。

    依据: 真实洗碗机内部为镂空铁丝搁架，盘子受铁丝托举而夹爪指尖可从空隙伸到盘底；
    实心薄板替身 ``r05_rack_support`` 在 ``k=127`` 顶住 ``right_gripper_link`` 将整车顶翘 23°。
    输入: og: 仿真句柄；rack: ``r05_rack_support`` 对象；robot: 机器人对象。
    输出: 含过滤 link 数量与搁架 prim 路径的字典。
    失败行为: 搁架缺少 root_link 或碰撞过滤 API 时抛 ``RuntimeError``。
    """
    rack_link = getattr(rack, "root_link", None)
    if rack_link is None:
        links = getattr(rack, "links", None) or {}
        rack_link = next(iter(links.values()), None)
    if rack_link is None:
        raise RuntimeError(f"{RACK_NAME} 缺少物理刚体连杆，无法配置碰撞过滤")
    robot_links = list((getattr(robot, "links", None) or {}).values())
    if not robot_links:
        raise RuntimeError("机器人缺少连杆集合，无法配置碰撞过滤")
    # ``_collision_filter_api`` 属性内部调用 ensure_usd_api（会自行开 editing_usd()），
    # 必须在进入外层 editing_usd() 之前全部预收集，避免嵌套断言。
    rack_api = rack_link._collision_filter_api
    rack_rel = rack_api.GetFilteredPairsRel()
    targets: list[tuple[Any, str]] = []
    for link in robot_links:
        link_api = getattr(link, "_collision_filter_api", None)
        prim_path = getattr(link, "prim_path", None)
        if link_api is None or not prim_path:
            continue
        targets.append((link_api.GetFilteredPairsRel(), str(prim_path)))
    if not targets:
        raise RuntimeError("未能对任何机器人连杆登记搁架碰撞过滤")
    with og.sim.editing_usd():
        for link_rel, prim_path in targets:
            rack_rel.AddTarget(prim_path)
            link_rel.AddTarget(rack_link.prim_path)
    return {"rack_prim": str(rack_link.prim_path), "filtered_robot_links": len(targets)}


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
    record_sim_states: bool = False,
) -> tuple[ExecutionConfig, dict[str, Any]]:
    """按 E-2B 实证口径装配执行配置与避障几何。

    输入: env/runtime/source 为已就绪的会话与被解码的源路径；qp_config 为 QP YAML；
        active_arm: 活动臂（默认右臂；both 时双手跟踪、双手豁免洗碗机、仅右手豁免台面与搁架）；
        record_sim_states: 是否逐帧落序列化仿真状态。
    输出: ``(ExecutionConfig, 障碍摘要)``；安全栈 13 个参数与豁免窗由通用层固定，
        本函数只传实体名与已装配的 QP 配置包。
    失败行为: 障碍提取失败或球体规格缺字段时异常原样抛出。
    """
    from wbog.runtime.sim.trajectory_stepper import build_safe_stack_execution_config
    from wbog.data.config.qp_config_loader import build_qp_bundle

    config, summary = build_safe_stack_execution_config(
        env, runtime, source,
        qp_bundle=build_qp_bundle(1.0 / 30.0, qp_config_path=qp_config),
        active_arm=str(active_arm),
        planar_exclude=(PLATE_NAME, RACK_NAME),
        spatial_exclude=(PLATE_NAME, RACK_NAME),
        active_arm_exempt_names=(DISHWASHER_NAME, COUNTER_NAME, RACK_NAME),
        record_sim_states=bool(record_sim_states),
        qp_config_label=qp_config,
    )
    if str(active_arm).strip().lower() == "both":
        all_spheres = tuple(str(spec["name"]) for spec in (config.arm_guard_spheres or ()))
        right_spheres = tuple(name for name in all_spheres if name.startswith("right_"))
        exempt: dict[str, tuple[str, ...]] = {}
        if all_spheres:
            exempt[DISHWASHER_NAME] = all_spheres
        if right_spheres:
            exempt[COUNTER_NAME] = right_spheres
            exempt[RACK_NAME] = right_spheres
        config = replace(config, arm_obstacle_exempt=exempt or None)
        summary["exempt"] = {name: list(spheres) for name, spheres in exempt.items()}
    return config, summary


def summarize_door_joint_curve(
    samples_rad: Sequence[float],
    source_indices: Sequence[int] | None = None,
    *,
    joint_name: str = "j_link_1",
    grasp_step: int | None = None,
    release_step: int | None = None,
    milestone_source_indices: Sequence[int] = (218, 568, 690, 1050, 1350, 1400, 1650, 1950, 2171, 2594),
) -> dict[str, Any]:
    """汇总洗碗机门关节曲线的起止、极值及关键源帧里程碑。

    输入: samples_rad 为按执行步采集的门关节角（最后可多 1 帧末态）；
        source_indices 为每步对应的源帧号；grasp_step/release_step 为执行步号。
    输出: 适合直接写入 ``record.json["door_joint_summary"]`` 的字典。
    失败行为: ``samples_rad`` 为空时返回 ``{"samples": 0}``。
    """
    arr = np.asarray(samples_rad, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return {"joint_name": joint_name, "samples": 0}
    deg = np.degrees(arr)
    min_idx = int(np.argmin(arr))
    max_idx = int(np.argmax(arr))
    out: dict[str, Any] = {
        "joint_name": joint_name,
        "samples": int(arr.size),
        "start_rad": float(arr[0]),
        "start_deg": float(deg[0]),
        "min_rad": float(arr[min_idx]),
        "min_deg": float(deg[min_idx]),
        "min_step": min_idx,
        "max_rad": float(arr[max_idx]),
        "max_deg": float(deg[max_idx]),
        "max_step": max_idx,
        "end_rad": float(arr[-1]),
        "end_deg": float(deg[-1]),
    }
    if grasp_step is not None and 0 <= int(grasp_step) < arr.size:
        out["at_grasp_step_deg"] = float(deg[int(grasp_step)])
    if release_step is not None and 0 <= int(release_step) < arr.size:
        out["at_release_step_deg"] = float(deg[int(release_step)])
    if source_indices is not None and len(source_indices) > 0:
        src = np.asarray(source_indices, dtype=np.int64).reshape(-1)
        milestones: dict[str, dict[str, Any]] = {}
        for target_src in milestone_source_indices:
            hits = np.where(src >= int(target_src))[0]
            if hits.size:
                step = int(hits[0])
                if step < arr.size:
                    milestones[str(int(target_src))] = {
                        "step": step,
                        "source_index": int(src[step]),
                        "deg": float(deg[step]),
                    }
        out["source_milestones"] = milestones
    return out


def apply_dishwasher_door_limit(
    og: Any,
    dishwasher: Any,
    *,
    max_deg: float,
    check_steps: int = 0,
    tol_deg: float = DOOR_LIMIT_TOL_DEG,
) -> dict[str, Any]:
    """把洗碗机门关节上限写进 PhysX 并可选空推校验是否会跌超上限。

    输入: og: 仿真句柄；dishwasher: 洗碗机实体；max_deg: 允许的最大张角（度）；
        check_steps: >0 时空推该步数复核实际门角不超过 ``max_deg + tol_deg``。
    输出: 含关节名、写入/回读限位与可选空推角度的字典。
    失败行为: 角度非法、实体无关节、回读未生效或空推跌超上限时抛 ``ValueError`` / ``RuntimeError``。
    """
    deg = float(max_deg)
    if not math.isfinite(deg) or deg < 0.0 or deg > 180.0:
        raise ValueError(f"door_max_deg 必须在 [0, 180] 内，实际 {max_deg!r}")
    steps = int(check_steps)
    if steps < 0:
        raise ValueError(f"check_steps 不能为负，实际 {check_steps!r}")
    joints = getattr(dishwasher, "joints", None) or {}
    if not joints:
        raise RuntimeError(f"{DISHWASHER_NAME} 缺少关节，无法设置门上限")
    joint_name, joint = next(iter(joints.items()))
    lower = getattr(joint, "lower_limit", None)
    lo = 0.0 if lower is None else float(lower)
    target_upper = max(lo, math.radians(deg))
    joint.upper_limit = target_upper
    readback = float(joint.upper_limit)
    if abs(readback - target_upper) > 1e-3:
        view = getattr(dishwasher, "_articulation_view", None)
        if view is not None and hasattr(view, "get_dof_limits") and hasattr(view, "set_dof_limits"):
            limits = view.get_dof_limits().clone()
            limits[..., 0, 1] = target_upper
            view.set_dof_limits(limits)
            readback = float(joint.upper_limit)
    if abs(readback - target_upper) > 1e-3:
        raise RuntimeError(
            f"洗碗机门上限写入未生效: expected={target_upper:.5f} rad, actual={readback:.5f} rad")
    if hasattr(dishwasher, "get_joint_positions") and hasattr(dishwasher, "set_joint_positions"):
        q = np.asarray(to_numpy(dishwasher.get_joint_positions()), dtype=np.float64).reshape(-1)
        if q.size and q[0] > target_upper:
            clamped = q.copy()
            clamped[0] = target_upper
            try:
                import torch
                t_q = torch.tensor(clamped, dtype=torch.float32)
                dishwasher.set_joint_positions(t_q)
                if hasattr(dishwasher, "set_joint_velocities"):
                    dishwasher.set_joint_velocities(torch.zeros_like(t_q))
            except ImportError:
                dishwasher.set_joint_positions(clamped)
                if hasattr(dishwasher, "set_joint_velocities"):
                    dishwasher.set_joint_velocities(np.zeros_like(clamped))
    out: dict[str, Any] = {
        "joint_name": str(joint_name),
        "max_deg": deg,
        "target_upper_rad": float(target_upper),
        "readback_upper_rad": readback,
        "readback_upper_deg": float(np.degrees(readback)),
        "check_steps": steps,
    }
    if steps > 0:
        for _ in range(steps):
            og.sim.step()
        q_after = np.asarray(to_numpy(dishwasher.get_joint_positions()), dtype=np.float64).reshape(-1)
        after_deg = float(np.degrees(q_after[0]))
        limit_deg = deg + float(tol_deg)
        passed = bool(after_deg <= limit_deg)
        out["after_steps_deg"] = after_deg
        out["limit_tol_deg"] = limit_deg
        out["passed"] = passed
        if not passed:
            raise RuntimeError(
                f"洗碗机门上限未生效: {steps} 步空推后 {after_deg:.2f}° > {limit_deg:.2f}°")
    return out


def _run_r05_trajectory(
    env: Any,
    runtime: Any,
    source: DecodedSourcePath,
    targets: np.ndarray,
    track_dir: str,
    execution: ExecutionConfig,
    *,
    active_arm: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """执行单条 R05 轨迹；双臂模式下通过 ``step_observer`` 零侵入采集门关节曲线。"""
    from wbog.runtime.sim.trajectory_stepper import run_controller_trajectory

    if str(active_arm).strip().lower() != "both":
        wbc = run_controller_trajectory(
            env, runtime, source, targets, track_dir, PLATE_NAME, COUNTER_NAME,
            None, execution_config=execution)
        return wbc, None

    from wbog.data.config.qp_config_loader import build_qp_bundle
    from wbog.data.media.rgb_video_export import save_camera_frames_async
    from wbog.runtime.robots.r1pro_action_mapping import map_body_velocity_to_environment_action
    from wbog.core.control.whole_body_velocity_qp import solve_whole_body_velocity
    from wbog.runtime.sim.trajectory_stepper import TrajectoryStepper

    by_name = {obj.name: obj for obj in getattr(getattr(env, "scene", None), "objects", ())}
    dishwasher = by_name.get(DISHWASHER_NAME)
    joint_names = list((getattr(dishwasher, "joints", None) or {}).keys())
    joint_name = str(joint_names[0]) if joint_names else "j_link_1"
    samples_rad: list[float] = []

    def _sample_door() -> None:
        if dishwasher is None or not hasattr(dishwasher, "get_joint_positions"):
            return
        q = np.asarray(to_numpy(dishwasher.get_joint_positions()), dtype=np.float64).reshape(-1)
        if q.size:
            samples_rad.append(float(q[0]))

    bundle = execution.qp_bundle or build_qp_bundle(execution.control_dt)
    stepper = TrajectoryStepper(
        env=env, runtime=runtime, source=source, command_targets=targets,
        run_dir=track_dir, object_name=PLATE_NAME, box_name=COUNTER_NAME,
        qp_bundle=bundle, config=execution, cameras=None,
        solve_fn=solve_whole_body_velocity,
        action_fn=map_body_velocity_to_environment_action,
        frame_fn=save_camera_frames_async,
        step_observer=lambda _step, _reading: _sample_door(),
    )
    wbc = stepper.run_sequence()
    _sample_door()
    src_indices = list(stepper.buffers.get("source_index") or ())
    door_summary = summarize_door_joint_curve(
        samples_rad, src_indices, joint_name=joint_name,
        grasp_step=wbc.get("grasp_step"), release_step=wbc.get("release_step"))
    if samples_rad:
        arr_rad = np.asarray(samples_rad, dtype=np.float64)
        np.savez_compressed(
            os.path.join(track_dir, "door_joint_curve.npz"),
            rad=arr_rad,
            deg=np.degrees(arr_rad),
            source_index=np.asarray(src_indices, dtype=np.int64),
        )
    return wbc, door_summary


def apply_base_perturbation(
    runtime: Any,
    source: DecodedSourcePath,
    delta: Sequence[float],
    *,
    tol_m: float = BASE_INIT_TOL_M,
    tol_deg: float = BASE_INIT_TOL_DEG,
) -> dict[str, Any]:
    """把底盘初态写到扰动后的位姿并核对实际落点（薄转发到 scene_probe）。

    输入: runtime: 机器人运行时；source: 已解码源路径（取第 0 帧底盘位姿）；delta: 偏移；
        tol_m/tol_deg: 通过判定的容差。
    输出: 含目标位姿、实测偏差与是否通过的字典。
    失败行为: 位姿非法时由 ``perturbed_base_pose`` 抛 ``ValueError``。
    """
    return _apply_base_perturbation_common(
        runtime, np.asarray(source.base_pose, dtype=np.float64)[0], delta,
        tol_m=tol_m, tol_deg=tol_deg)


def place_target_margin(env: Any, goal_xy: Sequence[float], counter_name: str = COUNTER_NAME) -> float:
    """给出落点目标到支撑台面 XY 边界的余量。

    输入: env: 环境；goal_xy: 目标落点世界 xy；counter_name: 支撑台面物体名。
    输出: 余量，单位 m；落点在台面内时为正值。
    失败行为: 台面缺失时抛 ``ValueError``。
    """
    box = aabb_min_max(scene_object_by_name(env, counter_name).aabb)
    if box is None:
        raise ValueError(f"{counter_name} 包围盒不可读")
    low, high = box
    return aabb_xy_margin(goal_xy, low[:2], high[:2])


def fit_place_delta(
    delta: Sequence[float],
    reference_xy: Sequence[float],
    low_xy: Sequence[float],
    high_xy: Sequence[float],
    *,
    keep_margin_m: float = 0.05,
) -> tuple[np.ndarray, float]:
    """把期望落点偏移按台面余量等比收缩（薄转发到 rigid_transforms）。

    输入: delta: 期望偏移 (dx, dy, dz)；reference_xy: 参照点（盘子实测 xy）；
        low_xy/high_xy: 台面 AABB 的 xy 边界；keep_margin_m: 收缩后要保留的最小边距。
    输出: ``(applied_delta, scale)``，``scale`` 为实际缩放比例（1.0 表示未收缩）。
    失败行为: delta 形状非法时抛 ``ValueError``。
    """
    return fit_delta_in_box(
        delta, reference_xy, low_xy, high_xy, keep_margin_m=keep_margin_m)


# ------------------------------------------------------------------ random 模式纯几何辅助

# 离线自检用的近似几何（与探针实测同形，避免 --dry-run 依赖仿真场景）。
DRY_RUN_CAVITY_SURFACE = SurfaceRegion(
    RACK_NAME, DISHWASHER_CAVITY_XY[0], DISHWASHER_CAVITY_XY[1], RACK_TOP_Z_M,
    margin_m=0.0)
DRY_RUN_COUNTER_SURFACE = SurfaceRegion(
    COUNTER_NAME, COUNTERTOP_XY[0], COUNTERTOP_XY[1], COUNTERTOP_TOP_Z_M,
    margin_m=PLACE_EDGE_MARGIN_M)
DRY_RUN_SOURCE_START_XY = (6.0528, 12.2900)


def build_r05_random_sampling_specs(
    *,
    cavity_surface: SurfaceRegion | None = None,
    counter_surface: SurfaceRegion | None = None,
    keep_out_boxes: Sequence[Any] = (),
) -> dict[str, Any]:
    """装配 R05 连续随机初始化的两项规格（起点洗碗机腔内 + 落点整张台面）。

    底盘不随机：调用方对每条样本强制 ``base_delta=(0,0,0)``，不构造 base 规格。
    起点在洗碗机 base_link 腔体内扣盘半宽均匀采样，required_supports 必含薄搁架；
    落点在 countertop_tpuwys_5 整张台面扣盘半宽+边距采样，不设 max_shift_m 死圈。
    输入: cavity_surface/counter_surface 为实测顶面区域；None 用探针常量构造。
        keep_out_boxes 为台面上需避开的物体二维 AABB。
    输出: ``{"pick": ObjectSamplingSpec, "place": ObjectSamplingSpec}``。
    失败行为: 区间退化时由采样层抛 ``RuntimeError``。
    """
    cavity = cavity_surface or DRY_RUN_CAVITY_SURFACE
    counter = counter_surface or DRY_RUN_COUNTER_SURFACE
    # 三维半宽：第三维半高使 proposal.pick_z = 顶面 z + 半厚，盘子质心落在搁架上不嵌入。
    half = (PLATE_HALF_XY_M[0], PLATE_HALF_XY_M[1], PLATE_HALF_Z_M)
    pick_spec = ObjectSamplingSpec(
        name=PLATE_NAME,
        surfaces=(cavity,),
        half_xy=half,
        yaw_range_deg=(0.0, 0.0),
        reference_xy=DRY_RUN_SOURCE_START_XY,
        required_supports=(RACK_NAME,),
    )
    place_spec = ObjectSamplingSpec(
        name=f"{COUNTER_NAME}_place",
        surfaces=(counter,),
        half_xy=half,
        yaw_range_deg=(0.0, 0.0),
        keep_out_boxes=tuple(keep_out_boxes),
        required_supports=(COUNTER_NAME,),
    )
    return {"pick": pick_spec, "place": place_spec}


def _cavity_surface_for_pick_max_y(pick_max_y: float | None = None) -> SurfaceRegion:
    """按可选的盘心最大 ``y`` 边界构造洗碗机腔内采样顶面（``None`` 时铺满整腔）。"""
    low_xy = DISHWASHER_CAVITY_XY[0]
    high_x, high_y = DISHWASHER_CAVITY_XY[1]
    if pick_max_y is not None:
        cap = float(pick_max_y)
        if not math.isfinite(cap):
            raise ValueError(f"pick_max_y 必须有限，收到 {pick_max_y!r}")
        high_y = min(high_y, cap + PLATE_HALF_XY_M[1])
        min_valid_y = low_xy[1] + 2.0 * PLATE_HALF_XY_M[1] + 1e-4
        if high_y <= min_valid_y:
            raise ValueError(
                f"pick_max_y={cap:.4f} 过小，腔体采样 y 区间退化（下限 {low_xy[1] + PLATE_HALF_XY_M[1]:.4f}）")
    return SurfaceRegion(RACK_NAME, low_xy, (high_x, high_y), RACK_TOP_Z_M, margin_m=0.0)


def _dry_run_random_proposals(
    *, seed: int = 0, count: int = DEFAULT_RANDOM_COUNT, pick_max_y: float | None = None,
) -> list[Any]:
    """纯离线生成随机样本（不建仿真），供 ``--mode random --dry-run`` 自检覆盖大范围。"""
    specs = build_r05_random_sampling_specs(
        cavity_surface=_cavity_surface_for_pick_max_y(pick_max_y))
    # base_spec=None：采样器产出 base_delta 恒为 (0,0,0)，底盘不随机。
    return sample_random_init_suite(
        np.random.default_rng(int(seed)), count=int(count),
        pick_spec=specs["pick"], place_spec=specs["place"],
        place_reference_xy=SOURCE_LANDING_XY, base_spec=None,
        tag_prefix="rand",
    )


def _candidate_targets_with_pick(
    source: DecodedSourcePath, candidate_pick_pose: np.ndarray,
    place_delta: Sequence[float],
    *,
    plate_arm: str | None = None,
) -> np.ndarray:
    """按“新起点位姿 + 落点偏移”构造双臂世界目标，支持按臂独立增广。

    r05 源路径 object_pose 全零（C2 导出缺陷），不能用 ``source.object_pose[0]`` 作起点基准；
    改用 settle 后的真实盘子位姿 ``candidate_pick_pose`` 作为 build_delta_profile 起点。
    双臂异步模式（``plate_arm="right"``）下，盘子偏移仅作用于右手，左手保持洗碗机原位关门。
    """
    from wbog.core.geometry.end_effector_targets import (
        build_candidate_targets, build_delta_profile,
    )

    if source.grasp_step is None:
        raise ValueError("源路径缺少抓取步，无法构造增量剖面")
    delta_place = np.asarray(place_delta, dtype=np.float64).reshape(-1)[:3]
    # 源 object_pose 全零：用探针实测的真实起点质心作基准，抓取段平移量 = 新起点 - 源起点。
    source_start_pose = np.eye(4, dtype=np.float64)
    source_start_pose[:3, 3] = np.asarray(SOURCE_START_POS, dtype=np.float64)
    transforms, _ = build_delta_profile(
        source_start_pose, candidate_pick_pose, int(source.grasp_step),
        source.release_step, len(source.actions), place_delta=delta_place)
    if plate_arm is not None:
        return build_candidate_targets(
            np.asarray(source.targets, dtype=np.float64),
            arm_transforms={plate_arm: transforms},
        )
    return build_candidate_targets(np.asarray(source.targets, dtype=np.float64), transforms)


def run_suite(
    suite: Sequence[Perturbation],
    *,
    out_dir: str,
    recording: str = DEFAULT_RECORDING,
    source_npz: str = DEFAULT_SOURCE_NPZ,
    qp_config: str = DEFAULT_QP_CONFIG,
    active_arm: str = "right",
    record_sim_states: bool = False,
    resume: bool = False,
    dry_run: bool = False,
    mode: str = "suite",
    count: int = DEFAULT_RANDOM_COUNT,
    seed: int = 0,
    limit: int | None = None,
    door_max_deg: float | None = None,
    rack_pass_robot: bool = False,
    pick_max_y: float | None = None,
) -> dict[str, Any]:
    """在 L3 场景里逐条执行扰动方案并落盘每轨 ``record.json``。

    输入: suite: 扰动套件；out_dir: 本批输出目录；recording/source_npz/qp_config 为资产路径；
        active_arm: 活动臂；resume: 为真时跳过已有完整 ``record.json`` 的轨（断点续跑）；
        dry_run 为真时只回放方案不建仿真；mode 取 suite（默认，逐位兼容）或 random；
        count/seed 仅 random 模式生效（20 轨大范围随机起点/落点，底盘不随机）；
        limit 仅 random 模式生效：本次最多执行 N 条未完成轨（None 不限），便于分批；
        resume 跳过的轨不计入 limit。
    输出: 含搁架检查、障碍摘要与逐轨结果的汇总字典。
    失败行为: 资产缺失或臂名非法时抛 ``FileNotFoundError`` / ``ValueError``。
    """
    if str(mode) not in ("suite", "random"):
        raise ValueError("mode 只能是 suite 或 random")
    if limit is not None and int(limit) < 1:
        raise ValueError("limit 必须 >= 1 或 None")
    if door_max_deg is not None:
        deg_val = float(door_max_deg)
        if not math.isfinite(deg_val) or deg_val < 0.0 or deg_val > 180.0:
            raise ValueError(f"door_max_deg 必须在 [0, 180] 内，实际 {door_max_deg!r}")
    if dry_run:
        if str(mode) == "random":
            proposals = _dry_run_random_proposals(
                seed=seed, count=count, pick_max_y=pick_max_y)
            random_block = {
                "count": int(count), "seed": int(seed),
                "limit": (None if limit is None else int(limit)),
                "pick_max_y": (None if pick_max_y is None else float(pick_max_y)),
                "samples": [item.summary() for item in proposals],
            }
            return {
                "mode": "random", "dry_run": True,
                "random": random_block,
                # 顶层镜像字段保留，便于与 r06 dry-run 口径一致地读 samples。
                "count": int(count), "seed": int(seed),
                "samples": random_block["samples"],
                "tracks": [],
            }
        return {"dry_run": True, "tracks": [item.summary() for item in suite]}
    if str(active_arm) not in ("left", "right", "both"):
        raise ValueError("active_arm 只能是 left、right 或 both")
    for path in (recording, source_npz):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
    os.makedirs(out_dir, exist_ok=True)

    source = load_source_path_npz(source_npz)
    # 录制里的洗碗机类是采集端自定义类（mmb_sim.*），本机不存在：按缺失清单做替身替换。
    summary: dict[str, Any] = {
        "task": "r05_dishwasher",
        "recording": recording, "source_npz": source_npz,
        "missing_object_classes": {}, "tracks": []}
    with open_l3_task_session(recording, camera_specs=()) as session:
        summary["missing_object_classes"] = dict(session.missing_classes)
        env = session.env
        runtime = session.runtime
        load_info = load_recording_frame(session, recording, CLEAN_STATE_INDEX)
        summary["state_load"] = load_info
        clean_state = session.og.sim.dump_state(serialized=False)
        plate = scene_object_by_name(env, PLATE_NAME)
        if str(mode) == "random":
            # 随机起点铺满洗碗机腔体：搁架口径放大到实测腔体尺寸并居中，
            # 保证腔内任意起点都有支撑面（suite 模式仍用 0.22x0.22 原位）。
            rack = install_rack(
                session.og, env, plate,
                scale_xy=RACK_RANDOM_SCALE_XY_M, center_xy=RACK_RANDOM_CENTER_XY_M)
        else:
            rack = install_rack(session.og, env, plate)
        rack_check = check_rack(session.og, plate)
        summary["rack"] = {**rack, "check": rack_check}
        if not rack_check["passed"]:
            raise RuntimeError(f"搁架校验失败: dz={rack_check['dz_m']:.5f} m")
        if rack_pass_robot:
            rack_obj = scene_object_by_name(env, RACK_NAME)
            summary["rack"]["robot_collision_filter"] = filter_rack_robot_collision(
                session.og, rack_obj, session.robot)
        session.og.sim.load_state(copy.deepcopy(clean_state), serialized=False)
        dishwasher = (scene_object_by_name(env, DISHWASHER_NAME)
                      if door_max_deg is not None else None)
        if door_max_deg is not None:
            summary["door_limit_check"] = apply_dishwasher_door_limit(
                session.og, dishwasher, max_deg=float(door_max_deg),
                check_steps=DOOR_LIMIT_CHECK_STEPS)
        counter_box = aabb_min_max(scene_object_by_name(env, COUNTER_NAME).aabb)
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
            env, runtime, source, qp_config=qp_config, active_arm=active_arm,
            record_sim_states=record_sim_states)
        summary["obstacles"] = obstacles
        summary_path = os.path.join(out_dir, "r05_suite.json")
        # 双臂异步模式：盘子增广仅作用于右臂，左臂保持洗碗机原位关门；单臂沿用旧行为。
        plate_arm = "right" if str(active_arm) == "both" else None

        if str(mode) == "random":
            # ---- 连续随机模式：起点洗碗机腔内 + 落点整张台面，底盘不随机 ----
            cavity = _cavity_surface_for_pick_max_y(pick_max_y)
            counter = SurfaceRegion(
                COUNTER_NAME, COUNTERTOP_XY[0], COUNTERTOP_XY[1],
                COUNTERTOP_TOP_Z_M, margin_m=PLACE_EDGE_MARGIN_M)
            specs = build_r05_random_sampling_specs(
                cavity_surface=cavity, counter_surface=counter)
            proposals = sample_random_init_suite(
                np.random.default_rng(int(seed)), count=int(count),
                pick_spec=specs["pick"], place_spec=specs["place"],
                place_reference_xy=reference_xy, base_spec=None,
                tag_prefix="rand",
            )
            summary["random"] = {
                "count": int(count), "seed": int(seed),
                "limit": (None if limit is None else int(limit)),
                "pick_max_y": (None if pick_max_y is None else float(pick_max_y)),
                "independent_arm_augmentation": bool(plate_arm is not None),
                "samples": [item.summary() for item in proposals],
            }
            executed_this_batch = 0
            for proposal in proposals:
                # limit：本次最多执行 N 条未完成轨；resume 跳过的轨不计入。
                if limit is not None and executed_this_batch >= int(limit):
                    break
                tag = proposal.tag
                track_dir = os.path.join(out_dir, tag)
                rec_path = os.path.join(track_dir, "record.json")
                if resume and is_completed_track_dir(
                        track_dir, require_sim_states=record_sim_states):
                    cached = read_json(rec_path)
                    cached["resumed"] = True
                    summary["tracks"].append(cached)
                    write_json(summary_path, summary)
                    continue
                executed_this_batch += 1
                os.makedirs(track_dir, exist_ok=True)
                session.og.sim.load_state(copy.deepcopy(clean_state), serialized=False)
                if door_max_deg is not None:
                    apply_dishwasher_door_limit(
                        session.og, dishwasher, max_deg=float(door_max_deg), check_steps=0)
                plate_orn = to_numpy(plate.get_orientation())
                target_orn = rotated_yaw_quaternion_xyzw(
                    float(proposal.pick_yaw_deg), plate_orn)
                settle = settle_object_pose(
                    session.og, env, plate,
                    np.array([float(proposal.pick_xy[0]), float(proposal.pick_xy[1]),
                              float(proposal.pick_z)], dtype=np.float64),
                    target_orn,
                    settle_steps=PICK_SETTLE_STEPS,
                    allowed_supports=(COUNTER_NAME, RACK_NAME, DISHWASHER_NAME),
                    required_supports=tuple(proposal.required_supports),
                    max_tilt_deg=PICK_TILT_PASS_DEG,
                    max_slide_m=PICK_MAX_SLIDE_M,
                    # 洗碗机是空心容器、整体 AABB 实心包住整个腔体；腔内盘子必然与其 AABB
                    # 相交，瞬移前的 AABB 穿模预检会把它误判为穿模。改在沉降后只记录清单，
                    # 由下面的业务后验按「除容器内壁与薄搁架外零穿模」放行。
                    pre_overlap_check=False,
                )
                # 业务后验：允许与容器内壁/薄搁架 AABB 相交，其它物体相交才是真穿模。
                overlaps = [str(name) for name in settle.get("aabb_overlap_objects", [])]
                unexpected = [name for name in overlaps
                              if name not in (DISHWASHER_NAME, RACK_NAME)]
                settle["unexpected_overlaps"] = unexpected
                settle["overlap_after_settling"] = True
                legal = bool(settle.get("passed", False)) and not unexpected
                record: dict[str, Any] = {
                    "tag": tag, "track": proposal.summary(),
                    "pick_init": {k: v for k, v in settle.items() if k != "pose"},
                    "base_delta_xy_yaw": list(proposal.base_delta_xy_yaw),
                    "initial_state_legal": legal,
                }
                if door_max_deg is not None:
                    record["door_max_deg"] = float(door_max_deg)
                if not record["initial_state_legal"]:
                    record.update(status="INITIAL_STATE_ILLEGAL", wbc=None)
                    write_json(rec_path, record)
                    summary["tracks"].append(record)
                    write_json(summary_path, summary)
                    continue
                applied_delta, scale = fit_place_delta(
                    proposal.place_delta_m, reference_xy,
                    counter_low, counter_high)
                record["place_delta_requested_m"] = [float(v) for v in proposal.place_delta_m]
                record["place_delta_applied_m"] = applied_delta.tolist()
                record["place_delta_scale"] = float(scale)
                record["reference_object_xy"] = [float(v) for v in reference_xy]
                targets = _candidate_targets_with_pick(
                    source, settle["pose"], applied_delta, plate_arm=plate_arm)
                record["independent_arm_augmentation"] = bool(plate_arm is not None)
                record["plate_augmented_arm"] = plate_arm
                goal_xy = np.asarray([reference_xy[0], reference_xy[1], goal_z]) + applied_delta
                record["goal_object_pos"] = goal_xy.tolist()
                record["place_target_margin_m"] = place_target_margin(env, goal_xy[:2])
                wbc, door_summary = _run_r05_trajectory(
                    env, runtime, source, targets, track_dir, execution,
                    active_arm=active_arm)
                record["wbc"] = wbc
                if door_summary is not None:
                    record["door_joint_summary"] = door_summary
                    record["execution_active_arm"] = str(active_arm)
                wbc = record["wbc"]
                if wbc.get("final_object_pos") is not None:
                    final_pos = np.asarray(wbc["final_object_pos"], dtype=np.float64)
                    record["final_error_vs_goal_m"] = float(np.linalg.norm(final_pos - goal_xy))
                    record["final_xy_error_vs_goal_m"] = float(
                        np.linalg.norm(final_pos[:2] - goal_xy[:2]))
                record["status"] = "EXECUTED"
                write_json(rec_path, record)
                summary["tracks"].append(record)
                write_json(summary_path, summary)
        else:
            for item in suite:
                track_dir = os.path.join(out_dir, item.tag)
                if resume and is_completed_track_dir(
                        track_dir, require_sim_states=record_sim_states):
                    # 断点续跑：已有完整记录就不再花物理仿真时间，直接回填并标记来源。
                    existing = read_json(os.path.join(track_dir, "record.json"))
                    record = dict(existing) if isinstance(existing, dict) else {}
                    record["resumed"] = True
                    # 早期落盘的 record 没有 ``initial_state_legal``，汇总端会把它当「未知」；
                    # 基座扰动的 ``passed`` 就是同一事实，就地回填以免历史轨被静默当合法。
                    if "initial_state_legal" not in record:
                        base = record.get("base_init")
                        if isinstance(base, dict) and isinstance(base.get("passed"), bool):
                            record["initial_state_legal"] = bool(base["passed"])
                    summary["tracks"].append(record)
                    write_json(summary_path, summary)
                    continue
                os.makedirs(track_dir, exist_ok=True)
                session.og.sim.load_state(copy.deepcopy(clean_state), serialized=False)
                if door_max_deg is not None:
                    apply_dishwasher_door_limit(
                        session.og, dishwasher, max_deg=float(door_max_deg), check_steps=0)
                base_init = apply_base_perturbation(runtime, source, item.base_delta_xy_yaw)
                record: dict[str, Any] = {"track": item.summary(), "base_init": base_init}
                if door_max_deg is not None:
                    record["door_max_deg"] = float(door_max_deg)
                if not base_init["passed"]:
                    # 基座扰动后机器人自身不稳：本轨没有执行，初态明确不合法（汇总端据此判 failed）。
                    record.update(status="BASE_INIT_UNSTABLE", wbc=None, initial_state_legal=False)
                    write_json(os.path.join(track_dir, "record.json"), record)
                    summary["tracks"].append(record)
                    write_json(summary_path, summary)
                    continue
                record["initial_state_legal"] = True
                applied_delta, scale = fit_place_delta(
                    item.place_delta_m, reference_xy, counter_low, counter_high)
                record["place_delta_requested_m"] = [float(v) for v in item.place_delta_m]
                record["place_delta_applied_m"] = applied_delta.tolist()
                record["place_delta_scale"] = float(scale)
                record["reference_object_xy"] = [float(v) for v in reference_xy]
                targets = candidate_targets(source, applied_delta, plate_arm=plate_arm)
                record["independent_arm_augmentation"] = bool(plate_arm is not None)
                record["plate_augmented_arm"] = plate_arm
                goal_xy = np.asarray([reference_xy[0], reference_xy[1], goal_z]) + applied_delta
                record["goal_object_pos"] = goal_xy.tolist()
                record["place_target_margin_m"] = place_target_margin(env, goal_xy[:2])
                # base_only 组的意图就是“不挪落点”，零增量合法；只有请求了偏移却收成零才算无空间。
                requested = float(np.linalg.norm(np.asarray(item.place_delta_m, dtype=np.float64)[:2]))
                if requested > 1e-6 and float(np.linalg.norm(applied_delta[:2])) <= 1e-6:
                    record.update(status="NO_ROOM_FOR_PLACE_DELTA", wbc=None)
                    write_json(os.path.join(track_dir, "record.json"), record)
                    summary["tracks"].append(record)
                    write_json(summary_path, summary)
                    continue
                wbc, door_summary = _run_r05_trajectory(
                    env, runtime, source, targets, track_dir, execution,
                    active_arm=active_arm)
                record["wbc"] = wbc
                if door_summary is not None:
                    record["door_joint_summary"] = door_summary
                    record["execution_active_arm"] = str(active_arm)
                wbc = record["wbc"]
                if wbc.get("final_object_pos") is not None:
                    final_pos = np.asarray(wbc["final_object_pos"], dtype=np.float64)
                    record["final_error_vs_goal_m"] = float(np.linalg.norm(final_pos - goal_xy))
                    record["final_xy_error_vs_goal_m"] = float(
                        np.linalg.norm(final_pos[:2] - goal_xy[:2]))
                record["status"] = "EXECUTED"
                write_json(os.path.join(track_dir, "record.json"), record)
                summary["tracks"].append(record)
                # 每完成一轨就刷新汇总：进程被杀时已跑的轨不会丢。
                write_json(summary_path, summary)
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


def prepare_rerender_scene(session: Any, run_root: str) -> None:
    """重渲染场景准备钩子：按 run_root/r05_suite.json 的 rack 几何装同款静态薄搁架。

    生产 run_suite 每轨会往场景加一个 r05_rack_support（对象 registry +1），所以生产
    sim_states.npz 的 state 比不含 rack 的重渲染场景长、对象 index 也多一位；直接在无 rack
    场景回放会因 registry index 越界失败。本钩子在会话建好后、回放前把同尺寸同位置的 rack
    装回并重推 10 步初始化，使 registry 与生产 state 逐位一致。尺寸从 r05_suite.json 的
    ``rack.scale_m[:2]``/``rack.center_xy`` 读取，suite/random 两种模式自动精确匹配、零硬编码。

    输入: session: 已建的 L3 回放会话；run_root: 运行根目录（含 r05_suite.json）。
    输出: 无返回值；就地装好并初始化 rack。
    失败行为: 汇总缺 rack 字段、几何非法或搁架校验不过时抛 ValueError/RuntimeError。
    """
    from pathlib import Path

    suite_path = Path(run_root) / "r05_suite.json"
    data = read_json(str(suite_path))
    if not isinstance(data, dict) or not isinstance(data.get("rack"), dict):
        raise ValueError(f"{suite_path} 缺少 rack 几何，无法补齐重渲染场景")
    rack_info = data["rack"]
    scale = rack_info.get("scale_m")
    center = rack_info.get("center_xy")
    if not isinstance(scale, (list, tuple)) or len(scale) < 2:
        raise ValueError("r05_suite.json 的 rack.scale_m 缺少 xy 尺寸")
    if not isinstance(center, (list, tuple)) or len(center) < 2:
        raise ValueError("r05_suite.json 的 rack.center_xy 缺少 xy 坐标")
    # 生产 install_rack 之前已把录制帧 f=CLEAN_STATE_INDEX 载入，盘子 aabb/位置处于初始态；
    # 重渲染会话刚建好尚未 load_state，先灌同一帧再装 rack，保证 top_z 计算口径一致。
    load_recording_frame(session, str(data.get("recording") or DEFAULT_RECORDING),
                         CLEAN_STATE_INDEX)
    plate = scene_object_by_name(session.env, PLATE_NAME)
    rack = install_rack(
        session.og, session.env, plate,
        scale_xy=(float(scale[0]), float(scale[1])),
        center_xy=(float(center[0]), float(center[1])))
    check = check_rack(session.og, plate)
    if not check.get("passed"):
        raise RuntimeError(f"重渲染搁架校验失败: dz={check.get('dz_m')} m")
    return


def build_parser() -> argparse.ArgumentParser:
    """构造 R05 增广入口的参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="r05_dishwasher", description="R05 洗碗机取盘：搁架 + 组合扰动增广")
    parser.add_argument("--out", default="outputs/runs/r05_suite", help="输出目录")
    parser.add_argument("--tags", default=None, help="逗号分隔的扰动标签")
    parser.add_argument("--all", action="store_true", help="执行整套 12 条")
    parser.add_argument("--mode", choices=("suite", "random"), default="suite",
                        help="suite=原 12 条组合扰动（默认，逐位兼容）；random=连续随机初态")
    parser.add_argument("--count", type=int, default=DEFAULT_RANDOM_COUNT,
                        help="random 模式的采样总轨数（默认 20）")
    parser.add_argument("--limit", type=int, default=None,
                        help="random 模式本次最多执行 N 条未完成轨（默认不限；分批跑用）")
    parser.add_argument("--seed", type=int, default=0, help="扰动套件/随机采样种子")
    parser.add_argument("--recording", default=DEFAULT_RECORDING, help="L3 录制文件")
    parser.add_argument("--source-npz", default=DEFAULT_SOURCE_NPZ, help="源路径 npz")
    parser.add_argument("--qp-config", default=DEFAULT_QP_CONFIG, help="QP 配置文件")
    parser.add_argument("--active-arm", default="right", choices=("left", "right", "both"))
    parser.add_argument("--door-max-deg", type=float, default=None,
                        help="可选：限制洗碗机门关节上限（度，如 80.0）并在运行前做 10 步空推自检")
    parser.add_argument("--rack-pass-robot", action="store_true",
                        help="可选：过滤薄搁架与机器人的物理碰撞（保留托盘支撑，避免夹爪顶翻底盘）")
    parser.add_argument("--pick-max-y", type=float, default=None,
                        help="可选：random 模式下限制盘子起点质心最大 y 坐标（米），避开腔内深处不可达区")
    parser.add_argument("--dry-run", action="store_true", help="只打印方案不建仿真")
    parser.add_argument("--resume", action="store_true",
                        help="跳过已有完整 record.json 的轨（断点续跑，默认关闭）")
    # 通用入口会把跨任务执行开关一并透传过来，任务侧按共享表声明以维持参数契约。

    add_shared_execution_arguments(parser, task_side=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：解析参数、挑选扰动并执行。

    输入: argv: 命令行参数序列；``None`` 时取 ``sys.argv[1:]``。
    输出: 成功返回 0。
    失败行为: 参数非法时 ``argparse`` 退出；标签不存在时抛 ``SystemExit``。
    """
    # argv 为 None 时必须让 argparse 自己读 sys.argv[1:]，否则 python -m 调用会静默丢参。
    args, unknown = build_parser().parse_known_args(None if argv is None else list(argv))
    warn_unknown_arguments(unknown, task_id="r05_dishwasher")
    count = int(args.count)
    if str(args.mode) == "random" and count < 1:
        raise SystemExit("--count 必须 >= 1")
    limit = getattr(args, "limit", None)
    if limit is not None and int(limit) < 1:
        raise SystemExit("--limit 必须 >= 1 或省略")
    suite = build_r05_perturbation_suite(args.seed)
    if args.tags:
        wanted = [tag.strip() for tag in str(args.tags).split(",") if tag.strip()]
        by_tag = {item.tag: item for item in suite}
        by_tag[BASELINE_TAG] = Perturbation(
            BASELINE_TAG, BASELINE_TAG, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        suite = [by_tag[tag] for tag in wanted if tag in by_tag]
        if not suite:
            raise SystemExit(f"没有匹配的扰动标签: {args.tags}")
    elif not args.all:
        suite = suite[:1]
    result = run_suite(
        suite, out_dir=args.out, recording=args.recording, source_npz=args.source_npz,
        qp_config=args.qp_config, active_arm=args.active_arm,
        record_sim_states=bool(args.record_sim_states), resume=bool(args.resume),
        dry_run=args.dry_run, mode=args.mode, count=count, seed=args.seed, limit=limit,
        door_max_deg=args.door_max_deg, rack_pass_robot=bool(args.rack_pass_robot),
        pick_max_y=args.pick_max_y)
    print(json.dumps({"out": args.out, "mode": args.mode,
                      "tracks": len(result["tracks"]),
                      "random_count": (
                          None if "random" not in result else result["random"]["count"]),
                      "dry_run": bool(result.get("dry_run"))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
