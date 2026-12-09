"""仿真世界探针：障碍提取、PhysX 接触采样与落地式初态沉降门。

本模块分两块职责。其一只读：障碍提取（二维底盘层与三维关键连杆）与接触采样只读场景对象的 AABB、
类别与当前物理步的接触对，不修改仿真状态。其二 ``settle_object_pose`` 是仓内唯一的落地式沉降门：
它写物体位姿、推进物理、恢复机器人，并给出初态合法性阶段报告；r05/r06/pnp 三个调用方共享同一套
阶段机与支撑面真值表，各自只透传自己的历史阈值（阈值不在本模块统一）。接触语义（允许部位、阶段
阈值）仍归 ``wbog.evaluation`` 层，机器人部位与物体角色由调用方传入。
放在仿真接入层而不是评估层，是为了让任务执行器能直接采样接触而无需依赖评估层。
除上述职责外，本模块也提供与场景绑定的薄助手：``scene_object_by_name``（按名字取物体）
与 ``apply_base_perturbation``（写底盘初态并核对实测偏差）；套件定义仍属任务层。

筛选口径:
  · 只保留固定基座（``fixed_base``）且类别不在 ``category_exclude`` 的对象，
    被抓取或搬动的动态物体不应限制底盘与手臂。
  · 二维口径只保留 AABB 与底盘高度带（默认 0.05–0.90 m）有交叠的对象；
    三维口径不做高度带过滤，改按顶面高度、尺度与到盘心表面距离剪枝。
  · 包含机器盘心且水平尺度超过 ``enclosing_extent_m`` 的「整房大壳子」跳过并单独记录：
    它们会让底盘永远处于碰撞内，导致约束恒为负。
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from wbog.core.geometry.planar_clearance import PlanarObstacle2D
from wbog.core.geometry.rigid_transforms import (
    perturbed_base_pose,
    pose_to_matrix_xyzw,
    quaternion_wxyz_to_matrix,
    quaternion_xyzw_to_wxyz,
    rotation_angle_between,
    upright_tilt_deg,
)
from wbog.core.geometry.spatial_clearance import BoxObstacle3D, make_box_obstacle

DEFAULT_HEIGHT_BAND_M = (0.05, 0.90)
"""底盘高度带（米）：低于 0.05 是地面接触层，高于 0.90 是台面以上。"""
DEFAULT_ENCLOSING_EXTENT_M = 2.0
"""判定「整房大壳子」的水平尺度阈值（米）。"""
DEFAULT_CATEGORY_EXCLUDE = ("agent", "ground", "floor", "ceiling")
"""默认排除的类别：机器人自身与地面/天花板类碰撞体。"""
DEFAULT_BASE_INIT_TOL_M = 0.05
"""底盘初态写入后允许的位置偏差（米）。"""
DEFAULT_BASE_INIT_TOL_DEG = 2.0
"""底盘初态写入后允许的航向偏差（度）。"""


def scene_object_by_name(env: Any, name: str) -> Any:
    """按名字取场景物体，缺失时抛出可操作的错误。

    输入: env: 带 ``scene.objects`` 的环境；name: 物体名。
    输出: 首个同名的场景物体。
    失败行为: 场景里没有该名字时抛 ``ValueError``，消息包含缺失的物体名。
    """
    for obj in env.scene.objects:
        if obj.name == name:
            return obj
    raise ValueError(f"场景缺少物体 {name}")


def apply_base_perturbation(
    runtime: Any,
    source_base_pose: np.ndarray,
    delta: Any,
    *,
    tol_m: float = DEFAULT_BASE_INIT_TOL_M,
    tol_deg: float = DEFAULT_BASE_INIT_TOL_DEG,
) -> dict[str, Any]:
    """把底盘初态写到扰动后的位姿并核对实测偏差。

    偏移是零时不动仿真，直接返回 ``applied=False``。偏差用“目标姿态与实测姿态之间”的
    夹角，不是目标姿态相对世界原点的绕 z 角；OmniGibson 的 ``get_position_orientation``
    给 xyzw，本模块内部工具用 wxyz，必须先换序再比。

    输入: runtime: 机器人运行时（需 ``set_base_pose_world`` 与 ``robot``）；
        source_base_pose: 源第 0 帧底盘位姿 (4, 4)；delta: ``(dx, dy, dyaw_deg)``；
        tol_m/tol_deg: 通过判定的位置与航向容差。
    输出: 含 ``applied``、目标/实测位姿、位置与角度偏差、``passed`` 的字典。
    失败行为: 位姿非法时由 ``perturbed_base_pose`` 抛 ``ValueError``。
    """
    target = perturbed_base_pose(np.asarray(source_base_pose, dtype=np.float64), delta)
    if not np.any(np.asarray(delta, dtype=np.float64)):
        return {"applied": False, "target_pos": target[:3, 3].tolist(),
                "deviation_m": 0.0, "deviation_deg": 0.0, "passed": True}
    runtime.set_base_pose_world(target)
    position, quat = runtime.robot.get_position_orientation()
    achieved = np.asarray(position, dtype=np.float64).reshape(-1)[:3]
    deviation_m = float(np.linalg.norm(achieved - target[:3, 3]))
    achieved_rotation = quaternion_wxyz_to_matrix(
        quaternion_xyzw_to_wxyz(np.asarray(quat, dtype=np.float64).reshape(-1)[:4]))
    deviation_deg = float(np.rad2deg(rotation_angle_between(target[:3, :3], achieved_rotation)))
    return {
        "applied": True,
        "target_pos": target[:3, 3].tolist(),
        "achieved_pos": achieved.tolist(),
        "achieved_quat_xyzw": [float(v) for v in np.asarray(quat, dtype=np.float64).reshape(-1)[:4]],
        "deviation_m": deviation_m,
        "deviation_deg": deviation_deg,
        "passed": bool(deviation_m <= float(tol_m) and deviation_deg <= float(tol_deg)),
    }


def aabb_min_max(value: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """把 OmniGibson 的扁平 AABB 统一成 ``(min_xyz, max_xyz)``。

    输入: value 为 ``(6,)`` 的 min/max 拼接或 ``(2, 3)`` 数组，可带 torch 张量。
    输出: 两个形状 (3,) 的数组；无法解析时返回 None。
    """
    if value is None:
        return None
    array = value.detach().cpu() if hasattr(value, "detach") else value
    array = np.asarray(array, dtype=float).reshape(-1)
    if array.size < 6:
        return None
    return array[:3].copy(), array[3:6].copy()


def query_aabb_overlaps(target_obj: Any, candidates: Iterable[Any], *, margin_m: float = 1e-3) -> list[str]:
    """返回与 ``target_obj`` 的三轴 AABB 均重叠超过 ``margin_m`` 的候选物体名。

    算法与依据: 轴对齐包围盒三轴同时重叠即视为穿模候选；``margin_m`` 用于吸收
    数值抖动，避免刚贴面就误判。物体自身与无法读取 AABB 的候选直接跳过。
    输入: target_obj: 被检查物体；candidates: 候选物体可迭代对象；
        margin_m: 判定重叠所需的每轴最小重叠量（米）。
    输出: 至多每个候选出现一次的物体名列表，顺序与候选顺序一致。
    失败行为: 目标物 AABB 不可解析时抛 ``ValueError``。
    """
    target_box = aabb_min_max(getattr(target_obj, "aabb", None))
    if target_box is None:
        raise ValueError(f"物体 {getattr(target_obj, 'name', '?')} 缺少可解析的 AABB")
    tmin, tmax = target_box
    threshold = float(margin_m)
    overlaps: list[str] = []
    for candidate in candidates:
        if candidate is target_obj:
            continue
        box = aabb_min_max(getattr(candidate, "aabb", None))
        if box is None:
            continue
        omin, omax = box
        if np.all(np.minimum(tmax, omax) - np.maximum(tmin, omin) > threshold):
            overlaps.append(str(candidate.name))
    return overlaps


def robot_signature(robot: Any) -> dict[str, np.ndarray]:
    """记录机器人基座位姿/速度与关节位置/速度，供落定后恢复校验。"""
    return {
        "base_pos": np.asarray(robot.get_position(), dtype=np.float64).reshape(-1),
        "base_orn": np.asarray(robot.get_orientation(), dtype=np.float64).reshape(-1),
        "base_lin": np.asarray(robot.get_linear_velocity(), dtype=np.float64).reshape(-1),
        "base_ang": np.asarray(robot.get_angular_velocity(), dtype=np.float64).reshape(-1),
        "joint_pos": np.asarray(robot.get_joint_positions(), dtype=np.float64).reshape(-1),
        "joint_vel": np.asarray(robot.get_joint_velocities(), dtype=np.float64).reshape(-1),
    }


def robot_field_diffs(
    robot: Any,
    reference: Mapping[str, np.ndarray],
    *,
    empty_is_inf: bool = False,
) -> dict[str, float]:
    """返回机器人各显式字段与参考值的最大绝对差；形状不一致记为 ``inf``。

    输入: robot: 机器人实例；reference: ``robot_signature`` 的参考快照；
        empty_is_inf: 字段为空数组时是否记 ``inf``（``False`` 记 ``0.0``，即「无可比字段不算偏离」）。
    输出: 字段名到最大绝对差（空/形状不符者按 ``empty_is_inf`` 记为 ``inf`` 或 ``0.0``）的字典。
    失败行为: 纯数值比较，不抛异常。
    """
    current = robot_signature(robot)
    diffs: dict[str, float] = {}
    for key, expected in reference.items():
        actual = np.asarray(current.get(key, np.zeros(0)), dtype=np.float64)
        expected_arr = np.asarray(expected, dtype=np.float64)
        if actual.shape != expected_arr.shape:
            diffs[key] = float("inf")
        elif not actual.size:
            diffs[key] = float("inf") if empty_is_inf else 0.0
        else:
            diffs[key] = float(np.max(np.abs(actual - expected_arr)))
    return diffs


def contact_objects(env: Any, obj: Any) -> list[str]:
    """返回与 ``obj`` 接触的其它物体名（读只读 PhysX 接触对）。

    输入: env: 带 ``scene.idx`` 的环境；obj: 目标物体。
    输出: 去重且排除自身的物体名列表；无 PhysX 或接口异常时返回空列表。
    失败行为: 不抛异常，接触查询失败退化为「无接触」。
    """
    try:
        from omnigibson.utils.usd_utils import RigidContactAPI
    except Exception:  # noqa: BLE001 - 纯逻辑环境无 PhysX
        return []
    mapping = link_object_map(env)
    try:
        pairs = RigidContactAPI.get_contact_pairs(getattr(env.scene, "idx", 0), {obj}, None, True)
    except Exception:  # noqa: BLE001 - 接触查询失败退化为无接触
        return []
    names: list[str] = []
    for _link, other in pairs:
        name = object_for_prim(other, mapping)
        if name and name != getattr(obj, "name", None) and name not in names:
            names.append(name)
    return names


def _quaternion_angle_deg_xyzw(first: Any, second: Any) -> float:
    """返回两个 xyzw 四元数之间的夹角（度），非有限或零模长退化为 ``0.0``。"""
    q1 = np.asarray(first, dtype=np.float64).reshape(-1)[:4]
    q2 = np.asarray(second, dtype=np.float64).reshape(-1)[:4]
    if q1.shape != (4,) or q2.shape != (4,):
        return 0.0
    if not (np.isfinite(q1).all() and np.isfinite(q2).all()):
        return 0.0
    n1 = float(np.linalg.norm(q1))
    n2 = float(np.linalg.norm(q2))
    if n1 <= 0.0 or n2 <= 0.0:
        return 0.0
    dot = min(1.0, abs(float(np.dot(q1 / n1, q2 / n2))))
    return float(np.degrees(2.0 * np.arccos(dot)))


def settle_object_pose(
    og: Any,
    env: Any,
    obj: Any,
    target_pos: Any,
    target_orn_xyzw: Any,
    *,
    settle_steps: int = 30,
    allowed_supports: Sequence[str] = (),
    required_supports: Sequence[str] = (),
    max_tilt_deg: float | None = 15.0,
    max_slide_m: float = 0.05,
    overlap_margin_m: float = 1e-3,
    overlap_radius_m: float = 0.35,
    pre_overlap_check: bool = True,
    reference_orn_xyzw: Any | None = None,
    max_orientation_delta_deg: float | None = None,
    max_lin_speed: float | None = None,
    max_ang_speed: float | None = None,
    robot_diff_empty_is_inf: bool = False,
) -> dict[str, Any]:
    """把物体瞬移到目标位姿、物理沉降并逐阶段校验初态合法性。

    本函数是全仓唯一的落地式沉降门：三个调用方（r06 随机初态、r06 套装扰动、pnp 候选初态）
    共享同一套阶段机与支撑面真值表，各自只在参数里透传自己的历史阈值，阈值本身不在这里统一。

    算法与依据:
      · 阶段一 ``apply_updates``：写入目标位置与朝向、清零速度并唤醒刚体；
      · 阶段二 ``before_settling``：对目标 ``overlap_radius_m`` 邻域做 AABB 穿模预检，
        瞬移最容易引入外部穿模，必须先查再沉降；
      · 阶段三 ``settling``：推进 ``settle_steps`` 步物理并恢复机器人状态，
        记录恢复残差；
      · 阶段四 ``after_settling``：倾角/朝向差、滑移、速度稳定、支撑面接触四项后验检查。
    输入:
      · og: OmniGibson 模块（需 ``sim.step_physics``）；env: 环境；obj: 目标物体。
      · target_pos: 目标世界位置 (3,)；target_orn_xyzw: 目标世界朝向 (4,)，xyzw 次序。
      · settle_steps: 沉降物理步数；allowed_supports/required_supports: 允许/必含支撑面。
      · max_tilt_deg/max_slide_m: 直立与滑移容差；``max_tilt_deg=None`` 不判直立（pnp 口径）。
      · overlap_margin_m/overlap_radius_m: 穿模预检的重叠余量与邻域半径。
      · pre_overlap_check: 为真时在瞬移后立刻预检穿模并直接判失败（r06 口径）；为假时改在沉降后
        只记录 ``aabb_overlap_objects`` 而不当作门（pnp 与 r06 套装扰动口径）。
      · reference_orn_xyzw/max_orientation_delta_deg: 给定参考朝向后额外判 ``orientation_ok``
        （pnp 用源轨迹朝向与 25°），不传则不判。
      · max_lin_speed/max_ang_speed: 给定时额外判 ``stable``（速度稳定，pnp 用 0.02/0.1）。
      · robot_diff_empty_is_inf: 机器人字段为空数组时是否按「未恢复」记 ``inf``（pnp 口径为真）。
    输出: 含 ``passed``、``failure_stage``、``checks``、``details`` 以及 ``pose``、
        ``settled_pos``/``settled_orn``、``tilt_deg``、``slide_m``、``settled_linear_speed``、
        ``settled_angular_speed``、``orientation_delta_deg``、``robot_restore_max_diff``、
        ``robot_restore_diffs`` 与接触/支撑/穿模列表的字典；字段与 ``InitializationReport``
        语义一致，可直接落盘审计。
    失败行为: 阶段内异常写成对应 ``failure_stage`` 并返回 ``passed=False``，不向上抛。
    """
    position = np.asarray(target_pos, dtype=np.float64).reshape(-1)[:3]
    orn = np.asarray(target_orn_xyzw, dtype=np.float64).reshape(-1)[:4]
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("target_pos 必须是有限三维向量")
    if orn.shape != (4,) or not np.isfinite(orn).all():
        raise ValueError("target_orn_xyzw 必须是有限四维向量")

    robot = env.scene.robots[0] if getattr(env.scene, "robots", None) else None
    robot_state = robot.dump_state(serialized=False) if robot is not None else None
    robot_reference = robot_signature(robot) if robot is not None else {}
    checks: dict[str, Any] = {}
    details: dict[str, Any] = {"target_pos": position.tolist(), "target_orn_xyzw": orn.tolist()}

    def _restore_robot() -> float:
        """把机器人恢复到写入前的状态并返回最大字段残差。"""
        if robot is None:
            details["robot_restore_diffs"] = {}
            return 0.0
        robot.load_state(robot_state, serialized=False)
        diffs = robot_field_diffs(robot, robot_reference, empty_is_inf=robot_diff_empty_is_inf)
        details["robot_restore_diffs"] = dict(diffs)
        return max(diffs.values()) if diffs else 0.0

    def _fail(stage: str) -> dict[str, Any]:
        """按阶段归因组装失败报告，并保证机器人状态复原。"""
        details["robot_restore_max_diff"] = _restore_robot()
        details["failure_stage"] = stage
        return {
            "passed": False,
            "failure_stage": stage,
            "checks": dict(checks),
            "details": dict(details),
            "pose": pose_to_matrix_xyzw(position, orn),
            "target_pos": position.tolist(),
            "tilt_deg": float("nan"),
            "slide_m": float("nan"),
            "aabb_overlap_objects": list(details.get("aabb_overlap_objects", [])),
        }

    try:
        try:
            import torch  # noqa: F401 - 仿真环境用 torch 张量写位姿
        except Exception:  # noqa: BLE001 - 纯逻辑假对象环境无 torch
            torch = None
        if torch is not None:
            device = obj.get_position().device
            obj.set_position_orientation(
                torch.tensor(position, dtype=torch.float32, device=device),
                torch.tensor(orn, dtype=torch.float32, device=device),
            )
        else:
            obj.set_position_orientation(
                np.asarray(position, dtype=np.float32),
                np.asarray(orn, dtype=np.float32),
            )
        try:
            if torch is not None:
                device = obj.get_position().device
                obj.set_linear_velocity(torch.zeros(3, device=device))
                obj.set_angular_velocity(torch.zeros(3, device=device))
            else:
                obj.set_linear_velocity(np.zeros(3, dtype=np.float32))
                obj.set_angular_velocity(np.zeros(3, dtype=np.float32))
            obj.wake()
        except Exception:  # noqa: BLE001 - 部分刚体无显式速度接口
            pass
    except Exception as error:  # noqa: BLE001 - 写位姿失败要归因到 apply_updates
        details["apply_error"] = repr(error)
        checks["applied"] = False
        return _fail("apply_updates")
    checks["applied"] = True

    def _overlap_objects(center: np.ndarray) -> list[str]:
        """列出以 ``center`` 为心、半径 ``overlap_radius_m`` 的邻域内与目标 AABB 穿模的物体名。"""
        nearby = [
            item for item in env.scene.objects
            if item is not obj
            and float(np.linalg.norm(np.asarray(item.get_position(), dtype=np.float64).reshape(-1)[:3]
                                    - center)) < float(overlap_radius_m)
        ]
        return query_aabb_overlaps(obj, nearby, margin_m=overlap_margin_m)

    overlaps: list[str] = []
    if pre_overlap_check:
        overlaps = _overlap_objects(position)
        details["aabb_overlap_objects"] = overlaps
        checks["no_external_overlap_before_settling"] = not overlaps
        if overlaps:
            return _fail("before_settling")

    try:
        for _ in range(int(settle_steps)):
            og.sim.step_physics()
    except Exception as error:  # noqa: BLE001 - 物理步异常归因到 settling
        details["settling_error"] = repr(error)
        checks["settled"] = False
        return _fail("settling")
    checks["settled"] = True
    restore_diff = _restore_robot()
    details["robot_restore_max_diff"] = restore_diff

    settled_pos = np.asarray(obj.get_position(), dtype=np.float64).reshape(-1)[:3]
    settled_orn = np.asarray(obj.get_orientation(), dtype=np.float64).reshape(-1)[:4]
    details["settled_pos"] = settled_pos.tolist()
    details["settled_orn"] = settled_orn.tolist()
    tilt = upright_tilt_deg(settled_orn)
    slide = float(np.linalg.norm(settled_pos - position))
    details["tilt_deg"] = tilt
    details["slide_m"] = slide

    def _speed(getter: str) -> float:
        """取刚体线/角速度模长；无速度接口的假对象退化为 ``0.0``。"""
        try:
            value = getattr(obj, getter)()
        except Exception:  # noqa: BLE001 - 部分假对象没有速度接口
            return 0.0
        return float(np.linalg.norm(np.asarray(value).reshape(-1)))

    linear_speed = _speed("get_linear_velocity")
    angular_speed = _speed("get_angular_velocity")
    details["settled_linear_speed"] = linear_speed
    details["settled_angular_speed"] = angular_speed
    orientation_delta: float | None = None
    if reference_orn_xyzw is not None:
        orientation_delta = _quaternion_angle_deg_xyzw(settled_orn, reference_orn_xyzw)
        details["orientation_delta_deg"] = orientation_delta
    contacts = contact_objects(env, obj)
    allowed = {str(name) for name in allowed_supports if name}
    # 支撑面判定只有一份真值表：列表与必含支撑匹配均取 evaluate_support_contacts。
    support_result = evaluate_support_contacts(contacts, allowed_supports, required_supports)
    supports = support_result["supports"]
    forbidden = support_result["forbidden"]
    required = support_result["required_supports"]
    required_matched = support_result["required_support_matched"]
    details.update(contact_objects=contacts, support_objects=supports,
                   forbidden_contacts=forbidden, required_supports=required)
    if not pre_overlap_check:
        # 未做瞬移前预检时，改在沉降后只记录穿模清单，不把它当作门（pnp 与 r06 套装扰动口径）。
        overlaps = _overlap_objects(settled_pos)
        details["aabb_overlap_objects"] = overlaps
        details["overlap_checked_after_settling"] = True
    checks.update(
        supported=bool(supports) if allowed else True,
        required_support_matched=bool(required_matched),
        no_forbidden_contact=(not forbidden) if allowed else True,
        not_slid=bool(slide <= float(max_slide_m)),
        robot_restored=bool(restore_diff <= 1e-4),
    )
    if max_tilt_deg is not None:
        checks["upright"] = bool(tilt <= float(max_tilt_deg))
    if orientation_delta is not None and max_orientation_delta_deg is not None:
        checks["orientation_ok"] = bool(orientation_delta <= float(max_orientation_delta_deg))
    if max_lin_speed is not None or max_ang_speed is not None:
        lin_limit = float("inf") if max_lin_speed is None else float(max_lin_speed)
        ang_limit = float("inf") if max_ang_speed is None else float(max_ang_speed)
        checks["stable"] = bool(linear_speed <= lin_limit and angular_speed <= ang_limit)
    passed = all(bool(value) for key, value in checks.items() if key != "applied") and bool(checks["applied"])
    if passed:
        return {
            "passed": True,
            "failure_stage": None,
            "checks": dict(checks),
            "details": dict(details),
            "pose": pose_to_matrix_xyzw(settled_pos, settled_orn),
            "target_pos": position.tolist(),
            "settled_pos": settled_pos.tolist(),
            "settled_orn": settled_orn.tolist(),
            "tilt_deg": tilt,
            "slide_m": slide,
            "contact_objects": contacts,
            "support_objects": supports,
            "required_supports": required,
            "forbidden_contacts": forbidden,
            "aabb_overlap_objects": overlaps,
            "robot_restore_max_diff": restore_diff,
            "robot_restore_diffs": dict(details.get("robot_restore_diffs", {})),
            "settled_linear_speed": linear_speed,
            "settled_angular_speed": angular_speed,
            "orientation_delta_deg": orientation_delta,
        }
    failed = {
        "passed": False,
        "failure_stage": "after_settling",
        "checks": dict(checks),
        "details": dict(details),
        "pose": pose_to_matrix_xyzw(settled_pos, settled_orn),
        "target_pos": position.tolist(),
        "settled_pos": settled_pos.tolist(),
        "settled_orn": settled_orn.tolist(),
        "tilt_deg": tilt,
        "slide_m": slide,
        "contact_objects": contacts,
        "support_objects": supports,
        "required_supports": required,
        "forbidden_contacts": forbidden,
        "aabb_overlap_objects": overlaps,
        "robot_restore_max_diff": restore_diff,
        "robot_restore_diffs": dict(details.get("robot_restore_diffs", {})),
        "settled_linear_speed": linear_speed,
        "settled_angular_speed": angular_speed,
        "orientation_delta_deg": orientation_delta,
    }
    return failed


def _contains_point_2d(min_xy: np.ndarray, max_xy: np.ndarray, point_xy: np.ndarray) -> bool:
    """判断二维点是否落在轴对齐矩形内（含边界）。"""
    return bool(np.all(point_xy >= min_xy - 1e-9) and np.all(point_xy <= max_xy + 1e-9))


def aabb_xy_surface_distance(point_xy: Any, min_xy: Any, max_xy: Any) -> float:
    """计算二维点到轴对齐矩形**表面**的距离（点在矩形内为 0）。

    用中心点距离会把长条厨柜、台面这类「中心远、边缘近」的家具误剪掉，
    而手臂真正会擦到的是它们的近侧表面，故剪枝一律用表面距离。

    输入: point_xy 为 (2,)；min_xy/max_xy 为矩形两角。
    输出: 非负距离（米）。
    失败行为: 形状不符时由 NumPy 抛异常。
    """
    point = np.asarray(point_xy, dtype=float).reshape(-1)[:2]
    low = np.asarray(min_xy, dtype=float).reshape(-1)[:2]
    high = np.asarray(max_xy, dtype=float).reshape(-1)[:2]
    gap = np.maximum(np.maximum(low - point, point - high), 0.0)
    return float(np.hypot(gap[0], gap[1]))


def robot_base_xy(robot: Any) -> np.ndarray:
    """取机器人底盘中心的二维坐标，供障碍提取的距离剪枝使用。

    输入: robot 需提供 ``get_position()``（可返回 torch 张量）。
    输出: 形状 (2,) 的 float 数组。
    失败行为: 位置维度不足 2 时抛 ValueError，避免把位姿矩阵的旋转项当成坐标。
    """
    position = robot.get_position()
    position = position.detach().cpu() if hasattr(position, "detach") else position
    flat = np.asarray(position, dtype=float).reshape(-1)
    if flat.size < 2:
        raise ValueError(f"机器人位置维度不足 2：shape={np.shape(position)}")
    return flat[:2].copy()


def extract_planar_obstacles(
    env: Any,
    *,
    robot: Any,
    exclude_names: Iterable[str] = (),
    height_band_m: Sequence[float] = DEFAULT_HEIGHT_BAND_M,
    initial_base_xy: Sequence[float] | None = None,
    fixed_only: bool = True,
    category_exclude: Iterable[str] = DEFAULT_CATEGORY_EXCLUDE,
    enclosing_extent_m: float = DEFAULT_ENCLOSING_EXTENT_M,
) -> dict[str, Any]:
    """提取底盘高度层的二维障碍矩形，并记录跳过原因。

    输入:
      · env: OmniGibson ``Environment``；robot: 场景机器人（用于取底盘中心与自身排除）。
      · exclude_names: 任务操作对象名（物体/盒子/砧板等），不参与底盘避障。
      · height_band_m: 底盘高度带 ``(z_min, z_max)``，单位米。
      · initial_base_xy: 显式指定底盘中心 xy；None 时用 ``robot.get_position()``。
      · fixed_only: 是否只保留 ``fixed_base`` 对象。
      · category_exclude: 需要跳过的对象类别。
      · enclosing_extent_m: 包含底盘中心且水平尺度超过该值的对象视为整房大壳子。
    输出: 字典，含 ``obstacles``（``PlanarObstacle2D`` 列表）、``base_xy``、
      ``height_band_m``、``counts``、``skipped_enclosing_objects``、
      ``skipped_dynamic_objects``、``skipped_by_name``。
    """
    band = (float(height_band_m[0]), float(height_band_m[1]))
    excluded = {str(name) for name in exclude_names}
    excluded_categories = {str(item).lower() for item in category_exclude}
    if initial_base_xy is None:
        base_xy = robot_base_xy(robot)
    else:
        base_xy = np.asarray(initial_base_xy, dtype=float).reshape(-1)[:2]
    robot_name = getattr(robot, "name", None)

    obstacles: list[PlanarObstacle2D] = []
    skipped_enclosing: list[dict[str, Any]] = []
    skipped_dynamic: list[str] = []
    skipped_by_name: list[str] = []
    skipped_band: list[str] = []
    skipped_visual_only: list[str] = []
    for obj in env.scene.objects:
        name = str(getattr(obj, "name", ""))
        if not name or name == robot_name or name in excluded:
            if name:
                skipped_by_name.append(name)
            continue
        if bool(getattr(obj, "visual_only", False)):
            skipped_visual_only.append(name)
            continue
        if str(getattr(obj, "category", "")).lower() in excluded_categories:
            continue
        if fixed_only and not bool(getattr(obj, "fixed_base", False)):
            skipped_dynamic.append(name)
            continue
        bounds = aabb_min_max(getattr(obj, "aabb", None))
        if bounds is None:
            continue
        low, high = bounds
        if high[2] <= band[0] or low[2] >= band[1]:
            skipped_band.append(name)
            continue
        extent = float(max(high[0] - low[0], high[1] - low[1]))
        if _contains_point_2d(low[:2], high[:2], base_xy) and extent > enclosing_extent_m:
            skipped_enclosing.append({
                "name": name,
                "category": str(getattr(obj, "category", "")),
                "extent_m": extent,
                "min": low.tolist(),
                "max": high.tolist(),
            })
            continue
        obstacles.append(PlanarObstacle2D(
            name=name,
            min_xy=(float(low[0]), float(low[1])),
            max_xy=(float(high[0]), float(high[1])),
        ))
    return {
        "obstacles": obstacles,
        "base_xy": [float(base_xy[0]), float(base_xy[1])],
        "height_band_m": [band[0], band[1]],
        "counts": {
            "kept": len(obstacles),
            "skipped_enclosing": len(skipped_enclosing),
            "skipped_dynamic": len(skipped_dynamic),
            "skipped_by_name": len(skipped_by_name),
            "skipped_band": len(skipped_band),
            "skipped_visual_only": len(skipped_visual_only),
        },
        "skipped_enclosing_objects": skipped_enclosing,
        "skipped_dynamic_objects": skipped_dynamic[:20],
        "skipped_by_name": skipped_by_name[:20],
        "skipped_band_objects": skipped_band[:20],
        "skipped_visual_only_objects": skipped_visual_only[:20],
    }


def extract_spatial_obstacles(
    env: Any,
    *,
    robot: Any,
    exclude_names: Sequence[str] = (),
    fixed_only: bool = True,
    category_exclude: Sequence[str] = DEFAULT_CATEGORY_EXCLUDE,
    initial_base_xy: Any = None,
    enclosing_extent_m: float = DEFAULT_ENCLOSING_EXTENT_M,
    min_top_z_m: float | None = None,
    max_extent_m: float | None = 6.0,
    max_distance_from_base_m: float | None = 2.5,
) -> dict[str, Any]:
    """提取静态 3D AABB 障碍，供任意关键连杆的球体避障使用。

    算法与依据:
      · 与 ``extract_planar_obstacles`` 共用同一套筛选口径（机器人自身/``exclude_names``/类别/
        固定基座/整房大壳子），但**不做底盘高度带过滤**：手臂避障需要台面、微波炉、柜门等
        真实 3D 体积，而不是底盘高度层切片；
      · 地面/天花板/房间外壳仍按类别与包围尺度剔除，避免把地面平面当成障碍物;
      · ``min_top_z_m`` 可选：丢弃顶面低于该高度的盒子（例如纯地面碰撞块），默认不过滤；
      · ``max_extent_m`` 与 ``max_distance_from_base_m`` 做尺度/距离剪枝：室外场景的灌木、
        远房壳子单轴可达几十米，若不过滤会让每步约束数膨到上千条；距离一律用「底盘中心到
        AABB 表面的二维距离」，默认 6.0 m / 2.5 m，既保留台面、橱柜这类长条家具
        （中心常在 3 m 外但表面很近），又剪掉几十米外的远景与整房外壳。
    输入: env/robot 为仿真对象；exclude_names 为操作对象名（目标物、盒、砧板）；
          initial_base_xy 用于判定“包围机器人中心的整房壳”；其余同 ``extract_planar_obstacles``。
    输出: ``{"obstacles": [BoxObstacle3D], "base_xy", "counts", "skipped_*", "boxes"}``，
          其中 ``boxes`` 为便于落盘的 ``{name, low, high}`` 列表。
    失败行为: 无有效 AABB 的对象被跳过而不报错；返回空列表是合法结果。
    """
    excluded = {str(name) for name in exclude_names}
    excluded_categories = {str(item).lower() for item in category_exclude}
    robot_name = getattr(robot, "name", None)
    base_xy = robot_base_xy(robot) if initial_base_xy is None else np.asarray(
        initial_base_xy, dtype=np.float64).reshape(-1)[:2]
    obstacles: list[BoxObstacle3D] = []
    skipped_enclosing: list[str] = []
    skipped_dynamic: list[str] = []
    skipped_by_name: list[str] = []
    skipped_low: list[str] = []
    skipped_large: list[str] = []
    skipped_far: list[str] = []
    skipped_visual_only: list[str] = []
    for obj in getattr(getattr(env, "scene", None), "objects", []) or []:
        name = str(getattr(obj, "name", "") or "")
        if not name or name == robot_name:
            continue
        if name in excluded:
            skipped_by_name.append(name)
            continue
        if bool(getattr(obj, "visual_only", False)):
            skipped_visual_only.append(name)
            continue
        category = str(getattr(obj, "category", "") or "").lower()
        if category in excluded_categories:
            skipped_dynamic.append(name)
            continue
        if fixed_only and not bool(getattr(obj, "fixed_base", False)):
            skipped_dynamic.append(name)
            continue
        bounds = aabb_min_max(getattr(obj, "aabb", None))
        if bounds is None:
            continue
        low, high = bounds
        if base_xy is not None:
            extent = float(max(high[0] - low[0], high[1] - low[1]))
            if extent > float(enclosing_extent_m) and _contains_point_2d(low[:2], high[:2], base_xy):
                skipped_enclosing.append(name)
                continue
        if min_top_z_m is not None and float(high[2]) < float(min_top_z_m):
            skipped_low.append(name)
            continue
        if max_extent_m is not None:
            extent_max = float(np.max(high - low))
            if extent_max > float(max_extent_m):
                skipped_large.append(name)
                continue
        if max_distance_from_base_m is not None and base_xy is not None:
            if aabb_xy_surface_distance(base_xy, low[:2], high[:2]) > float(max_distance_from_base_m):
                skipped_far.append(name)
                continue
        obstacles.append(make_box_obstacle(name, low, high))
    return {
        "obstacles": obstacles,
        "boxes": [{"name": ob.name, "low": ob.low.tolist(), "high": ob.high.tolist()} for ob in obstacles],
        "base_xy": None if base_xy is None else [float(base_xy[0]), float(base_xy[1])],
        "counts": {
            "kept": len(obstacles),
            "skipped_enclosing": len(skipped_enclosing),
            "skipped_dynamic": len(skipped_dynamic),
            "skipped_by_name": len(skipped_by_name),
            "skipped_low": len(skipped_low),
            "skipped_large": len(skipped_large),
            "skipped_far": len(skipped_far),
            "skipped_visual_only": len(skipped_visual_only),
        },
        "skipped_enclosing_objects": skipped_enclosing[:20],
        "skipped_dynamic_objects": skipped_dynamic[:20],
        "skipped_by_name_objects": skipped_by_name[:20],
        "skipped_large_objects": skipped_large[:20],
        "skipped_far_objects": skipped_far[:20],
        "skipped_low_objects": skipped_low[:20],
        "skipped_visual_only_objects": skipped_visual_only[:20],
    }


def link_object_map(env: Any) -> dict[str, str]:
    """建立 link prim 路径到物体名的映射，供初态检查与接触采样共用。

    输入: env: 带 ``scene.objects`` 的 OmniGibson 环境（或等价假环境）。
    输出: 返回 ``{link.prim_path: object.name}``；没有 links 的对象跳过。
    失败行为: 环境缺少 ``scene.objects`` 时抛 ``AttributeError``。
    """
    mapping: dict[str, str] = {}
    for obj in env.scene.objects:
        for link in getattr(obj, "links", {}).values():
            mapping[link.prim_path] = obj.name
    return mapping


def object_for_prim(prim_path: str | None, mapping: Mapping[str, str]) -> str | None:
    """把 rigid body prim 路径解析为物体名，取最长匹配前缀。

    输入: prim_path: 待解析的 prim 路径；mapping: ``link_object_map`` 结果。
    输出: 返回命中的物体名；空路径或无法匹配时返回 ``None``。
    失败行为: 不抛异常，未命中即 ``None``。
    """
    if not prim_path:
        return None
    if prim_path in mapping:
        return mapping[prim_path]
    best = None
    for path, name in mapping.items():
        if prim_path.startswith(path) and (best is None or len(path) > len(best[0])):
            best = (path, name)
    return best[1] if best else None


def classify_robot_contact_part(prim_path: str) -> str:
    """把机器人 link 路径归为 ``right_gripper`` / ``left_gripper`` / ``other_robot``。

    输入: prim_path: 机器人侧的 link prim 路径。
    输出: 返回三个部位名之一；夹爪指节（finger）与夹爪根（gripper）归同一手臂。
    失败行为: 不抛异常，无法识别的手指／腕部一律归 ``other_robot``。
    """
    lowered = str(prim_path).lower()
    if "right_gripper" in lowered or "right_finger" in lowered:
        return "right_gripper"
    if "left_gripper" in lowered or "left_finger" in lowered:
        return "left_gripper"
    return "other_robot"


def empty_contact_result() -> dict[str, Any]:
    """返回「本步无接触信息」的空结果。

    输出: ``available=False`` 且三组命中全为 False、``pairs`` 三组空列表。
    失败行为: 不抛异常；每次调用返回新的独立字典，避免调用方互污染。
    """
    return {
        "available": False,
        "robot_box": False,
        "robot_object": False,
        "object_box": False,
        "pairs": {"robot_box": [], "robot_object": [], "object_box": []},
    }


def sample_body_contacts(
    env: Any,
    robot: Any,
    target_object: Any,
    support_object: Any = None,
    link_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """只读查询当前物理步的接触对，按机器人／目标物／支撑物三组归类。

    输入:
      · env/robot: 仿真环境与机器人对象；target_object: 被搬运/抓取的物体。
      · support_object: 放置容器（可为 ``None``，此时 ``robot_box`` 与 ``object_box`` 恒 False）。
      · link_map: 可选的 ``link_object_map(env)`` 缓存，单轨迹内复用一次构建结果。
    输出:
      · ``{available, robot_box, robot_object, object_box, pairs}``；``pairs`` 每项为
        ``{part, robot_prim, other_prim}``，``part`` 由 ``classify_robot_contact_part`` 或
        ``"object"`` 给出。``support_object`` 为 ``None`` 时不报错，只跳过支撑物两组。
    失败行为: 没有 omnigibson、对象缺少 ``links`` 或接触 API 抛异常时降级为
      ``available=False``，不伪装为通过。
    """
    empty = empty_contact_result()
    try:
        from omnigibson.utils.usd_utils import RigidContactAPI
    except Exception:  # noqa: BLE001 - 离线环境没有 omnigibson
        return empty
    if not hasattr(robot, "links") or not hasattr(target_object, "links"):
        return empty
    if support_object is not None and not hasattr(support_object, "links"):
        return empty
    mapping = link_map if link_map is not None else link_object_map(env)
    scene_idx = getattr(getattr(env, "scene", None), "idx", 0)
    robot_name = getattr(robot, "name", None)
    target_name = getattr(target_object, "name", None)
    support_name = None if support_object is None else getattr(support_object, "name", None)
    result = empty_contact_result()
    result["available"] = True
    queries = [("robot_object", {robot}, {target_object}, target_name)]
    if support_object is not None:
        queries.insert(0, ("robot_box", {robot}, {support_object}, support_name))
        queries.append(("object_box", {target_object}, {support_object}, support_name))
    try:
        for key, query_set, with_set, expected in queries:
            pairs = RigidContactAPI.get_contact_pairs(scene_idx, query_set, with_set, True)
            for query_prim, other_prim in pairs:
                if object_for_prim(other_prim, mapping) != expected:
                    continue
                if key != "object_box" and robot_name is not None:
                    if object_for_prim(query_prim, mapping) != robot_name:
                        continue
                part = ("object" if key == "object_box"
                        else classify_robot_contact_part(str(query_prim)))
                result["pairs"][key].append({
                    "part": part,
                    "robot_prim": str(query_prim),
                    "other_prim": str(other_prim),
                })
            result[key] = bool(result["pairs"][key])
    except Exception:  # noqa: BLE001 - 接触 API 异常时降级，不伪装为通过
        return empty
    return result


def evaluate_support_contacts(
    contacts: Sequence[str],
    allowed_supports: Sequence[str],
    required_supports: Sequence[str] | None = None,
) -> dict[str, Any]:
    """判定沉降后的接触对象是否满足允许支撑面与必含支撑面约束（纯逻辑可离线单测）。

    算法与依据:
      · ``supports`` 为命中允许支撑集合的物体列表，``forbidden`` 为所有其它接触物体；
      · 当指定 ``required_supports``（如只许落在砧板或候选声明的 ``start_surface``）时，
        即使物体落在另一合法支撑面（如低 5 cm 台面），未命中必含集合仍判 ``supported=False``。
    输入:
      · contacts: 物理沉降后与目标物接触的物体名列表。
      · allowed_supports: 允许接触的支撑面名称集合（如砧板与主台面）。
      · required_supports: 可选必含支撑面集合；为空或 ``None`` 时退化为「命中任一允许支撑面即可」。
    输出: 含 ``supports`` / ``forbidden`` / ``required_supports`` / ``required_support_matched`` /
      ``supported`` / ``no_forbidden_contact`` 的字典。
    失败行为: 纯内存集合运算，不抛异常。
    """
    allowed = {str(name) for name in allowed_supports if name}
    required = sorted({str(name) for name in (required_supports or ()) if name})
    contact_list = [str(name) for name in contacts if name]
    supports = [name for name in contact_list if name in allowed]
    forbidden = [name for name in contact_list if name not in allowed]
    required_matched = True if not required else any(name in required for name in contact_list)
    return {
        "supports": supports,
        "forbidden": forbidden,
        "required_supports": required,
        "required_support_matched": bool(required_matched),
        "supported": bool(supports) and bool(required_matched),
        "no_forbidden_contact": not forbidden,
    }


def resolve_required_supports(
    candidate: Mapping[str, Any],
    allowed_supports: Sequence[str],
    required_supports: Sequence[str] | None = None,
) -> list[str]:
    """解析本次沉降校验生效的必含支撑面列表。

    规则: 显式传参 ``required_supports`` 优先；否则若候选字典声明了
      ``required_support`` 或 ``start_surface`` 且它属于 ``allowed_supports``，自动启用该支撑面约束；
      旧候选未声明这些字段时返回空列表（与历史「任一允许支撑面即可」口径完全一致）。
    输入: candidate 为候选提议字典；allowed_supports 为允许支撑面列表；required_supports 为显式覆盖。
    输出: 升序去重的必含支撑面名称列表；空列表表示不限制具体落到哪一块允许支撑面。
    """
    if required_supports is not None:
        return sorted({str(name) for name in required_supports if name})
    allowed = {str(name) for name in allowed_supports if name}
    for key in ("required_support", "start_surface"):
        raw = candidate.get(key)
        if isinstance(raw, str) and raw.strip() and raw.strip() in allowed:
            return [raw.strip()]
    return []


def scale_object_mass(og: Any, obj: Any, target_total_mass_kg: float) -> dict[str, Any]:
    """按各实体 link 原质量占比把动态物体总质量等比缩放到目标值并回读校验。

    算法与依据:
      · 录制场景反序列化常回落资产默认质量（如 0.181 kg），与任务配置（1.6 / 3.2 kg）相差近 10 倍；
      · 与 ``set_base_mass`` 一致，在 ``og.sim.stop() → 写各非极小质量 link.mass → og.sim.play()``
        中修改，跳过 ``mass <= 1e-6`` 的元信息虚 link（如 ``meta__*_fillable_*``），并回读总质量验证。
    输入: og: OmniGibson 模块；obj: 目标物体；target_total_mass_kg: 目标总质量（kg，须为正有限值）。
    输出: 含缩放前后总质量与各 link 质量的字典。
    失败行为: 目标质量非正、物体无有效质量 link 或回读不符时抛 ``ValueError``/``RuntimeError``。
    """
    target = float(target_total_mass_kg)
    if not math.isfinite(target) or target <= 0.0:
        raise ValueError(f"target_total_mass_kg 必须为正有限值，收到 {target_total_mass_kg!r}")
    links = getattr(obj, "links", None) or {}
    before_links = {
        str(name): float(getattr(link, "mass", 0.0))
        for name, link in links.items()
    }
    physical_names = [name for name, mass in before_links.items() if mass > 1e-6]
    before_total = float(sum(before_links[name] for name in physical_names))
    if not physical_names or before_total <= 0.0:
        raise RuntimeError(f"物体 {getattr(obj, 'name', obj)} 缺少可缩放的有效质量 link: {before_links}")
    scale = target / before_total
    sim = getattr(og, "sim", None)
    was_playing = bool(getattr(sim, "is_playing", lambda: False)()) if sim is not None else False
    try:
        if was_playing:
            sim.stop()
        for name in physical_names:
            links[name].mass = float(before_links[name] * scale)
    finally:
        if was_playing and not sim.is_playing():
            sim.play()
    after_links = {
        str(name): float(getattr(link, "mass", 0.0))
        for name, link in links.items()
    }
    after_total = float(sum(after_links[name] for name in physical_names))
    if not math.isclose(after_total, target, rel_tol=1e-2, abs_tol=1e-3):
        raise RuntimeError(
            f"物体 {getattr(obj, 'name', obj)} 质量缩放未生效: target={target}, after={after_total}"
        )
    return {
        "object": str(getattr(obj, "name", "")),
        "before_total_kg": before_total,
        "after_total_kg": after_total,
        "target_total_kg": target,
        "scale": scale,
        "links_after": after_links,
    }


def lock_object_joints(
    og: Any,
    obj: Any,
    target_position: float = 0.0,
    *,
    tolerance: float = 1e-3,
) -> dict[str, Any]:
    """把带铰链关节的物体（如带盖纸箱）全部关节锁死在指定位置并回读校验。

    算法与依据:
      · 纸箱盖关节若保持自由转动（0..2.97 rad），双臂抱持时盖子张开会顶偏手掌引发掉箱；
      · OmniGibson 的 ``joint.lower_limit`` / ``upper_limit`` setter 依赖播放态有效的 PhysX
        ``articulation_view``，因此必须在**播放态**直接写入（停播状态下调用会使 ``get_dof_limits``
        返回 ``None``）；上下限保留极小正容差 ``tolerance``（默认 ``1e-3`` rad ≈ 0.06°），避免
        PhysX 退化区间，同时把关节位置与速度归位。
    输入: og: OmniGibson 模块（保留签名兼容）；obj: 目标物体；
        target_position: 锁定位置（默认 0.0）；tolerance: 上界偏移容差（非负，默认 1e-3）。
    输出: 含被锁定关节名与回读上下限的字典；无关节时返回 ``locked_joints={}``。
    失败行为: 目标位置/容差非法抛 ``ValueError``；底层写限位失败异常原样抛出。
    """
    _ = og
    pos = float(target_position)
    tol = float(tolerance)
    if not math.isfinite(pos) or not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"target_position/tolerance 非法: {(target_position, tolerance)!r}")
    joints = getattr(obj, "joints", None) or {}
    if not isinstance(joints, Mapping) or not joints:
        return {"object": str(getattr(obj, "name", "")), "locked_joints": {}}
    lo, hi = pos, pos + tol
    locked: dict[str, dict[str, float]] = {}
    for name, joint in joints.items():
        if getattr(joint, "upper_limit", None) is None or getattr(joint, "lower_limit", None) is None:
            continue
        # 先把上界拉高/对齐再收紧下界，避免中间态 lower > upper。
        joint.upper_limit = max(hi, float(joint.lower_limit))
        joint.lower_limit = lo
        joint.upper_limit = hi
        locked[str(name)] = {
            "lower": float(joint.lower_limit),
            "upper": float(joint.upper_limit),
        }
    if locked and hasattr(obj, "set_joint_positions"):
        import torch

        zeros = torch.full((len(joints),), pos, dtype=torch.float32)
        obj.set_joint_positions(zeros)
        if hasattr(obj, "set_joint_velocities"):
            obj.set_joint_velocities(torch.zeros_like(zeros))
    return {"object": str(getattr(obj, "name", "")), "locked_joints": locked}
