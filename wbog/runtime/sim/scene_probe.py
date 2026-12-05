"""只读仿真世界探针：障碍提取（二维底盘层与三维关键连杆）与 PhysX 接触采样。

本模块只读场景对象的 AABB、类别与当前物理步的接触对，不修改仿真状态、不做合法性判定；
接触语义（允许部位、阶段阈值）归 ``wbog.evaluation`` 层，机器人部位与物体角色由调用方传入。
放在仿真接入层而不是评估层，是为了让任务执行器能直接采样接触而无需依赖评估层。
除障碍提取外，本模块也提供两个与场景绑定的薄助手：``scene_object_by_name``（按名字取物体）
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

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from wbog.core.geometry.planar_clearance import PlanarObstacle2D
from wbog.core.geometry.rigid_transforms import (
    perturbed_base_pose,
    quaternion_wxyz_to_matrix,
    quaternion_xyzw_to_wxyz,
    rotation_angle_between,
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
    for obj in env.scene.objects:
        name = str(getattr(obj, "name", ""))
        if not name or name == robot_name or name in excluded:
            if name:
                skipped_by_name.append(name)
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
        },
        "skipped_enclosing_objects": skipped_enclosing,
        "skipped_dynamic_objects": skipped_dynamic[:20],
        "skipped_by_name": skipped_by_name[:20],
        "skipped_band_objects": skipped_band[:20],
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
    for obj in getattr(getattr(env, "scene", None), "objects", []) or []:
        name = str(getattr(obj, "name", "") or "")
        if not name or name == robot_name:
            continue
        if name in excluded:
            skipped_by_name.append(name)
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
        },
        "skipped_enclosing_objects": skipped_enclosing[:20],
        "skipped_dynamic_objects": skipped_dynamic[:20],
        "skipped_by_name_objects": skipped_by_name[:20],
        "skipped_large_objects": skipped_large[:20],
        "skipped_far_objects": skipped_far[:20],
        "skipped_low_objects": skipped_low[:20],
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
