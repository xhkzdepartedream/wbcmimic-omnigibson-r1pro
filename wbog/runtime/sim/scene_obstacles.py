"""从 OmniGibson 场景提取底盘高度层的二维障碍矩形。

本模块属于 runtime 适配层：只读取场景对象的 AABB 与类别，不修改仿真状态，
也不触发 AABB 之外的计算。供移动操作任务在回合开始时提取一次「底盘会撞到的东西」，
再交给 ``wbog.core.geometry.planar_clearance`` 生成 QP 半空间约束。

筛选口径：
· 只保留固定基座（``fixed_base``）且类别不在 ``category_exclude`` 的对象，
  被抓取/搬动的动态物体不应限制底盘。
· 只保留 AABB 与给定高度带（默认底盘高度层 0.05–0.90 m）有交叠的对象，
  台面之上的杯碗、天花板与地面不参与。
· 包含机器人中心且尺度超过 ``enclosing_extent_m`` 的「整房大壳子」（房间外壳、
  地面板、巨型碰撞体）跳过并单独记录：它们会让底盘永远处于碰撞内，导致约束恒为负。
· ``exclude_names`` 用于排除任务操作对象（目标物体、放置盒、砧板等）。
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from wbog.core.geometry.planar_clearance import PlanarObstacle2D
from wbog.core.geometry.spatial_clearance import BoxObstacle3D, make_box_obstacle

DEFAULT_HEIGHT_BAND_M = (0.05, 0.90)
"""底盘高度带（米）：低于 0.05 是地面接触层，高于 0.90 是台面以上。"""
DEFAULT_ENCLOSING_EXTENT_M = 2.0
"""判定「整房大壳子」的水平尺度阈值（米）。"""
DEFAULT_CATEGORY_EXCLUDE = ("agent", "ground", "floor", "ceiling")
"""默认排除的类别：机器人自身与地面/天花板类碰撞体。"""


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
