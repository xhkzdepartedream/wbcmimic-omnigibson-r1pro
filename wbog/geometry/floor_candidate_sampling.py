"""房间地面候选点的纯数值采样。

本模块只处理 NumPy 数组：按最小源距离与最小间距过滤候选点，用显式 ``numpy.random.Generator``
依次抽出柜体点、柜体偏航、机器人点、机器人偏航。它不读地图、不认识柜子或房间，也不知道
哪些实体该一起搬移。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np


class FloorSamplingError(RuntimeError):
    """候选点不足或参数非法，无法产生一组地点时抛出。"""


@dataclass(frozen=True)
class RoomTaskPoseSample:
    """一次房间级采样的结果。

    属性:
      · object_xy_world: 柜体选中的世界 xy，单位 m。
      · robot_xy_world: 机器人选中的世界 xy，单位 m。
      · object_yaw_rad: 柜体的目标世界偏航，取值 [-π, π)。
      · robot_yaw_rad: 机器人的目标世界偏航，取值 [-π, π)。
      · object_index: 柜体点在原始候选数组里的下标。
      · robot_index: 机器人在原始候选数组里的下标。
      · object_candidates_before/after: 柜体过滤前后候选数。
      · robot_candidates_before/after: 机器人过滤前后候选数。
      · object_source_distance_m: 柜体选中点与源柜体位置的距离。
      · robot_source_distance_m: 机器人选中点与源机器人位置的距离。
      · pair_distance_m: 两个选中点的间距。
      · detail: 采样规则说明，可 JSON 序列化。
    """

    object_xy_world: np.ndarray
    robot_xy_world: np.ndarray
    object_yaw_rad: float
    robot_yaw_rad: float
    object_index: int
    robot_index: int
    object_candidates_before: int
    object_candidates_after: int
    robot_candidates_before: int
    robot_candidates_after: int
    object_source_distance_m: float
    robot_source_distance_m: float
    pair_distance_m: float
    detail: Mapping[str, object] = field(default_factory=dict)


def _as_points(value, name: str) -> np.ndarray:
    """把候选点转成 (N, 2) 的有限浮点数组。

    输入:
      · value: 候选点数组。
      · name: 出错信息里的名字。
    输出:
      · 返回副本形状为 (N, 2) 的 float64 数组。
    失败行为:
      · 形状不是 (N, 2) 或含非有限值时抛 ``FloorSamplingError``。
    """
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        return array.reshape(0, 2)
    if array.ndim != 2 or array.shape[1] != 2:
        raise FloorSamplingError(f"{name} must be (N, 2), got {array.shape}")
    if not np.isfinite(array).all():
        raise FloorSamplingError(f"{name} contains non-finite values")
    return array


def _as_xy(value, name: str) -> np.ndarray:
    """把单个平面位置转成有限二维数组。

    输入:
      · value: 平面位置，长度 2 或 3。
      · name: 出错信息里的名字。
    输出:
      · 返回长度 2 的 float64 数组。
    失败行为:
      · 长度不符或含非有限值时抛 ``FloorSamplingError``。
    """
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size not in (2, 3) or not np.isfinite(array).all():
        raise FloorSamplingError(f"{name} must be a finite 2- or 3-vector")
    return np.array(array[:2], dtype=np.float64)


def _non_negative(value, name: str) -> float:
    """校验一个非负有限距离参数。

    输入:
      · value: 参数取值。
      · name: 出错信息里的名字。
    输出:
      · 返回 float。
    失败行为:
      · 非有限或为负时抛 ``FloorSamplingError``。
    """
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise FloorSamplingError(f"{name} must be a non-negative finite number")
    return number


def sample_room_task_poses(
    object_candidates_xy,
    robot_candidates_xy,
    object_source_xy,
    robot_source_xy,
    min_object_source_distance_m: float,
    min_robot_source_distance_m: float,
    min_pair_distance_m: float,
    rng: np.random.Generator,
) -> RoomTaskPoseSample:
    """从两个候选域各采一个地点与一个整圈偏航。

    算法与依据:
      · 固定顺序：过滤柜体候选 → 抽柜体点 → 抽柜体偏航 → 过滤机器人候选（同时排除离柜体
        过近的点）→ 抽机器人点 → 抽机器人偏航。
      · 偏航在 ``[-π, π)`` 上均匀抽样，由调用方传入的生成器产生，不使用全局随机状态。
      · 过滤只按平面距离，不含三维碰撞；三维检查由后续原始刚体路径对检查完成。
    输入:
      · object_candidates_xy: 柜体候选点，形状 (N, 2)，单位 m。
      · robot_candidates_xy: 机器人候选点，形状 (M, 2)，单位 m。
      · object_source_xy: 本次实测柜体源位置，单位 m。
      · robot_source_xy: 本次实测机器人源位置，单位 m。
      · min_object_source_distance_m: 柜体点与柜体源位置的最小距离，单位 m。
      · min_robot_source_distance_m: 机器人点与机器人源位置的最小距离，单位 m。
      · min_pair_distance_m: 两个选中点的最小间距，单位 m。
      · rng: 显式随机数生成器。
    输出:
      · 返回 ``RoomTaskPoseSample``，含选中坐标、下标、偏航与过滤前后数量。
    失败行为:
      · 候选为空、过滤后为空、参数非有限或为负时抛 ``FloorSamplingError``；
        不回退到源位置，也不缩小角度范围。
    """
    object_points = _as_points(object_candidates_xy, "object_candidates_xy")
    robot_points = _as_points(robot_candidates_xy, "robot_candidates_xy")
    object_source = _as_xy(object_source_xy, "object_source_xy")
    robot_source = _as_xy(robot_source_xy, "robot_source_xy")
    object_distance = _non_negative(min_object_source_distance_m, "min_object_source_distance_m")
    robot_distance = _non_negative(min_robot_source_distance_m, "min_robot_source_distance_m")
    pair_distance = _non_negative(min_pair_distance_m, "min_pair_distance_m")

    object_ok = np.linalg.norm(object_points - object_source, axis=1) >= object_distance
    object_indices = np.flatnonzero(object_ok)
    if object_indices.size == 0:
        raise FloorSamplingError(
            f"柜体候选为空：{object_points.shape[0]} 个候选点中没有距源位置 ≥ {object_distance} m 的点"
        )
    object_pick = int(object_indices[int(rng.integers(0, object_indices.size))])
    object_xy = object_points[object_pick]
    object_yaw = float(rng.uniform(-np.pi, np.pi))

    robot_ok = np.linalg.norm(robot_points - robot_source, axis=1) >= robot_distance
    robot_ok &= np.linalg.norm(robot_points - object_xy, axis=1) >= pair_distance
    robot_indices = np.flatnonzero(robot_ok)
    if robot_indices.size == 0:
        raise FloorSamplingError(
            f"机器人候选为空：{int(np.count_nonzero(np.linalg.norm(robot_points - robot_source, axis=1) >= robot_distance))}"
            f" 个点满足源距离，但没有同时距柜体 ≥ {pair_distance} m 的点"
        )
    robot_pick = int(robot_indices[int(rng.integers(0, robot_indices.size))])
    robot_xy = robot_points[robot_pick]
    robot_yaw = float(rng.uniform(-np.pi, np.pi))

    return RoomTaskPoseSample(
        object_xy_world=object_xy,
        robot_xy_world=robot_xy,
        object_yaw_rad=object_yaw,
        robot_yaw_rad=robot_yaw,
        object_index=object_pick,
        robot_index=robot_pick,
        object_candidates_before=int(object_points.shape[0]),
        object_candidates_after=int(object_indices.size),
        robot_candidates_before=int(robot_points.shape[0]),
        robot_candidates_after=int(robot_indices.size),
        object_source_distance_m=float(np.linalg.norm(object_xy - object_source)),
        robot_source_distance_m=float(np.linalg.norm(robot_xy - robot_source)),
        pair_distance_m=float(np.linalg.norm(robot_xy - object_xy)),
        detail={
            "min_object_source_distance_m": object_distance,
            "min_robot_source_distance_m": robot_distance,
            "min_pair_distance_m": pair_distance,
            "yaw_range_rad": [-np.pi, np.pi],
        },
    )