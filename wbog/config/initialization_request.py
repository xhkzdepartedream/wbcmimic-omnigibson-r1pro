"""初始化请求 JSON 的解析与校验。

本模块只负责把一份 JSON 请求变成已校验的 ``InitializationRequest``：策略标识、随机种子、
显式偏移与采样区间。它不读任务清单、不创建仿真、不产生随机数，采样由任务初始化器用调用方
传入的 ``numpy.random.Generator`` 完成。请求非法时在任何场景写入之前抛
``UnsupportedInitializationStrategy``。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from wbog.contracts.task_hooks import (
    INITIALIZATION_STRATEGIES,
    InitializationRequest,
    UnsupportedInitializationStrategy,
)

#: 需要的显式偏移键（单位 m / rad）；四种都在显式策略里必填。
EXPLICIT_POSE_KEYS = (
    "object_translation_world_m",
    "object_yaw_offset_rad",
    "robot_translation_world_m",
    "robot_yaw_offset_rad",
)

#: 需要的采样区间键。
RANDOM_BOUND_KEYS = (
    "object_xy_offset_bounds_m",
    "object_yaw_offset_bounds_rad",
    "robot_xy_offset_bounds_m",
    "robot_yaw_offset_bounds_rad",
)

#: 随机策略标识；只有它们要求随机种子。
STRATEGY_RANDOM = "random_task_poses"
STRATEGY_ROOM = "random_room_task_poses"
STRATEGY_RANKED_ROOM = "ranked_room_task_poses"
STRATEGY_CONSTRAINED_ROOM = "constrained_room_task_poses"

#: 房间级策略可由请求覆盖的采样域参数；房间名与 clearance 只允许来自任务清单，
#: 否则基线与计划可能用不同的地图参数。
ROOM_OVERRIDE_KEYS = ("min_source_distance_m", "min_pair_distance_m")
ROOM_CONFIG_ONLY_KEYS = ("room_instance", "object_room_clearance_m", "robot_room_clearance_m")

#: 需要显式平面位姿的策略标识。
STRATEGY_EXPLICIT_POSE = "explicit_task_poses"


def _reject_constant(name: str):
    """拒绝 JSON 里的 NaN／Infinity 常量。

    输入:
      · name: 解析器遇到的常量名。
    输出:
      · 本函数不返回，总是抛错。
    失败行为:
      · 总是抛 ``UnsupportedInitializationStrategy``。
    """
    raise UnsupportedInitializationStrategy(f"请求含非有限常量: {name}")


def _require_mapping(value: Any, name: str) -> dict:
    """确认取值为映射并返回普通字典。

    输入:
      · value: 待检查取值。
      · name: 出错信息里的字段名。
    输出:
      · 返回该映射的浅拷贝。
    失败行为:
      · 取值不是映射时抛 ``UnsupportedInitializationStrategy``。
    """
    if not isinstance(value, Mapping):
        raise UnsupportedInitializationStrategy(f"{name} 必须是对象")
    return dict(value)


def _finite_vector(value: Any, name: str, size: int) -> list[float]:
    """校验固定长度的有限数值向量。

    输入:
      · value: 待校验取值。
      · name: 字段名。
      · size: 期望长度。
    输出:
      · 返回长度为 ``size`` 的 float 列表。
    失败行为:
      · 长度不符或含非有限值时抛 ``UnsupportedInitializationStrategy``。
    """
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size != size:
        raise UnsupportedInitializationStrategy(f"{name} 必须是长度 {size} 的向量")
    if not np.isfinite(array).all():
        raise UnsupportedInitializationStrategy(f"{name} 必须是有限值")
    return [float(item) for item in array]


def _finite_bounds(value: Any, name: str) -> list[list[float]]:
    """校验一组有限、且下界不大于上界的区间。

    输入:
      · value: 待校验取值，形如 ``[[lo, hi], [lo, hi]]`` 或 ``[lo, hi]``。
      · name: 字段名。
    输出:
      · 返回二维列表，每项为 ``[lo, hi]``。
    失败行为:
      · 结构不符、非有限或出现反向区间时抛 ``UnsupportedInitializationStrategy``。
    """
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != 2 or array.shape[0] not in (1, 2):
        raise UnsupportedInitializationStrategy(f"{name} 必须是 [[lo, hi], ...] 形式")
    if not np.isfinite(array).all():
        raise UnsupportedInitializationStrategy(f"{name} 必须是有限值")
    if (array[:, 0] > array[:, 1]).any():
        raise UnsupportedInitializationStrategy(f"{name} 存在反向区间")
    return [[float(lo), float(hi)] for lo, hi in array]


def _validate_planar_translation(value: Any, name: str) -> list[float]:
    """校验三维平移向量且 z 分量为零。

    输入:
      · value: 待校验取值。
      · name: 字段名。
    输出:
      · 返回长度为 3 的 float 列表。
    失败行为:
      · 长度不符、非有限或 z 非零时抛 ``UnsupportedInitializationStrategy``。
    """
    vector = _finite_vector(value, name, 3)
    if vector[2] != 0.0:
        raise UnsupportedInitializationStrategy(f"{name} 首轮只支持零 z 偏移")
    return vector


def _validate_seed(value: Any, strategy_id: str) -> int | None:
    """校验随机种子。

    输入:
      · value: 请求中的 ``random_seed``。
      · strategy_id: 策略标识。
    输出:
      · 随机策略返回非负整数；其他策略在未给出时返回 None。
    失败行为:
      · 随机策略缺种子、种子为布尔／负数／非整数时抛 ``UnsupportedInitializationStrategy``。
    """
    if value is None:
        if strategy_id in (STRATEGY_RANDOM, STRATEGY_ROOM, STRATEGY_RANKED_ROOM, STRATEGY_CONSTRAINED_ROOM):
            raise UnsupportedInitializationStrategy("随机策略必须提供非负整数 random_seed")
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise UnsupportedInitializationStrategy("random_seed 必须是整数")
    if value < 0:
        raise UnsupportedInitializationStrategy("random_seed 不能为负；0 是合法种子")
    return int(value)


def _non_negative_scalar(value: Any, name: str) -> float:
    """校验非负有限标量。

    输入:
      · value: 待校验取值。
      · name: 字段名。
    输出:
      · 返回 float。
    失败行为:
      · 非数值、非有限或为负时抛 ``UnsupportedInitializationStrategy``。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UnsupportedInitializationStrategy(f"{name} 必须是数值")
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise UnsupportedInitializationStrategy(f"{name} 必须是非负有限数")
    return number


def build_initialization_request(payload: Mapping[str, Any]) -> InitializationRequest:
    """把已解析的 JSON 字典变成校验过的请求。

    输入:
      · payload: 含 ``strategy_id``、可选 ``random_seed`` 与 ``parameters`` 的映射。
    输出:
      · 返回 ``InitializationRequest``；参数值为普通 Python 数值，可直接序列化。
    失败行为:
      · 策略未知、必填参数缺失、区间反向、数值非有限或种子非法时抛
        ``UnsupportedInitializationStrategy``。
    """
    data = _require_mapping(payload, "初始化请求")
    strategy_id = data.get("strategy_id")
    if not isinstance(strategy_id, str) or strategy_id not in INITIALIZATION_STRATEGIES:
        raise UnsupportedInitializationStrategy(f"未实现的初始化策略: {strategy_id!r}")
    random_seed = _validate_seed(data.get("random_seed"), strategy_id)
    parameters = _require_mapping(data.get("parameters", {}), "parameters")

    if strategy_id == STRATEGY_EXPLICIT_POSE:
        for key in EXPLICIT_POSE_KEYS:
            if key not in parameters:
                raise UnsupportedInitializationStrategy(f"策略 {strategy_id} 缺少参数 {key}")
        parameters["object_translation_world_m"] = _validate_planar_translation(
            parameters["object_translation_world_m"], "object_translation_world_m")
        parameters["robot_translation_world_m"] = _validate_planar_translation(
            parameters["robot_translation_world_m"], "robot_translation_world_m")
        parameters["object_yaw_offset_rad"] = _finite_vector(
            parameters["object_yaw_offset_rad"], "object_yaw_offset_rad", 1)[0]
        parameters["robot_yaw_offset_rad"] = _finite_vector(
            parameters["robot_yaw_offset_rad"], "robot_yaw_offset_rad", 1)[0]

    if strategy_id == STRATEGY_RANDOM:
        for key in RANDOM_BOUND_KEYS:
            if key not in parameters:
                raise UnsupportedInitializationStrategy(f"策略 {strategy_id} 缺少参数 {key}")
            parameters[key] = _finite_bounds(parameters[key], key)
        for key in ("object_xy_offset_bounds_m", "robot_xy_offset_bounds_m"):
            if len(parameters[key]) != 2:
                raise UnsupportedInitializationStrategy(f"{key} 必须同时给出 x 与 y 区间")

    if strategy_id in (STRATEGY_ROOM, STRATEGY_RANKED_ROOM, STRATEGY_CONSTRAINED_ROOM):
        for key in ROOM_CONFIG_ONLY_KEYS:
            if key in parameters:
                raise UnsupportedInitializationStrategy(
                    f"{key} 只能写在任务清单里，请求不能覆盖")
        for key in ROOM_OVERRIDE_KEYS:
            if key in parameters:
                parameters[key] = _non_negative_scalar(parameters[key], key)

    if "translation_world_m" in parameters:
        parameters["translation_world_m"] = _validate_planar_translation(
            parameters["translation_world_m"], "translation_world_m")

    return InitializationRequest(
        strategy_id=strategy_id, parameters=parameters, random_seed=random_seed
    )


def load_initialization_request(path: str | Path) -> InitializationRequest:
    """从 JSON 文件加载初始化请求。

    输入:
      · path: JSON 文件路径。
    输出:
      · 返回校验过的 ``InitializationRequest``。
    失败行为:
      · 文件缺失或不是合法 JSON 时抛 ``OSError``／``json.JSONDecodeError``；内容非法时抛
        ``UnsupportedInitializationStrategy``。
    """
    text = Path(path).read_text()
    payload = json.loads(text, parse_constant=_reject_constant)
    return build_initialization_request(payload)