"""R1Pro 两套检查环境配置：A 组自配置与官方 23 维契约。

本模块只声明两套检查环境各自的控制器契约，不创建 OmniGibson 环境、不占 GPU。
两套配置不能合并成一个：A 组自配置底盘输出限位为 ±1.5 m/s、±π rad/s，官方配置的
底盘输出限位为 ±0.75 m/s、±1 rad/s；主生成流程只用官方配置。每套契约都包含 23 维
动作索引、底盘输入/输出限位与控制周期，可直接喂给纯映射函数做缩放验证。
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np

from .r1pro_robot_runtime import A_GROUP_CONTROLLER_CONFIG
#: 两套检查环境的名字。
A_GROUP_PROFILE = "a_group"
OFFICIAL_PROFILE = "official"

#: 23 维动作里各控制器组占据的索引；顺序来自已验收的 A2_action_map 实测布局。
ACTION_INDEX_LAYOUT = {
    "base": np.arange(0, 3),
    "trunk": np.arange(3, 7),
    "arm_left": np.arange(7, 14),
    "arm_right": np.arange(15, 22),
    "gripper_left": np.array([14]),
    "gripper_right": np.array([22]),
}

#: 控制器组出现在动作里的顺序。
CONTROLLER_ORDER = (
    "base", "trunk", "arm_left", "gripper_left", "arm_right", "gripper_right"
)


def _controller_contract(action_index, input_limits, output_limits):
    """把动作索引与底盘限位装配成一个契约字典。

    输入:
      · action_index: 控制器组名到索引数组的映射。
      · input_limits: 底盘归一化输入限位 ``[low, high]``。
      · output_limits: 底盘物理输出限位 ``[low, high]``。
    输出:
      · 返回含 action_idx、base_command_input_limits、base_command_output_limits 的契约。
    失败行为:
      · 输入形状不合法时由 NumPy 抛出异常。
    """
    return {
        "action_idx": {name: np.asarray(indices, dtype=int)
                       for name, indices in action_index.items()},
        "base_command_input_limits": [np.asarray(input_limits[0], dtype=float),
                                      np.asarray(input_limits[1], dtype=float)],
        "base_command_output_limits": [np.asarray(output_limits[0], dtype=float),
                                       np.asarray(output_limits[1], dtype=float)],
    }


def a_group_check_environment():
    """构造 A 组自配置检查环境的控制器契约。

    输入:
      · 无参数，使用固定的 A 组自配置控制器限位。
    输出:
      · 返回契约字典，底盘输出限位 ±[1.5, 1.5, π] m/s、m/s、rad/s。
    失败行为:
      · 正常情况下不抛异常。
    """
    index = copy.deepcopy(ACTION_INDEX_LAYOUT)
    input_limits = ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
    output_limits = ([-1.5, -1.5, -math.pi], [1.5, 1.5, math.pi])
    contract = _controller_contract(index, input_limits, output_limits)
    contract["profile"] = A_GROUP_PROFILE
    contract["controller_config"] = copy.deepcopy(A_GROUP_CONTROLLER_CONFIG)
    return contract


def official_check_environment(robot_yaml_path=None, image_resolution=128):
    """构造官方 23 维检查环境的控制器契约与机器人规格。

    输入:
      · robot_yaml_path: 官方 r1pro.yaml 路径；为 None 时从已安装 omnigibson 包定位。
      · image_resolution: 只用于覆盖视觉传感器分辨率，默认 128。
    输出:
      · 返回 ``(contract, robot_spec)``：契约底盘输出限位 ±[0.75, 0.75, 1.0]，以及
        已深拷贝、仅修改传感器分辨率的官方机器人规格。
    失败行为:
      · yaml 缺字段、文件不存在或 action_dim / action_normalize 契约不符时抛异常。
    """
    import yaml

    if robot_yaml_path is None:
        import omnigibson as og
        path = Path(og.__file__).parent / "eval/r1pro.yaml"
    else:
        path = Path(robot_yaml_path)
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec.pop("eval", None)
    spec["sensor_config"]["VisionSensor"]["sensor_kwargs"].update(
        image_height=image_resolution, image_width=image_resolution
    )
    spec["obs_modalities"] = ["proprio", "rgb", "depth_linear"]
    base = spec["controller_config"]["base"]
    input_limits = base["command_input_limits"]
    output_limits = base["command_output_limits"]
    contract = _controller_contract(copy.deepcopy(ACTION_INDEX_LAYOUT), input_limits, output_limits)
    contract["profile"] = OFFICIAL_PROFILE
    if int(spec.get("action_dim", 23)) != 23 or spec.get("action_normalize") is not False:
        raise RuntimeError("Official action contract changed")
    return contract, copy.deepcopy(spec)


def controller_scale(contract):
    """读取一套契约底盘三轴从物理值到归一化值的缩放系数。

    输入:
      · contract: ``a_group_check_environment`` 或 ``official_check_environment`` 的契约。
    输出:
      · 返回 ``(scale_x, scale_y, scale_yaw)`` 三轴 float64 缩放值。
    失败行为:
      · 契约限位退化导致除零时由 NumPy 抛出异常。
    """
    input_low, input_high = contract["base_command_input_limits"]
    output_low, output_high = contract["base_command_output_limits"]
    return (input_high - input_low) / (output_high - output_low)
