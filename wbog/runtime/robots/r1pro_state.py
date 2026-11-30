"""R1Pro 实测状态适配：把运行时读数整理成契约中的 ``RobotState``。

关节顺序、夹爪关节和相对末端基准都由机器人层决定，pipeline 只消费结果。这里不推进
仿真、不读任务对象，也不在字段缺失时用别的坐标系顶替。
"""
from __future__ import annotations

import numpy as np

from wbog.core.contracts.trajectory_records import RobotState

#: 受控关节在 ``all_joint_positions`` 中的分量顺序：躯干 4 + 左臂 7 + 右臂 7。
END_EFFECTOR_ARMS = ("left", "right")


def _arm_indices(runtime) -> dict[str, list[int]]:
    """取得运行时记录的每臂关节索引。

    输入: runtime: ``R1ProRobotRuntime`` 及其兼容实现，需有 ``trunk_idx`` 与 ``arm_idx``。
    输出: 返回 ``{"trunk": [...], "left": [...], "right": [...]}`` 的索引列表。
    失败行为:
      · 缺少属性时抛 ``AttributeError``；索引长度不为 4/7/7 时抛 ``ValueError``。
    """
    trunk = list(runtime.trunk_idx)
    left = list(runtime.arm_idx["left"])
    right = list(runtime.arm_idx["right"])
    if (len(trunk), len(left), len(right)) != (4, 7, 7):
        raise ValueError("受控关节索引必须是躯干 4、每臂 7")
    return {"trunk": trunk, "left": left, "right": right}


def controlled_joint_indices(runtime) -> np.ndarray:
    """返回 18 个受控关节在全部关节里的索引。

    输入: runtime: 提供 ``trunk_idx`` 与 ``arm_idx`` 的机器人运行时。
    输出: 返回形状 (18,) 的 int64 索引数组，顺序为躯干 4 + 左臂 7 + 右臂 7。
    失败行为: 索引缺失或长度不符时异常原样抛出。
    """
    indices = _arm_indices(runtime)
    return np.asarray(indices["trunk"] + indices["left"] + indices["right"], dtype=np.int64)


def finger_joint_index(runtime, arm: str) -> int:
    """返回某只手夹爪关节的索引。

    输入:
      · runtime: 提供 ``finger_idx`` 的机器人运行时。
      · arm: ``"left"`` 或 ``"right"``。
    输出: 返回该手第一个夹爪关节在全部关节中的索引。
    失败行为:
      · 该手没有夹爪关节时抛 ``KeyError``；臂名非法时抛 ``KeyError``。
    """
    return int(runtime.finger_idx[arm][0])


def finger_command_from_action(action, runtime, arm: str) -> float:
    """从 23 维环境动作里取出某只手的夹爪指令。

    输入:
      · action: 形状 (23,) 的环境动作。
      · runtime: 提供 ``controller_contract`` 的运行时。
      · arm: ``"left"`` 或 ``"right"``。
    输出: 返回该手夹爪指令的浮点值。
    失败行为: 动作形状不符或控制器契约缺 ``action_idx`` 时抛 ``ValueError`` / ``KeyError``。
    """
    array = np.asarray(action, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("动作必须是一维数组")
    contract = runtime.controller_contract
    index = int(np.asarray(contract["action_idx"]["gripper_" + arm]).ravel()[0])
    return float(array[index])


def capture_robot_state(runtime, reading=None, *, include_relative_eef: bool = True) -> RobotState:
    """读取一次实测状态并整理成契约对象。

    输入:
      · runtime: 提供 ``read`` 与 ``relative_eef`` 的机器人运行时。
      · reading: 可选的已读取量测字典；给出时不再重复调用 ``runtime.read``。
      · include_relative_eef: 控制热路径可设为 False，跳过两次 ``relative_eef`` 后端读取；
        显式读取相对末端的调用保持默认 True，行为不变。
    输出: 返回 ``RobotState``；``eef_poses_relative`` 来自 ``get_relative_eef_pose``，
        跳过时为全 NaN，明确表示本时刻没有读取、不用世界系末端顶替。
    失败行为: 读数失败或相对末端不可用时异常原样抛出，不用世界系末端顶替。
    """
    reading = dict(runtime.read() if reading is None else reading)
    all_joints = np.asarray(reading["q"], dtype=np.float64)
    controlled = all_joints[controlled_joint_indices(runtime)]
    world = np.stack([
        np.asarray(reading["eef"][arm], dtype=np.float64) for arm in END_EFFECTOR_ARMS
    ])
    if include_relative_eef:
        relative = np.stack([
            np.asarray(runtime.relative_eef(arm), dtype=np.float64) for arm in END_EFFECTOR_ARMS
        ])
    else:
        relative = np.full((2, 4, 4), np.nan, dtype=np.float64)
    return RobotState(
        base_pose_world=np.asarray(reading["T_world_base"], dtype=np.float64),
        controlled_joint_positions=controlled,
        all_joint_positions=all_joints,
        eef_poses_world=world,
        eef_poses_relative=relative,
    )


def q21_from_action(action, runtime) -> np.ndarray:
    """把 23 维环境动作里的躯干/双臂绝对关节位置装成 21 维 QP 状态。

    输入:
      · action: 形状 (23,) 的环境动作；双夹爪通道不进入 QP。
      · runtime: 提供 ``controller_contract`` 的机器人运行时。
    输出: 返回形状 (21,) 的 float64 向量；底盘三轴置零，躯干 4 + 左臂 7 + 右臂 7 取自动作。
    失败行为: 动作非一维、控制器契约缺组或组长度不是 4/7/7 时抛 ``ValueError``。
    """
    array = np.asarray(action, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("动作必须是一维数组")
    contract = runtime.controller_contract
    indices = contract["action_idx"]
    vector = np.zeros(21)
    for name, target, size in (("trunk", vector[3:7], 4),
                               ("arm_left", vector[7:14], 7),
                               ("arm_right", vector[14:21], 7)):
        group = np.asarray(indices[name], dtype=np.int64).ravel()
        if group.size != size:
            raise ValueError(f"控制器组 {name} 应有 {size} 维，实际 {group.size}")
        target[:] = array[group]
    return vector


def command_eef_targets(action, runtime, base_pose_world) -> dict[str, np.ndarray]:
    """按同一控制时刻的根位姿，把动作里的绝对关节命令解成世界系末端目标。

    输入:
      · action: 形状 (23,) 的环境动作。
      · runtime: 提供 ``q21_from_action`` 所需控制器契约和 ``kinematic_model`` 的运行时。
      · base_pose_world: 该控制时刻的 4x4 底盘世界位姿。
    输出: 返回 ``{"left": 4x4, "right": 4x4}`` 世界系末端目标。
    失败行为: 动作/契约非法或运动学模型不可用时异常原样抛出。
    """
    q21 = q21_from_action(action, runtime)
    return runtime.kinematic_model.compute_end_effector_poses_world(base_pose_world, q21)
