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


def capture_robot_state(runtime, reading=None) -> RobotState:
    """读取一次实测状态并整理成契约对象。

    输入:
      · runtime: 提供 ``read`` 与 ``relative_eef`` 的机器人运行时。
      · reading: 可选的已读取量测字典；给出时不再重复调用 ``runtime.read``。
    输出: 返回 ``RobotState``；``eef_poses_relative`` 直接来自 ``get_relative_eef_pose``。
    失败行为: 读数失败或相对末端不可用时异常原样抛出，不用世界系末端顶替。
    """
    reading = dict(runtime.read() if reading is None else reading)
    all_joints = np.asarray(reading["q"], dtype=np.float64)
    controlled = all_joints[controlled_joint_indices(runtime)]
    world = np.stack([
        np.asarray(reading["eef"][arm], dtype=np.float64) for arm in END_EFFECTOR_ARMS
    ])
    relative = np.stack([
        np.asarray(runtime.relative_eef(arm), dtype=np.float64) for arm in END_EFFECTOR_ARMS
    ])
    return RobotState(
        base_pose_world=np.asarray(reading["T_world_base"], dtype=np.float64),
        controlled_joint_positions=controlled,
        all_joint_positions=all_joints,
        eef_poses_world=world,
        eef_poses_relative=relative,
    )
