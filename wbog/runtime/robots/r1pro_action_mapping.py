"""21 维速度到 23 维环境动作的纯映射。

本模块从 official_sim.OfficialSim.action 中抽出与仿真无关的动作映射：底盘三轴由
控制器输入/输出限位做局部归一化，躯干四轴与双臂十四轴为上一状态实测关节位置加
求解速度乘控制周期得到的绝对位置，双手夹爪单独写入。它不推进仿真、不读任务对象、
不接触 OmniGibson，只消费已解析好的控制器契约。
"""
from __future__ import annotations

import numpy as np


def _controlled_joint_positions(state):
    """从状态对象或数组里取出 18 维受控关节位置。
    输入: state: RobotState 对象（读 controlled_joint_positions），或 18 维数组（直用），或 21 维数组（取 [3:21]）。
    输出: 返回形状 (18,) 的 float64 受控关节位置，顺序为躯干 4 + 左臂 7 + 右臂 7。
    失败行为:
      · state 既无该属性也不是可转换数组时抛 AttributeError 或 ValueError；数组维度非 18/21 时抛 ValueError。
    """
    if hasattr(state, "controlled_joint_positions"):
        q = np.asarray(state.controlled_joint_positions, dtype=np.float64)
    else:
        q = np.asarray(state, dtype=np.float64)
    if q.shape == (21,):
        q = q[3:21]
    if q.shape != (18,):
        raise ValueError("controlled joint positions must have shape (18,) or (21,)")
    return q


def map_body_velocity_to_environment_action(state, body_velocity, controller_contract,
                                            control_dt_s, gripper_commands,
                                            idle_arm_targets=None):
    """把 21 维速度映射成 23 维环境动作，不推进仿真。
    输入:
      · state: RobotState 或 18/21 维受控关节位置数组；body_velocity: 形状 (21,) 的有限速度。
      · controller_contract: 普通 dict，键 action_idx（group->索引）、base_command_output_limits=[low3,high3]、base_command_input_limits=[il3,ih3]；任一组限位为 None 表示该组不裁剪，底盘走物理速度直传。
      · control_dt_s: 控制周期，单位 s；gripper_commands: {left|right: 夹爪指令}，缺省 1.0；idle_arm_targets: 可选的 {arm: 7 维位置} 覆盖对应手臂。
    输出: 返回形状 (23,) 的 float64 动作：底盘 3 局部归一化速度、躯干 4 + 双臂 14 绝对关节位置、夹爪 2 单独写入。
    失败行为:
      · body_velocity 形状非 (21,) 或含非有限值抛 ValueError('invalid speed')；底盘动作超范围抛 ValueError('base action range')；限位含非有限值抛 ValueError('non-finite base command limits')；最终动作含非有限值抛 ValueError('non-finite action')；受控关节形状不符时由 _controlled_joint_positions 抛 ValueError。
    """
    u = np.asarray(body_velocity, dtype=float)
    if u.shape != (21,) or not np.isfinite(u).all():
        raise ValueError('invalid speed')
    q = _controlled_joint_positions(state)
    action_idx = controller_contract["action_idx"]
    action = np.zeros(23)
    out_limits = controller_contract["base_command_output_limits"]
    in_limits = controller_contract["base_command_input_limits"]
    if out_limits is None:
        low = high = None
    else:
        low, high = out_limits
    if in_limits is None:
        il = ih = None
    else:
        il, ih = in_limits
    low = np.asarray(low, dtype=np.float64) if low is not None else None
    high = np.asarray(high, dtype=np.float64) if high is not None else None
    il = np.asarray(il, dtype=np.float64) if il is not None else None
    ih = np.asarray(ih, dtype=np.float64) if ih is not None else None
    if il is None or ih is None or low is None or high is None:
        # OmniGibson 控制器 command_input/output_limits 缺省即不裁剪不缩放：
        # R05 录制把 base 声明为 null 限位，物理速度 (m/s, rad/s) 直接写入动作。
        action[action_idx["base"]] = u[:3]
    else:
        limits = np.concatenate([low, high, il, ih])
        if not np.isfinite(limits).all():
            raise ValueError('non-finite base command limits')
        action[action_idx["base"]] = il + (u[:3] - low) * (ih - il) / (high - low)
    target = q + u[3:] * control_dt_s
    action[action_idx["trunk"]] = target[:4]
    action[action_idx["arm_left"]] = target[4:11]
    action[action_idx["arm_right"]] = target[11:18]
    if idle_arm_targets:
        for arm, values in idle_arm_targets.items():
            action[action_idx["arm_" + arm]] = values
    for arm in ("left", "right"):
        action[action_idx["gripper_" + arm]] = (gripper_commands or {}).get(arm, 1.)
    scaled = il is not None and ih is not None and low is not None and high is not None
    if scaled and np.abs(action[action_idx["base"]]).max() > 1 + 1e-8:
        raise ValueError('base action range')
    if not np.isfinite(action).all():
        raise ValueError('non-finite action')
    return action
