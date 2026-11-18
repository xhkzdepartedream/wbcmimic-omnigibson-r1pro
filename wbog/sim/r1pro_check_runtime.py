"""自检用的仿真适配：把会话与机器人运行时拼成检查脚本要用的形状。

A 组自检（``scripts/checks``）与官方台架（``wbog.official_sim``）共用本基类。它不做业务
判断，只负责建会话、暴露实测读数、把动作送进环境。
"""
from __future__ import annotations

import numpy as np

from wbog.robots.r1pro_kinematics import R1ProKinematicModel
from wbog.sim.omnigibson_session import close_simulation_session, create_omnigibson_session
from wbog.sim.r1pro_robot_runtime import (
    A_GROUP_CONTROLLER_CONFIG,
    R1ProRobotRuntime,
    to_jsonable,
)

#: 自检环境配置：一路外部相机 + R1Pro 机器人，与旧 A 组台架一致。
CHECK_ENVIRONMENT_CONFIG = {
    "env": {
        "device": None,
        "automatic_reset": False,
        "initial_pos_z_offset": 0.1,
        "external_sensors": [{
            "sensor_type": "VisionSensor",
            "name": "external_sensor0",
            "relative_prim_path": "/external_sensor0",
            "modalities": ["rgb", "depth_linear"],
            "sensor_kwargs": {"image_height": 480, "image_width": 640},
            "pose_frame": "scene",
        }],
    },
    "render": {"viewer_width": 640, "viewer_height": 480},
    "scene": {"type": "Scene", "include_robots": True},
    "robots": [{
        "model": "r1pro",
        "obs_modalities": ["rgb", "depth_linear"],
        "action_normalize": True,
        "action_type": "continuous",
        "grasping_mode": "assisted",
        "self_collision": True,
        "controller_config": A_GROUP_CONTROLLER_CONFIG,
    }],
    "objects": [],
}


class CheckSim:
    """旧自检脚本使用的最小仿真句柄集合。

    属性:
      · session: ``SimulationSession``，持有 og / env / torch。
      · runtime: ``R1ProRobotRuntime``，提供实测读数与动作执行。
      · model: 与机器人 URDF 一致的运动学模型。
    """

    def __init__(self):
        """按自检配置创建会话与机器人运行时。

        输入:
          · 无参数。
        输出:
          · 返回已建好会话的实例；``robot``、``env``、``og``、``th`` 等属性可直接读取。
        失败行为:
          · OmniGibson 或运行时构造失败时异常原样抛出，不返回半初始化对象。
        """
        self.session = create_omnigibson_session(dict(CHECK_ENVIRONMENT_CONFIG))
        self.og = self.session.og
        self.env = self.session.env
        self.th = self.session.torch
        self.robot = self.session.robot
        self.runtime = R1ProRobotRuntime(
            self.session.og, self.session.env, self.session.robot, self.session.torch,
            robot_spec=CHECK_ENVIRONMENT_CONFIG["robots"][0],
        )
        self.model = R1ProKinematicModel(str(self.robot.urdf_path))
        self.joints = self.runtime.joints
        self.joint_names = self.runtime.joint_names
        self.n_joint = self.runtime.n_joint
        self.action_dim = self.runtime.action_dim
        self.ctrl = self.runtime.ctrl
        self.control_freq = self.runtime.control_freq
        self.control_dt = self.runtime.control_dt
        self.base_joint_idx = self.runtime.base_joint_idx
        self.trunk_idx = self.runtime.trunk_idx
        self.arm_idx = self.runtime.arm_idx
        self.finger_idx = self.runtime.finger_idx
        self.device = getattr(self.env, "device", None)

    def read(self):
        """读取一次实测状态。

        输入:
          · 无参数。
        输出:
          · 返回 ``R1ProRobotRuntime.read`` 的字典。
        失败行为:
          · 读数失败时异常原样抛出。
        """
        return self.runtime.read()

    def q21(self, state):
        """把实测状态整理成 21 维速度坐标。

        输入:
          · state: ``read`` 返回的字典。
        输出:
          · 返回长度 21 的数组。
        失败行为:
          · 关节索引缺失时抛 ``KeyError``。
        """
        return self.runtime.q21(state)

    def set_base(self, position, quat_wxyz):
        """写入底盘位姿。

        输入:
          · position: 三维位置；quat_wxyz: wxyz 顺序四元数。
        输出:
          · 无返回值。
        失败行为:
          · 后端写入失败时异常原样抛出。
        """
        self.runtime.set_base(position, quat_wxyz)

    def set_body_joints(self, q_values, indices):
        """写入指定关节位置。

        输入:
          · q_values: 关节值；indices: 对应的关节下标。
        输出:
          · 无返回值。
        失败行为:
          · 长度不一致时由后端抛错。
        """
        self.runtime.set_body_joints(q_values, indices)

    def step_sim(self, n=1):
        """空推进若干仿真步。

        输入:
          · n: 步数。
        输出:
          · 无返回值。
        失败行为:
          · n 为负时抛 ``ValueError``。
        """
        self.runtime.step_sim(n)

    def act(self, action_vector, n_steps=1):
        """把一个环境动作送入环境。

        输入:
          · action_vector: 23 维动作；n_steps: 步数。
        输出:
          · 返回 ``(terminated, truncated)``。
        失败行为:
          · 动作维度不符时抛 ``ValueError``。
        """
        return self.runtime.act(action_vector, n_steps)

    def zero_action(self):
        """返回与动作维度一致的零动作。

        输入:
          · 无参数。
        输出:
          · 返回零数组。
        失败行为:
          · 本方法不抛异常。
        """
        return self.runtime.zero_action()

    def limits_for(self, group):
        """读取控制器组的输入与输出限位。

        输入:
          · group: 组名。
        输出:
          · 返回 ``(in_low, in_high, out_low, out_high)``。
        失败行为:
          · 组名不存在时抛 ``KeyError``。
        """
        return self.runtime.limits_for(group)

    def normalize(self, group, values):
        """把物理指令归一化到输入区间。

        输入:
          · group: 组名；values: 物理值。
        输出:
          · 返回归一化数组。
        失败行为:
          · 组名不存在或限位退化时异常原样抛出。
        """
        return self.runtime.normalize(group, values)

    def denormalize(self, group, action):
        """把归一化动作还原成物理指令。

        输入:
          · group: 组名；action: 归一化值。
        输出:
          · 返回物理值数组。
        失败行为:
          · 组名不存在或限位退化时异常原样抛出。
        """
        return self.runtime.denormalize(group, action)

    def get_physics_dt(self):
        """返回物理步长。

        输入:
          · 无参数。
        输出:
          · 返回秒为单位的物理步长。
        失败行为:
          · 后端不可用时异常原样抛出。
        """
        return float(self.og.sim.get_physics_dt())

    def shutdown(self):
        """关闭会话。

        输入:
          · 无参数。
        输出:
          · 无返回值。
        失败行为:
          · 关闭失败时异常原样抛出。
        """
        close_simulation_session(self.session)


def to_np(value):
    """把张量或数组转成 float64 NumPy 数组。

    输入:
      · value: 可转换值。
    输出:
      · 返回 float64 数组。
    失败行为:
      · 无法转换时抛 ``TypeError``。
    """
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().astype(np.float64)
    return np.asarray(value, dtype=np.float64)


__all__ = ["CheckSim", "CHECK_ENVIRONMENT_CONFIG", "to_jsonable", "to_np"]