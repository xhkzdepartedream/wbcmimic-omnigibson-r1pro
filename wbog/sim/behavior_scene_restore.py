"""BEHAVIOR 源场景恢复：只恢复环境、全部 TRO 状态与机器人。

本模块承接 ``seed_scene`` 中恢复场景的执行部分：加载 TRO 状态、设置底盘质量与初始位姿、
按源状态写入受控关节与夹爪指关节、把机器人摆成静止并刷新 USD/接触/传感器缓存。它不再
返回固定柜体，而是返回场景接口与机器人运行时接口；环境配置由配置层提供，本模块不复制
一份环境配置，也不出现任何任务专名。关节名常量取自迁移后的 ``wbog.robots.r1pro_kinematics``，
集成阶段切换到新模型模块时保持同名导出。所有 OmniGibson / torch 依赖只在函数内使用。
"""
from __future__ import annotations

import json

import numpy as np

from wbog.robots.r1pro_kinematics import ARM_JOINT_NAMES, TRUNK_JOINT_NAMES

from .omnigibson_scene_access import OmniGibsonSceneAccess
from .r1pro_robot_runtime import R1ProRobotRuntime

#: 采集阶段由 JoyLo 的 og_robot.py 与 replay_data.py 显式设定的底盘质量，单位 kg。
BASE_LINK_MASS_KG = 250.0

#: TRO 状态里保存机器人初始位姿的键名。
ROBOT_POSES_KEY = "robot_poses"

#: 恢复后用于刷新空间状态缓存的仿真步数，与成功恢复的那次运行保持一致。
REFRESH_STEPS = 2


def to_numpy(value):
    """把张量或数组转成 float64 的 NumPy 数组。

    输入:
      · value: 带 ``detach`` 的张量、带 ``tolist`` 的对象或任意可转换值。
    输出:
      · 返回 float64 的 ``np.ndarray``。
    失败行为:
      · 输入无法转换为数值数组时抛 ``TypeError`` 或 ``ValueError``。
    """
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().astype(np.float64)
    return np.asarray(value, dtype=np.float64)


def restore_behavior_source_scene(env, source_state, tro_state_path, instance_id=188,
                                  robot_name="R1Pro", *, scene_access_factory=None,
                                  runtime_factory=None):
    """在已创建环境上恢复 TRO 状态与机器人，返回场景接口和机器人接口。

    输入:
      · env: 已创建的 BEHAVIOR 环境。
      · source_state: 61 维源状态，用于写受控关节与夹爪指关节。
      · tro_state_path: TRO 状态 JSON 文件路径。
      · instance_id: 实例编号，默认 188；仅用于缺失文件时的报错信息。
      · robot_name: TRO 中机器人初始位姿的键名。
      · scene_access_factory: 可选的场景接口工厂，离线测试可注入。
      · runtime_factory: 可选的机器人运行时工厂，离线测试可注入。
    输出:
      · 返回 ``(scene, robot_runtime, tro)``：场景接口、机器人运行时和已加载的 TRO 字典。
    失败行为:
      · TRO 文件缺失、对象缺失、关节名缺失或 OmniGibson 操作失败时异常原样抛出。
    """
    import torch
    import omnigibson as og
    from omnigibson.utils.python_utils import recursively_convert_to_torch

    tro = json.loads(open(tro_state_path, encoding="utf-8").read())
    robot = env.scene.robots[0]

    # 这是采集时的质量，由 JoyLo 的 og_robot.py 和 replay_data.py 显式设定。
    og.sim.stop()
    robot.base_footprint_link.mass = BASE_LINK_MASS_KG
    og.sim.play()
    env.reset(get_obs=False)

    scope = env.task.object_scopes[0]
    for name, state in tro.items():
        if name == ROBOT_POSES_KEY:
            continue
        if name not in scope or scope[name] is None:
            raise RuntimeError(f"Missing TRO object: {name}")
        scope[name].load_state(recursively_convert_to_torch(state), serialized=False)

    initial_pose = tro[ROBOT_POSES_KEY][robot_name][0]
    robot.set_position_orientation(
        torch.tensor(initial_pose["position"]),
        torch.tensor(initial_pose["orientation"]),
        frame="scene",
    )

    names = list(robot.joints)
    controlled = TRUNK_JOINT_NAMES + ARM_JOINT_NAMES["left"] + ARM_JOINT_NAMES["right"]
    indices = np.array([names.index(name) for name in controlled])
    q = to_numpy(robot.get_joint_positions()).copy()
    q[indices] = np.r_[source_state[53:57], source_state[3:10], source_state[28:35]]
    for arm, start in (("left", 24), ("right", 49)):
        finger_indices = [
            index for index, name in enumerate(names)
            if name.startswith(arm + "_gripper_finger_joint")
        ]
        if len(finger_indices) != 2:
            raise RuntimeError(f"Expected two {arm} finger joints")
        q[finger_indices] = source_state[start:start + 2]
    robot.set_joint_positions(torch.tensor(q, dtype=torch.float32))
    robot.set_joint_velocities(torch.zeros(len(q), dtype=torch.float32))
    robot.keep_still()

    # 刷新 USD / 接触 / 传感器状态，与成功恢复的那次运行保持一致。
    for _ in range(REFRESH_STEPS):
        og.sim.step()

    scene_factory = scene_access_factory or OmniGibsonSceneAccess
    runtime_builder = runtime_factory or (
        lambda og_module, environment, rb, torch_module: R1ProRobotRuntime(
            og_module, environment, rb, torch_module
        )
    )
    scene = scene_factory(env=env, og=og, torch=torch)
    robot_runtime = runtime_builder(og, env, robot, torch)
    return scene, robot_runtime, tro
