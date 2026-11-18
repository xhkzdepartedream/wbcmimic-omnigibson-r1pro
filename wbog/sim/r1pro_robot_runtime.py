"""R1Pro 机器人运行时：实测状态读取与动作执行。

本模块承接 ``simulation_base.py`` 中 ``read`` / ``q21`` / ``set_base`` /
``set_body_joints`` / ``step_sim`` / ``act`` / ``zero_action`` / ``limits_for`` /
``normalize`` / ``denormalize`` 以及控制器表构建与数值转换辅助。它只操作机器人已公开的
接口和 ``robot._controllers`` 暴露的 (group_key, controller_idx) 元组，不读取控制器对象
内部的其它私有结构，也不求解 QP、不读取任务对象。所有 OmniGibson / torch 依赖都在函数
内或会话创建后使用，模块导入本身不加载仿真后端。
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from wbog.robots.r1pro_kinematics import ARM_JOINT_NAMES, BASE_JOINT_NAMES, TRUNK_JOINT_NAMES
from wbog.geometry.rigid_transforms import matrix_to_quaternion_wxyz

#: A 组自配置检查环境所用控制器表：底盘速度限位 ±1.5 m/s、±π rad/s，其余为关节位置控制。
A_GROUP_CONTROLLER_CONFIG = {
    "base": {"name": "HolonomicBaseJointController", "motor_type": "velocity", "vel_kp": 150,
             "command_input_limits": "default", "command_output_limits": "default",
             "use_impedances": False},
    "trunk": {"name": "JointController", "motor_type": "position", "pos_kp": 150,
              "command_input_limits": "default", "command_output_limits": "default",
              "use_impedances": False, "use_delta_commands": False},
    "arm_left": {"name": "JointController", "motor_type": "position", "pos_kp": 150,
                 "command_input_limits": "default", "command_output_limits": "default",
                 "use_impedances": False, "use_delta_commands": False},
    "arm_right": {"name": "JointController", "motor_type": "position", "pos_kp": 150,
                  "command_input_limits": "default", "command_output_limits": "default",
                  "use_impedances": False, "use_delta_commands": False},
    "gripper_left": {"name": "MultiFingerGripperController", "mode": "smooth",
                     "command_input_limits": "default", "command_output_limits": "default"},
    "gripper_right": {"name": "MultiFingerGripperController", "mode": "smooth",
                      "command_input_limits": "default", "command_output_limits": "default"},
}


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


def quaternion_xyzw_to_wxyz(quat):
    """把 OmniGibson 的 (x, y, z, w) 四元数转成 (w, x, y, z) 顺序。

    输入:
      · quat: 长度为 4 的四元数，顺序为 (x, y, z, w)。
    输出:
      · 返回 float64 数组，顺序为 (w, x, y, z)。
    失败行为:
      · 输入长度不是 4 时由 NumPy 广播规则抛出异常。
    """
    q = np.asarray(quat, dtype=np.float64)
    return np.array([q[3], q[0], q[1], q[2]])


def quaternion_wxyz_to_xyzw(quat):
    """把 (w, x, y, z) 四元数转成 OmniGibson 的 (x, y, z, w) 顺序。

    输入:
      · quat: 长度为 4 的四元数，顺序为 (w, x, y, z)。
    输出:
      · 返回 float64 数组，顺序为 (x, y, z, w)。
    失败行为:
      · 输入长度不是 4 时由 NumPy 广播规则抛出异常。
    """
    q = np.asarray(quat, dtype=np.float64)
    return np.array([q[1], q[2], q[3], q[0]])


def pose_matrix_from_xyzw(position, quat_xyzw):
    """用平移加 (x, y, z, w) 四元数构造 4x4 世界位姿矩阵。

    输入:
      · position: 长度为 3 的平移，单位 m。
      · quat_xyzw: 长度为 4 的四元数，顺序为 (x, y, z, w)。
    输出:
      · 返回 (4, 4) float64 刚体变换矩阵。
    失败行为:
      · 四元数零模或输入形状不符时抛出线性代数相关异常。
    """
    w, x, y, z = quaternion_xyzw_to_wxyz(quat_xyzw)
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0:
        raise ValueError("zero quaternion")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(position, dtype=np.float64)
    return matrix


def to_jsonable(value, depth=0):
    """把可能包含张量与 NumPy 值的对象转成可 JSON 序列化的结构。

    输入:
      · value: 任意需要落盘的对象。
      · depth: 当前递归深度，超过 5 层退化为 ``repr``。
    输出:
      · 返回由基本类型、列表与字典组成的结构。
    失败行为:
      · 无法解释的对象退化为 ``repr`` 字符串，不抛异常。
    """
    if depth > 5:
        return repr(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item, depth + 1) for item in value]
    if isinstance(value, dict):
        return {str(key): to_jsonable(item, depth + 1) for key, item in value.items()}
    if hasattr(value, "detach"):
        return to_jsonable(to_numpy(value), depth + 1)
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:  # noqa: BLE001
            return repr(value)
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return repr(value)


def build_controller_table(robot):
    """通过 ``ControllerView`` 读取各控制器组的元数据，构成控制表。

    输入:
      · robot: 已创建的 OmniGibson 机器人，其 ``_controllers`` 保存 group_key 与索引。
    输出:
      · 返回 group 名到元数据字典的映射，含输入/输出限位与控制周期。
    失败行为:
      · ``ControllerView`` 缺少必需静态方法或控制器组元数据不可读时异常原样抛出。
    """
    from omnigibson.controllers.controller_view import ControllerView as CV

    control_limits = robot.control_limits
    limit_keys = {}
    for key in control_limits:
        for tag in ("VELOCITY", "POSITION", "EFFORT"):
            if tag.lower() in str(key).lower():
                limit_keys[tag.lower()] = key

    def view_get(name, group_key, default=None):
        """安全读取 ControllerView 的静态方法，缺失或失败时返回默认值。

        输入:
          · name: ControllerView 上的方法名。
          · group_key: 控制器组标识。
          · default: 读取失败时返回的默认值。
        输出:
          · 返回方法结果或默认值。
        失败行为:
          · 方法不存在或调用抛错时返回默认值，不向外传播。
        """
        fn = getattr(CV, name, None)
        if fn is None:
            return default
        try:
            return fn(group_key)
        except Exception:  # noqa: BLE001
            return default

    table = {}
    for group, (group_key, idx) in robot._controllers.items():
        motor = view_get("get_motor_type", group_key)
        control_type = view_get("get_control_type", group_key)
        dof = to_numpy(CV.get_dof_idx(group_key)).astype(int)
        key = None
        if motor is not None:
            key = limit_keys.get(str(motor).lower())
        if key is None and control_type is not None:
            tag = str(control_type).lower()
            for name, candidate in limit_keys.items():
                if name in tag:
                    key = candidate
                    break
        finger_reference = None
        if key is None:
            position_key = limit_keys.get("position")
            if position_key is not None:
                finger_reference = [
                    to_numpy(control_limits[position_key][0])[dof].tolist(),
                    to_numpy(control_limits[position_key][1])[dof].tolist(),
                ]
            out_low, out_high = None, None
        else:
            out_low = to_numpy(control_limits[key][0])[dof]
            out_high = to_numpy(control_limits[key][1])[dof]
        input_limits = to_numpy(CV.get_command_input_limits(group_key))
        table[group] = {
            "group_key": group_key,
            "controller_idx": int(idx),
            "type": str(view_get("get_controller_type_str", group_key)),
            "control_type": str(control_type),
            "motor_type": str(motor) if motor is not None else None,
            "mode": view_get("get_mode", group_key),
            "use_delta_commands": bool(view_get("get_use_delta_commands", group_key, False)),
            "command_dim": int(view_get("get_command_dim", group_key)),
            "control_dim": int(view_get("get_control_dim", group_key)),
            "dof_idx": dof,
            "in_limits": input_limits,
            "out_limits": [out_low, out_high],
            "control_limits_key": str(key) if key is not None else None,
            "finger_position_limits_reference": finger_reference,
            "control_freq": float(view_get(
                "get_control_freq", group_key, getattr(robot, "_control_freq", 30.0)
            )),
            "isaac_kp": view_get("get_isaac_kp", group_key),
            "isaac_kd": view_get("get_isaac_kd", group_key),
        }
    return table


class R1ProRobotRuntime:
    """R1Pro 实测状态读取与动作执行器。

    实例持有已创建会话的 og / env / robot / torch 句柄以及预先建好的控制器表和关节索引，
    所有读操作都取仿真实测值，所有写操作都经机器人公开接口推进。
    """

    def __init__(self, og, env, robot, torch, robot_spec=None):
        """用已创建会话的句柄构造运行时。

        输入:
          · og: omnigibson 模块。
          · env: ``og.Environment`` 实例。
          · robot: 环境中的 R1Pro 机器人。
          · torch: 已导入的 torch 模块。
          · robot_spec: 可选的环境配置里该机器人的 yaml 段；给出时底盘限位以它为准，
            因为 ``control_limits`` 反映的是求解器上限，不是官方 yaml 的命令输出限位。
        输出:
          · 返回已建好控制器表与关节索引的运行时。
        失败行为:
          · 控制器表构建失败或关节名缺失时异常原样抛出。
        """
        self.og = og
        self.env = env
        self.robot = robot
        self.th = torch
        self.joints = robot.joints
        self.joint_names = list(self.joints.keys())
        self.n_joint = len(self.joint_names)
        self.action_dim = int(robot.action_dim)
        self.robot_spec = robot_spec
        self.ctrl = build_controller_table(robot)
        self.control_freq = float(self.ctrl[list(self.ctrl)[0]]["control_freq"])
        self.control_dt = 1.0 / self.control_freq
        self.base_joint_idx = [
            self.joint_names.index(name) for name in BASE_JOINT_NAMES if name in self.joint_names
        ]
        self.trunk_idx = [self.joint_names.index(name) for name in TRUNK_JOINT_NAMES]
        self.arm_idx = {
            arm: [self.joint_names.index(name) for name in ARM_JOINT_NAMES[arm]]
            for arm in ("left", "right")
        }
        self.finger_idx = {
            arm: [index for index, name in enumerate(self.joint_names)
                  if name.startswith(f"{arm}_gripper_finger_joint")]
            for arm in ("left", "right")
        }

    def read(self):
        """读取底盘、末端、夹爪 link 与全部关节的实测状态。

        输入:
          · 无参数，读取当前仿真状态。
        输出:
          · 返回含 ``T_world_base``、四元数两种顺序、``q``、``eef``、``gripper_link`` 与
            ``fingers`` 的字典。
        失败行为:
          · 机器人位置或关节读取失败时异常原样抛出，不填单位矩阵。
        """
        pos, quat = self.robot.get_position_orientation()
        base_pos = to_numpy(pos)
        base_quat = to_numpy(quat)
        q = to_numpy(self.robot.get_joint_positions())
        eef = {}
        grip = {}
        for arm in ("left", "right"):
            p, o = self.robot.eef_links[arm].get_position_orientation()
            eef[arm] = pose_matrix_from_xyzw(to_numpy(p), to_numpy(o))
            link_position, link_orientation = self.robot.links[f"{arm}_gripper_link"].get_position_orientation()
            grip[arm] = pose_matrix_from_xyzw(to_numpy(link_position), to_numpy(link_orientation))
        return {
            "T_world_base": pose_matrix_from_xyzw(base_pos, base_quat),
            "base_pos": base_pos,
            "base_quat_xyzw": base_quat,
            "base_quat_wxyz": quaternion_xyzw_to_wxyz(base_quat),
            "q": q,
            "eef": eef,
            "gripper_link": grip,
            "fingers": {arm: q[self.finger_idx[arm]] for arm in ("left", "right")},
        }

    def q21(self, state):
        """把实测状态整理成 QP 使用的 21 维速度坐标向量。

        输入:
          · state: ``read`` 返回的状态字典。
        输出:
          · 返回长度 21 的 float64 数组，前三维亚盘位置由位姿矩阵承载故置零。
        失败行为:
          · state 缺少 ``q`` 或关节索引越界时抛 ``KeyError`` 或 ``IndexError``。
        """
        vector = np.zeros(21)
        vector[3:7] = state["q"][self.trunk_idx]
        vector[7:14] = state["q"][self.arm_idx["left"]]
        vector[14:21] = state["q"][self.arm_idx["right"]]
        return vector

    def set_base(self, position, quat_wxyz):
        """把机器人底盘根位姿写到指定世界位姿并空跑两步刷新几何。

        输入:
          · position: 长度为 3 的目标平移，单位 m。
          · quat_wxyz: 长度为 4 的目标四元数，顺序为 (w, x, y, z)。
        输出:
          · 无返回值，直接写入机器人根位姿。
        失败行为:
          · 位姿非法或写入失败时异常原样抛出。
        """
        self.robot.set_position_orientation(
            position=self.th.tensor(position, dtype=self.th.float32),
            orientation=self.th.tensor(quaternion_wxyz_to_xyzw(quat_wxyz), dtype=self.th.float32),
        )
        self.step_sim(2)

    def set_base_pose_world(self, pose_4x4):
        """把机器人根位姿写到指定世界位姿，不推进物理。

        算法与依据:
          · 任务初始化要求"写全部位姿 → 清速度 → 稳定前检查 → 显式稳定"的顺序；
            旧 ``set_base`` 末尾会空跑两步物理，不能用于该步骤。
          · 位姿写入用 ``set_position_orientation``；OmniGibson 在仿真运行态下改为
            ``articulation_view.set_world_poses`` 并 ``sync_physx_to_fabric()``，再把
            tensorized 状态缓存标脏，因此随后的位姿与重叠查询读到的就是新位姿，
            不需要物理步。
        输入:
          · pose_4x4: 形状 (4, 4) 的目标世界位姿，平移单位 m。
        输出:
          · 无返回值；只写根位姿与后端同步，不推进仿真。
        失败行为:
          · 位姿非有限或形状不符时抛 ``ValueError``；写入失败时异常原样抛出。
        """
        matrix = np.asarray(pose_4x4, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("set_base_pose_world expects a finite 4x4 matrix")
        position = matrix[:3, 3]
        quat_wxyz = matrix_to_quaternion_wxyz(matrix[:3, :3])
        self.robot.set_position_orientation(
            position=self.th.tensor(position, dtype=self.th.float32),
            orientation=self.th.tensor(quaternion_wxyz_to_xyzw(quat_wxyz), dtype=self.th.float32),
        )

    def joint_state_for_replay(self):
        """给出重播写入用的整机关节位置：受控关节沿用实测，浮动基座关节置零。

        算法与依据:
          · 浮动基座的根位姿由基座虚拟关节表示；停播重播时 PhysX 从 USD 重建根位姿，
            现场实测“写根 link 的 xform + 基座关节沿用源值”会得到错误根位姿，而
            “写 xform + 基座关节置零”能精确落在目标位姿上（4.45, 6.85, 0.005）。
          · 受控关节保持实测值，重播后由 ``apply_stopped_physics_teleport`` 的核对把关；
            核对不通过就报错，不把部分重置当成功。
        输入:
          · 无参数，读取当前机器人关节位置。
        输出:
          · 返回与 ``robot.joints`` 顺序对齐的一维 float64 数组。
        失败行为:
          · 关节读取失败时异常原样抛出。
        """
        q = np.asarray(to_numpy(self.robot.get_joint_positions()), dtype=np.float64).copy()
        controlled = set(TRUNK_JOINT_NAMES) | set(ARM_JOINT_NAMES["left"]) | set(ARM_JOINT_NAMES["right"])
        for index, name in enumerate(self.joint_names):
            if name in controlled or "gripper_finger" in name:
                continue
            q[index] = 0.0
        return q

    def set_body_joints(self, q_values, indices):
        """把指定关节位置写入机器人，其余关节保持实测值。

        输入:
          · q_values: 按机器人关节顺序给出的目标关节位置数组。
          · indices: 需要写入的关节下标序列。
        输出:
          · 无返回值，直接写入并空跑两步刷新几何。
        失败行为:
          · 下标越界或写入失败时异常原样抛出。
        """
        full = to_numpy(self.robot.get_joint_positions()).copy()
        for index in indices:
            full[index] = q_values[index]
        self.robot.set_joint_positions(self.th.tensor(full, dtype=self.th.float32))
        self.step_sim(2)

    def step_sim(self, n=1):
        """只推进物理仿真，不送入任何动作。

        输入:
          · n: 推进步数，默认 1。
        输出:
          · 无返回值。
        失败行为:
          · n 为负数或物理步进抛错时异常原样抛出。
        """
        for _ in range(n):
            self.og.sim.step()

    def act(self, action_vector, n_steps=1):
        """把一个环境动作送入环境并推进若干控制周期。

        输入:
          · action_vector: 形如 action_dim 的一维动作。
          · n_steps: 重复步数，默认 1。
        输出:
          · 返回 ``(terminated, truncated)`` 两个布尔值；任一步为真即提前结束。
        失败行为:
          · 动作维度不符或环境.step 抛错时异常原样抛出。
        """
        action = self.th.tensor(np.asarray(action_vector, dtype=np.float32))
        terminated = truncated = False
        for _ in range(n_steps):
            result = self.env.step(action)
            if len(result) >= 5:
                terminated = bool(np.asarray(result[2]).any())
                truncated = bool(np.asarray(result[3]).any())
            elif len(result) >= 4:
                terminated = bool(np.asarray(result[2]).any())
            if terminated or truncated:
                break
        return terminated, truncated

    def zero_action(self):
        """生成一个与机器人动作维度一致的零动作。

        输入:
          · 无参数。
        输出:
          · 返回长度为 ``action_dim`` 的 float64 零数组。
        失败行为:
          · ``action_dim`` 未初始化时由 NumPy 抛出形状异常。
        """
        return np.zeros(self.action_dim)

    def set_base_mass(self, kilograms):
        """设置底盘 link 的质量并重启仿真播放。

        输入:
          · kilograms: 目标质量，单位 kg。
        输出:
          · 无返回值；仿真在调用后继续播放。
        失败行为:
          · 机器人缺少 ``base_footprint_link`` 时抛 ``AttributeError``。
        """
        self.og.sim.stop()
        self.robot.base_footprint_link.mass = float(kilograms)
        self.og.sim.play()

    def reset_environment(self):
        """复位环境到配置初态，不取观测。

        输入:
          · 无参数。
        输出:
          · 无返回值。
        失败行为:
          · 环境复位失败时异常原样抛出。
        """
        self.env.reset(get_obs=False)

    def render(self):
        """刷新一次渲染，使刚载入的状态反映到图像与空间缓存。

        输入:
          · 无参数。
        输出:
          · 无返回值。
        失败行为:
          · 渲染失败时异常原样抛出。
        """
        self.og.sim.render()

    @property
    def kinematic_model(self):
        """返回与该机器人 URDF 一致的运动学模型。

        输入:
          · 无参数。
        输出:
          · 首次访问时按 ``robot.urdf_path`` 构造并缓存 ``R1ProKinematicModel``。
        失败行为:
          · URDF 不可读或解析失败时异常原样抛出，不返回空模型。
        """
        cached = getattr(self, "_kinematic_model", None)
        if cached is None:
            from wbog.robots.r1pro_kinematics import R1ProKinematicModel

            cached = R1ProKinematicModel(str(self.robot.urdf_path))
            self._kinematic_model = cached
        return cached

    def relative_eef(self, arm):
        """读取一只手的末端相对位姿。

        输入:
          · arm: ``"left"`` 或 ``"right"``。
        输出:
          · 返回该手 ``get_relative_eef_pose`` 给出的 4×4 位姿矩阵。
        失败行为:
          · 机器人缺少该方法或臂名非法时异常原样抛出，不回退世界系位姿。
        """
        position, orientation = self.robot.get_relative_eef_pose(arm)
        return pose_matrix_from_xyzw(to_numpy(position), to_numpy(orientation))

    def contact_pairs(self, other_objects, current_only=True):
        """读取双手夹爪 link 与给定物体之间的接触对。

        输入:
          · other_objects: 参与接触判定的物体集合，通常含被操作的机构。
          · current_only: 为真时只统计当前步接触；为假时含本步区间内接触。
        输出:
          · 返回 ``{left|right: 排序后的接触对列表}``。
        失败行为:
          · 任一手的夹爪 link 没有接触传感器行时抛 ``RuntimeError``。
        """
        from omnigibson.utils.usd_utils import RigidContactAPI

        pairs = {}
        for arm in ("left", "right"):
            links = {
                link for name, link in self.robot.links.items()
                if name.startswith(arm) and ("gripper" in name or "eef" in name)
            }
            if not links or RigidContactAPI.get_contact_row_indices(0, links).numel() == 0:
                raise RuntimeError(f"夹爪 {arm} 没有接触传感器行")
            pairs[arm] = sorted(
                RigidContactAPI.get_contact_pairs(0, links, set(other_objects), current_only=current_only)
            )
        return pairs

    @property
    def controller_contract(self):
        """返回动作映射所需的控制器契约。

        输入:
          · 无参数。
        输出:
          · 返回含 ``action_idx``、``base_command_output_limits`` 与
            ``base_command_input_limits`` 的字典，全部取自当前机器人的控制表。
        失败行为:
          · 缺少必要控制器组时抛 ``KeyError``。
        """
        # 动作向量分量的位置来自机器人自己的控制器动作索引；dof_idx 是全局关节位置，
        # 不能拿来当动作下标（夹爪落在 24/49，而动作空间只有 23 维）。
        spec_limits = None
        if isinstance(self.robot_spec, Mapping):
            controller_config = self.robot_spec.get("controller_config") or {}
            base_config = controller_config.get("base") or {}
            if "command_output_limits" in base_config and "command_input_limits" in base_config:
                spec_limits = (
                    np.asarray(base_config["command_output_limits"], dtype=float),
                    np.asarray(base_config["command_input_limits"], dtype=float),
                )
        robot_index = getattr(self.robot, "controller_action_idx", None)
        if robot_index:
            action_idx = {
                str(group): np.asarray(index, dtype=np.int64)
                for group, index in robot_index.items()
            }
        else:
            action_idx = {
                group: np.asarray(controller["dof_idx"], dtype=np.int64)
                for group, controller in self.ctrl.items()
            }
        if spec_limits is not None:
            output_limits, input_limits = spec_limits
            low, high = output_limits[0], output_limits[1]
            in_low, in_high = input_limits[0], input_limits[1]
        else:
            _in_low, _in_high, low, high = self.limits_for("base")
            values = to_numpy(self.ctrl["base"]["in_limits"])
            in_low = np.atleast_1d(values[0] if np.ndim(values) == 2 else values)
            in_high = np.atleast_1d(values[1] if np.ndim(values) == 2 else values)
        return {
            "action_idx": action_idx,
            "base_command_output_limits": [np.asarray(low, dtype=float), np.asarray(high, dtype=float)],
            "base_command_input_limits": [np.asarray(in_low, dtype=float), np.asarray(in_high, dtype=float)],
        }

    def limits_for(self, group):
        """读取一个控制器组的输入与输出限位。

        输入:
          · group: 控制器组名，例如 ``base``。
        输出:
          · 返回 ``(in_low, in_high, out_low, out_high)`` 四元组。
        失败行为:
          · 组名不存在时抛 ``KeyError``；输出限位未显式给出时抛 ``NotImplementedError``。
        """
        controller = self.ctrl.get(group)
        if controller is None:
            raise KeyError(f"controller group {group} not found; have {list(self.ctrl)}")
        values = to_numpy(controller["in_limits"])
        in_low = np.atleast_1d(values[0] if np.ndim(values) == 2 else values)
        in_high = np.atleast_1d(values[1] if np.ndim(values) == 2 else values)
        out_low, out_high = controller["out_limits"][0], controller["out_limits"][1]
        if out_low is None or out_high is None:
            raise NotImplementedError(f"controller {group} has no explicit command output limits")
        return in_low, in_high, out_low, out_high

    def normalize(self, group, values):
        """把物理指令值按控制器限位归一化到输入区间。

        输入:
          · group: 控制器组名。
          · values: 物理指令值，单位由该组控制器决定。
        输出:
          · 返回归一化后的 float64 数组。
        失败行为:
          · 组名不存在或限位退化导致除零时异常原样抛出。
        """
        in_low, in_high, out_low, out_high = self.limits_for(group)
        values = np.atleast_1d(np.asarray(values, dtype=np.float64))
        return in_low + (values - out_low) * (in_high - in_low) / (out_high - out_low)

    def denormalize(self, group, action):
        """把归一化动作按控制器限位映射回物理指令值。

        输入:
          · group: 控制器组名。
          · action: 归一化到输入区间的一维动作。
        输出:
          · 返回物理指令值的 float64 数组。
        失败行为:
          · 组名不存在或输入限位退化导致除零时异常原样抛出。
        """
        in_low, in_high, out_low, out_high = self.limits_for(group)
        action = np.atleast_1d(np.asarray(action, dtype=np.float64))
        return out_low + (action - in_low) * (out_high - out_low) / (in_high - in_low)
