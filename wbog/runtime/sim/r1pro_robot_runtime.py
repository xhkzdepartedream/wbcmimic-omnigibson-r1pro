"""R1Pro 机器人运行时：实测状态读取与动作执行。

本模块承接 ``simulation_base.py`` 中 ``read`` / ``q21`` / ``set_base`` /
``set_body_joints`` / ``step_sim`` / ``act`` / ``zero_action`` / ``limits_for`` /
``normalize`` / ``denormalize`` 以及控制器表构建与数值转换辅助。它只操作机器人已公开的
接口和 ``robot._controllers`` 暴露的 (group_key, controller_idx) 元组，不读取控制器对象
内部的其它私有结构，也不求解 QP、不读取任务对象。所有 OmniGibson / torch 依赖都在函数
内或会话创建后使用，模块导入本身不加载仿真后端。
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from wbog.runtime.robots.r1pro_kinematics import ARM_JOINT_NAMES, BASE_JOINT_NAMES, TRUNK_JOINT_NAMES
from wbog.core.geometry.rigid_transforms import (
    matrix_to_quaternion_wxyz,
    pose_to_matrix_xyzw,
    quaternion_wxyz_to_xyzw,
    quaternion_xyzw_to_wxyz,
)
from wbog.data.storage.json_files import to_numpy_array as to_numpy


def to_jsonable(value, depth=0):
    """把可能包含张量与 NumPy 值的对象转成可 JSON 序列化的结构。

    输入:
      · value: 任意需要落盘的对象。
      · depth: 当前递归深度，超过 5 层退化为 ``repr``。
    输出: 返回由基本类型、列表与字典组成的结构。
    失败行为: 无法解释的对象退化为 ``repr`` 字符串，不抛异常。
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

    输入: robot: 已创建的 OmniGibson 机器人，其 ``_controllers`` 保存 group_key 与索引。
    输出: 返回 group 名到元数据字典的映射，含输入/输出限位与控制周期。
    失败行为: ``ControllerView`` 缺少必需静态方法或控制器组元数据不可读时异常原样抛出。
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
        输出: 返回方法结果或默认值。
        失败行为: 方法不存在或调用抛错时返回默认值，不向外传播。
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
        raw_input_limits = CV.get_command_input_limits(group_key)
        # command_input_limits=None 表示控制器不裁剪输入（OmniGibson 语义），必须保留 None，
        # 不能转成数组——np.asarray(None, dtype=float) 会静默变成 nan 并污染动作。
        input_limits = (None if raw_input_limits is None
                        else to_numpy(raw_input_limits))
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

        输出: 返回含 ``T_world_base``、四元数两种顺序、``q``、``eef``、``gripper_link`` 与 ``fingers`` 的字典。
        失败行为: 机器人位置或关节读取失败时异常原样抛出，不填单位矩阵。
        """
        pos, quat = self.robot.get_position_orientation()
        base_pos = to_numpy(pos)
        base_quat = to_numpy(quat)
        q = to_numpy(self.robot.get_joint_positions())
        eef = {}
        grip = {}
        for arm in ("left", "right"):
            p, o = self.robot.eef_links[arm].get_position_orientation()
            eef[arm] = pose_to_matrix_xyzw(to_numpy(p), to_numpy(o))
            link_position, link_orientation = self.robot.links[f"{arm}_gripper_link"].get_position_orientation()
            grip[arm] = pose_to_matrix_xyzw(to_numpy(link_position), to_numpy(link_orientation))
        return {
            "T_world_base": pose_to_matrix_xyzw(base_pos, base_quat),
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

        输入: state: ``read`` 返回的状态字典。
        输出: 返回长度 21 的 float64 数组，前三维亚盘位置由位姿矩阵承载故置零。
        失败行为: state 缺少 ``q`` 或关节索引越界时抛 ``KeyError`` 或 ``IndexError``。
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
        失败行为: 位姿非法或写入失败时异常原样抛出。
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
        输入: pose_4x4: 形状 (4, 4) 的目标世界位姿，平移单位 m。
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
        输出: 返回与 ``robot.joints`` 顺序对齐的一维 float64 数组。
        失败行为: 关节读取失败时异常原样抛出。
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
        失败行为: 下标越界或写入失败时异常原样抛出。
        """
        full = to_numpy(self.robot.get_joint_positions()).copy()
        for index in indices:
            full[index] = q_values[index]
        self.robot.set_joint_positions(self.th.tensor(full, dtype=self.th.float32))
        self.step_sim(2)

    def step_sim(self, n=1):
        """只推进物理仿真，不送入任何动作。

        输入: n: 推进步数，默认 1。
        失败行为: n 为负数或物理步进抛错时异常原样抛出。
        """
        for _ in range(n):
            self.og.sim.step()

    def act(self, action_vector, n_steps=1):
        """把一个环境动作送入环境并推进若干控制周期。

        输入:
          · action_vector: 形如 action_dim 的一维动作。
          · n_steps: 重复步数，默认 1。
        输出: 返回 ``(terminated, truncated)`` 两个布尔值；任一步为真即提前结束。
        失败行为: 动作维度不符或环境.step 抛错时异常原样抛出。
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

        输出: 返回长度为 ``action_dim`` 的 float64 零数组。
        失败行为: ``action_dim`` 未初始化时由 NumPy 抛出形状异常。
        """
        return np.zeros(self.action_dim)

    def set_base_mass(self, kilograms):
        """设置底盘 link 的质量并重启仿真播放。

        输入: kilograms: 目标质量，单位 kg。
        失败行为: 机器人缺少 ``base_footprint_link`` 时抛 ``AttributeError``。
        """
        self.og.sim.stop()
        self.robot.base_footprint_link.mass = float(kilograms)
        self.og.sim.play()

    def reset_environment(self):
        """复位环境到配置初态，不取观测。

        失败行为: 环境复位失败时异常原样抛出。
        """
        self.env.reset(get_obs=False)

    def render(self):
        """刷新一次渲染，使刚载入的状态反映到图像与空间缓存。

        失败行为: 渲染失败时异常原样抛出。
        """
        self.og.sim.render()

    @property
    def kinematic_model(self):
        """返回与该机器人 URDF 一致的运动学模型。

        输出: 首次访问时按 ``robot.urdf_path`` 构造并缓存 ``R1ProKinematicModel``。
        失败行为: URDF 不可读或解析失败时异常原样抛出，不返回空模型。
        """
        cached = getattr(self, "_kinematic_model", None)
        if cached is None:
            from wbog.runtime.robots.r1pro_kinematics import R1ProKinematicModel

            cached = R1ProKinematicModel(str(self.robot.urdf_path))
            self._kinematic_model = cached
        return cached

    def relative_eef(self, arm):
        """读取一只手的末端相对位姿。

        输入: arm: ``"left"`` 或 ``"right"``。
        输出: 返回该手 ``get_relative_eef_pose`` 给出的 4×4 位姿矩阵。
        失败行为: 机器人缺少该方法或臂名非法时异常原样抛出，不回退世界系位姿。
        """
        position, orientation = self.robot.get_relative_eef_pose(arm)
        return pose_to_matrix_xyzw(to_numpy(position), to_numpy(orientation))

    def contact_pairs(self, other_objects, current_only=True):
        """读取双手夹爪 link 与给定物体之间的接触对。

        输入:
          · other_objects: 参与接触判定的物体集合，通常含被操作的机构。
          · current_only: 为真时只统计当前步接触；为假时含本步区间内接触。
        输出: 返回 ``{left|right: 排序后的接触对列表}``。
        失败行为: 任一手的夹爪 link 没有接触传感器行时抛 ``RuntimeError``。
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

        输出: 返回含 ``action_idx``、``base_command_output_limits`` 与 ``base_command_input_limits`` 的字典，全部取自当前机器人的控制表。
        失败行为:
          · 缺少必要控制器组时抛 ``KeyError``。
          · 机器人未声明 ``controller_action_idx`` 时抛 ``RuntimeError``：``dof_idx`` 是全局关节位置下标，不是动作下标。
        """
        # 动作向量分量的位置来自机器人自己的控制器动作索引；dof_idx 是全局关节位置，
        # 不能拿来当动作下标（夹爪落在 24/49，而动作空间只有 23 维）。
        spec_limits = None
        if isinstance(self.robot_spec, Mapping):
            controller_config = self.robot_spec.get("controller_config") or {}
            base_config = controller_config.get("base") or {}
            out_cfg = base_config.get("command_output_limits")
            in_cfg = base_config.get("command_input_limits")
            # 只有两者都非 None 才能转 float；None 是 OmniGibson 的“不裁剪”语义，
            # np.asarray(None, dtype=float) 会静默变 nan，必须在源头保留。
            if out_cfg is not None and in_cfg is not None:
                spec_limits = (
                    np.asarray(out_cfg, dtype=float),
                    np.asarray(in_cfg, dtype=float),
                )
        robot_index = getattr(self.robot, "controller_action_idx", None)
        if not robot_index:
            # 不再回退到 controller["dof_idx"]：那是全局关节位置下标，当动作下标用会把
            # 夹爪/躯干写到错误的动作分量上（实测夹爪落在 24/49，而动作空间只有 23 维）。
            raise RuntimeError(
                "机器人未声明 controller_action_idx，拒绝用 dof_idx 冒充动作下标："
                "dof_idx 是全局关节位置下标，不是动作向量下标"
            )
        action_idx = {
            str(group): np.asarray(index, dtype=np.int64)
            for group, index in robot_index.items()
        }
        if spec_limits is not None:
            output_limits, input_limits = spec_limits
            low, high = output_limits[0], output_limits[1]
            in_low, in_high = input_limits[0], input_limits[1]
        else:
            base_ctrl = self.ctrl["base"]
            raw_in = base_ctrl["in_limits"]
            if raw_in is None:
                # 输入限位缺省 = 物理速度直传：契约返回 None，映射层据此绕过归一化。
                # 输出限位此时不参与映射，原样保留（可能为 None，不能在返回处转成 nan）。
                in_low = in_high = None
                low, high = base_ctrl["out_limits"][0], base_ctrl["out_limits"][1]
            else:
                _in_low, _in_high, low, high = self.limits_for("base")
                values = to_numpy(raw_in)
                in_low = np.atleast_1d(values[0] if np.ndim(values) == 2 else values)
                in_high = np.atleast_1d(values[1] if np.ndim(values) == 2 else values)
        base_in_limits = None
        if in_low is not None and in_high is not None:
            base_in_limits = [np.asarray(in_low, dtype=float), np.asarray(in_high, dtype=float)]
        base_out_limits = None
        if low is not None and high is not None:
            base_out_limits = [np.asarray(low, dtype=float), np.asarray(high, dtype=float)]
        return {
            "action_idx": action_idx,
            "base_command_output_limits": base_out_limits,
            "base_command_input_limits": base_in_limits,
        }

    def limits_for(self, group):
        """读取一个控制器组的输入与输出限位。

        输入: group: 控制器组名，例如 ``base``。
        输出: 返回 ``(in_low, in_high, out_low, out_high)`` 四元组。
        失败行为:
          · 组名不存在时抛 ``KeyError``；输出限位未显式给出时抛 ``NotImplementedError``。
        """
        controller = self.ctrl.get(group)
        if controller is None:
            raise KeyError(f"controller group {group} not found; have {list(self.ctrl)}")
        if controller["in_limits"] is None:
            raise NotImplementedError(
                f"controller {group} has no explicit command input limits; "
                "normalization is undefined (use the pass-through contract instead)"
            )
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
        输出: 返回归一化后的 float64 数组。
        失败行为: 组名不存在或限位退化导致除零时异常原样抛出。
        """
        in_low, in_high, out_low, out_high = self.limits_for(group)
        values = np.atleast_1d(np.asarray(values, dtype=np.float64))
        return in_low + (values - out_low) * (in_high - in_low) / (out_high - out_low)

    def denormalize(self, group, action):
        """把归一化动作按控制器限位映射回物理指令值。

        输入:
          · group: 控制器组名。
          · action: 归一化到输入区间的一维动作。
        输出: 返回物理指令值的 float64 数组。
        失败行为: 组名不存在或输入限位退化导致除零时异常原样抛出。
        """
        in_low, in_high, out_low, out_high = self.limits_for(group)
        action = np.atleast_1d(np.asarray(action, dtype=np.float64))
        return out_low + (action - in_low) * (out_high - out_low) / (in_high - in_low)


def _physical_gripper_contact_groups(robot: Any, *, include_palms: bool) -> dict[str, list[Any]]:
    """收集纯物理抓取需要刷摩擦的手指 link 与可选手掌 link。"""
    fingers = {link.name: link for links in robot.finger_links.values() for link in links}
    groups: dict[str, list[Any]] = {"finger_friction": list(fingers.values())}
    if include_palms:
        groups["palm_friction"] = [robot.links[f"{arm}_gripper_link"] for arm in robot.finger_links]
    return groups


def apply_physical_gripper(
    og: Any,
    robot: Any,
    *,
    static_friction: float,
    dynamic_friction: float,
    max_effort_n: float,
    include_palms: bool = True,
) -> dict[str, Any]:
    """为 ``grasping_mode == "physical"`` 机器人写入高摩擦接触材质与手指力矩并回读校验。

    算法与依据:
      · 仅在 USD 层绑定 ``PhysicsMaterial`` 不够：已初始化的 PhysX ``rigid_body_view``
        会保留默认接触材质（实测 0.5/0.5），必须同步通过 ``set_material_properties`` 刷新
        运行时 view，再设置手指关节 ``max_effort``（与上游 ``mmb_sim/sim/grasp.py`` 口径一致）。
      · 写入后立即逐 link / 逐手指关节回读核验；任一未生效直接抛 ``RuntimeError``，绝不静默放行。
    输入:
      · og/robot: 已初始化的 OmniGibson 模块与机器人对象。
      · static_friction / dynamic_friction: 静/动摩擦系数（要求 ``0 <= dynamic <= static``）。
      · max_effort_n: 手指关节最大出力（N，必须为正有限值）。
      · include_palms: 是否同时刷新 ``<arm>_gripper_link`` 手掌摩擦（双臂抱持整箱必开）。
    输出: 含 ``applied``、实测摩擦表与 ``max_effort_n_by_joint`` 的摘要字典。
    失败行为: 参数非法抛 ``ValueError``；PhysX 材质或关节出力回读不符抛 ``RuntimeError``。
    """
    if getattr(robot, "grasping_mode", None) != "physical":
        return {"applied": False, "reason": f"grasping_mode={getattr(robot, 'grasping_mode', None)!r}"}
    static = float(static_friction)
    dynamic = float(dynamic_friction)
    effort = float(max_effort_n)
    if not all(math.isfinite(value) for value in (static, dynamic, effort)):
        raise ValueError("物理夹爪摩擦与出力参数必须为有限数值")
    if not (0.0 <= dynamic <= static) or effort <= 0.0:
        raise ValueError("要求 0 <= dynamic_friction <= static_friction 且 max_effort_n > 0")

    import torch
    from omnigibson import lazy

    groups = _physical_gripper_contact_groups(robot, include_palms=bool(include_palms))
    for links in groups.values():
        for link in links:
            identifier = lazy.pxr.Tf.MakeValidIdentifier(link.name)
            mat_name = f"{identifier}_physics_mat"
            with og.sim.editing_usd():
                material = lazy.isaacsim.core.api.materials.physics_material.PhysicsMaterial(
                    prim_path=f"{robot.prim_path}/Looks/{mat_name}",
                    name=mat_name,
                    static_friction=static,
                    dynamic_friction=dynamic,
                )
            for mesh in link.collision_meshes.values():
                mesh.apply_physics_material(material)
            view = og.sim.physics_sim_view.create_rigid_body_view(link.prim_path)
            properties = view.get_material_properties().clone()
            properties[..., :2] = properties.new_tensor([static, dynamic])
            indices = torch.arange(view.count, dtype=torch.int32, device=properties.device)
            view.set_material_properties(properties, indices)

    for names in robot.finger_joint_names.values():
        for name in names:
            robot.joints[name].max_effort = effort

    # 回读强校验，避免 USD/PhysX 静默吞修改。
    joint_limits = {
        name: float(robot.joints[name].max_effort)
        for names in robot.finger_joint_names.values()
        for name in names
    }
    if any(not math.isclose(value, effort, abs_tol=1e-4) for value in joint_limits.values()):
        raise RuntimeError(f"物理夹爪 max_effort 未生效: {joint_limits}")
    measured: dict[str, dict[str, list[float]]] = {}
    for category, links in groups.items():
        table: dict[str, list[float]] = {}
        for link in links:
            view = og.sim.physics_sim_view.create_rigid_body_view(link.prim_path)
            pairs = view.get_material_properties()[0, :, :2].tolist()
            if not pairs or any(
                not math.isclose(float(val), target, abs_tol=1e-4)
                for pair in pairs
                for val, target in zip(pair, (static, dynamic))
            ):
                raise RuntimeError(f"物理夹爪摩擦未生效 ({link.name}): {pairs}")
            table[link.name] = [float(pairs[0][0]), float(pairs[0][1])]
        measured[category] = table
    return {
        "applied": True,
        "include_palms": bool(include_palms),
        "expected_friction": [static, dynamic],
        "expected_max_effort_n": effort,
        "measured": measured,
        "max_effort_n_by_joint": joint_limits,
    }


def scale_robot_joint_drives(
    robot: Any,
    joint_names: Sequence[str],
    *,
    stiffness_scale: float = 1.0,
    damping_scale: float = 1.0,
    max_force_scale: float = 1.0,
) -> dict[str, Any]:
    """按比例缩放指定机器人关节的 PhysX 驱动刚度、阻尼与最大力矩并回读校验。

    算法与依据:
      · 面向双臂搬运重物等重载场景（如 ``torso_joint1`` 4×刚度/4×阻尼/2×力矩防髋俯仰下坠），
        经 ``robot._articulation_view`` 直接修改运行态 PhysX 驱动（``save_to_usd=False``），
        不污染资产文件。
    输入:
      · robot: 具备有效 ``_articulation_view`` 与 ``dof_names_ordered`` 的机器人对象。
      · joint_names: 待缩放的关节名序列（须非空且均存在）。
      · stiffness_scale / damping_scale / max_force_scale: 正有限缩放倍数。
    输出: 含各关节缩放前后 ``kp/kd/max_effort`` 的摘要字典。
    失败行为: 缩放倍数非正、关节名缺失或回读校验偏差超限时抛 ``ValueError``/``RuntimeError``。
    """
    names = tuple(str(name) for name in joint_names)
    if not names:
        raise ValueError("joint_names 不能为空")
    scales = (float(stiffness_scale), float(damping_scale), float(max_force_scale))
    if any((not math.isfinite(val)) or val <= 0.0 for val in scales):
        raise ValueError("刚度、阻尼与力矩缩放倍数必须为正有限值")
    view = getattr(robot, "_articulation_view", None)
    if view is None or not getattr(view, "is_physics_handle_valid", lambda: True)():
        raise RuntimeError("机器人缺少有效的 PhysX _articulation_view")
    ordered = list(getattr(robot, "dof_names_ordered", ()))
    missing = [name for name in names if name not in ordered]
    if missing:
        raise ValueError(f"机器人 DOF 列表缺少关节: {missing}")

    import torch

    dof_idx = torch.tensor([ordered.index(name) for name in names], dtype=torch.long)
    kps_before, kds_before = view.get_gains()
    eff_before = view.get_max_efforts()
    kp_target = kps_before[:, dof_idx] * scales[0]
    kd_target = kds_before[:, dof_idx] * scales[1]
    eff_target = eff_before[:, dof_idx] * scales[2]
    if scales[0] != 1.0 or scales[1] != 1.0:
        view.set_gains(kps=kp_target, kds=kd_target, joint_indices=dof_idx, save_to_usd=False)
    if scales[2] != 1.0:
        view.set_max_efforts(eff_target, joint_indices=dof_idx)

    kps_after, kds_after = view.get_gains()
    eff_after = view.get_max_efforts()
    report_joints: dict[str, dict[str, list[float]]] = {}
    for pos, name in enumerate(names):
        idx = int(dof_idx[pos].item())
        before_vals = [float(kps_before[0, idx]), float(kds_before[0, idx]), float(eff_before[0, idx])]
        after_vals = [float(kps_after[0, idx]), float(kds_after[0, idx]), float(eff_after[0, idx])]
        expected_vals = [before_vals[i] * scales[i] for i in range(3)]
        for actual, expected in zip(after_vals, expected_vals):
            if not math.isclose(actual, expected, rel_tol=1e-3, abs_tol=1e-3):
                raise RuntimeError(
                    f"关节 {name} 驱动缩放未生效: before={before_vals}, after={after_vals}, expected={expected_vals}"
                )
        report_joints[name] = {"before": before_vals, "after": after_vals}
    return {
        "applied": True,
        "scales": {"stiffness": scales[0], "damping": scales[1], "max_force": scales[2]},
        "joints": report_joints,
    }
