"""R1Pro 双臂 21 维受控轴的正向运动学与几何雅可比。

本模块在 Q21_NAMES 定义的 21 个受控速度轴上做 FK 与雅可比：底盘 3（本体系）、
躯干 4、左臂 7、右臂 7。位姿一律在世界坐标系，雅可比的各列 twist 表达在对应
末端坐标系下（与 roboticstoolbox 的 jacobe 一致）。末端 link 不在 URDF 内，
本模块通过 USD 资产声明的固定偏移把它挂到夹爪 link 上，并保留原偏置数值。
"""
from __future__ import annotations

import numpy as np

from .urdf_kinematics import KinematicChain, _axis_angle_mat, parse_urdf_joints

BASE_JOINT_NAMES = ["base_x", "base_y", "base_yaw"]
TRUNK_JOINT_NAMES = ["torso_joint1", "torso_joint2", "torso_joint3", "torso_joint4"]
ARM_JOINT_NAMES = {
    arm: [f"{arm}_arm_joint{i}" for i in range(1, 8)] for arm in ("left", "right")
}
ARM_EEF_LINK = {"left": "left_eef_link", "right": "right_eef_link"}
ARM_GRIPPER_LINK = {"left": "left_gripper_link", "right": "right_gripper_link"}

Q21_NAMES = (
    BASE_JOINT_NAMES
    + TRUNK_JOINT_NAMES
    + ARM_JOINT_NAMES["left"]
    + ARM_JOINT_NAMES["right"]
)


class R1ProKinematicModel:
    """在 Q21_NAMES 上做 FK 与雅可比的运动学模型。

    属性:
      · joints: 关节名到 UrdfJoint 的映射；eef_offsets: 两侧末端固定偏置。
      · chains: 两侧从 base_link 到夹爪 link 的 KinematicChain（含末端偏置）。
      · col_index: 关节名到 0..20 列的映射；base_cols/trunk_cols/arm_cols: 分组列号。
    """

    def __init__(self, urdf_path, eef_offsets=None):
        """构造 R1Pro 运动学模型并校验所有链关节都有 Q21 列。
        输入:
          · urdf_path: R1Pro URDF 文件路径；eef_offsets: 可选的左右末端 4x4 偏置，默认取 USD 声明值。
        输出:
          · 无返回值；建好两侧运动链与列索引。
        失败行为:
          · 链上有关节名不在 Q21_NAMES 时抛 KeyError；URDF 解析失败时抛出解析异常。
        """
        joints = parse_urdf_joints(urdf_path)
        self.joints = joints
        self.eef_offsets = eef_offsets or self.default_eef_offsets()
        self.chains = {
            arm: KinematicChain(joints, "base_link", ARM_GRIPPER_LINK[arm], post=self.eef_offsets[arm])
            for arm in ("left", "right")
        }
        self.col_index = {name: i for i, name in enumerate(Q21_NAMES)}
        self.base_cols = [0, 1, 2]
        self.trunk_cols = [3, 4, 5, 6]
        self.arm_cols = {"left": list(range(7, 14)), "right": list(range(14, 21))}
        for arm, ch in self.chains.items():
            missing = [n for n in ch.dof_names if n not in self.col_index]
            if missing:
                raise KeyError(f"chain {arm} has joints without a Q21 column: {missing}")

    @staticmethod
    def default_eef_offsets():
        """返回 USD 资产声明的左右末端固定偏置。
        输入:
          · 无外部输入。
        输出:
          · 返回 dict[str, np.ndarray]，左右各为 4x4 变换：平移 (0, 0, -0.06) m，绕 y 轴 180 度。
        失败行为:
          · 本方法不抛异常。
        """
        T = np.eye(4)
        T[:3, 3] = [0.0, 0.0, -0.06]
        T[:3, :3] = _axis_angle_mat(np.array([0.0, 1.0, 0.0]), np.pi)
        return {"left": T.copy(), "right": T.copy()}

    def q_dict(self, q21):
        """把 21 维状态向量转成关节名到数值的映射。
        输入:
          · q21: 形状 (21,) 的状态向量，顺序由 Q21_NAMES 给出。
        输出:
          · 返回 dict[str, float]；长度不足时只映射已有部分。
        失败行为:
          · q21 长度不足 21 时按 enumerate 实际长度映射，不补齐。
        """
        return {name: float(q21[i]) for i, name in enumerate(Q21_NAMES)}

    def joint_limits(self):
        """按 Q21_NAMES 顺序返回位置与速度限位。
        输入:
          · 无外部输入，读取 self.joints 的 limit 字段。
        输出:
          · 返回 (lower, upper, velocity) 三个 21 维数组；底盘三轴位置限位为正负无穷、速度限位为零。
        失败行为:
          · 某个关节名不在 self.joints 时抛 KeyError。
        """
        lower = np.zeros(len(Q21_NAMES))
        upper = np.zeros(len(Q21_NAMES))
        velocity = np.zeros(len(Q21_NAMES))
        lower[0:3] = -np.inf
        upper[0:3] = np.inf
        for i, name in enumerate(Q21_NAMES[3:], start=3):
            j = self.joints[name]
            lower[i] = j.lower
            upper[i] = j.upper
            velocity[i] = j.velocity
        return lower, upper, velocity

    def compute_end_effector_poses_world(self, T_world_base, q21):
        """计算左右末端在世界坐标系下的 4x4 位姿。
        输入:
          · T_world_base: 4x4 底盘世界变换；q21: 形状 (21,) 状态向量。
        输出:
          · 返回 dict[str, np.ndarray]，左右各为 4x4 世界系末端位姿。
        失败行为:
          · 内部链 FK 的失败行为一致；不校验 q21 长度。
        """
        qd = self.q_dict(q21)
        out = {}
        for arm, ch in self.chains.items():
            out[arm] = T_world_base @ ch.fk(qd)
        return out

    def compute_gripper_link_poses_world(self, T_world_base, q21):
        """计算左右夹爪 link 在世界坐标系下的 4x4 位姿（不含末端偏置）。
        输入:
          · T_world_base: 4x4 底盘世界变换；q21: 形状 (21,) 状态向量。
        输出:
          · 返回 dict[str, np.ndarray]，左右各为 4x4 世界系夹爪 link 位姿。
        失败行为:
          · 链构造失败时抛 KeyError；不校验 q21 长度。
        """
        qd = self.q_dict(q21)
        out = {}
        for arm in ("left", "right"):
            ch = KinematicChain(self.joints, "base_link", ARM_GRIPPER_LINK[arm])
            out[arm] = T_world_base @ ch.fk(qd)
        return out

    def compute_end_effector_jacobians(self, T_world_base, q21):
        """计算左右末端的 6x21 几何雅可比，twist 表达在各末端坐标系下。
        输入:
          · T_world_base: 4x4 底盘世界变换；q21: 形状 (21,) 状态向量。
        输出:
          · 返回 dict[str, np.ndarray]，左右各为 6x21 雅可比；线速度与角速度三行都先算到世界系，再左乘末端旋转的转置换到末端系。
        失败行为:
          · 内部链 jacobian 的失败行为一致；不校验 q21 长度或奇异位形。
        """
        qd = self.q_dict(q21)
        R_wb = T_world_base[:3, :3]
        p_wb = T_world_base[:3, 3]
        out = {}
        for arm, ch in self.chains.items():
            J_chain, T_base_eef = ch.jacobian(qd)
            T_world_eef = T_world_base @ T_base_eef
            R_we = T_world_eef[:3, :3]
            p_we = T_world_eef[:3, 3]
            J_w = np.zeros((6, len(Q21_NAMES)))
            for k, name in enumerate(ch.dof_names):
                col = self.col_index[name]
                J_w[:3, col] = R_wb @ J_chain[:3, k]
                J_w[3:, col] = R_wb @ J_chain[3:, k]
            J_w[:3, 0] = R_wb[:, 0]
            J_w[:3, 1] = R_wb[:, 1]
            z_w = R_wb[:, 2]
            J_w[:3, 2] = np.cross(z_w, p_we - p_wb)
            J_w[3:, 2] = z_w
            J_e = np.zeros_like(J_w)
            J_e[:3, :] = R_we.T @ J_w[:3, :]
            J_e[3:, :] = R_we.T @ J_w[3:, :]
            out[arm] = J_e
        return out
