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
        输出: 返回 dict[str, np.ndarray]，左右各为 4x4 变换：平移 (0, 0, -0.06) m，绕 y 轴 180 度。
        失败行为: 本方法不抛异常。
        """
        T = np.eye(4)
        T[:3, 3] = [0.0, 0.0, -0.06]
        T[:3, :3] = _axis_angle_mat(np.array([0.0, 1.0, 0.0]), np.pi)
        return {"left": T.copy(), "right": T.copy()}

    def q_dict(self, q21):
        """把 21 维状态向量转成关节名到数值的映射。
        输入: q21: 形状 (21,) 的状态向量，顺序由 Q21_NAMES 给出。
        输出: 返回 dict[str, float]；长度不足时只映射已有部分。
        失败行为: q21 长度不足 21 时按 enumerate 实际长度映射，不补齐。
        """
        return {name: float(q21[i]) for i, name in enumerate(Q21_NAMES)}

    def joint_limits(self):
        """按 Q21_NAMES 顺序返回位置与速度限位。
        输出: 返回 (lower, upper, velocity) 三个 21 维数组；底盘三轴位置限位为正负无穷、速度限位为零。
        失败行为: 某个关节名不在 self.joints 时抛 KeyError。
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
        输入: T_world_base: 4x4 底盘世界变换；q21: 形状 (21,) 状态向量。
        输出: 返回 dict[str, np.ndarray]，左右各为 4x4 世界系末端位姿。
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
        输入: T_world_base: 4x4 底盘世界变换；q21: 形状 (21,) 状态向量。
        输出: 返回 dict[str, np.ndarray]，左右各为 4x4 世界系夹爪 link 位姿。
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
        输入: T_world_base: 4x4 底盘世界变换；q21: 形状 (21,) 状态向量。
        输出: 返回 dict[str, np.ndarray]，左右各为 6x21 雅可比；线速度与角速度三行都先算到世界系，再左乘末端旋转的转置换到末端系。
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

    def link_chain(self, link):
        """返回以底盘为根、到指定 link 的运动学链（惰性缓存，避免逐步重建）。

        输入: link 为 URDF 中的连杆名。
        输出: KinematicChain 实例；link 不在 URDF 链上时由构造器抛异常。
        """
        cache = self.__dict__.setdefault("_link_chains", {})
        if link not in cache:
            cache[link] = KinematicChain(self.joints, "base_link", link)
        return cache[link]

    def compute_link_poses_world(self, T_world_base, q21, links):
        """计算任意指定 link 的世界系 4x4 位姿。

        输入: T_world_base 为 4x4 底盘世界变换；q21 为 (21,) 状态向量；links 为连杆名序列。
        输出: ``dict[link] -> (4, 4)`` 世界系位姿。
        失败行为: link 不在 URDF 链上时抛 KeyError/ValueError（由链构造器决定）；不校验 q21 长度。
        """
        qd = self.q_dict(q21)
        out = {}
        for link in links:
            out[link] = T_world_base @ self.link_chain(link).fk(qd)
        return out

    def compute_link_linear_jacobians_world(self, T_world_base, q21, links):
        """计算任意指定 link 的世界系 3x21 线速度雅可比。

        算法与依据:
          · 与 ``compute_end_effector_jacobians`` 同构：链内列先左乘底盘旋转搬到世界系；
            底盘三列分别取 ``R_wb[:, 0]``、``R_wb[:, 1]``、``cross(z_w, p_link - p_base)``；
          · 只取旋转部分的前三行（球心速度约束只需线速度），故不额外左乘 link 旋转的转置。
        输入: T_world_base 为 4x4 底盘世界变换；q21 为 (21,)；links 为连杆名序列。
        输出: ``dict[link] -> (3, 21)`` 世界系线速度雅可比。
        失败行为: 链构造失败与内部雅可比失败行为一致；不校验 q21 长度或奇异位形。
        """
        qd = self.q_dict(q21)
        R_wb = T_world_base[:3, :3]
        p_wb = T_world_base[:3, 3]
        out = {}
        for link in links:
            chain = self.link_chain(link)
            J_chain, T_base_link = chain.jacobian(qd)
            p_wl = (T_world_base @ T_base_link)[:3, 3]
            J_w = np.zeros((3, len(Q21_NAMES)), dtype=np.float64)
            for k, name in enumerate(chain.dof_names):
                J_w[:, self.col_index[name]] = R_wb @ J_chain[:3, k]
            J_w[:, 0] = R_wb[:, 0]
            J_w[:, 1] = R_wb[:, 1]
            J_w[:, 2] = np.cross(R_wb[:, 2], p_wl - p_wb)
            out[link] = J_w
        return out



ARM_WRIST_LINK = {"left": "left_arm_link5", "right": "right_arm_link5"}
ARM_ELBOW_LINK = {"left": "left_arm_link3", "right": "right_arm_link3"}
ARM_FOREARM_LINK = {"left": "left_arm_link7", "right": "right_arm_link7"}


def default_guard_spheres():
    """返回 R1Pro 默认的臂部避障球体规格（每臂 4 个，覆盖手背、手腕、肘部）。

    偏移量是相对宿主 link 局部坐标系，均沿 -z 方向（即朝夹爪开口反侧）；
    半径按连杆本体再放粗一档（8-11 cm）估计：小半径在 3D 场景里容易穿过微波炉门、
    桌沿这类薄障碍，宁可略保守；实测可用 ``resolve_guard_spheres`` 的 ``radius_scale`` 再放大。
    输出: 返回 list[dict]，每项含 name/link/offset/radius；不在此处校验 link 是否存在。
    失败行为: 本函数不抛异常；调用方应先用 ``resolve_guard_spheres`` 滤掉未知 link。
    """
    specs = []
    for arm in ("left", "right"):
        specs.extend([
            {"name": f"{arm}_hand_back", "link": ARM_GRIPPER_LINK[arm],
             "offset": (0.0, 0.0, -0.10), "radius": 0.083},
            {"name": f"{arm}_hand_mid", "link": ARM_FOREARM_LINK[arm],
             "offset": (0.0, 0.0, 0.0), "radius": 0.075},
            {"name": f"{arm}_wrist", "link": ARM_WRIST_LINK[arm],
             "offset": (0.0, 0.0, 0.0), "radius": 0.090},
            {"name": f"{arm}_elbow", "link": ARM_ELBOW_LINK[arm],
             "offset": (0.0, 0.0, 0.0), "radius": 0.105},
        ])
    return specs


def resolve_guard_spheres(model, specs, radius_scale=1.0):
    """把球体规格里 URDF 中不存在的 link 过滤掉，并按比例缩放半径。

    输入: model 为 R1ProKinematicModel；specs 为 ``[{link, radius, offset, name}]``；
        radius_scale 为半径乘数（实测常用 1.5-2.0，用于补偿薄障碍穿透）。
    输出: ``(list[dict], list[str])``，第二项是被丢弃的 link 名，供上层如实记录。
    失败行为: 非正半径乘数抛 ValueError；只有链构造报 KeyError/ValueError 会被当作“未知 link”吞掉。
    """
    scale = float(radius_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("radius_scale 必须是正有限数")
    kept, skipped = [], []
    for spec in specs:
        link = str(spec.get("link"))
        try:
            model.link_chain(link)
        except (KeyError, ValueError):
            skipped.append(link)
            continue
        item = dict(spec)
        item["radius"] = float(item["radius"]) * scale
        kept.append(item)
    return kept, skipped
