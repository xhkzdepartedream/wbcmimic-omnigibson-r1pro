"""R1Pro kinematics extracted from the OmniGibson robot URDF.

Scope: geometric FK and geometric Jacobian for the two arms of R1Pro over the 21 controlled
velocity axes used by the WBC QP:

    0 base_x, 1 base_y, 2 base_yaw, 3..6 torso_joint1..4, 7..13 left_arm_joint1..7,
    14..20 right_arm_joint1..7

Base axes are expressed in the robot base-link frame (body frame), matching
OmniGibson's HolonomicBaseJointController, whose velocity command is
[vx, vy, vrz] "in the base link frame" (omnigibson/controllers/holonomic_base_joint_controller.py).

The end-effector frame used by OmniGibson (`left_eef_link` / `right_eef_link`) is not part of the
URDF; it is attached to the gripper link by a fixed joint in the USD asset. A constant offset is
therefore appended to each chain and is verified against OmniGibson at runtime (test A3).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

MOVABLE = ("revolute", "continuous", "prismatic")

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


def _rpy_to_mat(rpy):
    r, p, y = [float(v) for v in rpy]
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _axis_angle_mat(axis, theta):
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n == 0:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


class Joint:
    __slots__ = ("name", "type", "parent", "child", "axis", "origin", "lower", "upper", "velocity")

    def __init__(self, name, jtype, parent, child, axis, origin, lower, upper, velocity):
        self.name = name
        self.type = jtype
        self.parent = parent
        self.child = child
        self.axis = axis
        self.origin = origin
        self.lower = lower
        self.upper = upper
        self.velocity = velocity

    @property
    def movable(self):
        return self.type in MOVABLE

    def as_dict(self):
        return {
            "name": self.name,
            "type": self.type,
            "parent": self.parent,
            "child": self.child,
            "axis": self.axis.tolist() if self.axis is not None else None,
            "origin_xyz": self.origin[:3, 3].tolist(),
            "lower": self.lower,
            "upper": self.upper,
            "velocity": self.velocity,
        }


def parse_urdf(path):
    root = ET.parse(path).getroot()
    joints = {}
    for jel in root.findall("joint"):
        name = jel.get("name")
        jtype = jel.get("type")
        parent = jel.find("parent").get("link")
        child = jel.find("child").get("link")
        ax_el = jel.find("axis")
        axis = np.array([float(v) for v in ax_el.get("xyz").split()]) if ax_el is not None else np.array([1.0, 0, 0])
        org_el = jel.find("origin")
        xyz = np.array([float(v) for v in (org_el.get("xyz") if org_el is not None else "0 0 0").split()])
        rpy = [float(v) for v in (org_el.get("rpy") if org_el is not None else "0 0 0").split()]
        origin = np.eye(4)
        origin[:3, :3] = _rpy_to_mat(rpy)
        origin[:3, 3] = xyz
        lim = jel.find("limit")
        lower = float(lim.get("lower")) if lim is not None and lim.get("lower") is not None else 0.0
        upper = float(lim.get("upper")) if lim is not None and lim.get("upper") is not None else 0.0
        vel = float(lim.get("velocity")) if lim is not None and lim.get("velocity") is not None else 0.0
        joints[name] = Joint(name, jtype, parent, child, axis, origin, lower, upper, vel)
    return joints


class Chain:
    """Serial chain root_link -> target_link with an optional fixed post-transform."""

    def __init__(self, joints, root_link, target_link, post=None):
        by_child = {j.child: j for j in joints.values()}
        seq = []
        cur = target_link
        while cur != root_link:
            if cur not in by_child:
                raise KeyError(f"link {cur!r} is not reachable from root {root_link!r}")
            j = by_child[cur]
            seq.append(j)
            cur = j.parent
        self.joints = list(reversed(seq))
        self.movable_joints = [j for j in self.joints if j.movable]
        self.post = np.eye(4) if post is None else np.asarray(post, dtype=np.float64)
        self.root_link = root_link
        self.target_link = target_link

    @property
    def dof_names(self):
        return [j.name for j in self.movable_joints]

    def fk(self, q_by_name, want_joint_frames=False):
        T = np.eye(4)
        frames = []
        for j in self.joints:
            T = T @ j.origin
            if j.movable:
                theta = float(q_by_name.get(j.name, 0.0))
                M = np.eye(4)
                if j.type == "prismatic":
                    M[:3, 3] = j.axis * theta
                else:
                    M[:3, :3] = _axis_angle_mat(j.axis, theta)
                # axis and anchor point of this joint, in root frame, before joint motion
                frames.append(
                    {
                        "name": j.name,
                        "type": j.type,
                        "axis_root": T[:3, :3] @ j.axis,
                        "origin_root": T[:3, 3].copy(),
                    }
                )
                T = T @ M
        T = T @ self.post
        if want_joint_frames:
            return T, frames
        return T

    def jacobian(self, q_by_name):
        """Geometric Jacobian of the target frame origin, expressed in the ROOT frame."""
        T, frames = self.fk(q_by_name, want_joint_frames=True)
        p = T[:3, 3]
        n = len(frames)
        J = np.zeros((6, n))
        for i, f in enumerate(frames):
            a = f["axis_root"]
            if f["type"] == "prismatic":
                J[:3, i] = a
            else:
                J[:3, i] = np.cross(a, p - f["origin_root"])
                J[3:, i] = a
        return J, T


class R1ProModel:
    """FK/Jacobian over Q21_NAMES; poses in world, Jacobians expressed in each eef frame."""

    def __init__(self, urdf_path, eef_offsets=None):
        joints = parse_urdf(urdf_path)
        self.joints = joints
        self.eef_offsets = eef_offsets or self.default_eef_offsets()
        self.chains = {
            arm: Chain(joints, "base_link", ARM_GRIPPER_LINK[arm], post=self.eef_offsets[arm])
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
        """Fixed joint declared in the USD asset: left_gripper_link -> left_eef_link,
        localPos0 = (0, 0, -0.06), localRot0 = (0, 0, 1, 0) (w, x, y, z) = 180 deg about y."""
        T = np.eye(4)
        T[:3, 3] = [0.0, 0.0, -0.06]
        T[:3, :3] = _axis_angle_mat(np.array([0.0, 1.0, 0.0]), np.pi)
        return {"left": T.copy(), "right": T.copy()}

    # ------------------------------------------------------------------ utilities
    def q_dict(self, q21):
        return {name: float(q21[i]) for i, name in enumerate(Q21_NAMES)}

    def joint_limits(self):
        lower = np.zeros(len(Q21_NAMES))
        upper = np.zeros(len(Q21_NAMES))
        velocity = np.zeros(len(Q21_NAMES))
        # base: planar velocity, no positional limit
        lower[0:3] = -np.inf
        upper[0:3] = np.inf
        for i, name in enumerate(Q21_NAMES[3:], start=3):
            j = self.joints[name]
            lower[i] = j.lower
            upper[i] = j.upper
            velocity[i] = j.velocity
        return lower, upper, velocity

    # ------------------------------------------------------------------ kinematics
    def fk(self, T_world_base, q21):
        qd = self.q_dict(q21)
        out = {}
        for arm, ch in self.chains.items():
            out[arm] = T_world_base @ ch.fk(qd)
        return out

    def fk_gripper(self, T_world_base, q21):
        """FK to the gripper link (URDF-correct frame, independent of the measured eef offset)."""
        qd = self.q_dict(q21)
        out = {}
        for arm in ("left", "right"):
            ch = Chain(self.joints, "base_link", ARM_GRIPPER_LINK[arm])
            out[arm] = T_world_base @ ch.fk(qd)
        return out

    def jacobian_eef(self, T_world_base, q21):
        """6x21 Jacobians; twist expressed in each eef frame (matches roboticstoolbox jacobe)."""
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
            # chain columns
            for k, name in enumerate(ch.dof_names):
                col = self.col_index[name]
                J_w[:3, col] = R_wb @ J_chain[:3, k]
                J_w[3:, col] = R_wb @ J_chain[3:, k]
            # base columns: body-frame (vx, vy, wz) applied at the base-link origin
            J_w[:3, 0] = R_wb[:, 0]
            J_w[:3, 1] = R_wb[:, 1]
            z_w = R_wb[:, 2]
            J_w[:3, 2] = np.cross(z_w, p_we - p_wb)
            J_w[3:, 2] = z_w
            # world -> eef frame
            J_e = np.zeros_like(J_w)
            J_e[:3, :] = R_we.T @ J_w[:3, :]
            J_e[3:, :] = R_we.T @ J_w[3:, :]
            out[arm] = J_e
        return out
