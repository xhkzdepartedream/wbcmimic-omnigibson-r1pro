"""Shared OmniGibson simulation base for the R1Pro adapter.

Extracted verbatim from the retired top-level ``run_a_all.py`` so that
``wbog/official_sim.py`` no longer imports a script. ``Sim`` builds a bare R1Pro
environment, reads state, and maps/normalises actions using the same controller
semantics that the A-group checks established. Nothing here solves the WBC QP or
runs closed-loop tracking.
"""
from __future__ import annotations

import numpy as np

from .robot_model import (
    ARM_JOINT_NAMES,
    BASE_JOINT_NAMES,
    R1ProModel,
    TRUNK_JOINT_NAMES,
)
from .util import pose_to_mat_xyzw, xyzw_to_wxyz

CONTROLLER_CONFIG = {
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


def to_np(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


def to_jsonable(v, depth=0):
    if depth > 5:
        return repr(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [to_jsonable(x, depth + 1) for x in v]
    if isinstance(v, dict):
        return {str(k): to_jsonable(x, depth + 1) for k, x in v.items()}
    if hasattr(v, "detach"):
        return to_jsonable(to_np(v), depth + 1)
    if hasattr(v, "tolist"):
        try:
            return v.tolist()
        except Exception:  # noqa: BLE001
            return repr(v)
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    return repr(v)


_VIEW_ATTRS = None


def _view_attrs():
    global _VIEW_ATTRS
    if _VIEW_ATTRS is None:
        from omnigibson.controllers.controller_view import ControllerView as CV

        _VIEW_ATTRS = [a for a in dir(CV) if a.startswith("get_")]
    return _VIEW_ATTRS


def safe(fn, *a, **kw):
    try:
        return {"ok": True, "value": to_jsonable(fn(*a, **kw))}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def json_roundtrip(obj):
    return json.loads(json.dumps(to_jsonable(obj)))


class Sim:
    def __init__(self):
        import omnigibson as og
        from omnigibson.macros import gm

        gm.USE_GPU_DYNAMICS = False
        self.og = og
        cfg = {
            "env": {
                "device": None, "automatic_reset": False, "initial_pos_z_offset": 0.1,
                "external_sensors": [{
                    "sensor_type": "VisionSensor", "name": "external_sensor0",
                    "relative_prim_path": "/external_sensor0",
                    "modalities": ["rgb", "depth_linear"],
                    "sensor_kwargs": {"image_height": 480, "image_width": 640},
                    "pose_frame": "scene",
                }],
            },
            "render": {"viewer_width": 640, "viewer_height": 480},
            "scene": {"type": "Scene", "include_robots": True},
            "robots": [{
                "model": "r1pro", "obs_modalities": ["rgb", "depth_linear"], "action_normalize": True,
                "action_type": "continuous", "grasping_mode": "assisted",
                "self_collision": True, "controller_config": CONTROLLER_CONFIG,
            }],
            "objects": [],
        }
        self.env = og.Environment(configs=cfg)
        self.robot = self.env.scene.robots[0]
        self.joints = self.robot.joints
        self.joint_names = list(self.joints.keys())
        self.n_joint = len(self.joint_names)
        self.action_dim = int(self.robot.action_dim)
        self.ctrl = self._build_ctrl_table()
        self.control_freq = float(self.ctrl[list(self.ctrl)[0]]["control_freq"])
        self.control_dt = 1.0 / self.control_freq
        self.base_joint_idx = [self.joint_names.index(n) for n in BASE_JOINT_NAMES
                               if n in self.joint_names]
        self.trunk_idx = [self.joint_names.index(n) for n in TRUNK_JOINT_NAMES]
        self.arm_idx = {a: [self.joint_names.index(n) for n in ARM_JOINT_NAMES[a]]
                        for a in ("left", "right")}
        self.finger_idx = {a: [self.joint_names.index(n) for n in self.joint_names
                               if n.startswith(f"{a}_gripper_finger_joint")] for a in ("left", "right")}
        self.model = R1ProModel(str(self.robot.urdf_path))
        self.th = __import__("torch")

    def _build_ctrl_table(self):
        """Controller metadata comes from OmniGibson's ControllerView, because OG 3.9 batches
        controllers and robot._controllers only stores (group_key, controller_idx) tuples."""
        from omnigibson.controllers.controller_view import ControllerView as CV

        cl = self.robot.control_limits
        cl_keys = {}
        for key in cl:
            for tag in ("VELOCITY", "POSITION", "EFFORT"):
                if tag.lower() in str(key).lower():
                    cl_keys[tag.lower()] = key
        def cvg(name, group_key, default=None):
            fn = getattr(CV, name, None)
            if fn is None:
                return default
            try:
                return fn(group_key)
            except Exception:  # noqa: BLE001
                return default

        table = {}
        for group, (group_key, idx) in self.robot._controllers.items():
            motor = cvg("get_motor_type", group_key)
            ctype = cvg("get_control_type", group_key)
            dof = to_np(CV.get_dof_idx(group_key)).astype(int)
            key = None
            if motor is not None:
                key = cl_keys.get(str(motor).lower())
            if key is None and ctype is not None:
                tag = str(ctype).lower()
                for name, k in cl_keys.items():
                    if name in tag:
                        key = k
                        break
            finger_ref = None
            if key is None:
                # MultiFingerGripperController does not expose motor_type / control_type names through
                # ControllerView; its command output limits are computed inside the controller.
                # Record the finger-joint position limits for reference and leave the mapping to A5.
                fk_key = cl_keys.get("position")
                if fk_key is not None:
                    finger_ref = [to_np(cl[fk_key][0])[dof].tolist(), to_np(cl[fk_key][1])[dof].tolist()]
                out_l = None
                out_u = None
            else:
                out_l = to_np(cl[key][0])[dof]
                out_u = to_np(cl[key][1])[dof]
            in_lim = to_np(CV.get_command_input_limits(group_key))
            table[group] = {
                "group_key": group_key,
                "controller_idx": int(idx),
                "type": str(cvg("get_controller_type_str", group_key)),
                "control_type": str(ctype),
                "motor_type": (str(motor) if motor is not None else None),
                "mode": cvg("get_mode", group_key),
                "use_delta_commands": bool(cvg("get_use_delta_commands", group_key, False)),
                "command_dim": int(cvg("get_command_dim", group_key)),
                "control_dim": int(cvg("get_control_dim", group_key)),
                "dof_idx": dof,
                "in_limits": in_lim,
                "out_limits": [out_l, out_u],
                "control_limits_key": (str(key) if key is not None else None),
                "finger_position_limits_reference": finger_ref,
                "control_freq": float(cvg("get_control_freq", group_key,
                                          getattr(self.robot, "_control_freq", 30.0))),
                "isaac_kp": cvg("get_isaac_kp", group_key),
                "isaac_kd": cvg("get_isaac_kd", group_key),
            }
        return table

    # ---------------- state
    def read(self):
        pos, quat = self.robot.get_position_orientation()
        base_pos = to_np(pos)
        base_quat = to_np(quat)
        q = to_np(self.robot.get_joint_positions())
        eef = {}
        grip = {}
        for arm in ("left", "right"):
            p, o = self.robot.eef_links[arm].get_position_orientation()
            eef[arm] = pose_to_mat_xyzw(to_np(p), to_np(o))
            lp, lo = self.robot.links[f"{arm}_gripper_link"].get_position_orientation()
            grip[arm] = pose_to_mat_xyzw(to_np(lp), to_np(lo))
        return {
            "T_world_base": pose_to_mat_xyzw(base_pos, base_quat),
            "base_pos": base_pos, "base_quat_xyzw": base_quat,
            "base_quat_wxyz": xyzw_to_wxyz(base_quat),
            "q": q, "eef": eef, "gripper_link": grip,
            "fingers": {a: q[self.finger_idx[a]] for a in ("left", "right")},
        }

    def q21(self, st):
        v = np.zeros(21)
        v[0:3] = 0.0  # base pose is carried by T_world_base
        v[3:7] = st["q"][self.trunk_idx]
        v[7:14] = st["q"][self.arm_idx["left"]]
        v[14:21] = st["q"][self.arm_idx["right"]]
        return v

    def set_base(self, pos, quat_wxyz):
        self.robot.set_position_orientation(
            position=self.th.tensor(pos, dtype=self.th.float32),
            orientation=self.th.tensor(wxyz_to_xyzw(quat_wxyz), dtype=self.th.float32))
        self.step_sim(2)

    def set_body_joints(self, q28, idx):
        full = to_np(self.robot.get_joint_positions()).copy()
        for i in idx:
            full[i] = q28[i]
        self.robot.set_joint_positions(self.th.tensor(full, dtype=self.th.float32))
        self.step_sim(2)

    def step_sim(self, n=1):
        for _ in range(n):
            self.og.sim.step()

    def act(self, action_vec, n_steps=1):
        a = self.th.tensor(np.asarray(action_vec, dtype=np.float32))
        for _ in range(n_steps):
            self.env.step(a)

    def zero_action(self):
        return np.zeros(self.action_dim)

    # ---------------- action normalization
    def limits_for(self, group):
        c = self.ctrl.get(group)
        if c is None:
            raise KeyError(f"controller group {group} not found; have {list(self.ctrl)}")
        in_l = np.atleast_1d(to_np(c["in_limits"])[0] if np.ndim(c["in_limits"]) == 2 else c["in_limits"])
        in_u = np.atleast_1d(to_np(c["in_limits"])[1] if np.ndim(c["in_limits"]) == 2 else c["in_limits"])
        out_l, out_u = c["out_limits"][0], c["out_limits"][1]
        if out_l is None or out_u is None:
            raise NotImplementedError(f"controller {group} has no explicit command output limits")
        return (in_l, in_u, out_l, out_u)

    def normalize(self, group, values):
        in_l, in_u, out_l, out_u = self.limits_for(group)
        values = np.atleast_1d(np.asarray(values, dtype=np.float64))
        a = in_l + (values - out_l) * (in_u - in_l) / (out_u - out_l)
        return a

    def denormalize(self, group, action):
        in_l, in_u, out_l, out_u = self.limits_for(group)
        action = np.atleast_1d(np.asarray(action, dtype=np.float64))
        return out_l + (action - in_l) * (out_u - out_l) / (in_u - in_l)

    def shutdown(self):
        self.og.shutdown()
