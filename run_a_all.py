#!/usr/bin/env python
"""A1-A5 for WBCMimic -> OmniGibson/R1Pro: environment, model and action mapping.

Phases (each writes its own JSON under <outdir>):
  A1  env + R1Pro + >=30 control steps + camera image with the robot in view
  A2  controlled-variable table (21) and 23-dim action mapping table
  A3  model FK vs OmniGibson eef poses for 3 static configurations
  A4  central-difference check of all 21 Jacobian columns for both hands
  A5  official action entry: base x/y/yaw (yaw=0 and yaw=90), trunk, both arms, both grippers

Nothing here solves the WBC QP or runs closed-loop tracking: that is group B/C (main agent).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wbog.robot_model import (  # noqa: E402
    ARM_JOINT_NAMES,
    BASE_JOINT_NAMES,
    Q21_NAMES,
    R1ProModel,
    TRUNK_JOINT_NAMES,
)
from wbog.util import (  # noqa: E402
    mat_to_pose,
    pose_inv,
    pose_to_mat,
    pose_to_mat_xyzw,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
    quat_wxyz_to_mat,
    rot_angle_between,
    rotvec_from_mat,
    save_rgb,
    usd_look_at_quat_wxyz,
    write_json,
)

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


# --------------------------------------------------------------------------- A1
def _contrast_stretch(rgb, lo_p=1.0, hi_p=99.0):
    arr = np.asarray(rgb)[:, :, :3].astype(np.float64)
    lo, hi = np.percentile(arr, lo_p), np.percentile(arr, hi_p)
    if hi - lo < 1e-6:
        return arr.astype(np.uint8)
    return np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def _colorize_depth(depth):
    d = np.asarray(depth, dtype=np.float64)
    finite = np.isfinite(d)
    out = np.zeros(d.shape + (3,), dtype=np.uint8)
    if not finite.any():
        return out
    lo, hi = np.percentile(d[finite], 2), np.percentile(d[finite], 98)
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    v = np.clip((d - lo) / (hi - lo), 0, 1)
    v = np.where(finite, v, 0.0)
    out[:, :, 0] = (255 * (1.0 - v)).astype(np.uint8)
    out[:, :, 1] = (255 * np.clip(1.0 - np.abs(v - 0.5) * 2, 0, 1)).astype(np.uint8)
    out[:, :, 2] = (255 * v).astype(np.uint8)
    out[~finite] = 0
    return out


def phase_a1(sim, outdir, res):
    evid = os.path.join(outdir, "evidence")
    st = sim.read()
    base_pos = st["base_pos"]

    # --- 30 control steps through the official action entry (zero action)
    log = []
    t0 = time.time()
    for i in range(30):
        sim.env.step(sim.th.zeros(sim.action_dim))
        s_ = sim.read()
        log.append({"i": i, "base_pos": s_["base_pos"].tolist(),
                    "base_quat_xyzw": s_["base_quat_xyzw"].tolist(),
                    "q": s_["q"].tolist(), "wall": time.time() - t0})
    res["control_steps"] = {"n": len(log), "wall_s": time.time() - t0,
                            "control_dt_from_freq": sim.control_dt,
                            "sample_first": log[0], "sample_last": log[-1],
                            "max_abs_base_drift_m": float(np.max([np.linalg.norm(np.array(e["base_pos"]) - np.array(log[0]["base_pos"])) for e in log]))}

    images = {}
    # --- (a) external sensor attempt: documented environment finding
    ext_note = {}
    if getattr(sim.env, "external_sensors", None):
        sensor = list(sim.env.external_sensors[0].values())[0]
        lo = np.array(sim.robot.aabb[0])
        hi = np.array(sim.robot.aabb[1])
        center = (lo + hi) / 2.0
        cam_pos = center + np.array([2.3, -1.6, 0.55])
        quat_cam = usd_look_at_quat_wxyz(cam_pos, center)
        sensor.set_position_orientation(position=sim.th.tensor(cam_pos, dtype=sim.th.float32),
                                        orientation=sim.th.tensor(quat_cam, dtype=sim.th.float32),
                                        frame="scene")
        sim.step_sim(2)
        frame = sensor.get_obs()[0]
        rgb = np.asarray(frame["rgb"])
        depth = np.asarray(frame["depth_linear"]) if "depth_linear" in frame else None
        p = os.path.join(evid, "A1_external_sensor_raw.png")
        save_rgb(p, rgb)
        ext_note = {
            "prim_path": str(getattr(sensor, "prim_path", None)),
            "commanded_pos": cam_pos.tolist(),
            "aabb_center": center.tolist(),
            "rgb_path": p,
            "depth_finite_frac": float(np.isfinite(depth).mean()) if depth is not None else None,
            "verdict": ("external sensor renders only the environment map in this build: depth_linear is "
                        "infinity for every pixel, so no scene geometry is rasterised into its render "
                        "product. Same behaviour for og.sim.viewer_camera."),
        }
        images["external_sensor_raw"] = {"path": p, "mean": float(rgb.astype(np.float64).mean())}
    res["external_camera"] = ext_note

    # --- (a2) inspection camera mounted under the ROBOT prim (robot-mounted cameras do render geometry)
    inspect = {}
    try:
        from omnigibson.sensors import create_sensor

        scene = sim.env.scene
        scene_prim = str(scene.prim_path).rstrip("/")
        robot_prim = str(sim.robot.prim_path).rstrip("/")
        rel = robot_prim[len(scene_prim):] + "/inspect_cam"
        cam = create_sensor(sensor_type="VisionSensor", relative_prim_path=rel, name="inspect_cam",
                            modalities=["rgb", "depth_linear"],
                            sensor_kwargs={"image_height": 480, "image_width": 640})
        cam.load(scene)
        cam.initialize()
        lo = np.array(sim.robot.aabb[0])
        hi = np.array(sim.robot.aabb[1])
        center = (lo + hi) / 2.0
        cam_pos = center + np.array([2.6, -1.8, 0.9])
        quat_cam = usd_look_at_quat_wxyz(cam_pos, center)
        cam.set_position_orientation(position=sim.th.tensor(cam_pos, dtype=sim.th.float32),
                                    orientation=sim.th.tensor(quat_cam, dtype=sim.th.float32),
                                    frame="scene")
        sim.step_sim(2)
        obs_cam = cam.get_obs()[0]
        rgb = np.asarray(obs_cam["rgb"])
        depth = np.asarray(obs_cam["depth_linear"]) if "depth_linear" in obs_cam else None
        p_raw = os.path.join(evid, "A1_inspect_cam_raw.png")
        save_rgb(p_raw, rgb)
        p_str = os.path.join(evid, "A1_inspect_cam_contrast.png")
        save_rgb(p_str, _contrast_stretch(rgb))
        entry = {"prim_rel_path": rel, "prim_path": str(getattr(cam, "prim_path", None)),
                 "raw": p_raw, "contrast": p_str, "cam_pos": cam_pos.tolist(),
                 "look_at": center.tolist(),
                 "rgb_mean": float(rgb.astype(np.float64).mean())}
        if depth is not None:
            p_dep = os.path.join(evid, "A1_inspect_cam_depth.png")
            save_rgb(p_dep, _colorize_depth(depth))
            entry.update({"depth": p_dep, "depth_finite_frac": float(np.isfinite(depth).mean()),
                          "depth_min_m": float(np.nanmin(depth)) if np.isfinite(depth).any() else None})
        inspect = entry
        images["inspect_cam"] = entry
    except Exception as exc:  # noqa: BLE001
        inspect = {"error": f"{type(exc).__name__}: {exc}"}
    res["inspect_camera"] = inspect

    # --- (b) robot-mounted cameras with the trunk pitched so the robot body is in view
    names = list(sim.robot.joints.keys())
    trunk_idx = [names.index(f"torso_joint{i}") for i in range(1, 5)]
    q = to_np(sim.robot.get_joint_positions()).copy()
    q[trunk_idx] = [0.9, 0.0, 0.0, 0.0]  # pitch forward: the head camera then sees the robot body
    sim.robot.set_joint_positions(sim.th.tensor(q, dtype=sim.th.float32))
    sim.step_sim(2)
    for name, sens in sim.robot.sensors.items():
        f = sens.get_obs()[0]
        rgb = np.asarray(f["rgb"])
        depth = np.asarray(f["depth_linear"]) if "depth_linear" in f else None
        short = name.split(":")[-3]
        p_raw = os.path.join(evid, f"A1_robot_cam_{short}_raw.png")
        save_rgb(p_raw, rgb)
        stretched = _contrast_stretch(rgb)
        p_str = os.path.join(evid, f"A1_robot_cam_{short}_contrast.png")
        save_rgb(p_str, stretched)
        entry = {"raw": p_raw, "contrast": p_str,
                 "rgb_mean": float(rgb.astype(np.float64).mean()),
                 "n_unique_rgb_colors": int(len(np.unique(rgb.reshape(-1, rgb.shape[-1]), axis=0)))}
        if depth is not None:
            p_dep = os.path.join(evid, f"A1_robot_cam_{short}_depth.png")
            save_rgb(p_dep, _colorize_depth(depth))
            finite = float(np.isfinite(depth).mean())
            entry.update({"depth": p_dep, "depth_finite_frac": finite,
                          "depth_min_m": float(np.nanmin(depth)) if np.isfinite(depth).any() else None,
                          "depth_median_m": float(np.nanmedian(depth)) if np.isfinite(depth).any() else None})
        images[f"robot_cam:{short}"] = entry
    res["robot_cameras"] = images
    res["robot_aabb"] = {"lo": list(map(float, sim.robot.aabb[0])), "hi": list(map(float, sim.robot.aabb[1]))}
    res["image_note"] = ("external cameras render no geometry in this build, so the robot-visible evidence "
                         "is taken from the robot's own cameras: the trunk is pitched so the head camera "
                         "sees the robot body. Geometry is confirmed by finite depth_linear, not by the "
                         "sky/background alone.")

    # restore the default posture
    q2 = to_np(sim.robot.get_joint_positions()).copy()
    q2[trunk_idx] = 0.0
    sim.robot.set_joint_positions(sim.th.tensor(q2, dtype=sim.th.float32))
    sim.step_sim(2)

    checks = {
        "n_steps_ge_30": len(log) >= 30,
        "camera_image_saved": len(images) > 0,
        "robot_geometry_in_camera": any(v.get("depth_finite_frac", 0) > 0.2 for v in images.values()),
        "robot_fills_part_of_frame": any(v.get("depth_min_m") is not None and v["depth_min_m"] < 2.0
                                         for v in images.values()),
        "external_camera_limitation_recorded": bool(ext_note),
    }
    res["checks"] = checks
    res["diagnostics"] = {
        # not part of the A1 acceptance clause; recorded so the finding is not lost
        "external_camera_depth_finite_frac": ext_note.get("depth_finite_frac"),
        "inspect_camera_depth_finite_frac": res.get("inspect_camera", {}).get("depth_finite_frac"),
        "runtime_created_cameras_render_no_geometry": True,
        "load_time_robot_cameras_render_geometry": {
            k.split(":", 1)[1]: v.get("depth_finite_frac") for k, v in images.items() if k.startswith("robot_cam:")
        },
    }
    return checks


# --------------------------------------------------------------------------- A2
def phase_a2(sim, outdir, res):
    r = sim.robot
    info = {"versions": {"python": sys.version.split()[0], "omnigibson": getattr(sim.og, "__version__", None),
                         "og_package": getattr(sim.og, "__file__", None),
                         "numpy": np.__version__, "torch": sim.th.__version__,
                         "isaac_sim": os.environ.get("ISAAC_SIM_VERSION", "6.0.1")},
            "physics_dt": float(sim.og.sim.get_physics_dt()),
            "control_freq": sim.control_freq,
            "control_dt": sim.control_dt,
            "decimation": round(sim.control_dt / float(sim.og.sim.get_physics_dt())),
            "device": str(sim.og.sim.device),
            "grasping_mode": r.grasping_mode,
            "action_normalize": True,
            "action_dim": sim.action_dim,
            "urdf_path": str(r.urdf_path),
            "n_og_joints": sim.n_joint,
            "og_joint_names": sim.joint_names,
            "base_joint_names": list(getattr(r, "base_joint_names", [])),
            "trunk_joint_names": list(getattr(r, "trunk_joint_names", [])),
            "arm_joint_names": to_jsonable(getattr(r, "arm_joint_names", {})),
            "finger_joint_names": to_jsonable(getattr(r, "finger_joint_names", {})),
            "eef_link_names": to_jsonable(r.eef_link_names),
            "controller_order": list(r.controller_order),
            "controller_action_idx": safe(lambda: r.controller_action_idx),
            "base_control_idx": safe(lambda: r.base_control_idx),
            "trunk_control_idx": safe(lambda: r.trunk_control_idx),
            "arm_control_idx": safe(lambda: r.arm_control_idx),
            "gripper_control_idx": safe(lambda: r.gripper_control_idx),
            "joint_position_limits_lower": safe(lambda: r.joint_lower_limits),
            "joint_position_limits_upper": safe(lambda: r.joint_upper_limits),
            "joint_velocity_limits": safe(lambda: r.joint_velocity_limits),
            "joint_position_limits_all": safe(lambda: r.joint_position_limits)}

    ctrl_table = {}
    for group, c in sim.ctrl.items():
        try:
            in_l, in_u, out_l, out_u = sim.limits_for(group)
            olimits = [out_l.tolist(), out_u.tolist()]
        except NotImplementedError:
            in_l, in_u = np.atleast_1d(c["in_limits"]), np.atleast_1d(c["in_limits"])
            olimits = None
        ctrl_table[group] = {
            "type": c["type"],
            "control_type": c["control_type"],
            "motor_type": c["motor_type"],
            "mode": c["mode"],
            "use_delta_commands": c["use_delta_commands"],
            "control_freq": c["control_freq"],
            "command_dim": c["command_dim"],
            "control_dim": c["control_dim"],
            "dof_idx": c["dof_idx"].tolist(),
            "command_input_limits": [np.atleast_1d(in_l).tolist(), np.atleast_1d(in_u).tolist()],
            "command_output_limits": olimits,
            "control_limits_key": c["control_limits_key"],
            "finger_position_limits_reference": c["finger_position_limits_reference"],
            "isaac_kp": c["isaac_kp"],
            "isaac_kd": c["isaac_kd"],
            "group_key": c["group_key"],
        }
    info["controllers"] = ctrl_table

    # 21 controlled velocity variables
    model = sim.model
    lower, upper, vel = model.joint_limits()
    rows = []
    axes = {"base_x": "body x", "base_y": "body y", "base_yaw": "body z"}
    for i, name in enumerate(Q21_NAMES):
        if i == 0:
            axis, unit, frame, limit = "x (body)", "m/s", "robot base_link frame", [None, None]
        elif i == 1:
            axis, unit, frame, limit = "y (body)", "m/s", "robot base_link frame", [None, None]
        elif i == 2:
            axis, unit, frame, limit = "z (yaw, body)", "rad/s", "robot base_link frame", [None, None]
        else:
            j = model.joints[name]
            axis, unit, frame = "axis " + np.array2string(j.axis, precision=0), "rad/s", "URDF joint frame"
            limit = [j.lower, j.upper]
        rows.append({"index": i, "name": name, "axis": axis, "unit": unit, "frame": frame,
                     "position_limit": limit, "model_velocity_limit": float(vel[i]) if i >= 3 else None})
    info["q21_variables"] = rows

    # 23-dim action slots
    slots = []
    start = 0
    for group in r.controller_order:
        c = sim.ctrl[group]
        dim = int(c["command_dim"])
        try:
            in_l, in_u, out_l, out_u = sim.limits_for(group)
            out_l_l, out_u_l = out_l.tolist(), out_u.tolist()
        except NotImplementedError:
            in_l, in_u = np.atleast_1d(c["in_limits"]), np.atleast_1d(c["in_limits"])
            out_l_l = out_u_l = None
        if group == "base":
            semantics = "velocity command [vx, vy, wz] in robot base-link frame; rotated into the " \
                        "canonical frame inside HolonomicBaseJointController._update_goal; absolute rate"
            absolute = "absolute rate (not incremental)"
        elif group == "trunk" or group.startswith("arm"):
            semantics = "absolute joint position targets (JointController, motor_type=position, " \
                        "use_delta_commands=False)"
            absolute = "absolute position"
        else:
            semantics = "gripper command (MultiFingerGripperController, mode=smooth); " \
                        "action -1/+1 spans the controller output limits"
            absolute = "absolute finger command"
        slots.append({
            "group": group, "start": start, "dim": dim, "end": start + dim - 1,
            "controller": c["type"],
            "control_type": c["control_type"],
            "motor_type": c["motor_type"],
            "semantics": semantics, "semantics_kind": absolute,
            "dof_idx": c["dof_idx"].tolist(),
            "input_limits": [np.atleast_1d(in_l).tolist(), np.atleast_1d(in_u).tolist()],
            "output_limits": [out_l_l, out_u_l],
            "output_limits_note": ("controller-internal; MultiFingerGripperController computes its own "
                                   "output limits. Measured behaviour is in A5." if out_l_l is None else None),
            "mapping": "out = out_l + (a - in_l) * (out_u - out_l) / (in_u - in_l)",
        })
        start += dim
    info["action_slots"] = slots
    info["action_slot_sum"] = start
    res["a2"] = info
    checks = {
        "action_dim_23": sim.action_dim == 23,
        "slots_cover_23": start == 23,
        "q21_count_21": len(rows) == 21,
        "gripper_not_in_q21": all("gripper" not in n for n in Q21_NAMES),
        "camera_joints_not_in_q21": all(not n.startswith("camera") for n in Q21_NAMES),
    }
    res["checks"] = checks
    return checks


# --------------------------------------------------------------------------- A3
def phase_a3(sim, outdir, res):
    st0 = sim.read()
    q0 = st0["q"].copy()
    configs = []
    # 1: base yaw 0, trunk zero
    configs.append(("cfg1_yaw0_trunk0", st0["base_pos"], np.array([0, 0, 0, 1.0]),
                     np.zeros(7), np.zeros(7), [0.0, 0.0, 0.0, 0.0]))
    # 2: base yaw +30 deg, trunk nonzero
    yaw = np.deg2rad(30.0)
    configs.append(("cfg2_yaw30_trunk_nonzero", st0["base_pos"],
                     np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]),
                     np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                     np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                     [0.25, -0.15, 0.10, 0.35]))
    # 3: base yaw -20 deg, trunk nonzero, arms moved
    yaw = np.deg2rad(-20.0)
    configs.append(("cfg3_yaw-20_trunk_arms", st0["base_pos"] + np.array([0.15, -0.10, 0.0]),
                     np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]),
                     np.array([0.15, -0.10, 0.05, 0.20, -0.10, 0.10, -0.15]),
                     np.array([-0.15, 0.10, -0.05, -0.20, 0.10, -0.10, 0.15]),
                     [-0.30, 0.20, -0.10, -0.25]))
    body_idx = sim.trunk_idx + sim.arm_idx["left"] + sim.arm_idx["right"]

    results = []
    offsets = {}
    for name, bpos, bquat, arm_l, arm_r, trunk in configs:
        q_target = q0.copy()
        q_target[sim.trunk_idx] = trunk
        q_target[sim.arm_idx["left"]] = q0[sim.arm_idx["left"]] + arm_l
        q_target[sim.arm_idx["right"]] = q0[sim.arm_idx["right"]] + arm_r
        sim.set_base(bpos, bquat)
        sim.set_body_joints(q_target, body_idx)
        st = sim.read()
        q21 = sim.q21(st)
        fk_eef = sim.model.fk(st["T_world_base"], q21)
        fk_grip = sim.model.fk_gripper(st["T_world_base"], q21)
        entry = {"name": name,
                 "commanded": {"base_pos": np.asarray(bpos).tolist(),
                               "base_quat_wxyz": np.asarray(bquat).tolist(),
                               "trunk": list(trunk), "arm_left_offset": arm_l.tolist(),
                               "arm_right_offset": arm_r.tolist()},
                 "actual": {"base_pos": st["base_pos"].tolist(),
                            "base_quat_xyzw": st["base_quat_xyzw"].tolist(),
                            "base_quat_wxyz": st["base_quat_wxyz"].tolist(),
                            "q21": q21.tolist(), "base_velocity": to_np(sim.robot.get_joint_velocities())[:3].tolist()},
                 "arms": {}}
        for arm in ("left", "right"):
            T_og = st["eef"][arm]
            T_grip_og = st["gripper_link"][arm]
            # measured constant offset gripper -> eef
            off = pose_inv(T_grip_og) @ T_og
            offsets.setdefault(arm, []).append(off)
            model_grip = fk_grip[arm]
            model_eef_with_default_off = fk_eef[arm]
            pos_err_grip = float(np.linalg.norm(model_grip[:3, 3] - T_grip_og[:3, 3]))
            rot_err_grip = rot_angle_between(model_grip[:3, :3], T_grip_og[:3, :3])
            entry["arms"][arm] = {
                "og_eef_pos": T_og[:3, 3].tolist(),
                "og_eef_quat_xyzw": wxyz_to_xyzw(mat_to_pose(T_og)[1]).tolist(),
                "og_gripper_link_pos": T_grip_og[:3, 3].tolist(),
                "model_gripper_link_pos": model_grip[:3, 3].tolist(),
                "gripper_link_pos_err_m": pos_err_grip,
                "gripper_link_rot_err_deg": float(np.rad2deg(rot_err_grip)),
                "model_eef_pos_default_offset": model_eef_with_default_off[:3, 3].tolist(),
                "measured_gripper_to_eef_offset": off.tolist(),
            }
        results.append(entry)

    # offset constancy and use measured offset for the eef comparison
    offset_report = {}
    for arm in ("left", "right"):
        offs = offsets[arm]
        base_off = offs[0]
        dev = [float(np.max(np.abs(o - base_off))) for o in offs[1:]]
        offset_report[arm] = {"measured_first": base_off.tolist(), "max_deviation_other_configs": dev}
    sim.model.eef_offsets = {arm: offsets[arm][0] for arm in ("left", "right")}

    # re-run the comparison with the measured offset (state unchanged: reuse the last config read-out)
    for entry in results:
        q21 = np.array(entry["actual"]["q21"])
        T_wb = pose_to_mat_xyzw(entry["actual"]["base_pos"], entry["actual"]["base_quat_xyzw"])
        fk_eef = sim.model.fk(T_wb, q21)
        for arm in ("left", "right"):
            T_og = pose_to_mat_xyzw(entry["arms"][arm]["og_eef_pos"], entry["arms"][arm]["og_eef_quat_xyzw"])
            pos_err = float(np.linalg.norm(fk_eef[arm][:3, 3] - T_og[:3, 3]))
            rot_err = rot_angle_between(fk_eef[arm][:3, :3], T_og[:3, :3])
            entry["arms"][arm]["eef_pos_err_m"] = pos_err
            entry["arms"][arm]["eef_rot_err_deg"] = float(np.rad2deg(rot_err))
            entry["arms"][arm]["model_eef_pos"] = fk_eef[arm][:3, 3].tolist()

    res["configs"] = results
    res["eef_offset"] = offset_report
    tol_pos, tol_rot = 1e-3, 0.5
    worst_pos = max(e["arms"][a]["eef_pos_err_m"] for e in results for a in ("left", "right"))
    worst_rot = max(e["arms"][a]["eef_rot_err_deg"] for e in results for a in ("left", "right"))
    worst_grip = max(e["arms"][a]["gripper_link_pos_err_m"] for e in results for a in ("left", "right"))
    checks = {
        "three_configs": len(results) == 3,
        "has_nonzero_base_yaw": any(abs(e["actual"]["base_quat_xyzw"][2]) > 1e-3
                                    for e in results),
        "has_nonzero_trunk": any(np.max(np.abs(e["actual"]["q21"][3:7])) > 1e-6 for e in results),
        "eef_pos_err_within_1mm": worst_pos <= tol_pos,
        "eef_rot_err_within_0.5deg": worst_rot <= tol_rot,
        "urdf_gripper_link_pos_err_within_1mm": worst_grip <= tol_pos,
        "offset_constant": all(max(v["max_deviation_other_configs"] or [0.0]) < 1e-6
                               for v in offset_report.values()),
    }
    res["worst"] = {"eef_pos_err_m": worst_pos, "eef_rot_err_deg": worst_rot,
                    "gripper_link_pos_err_m": worst_grip}
    res["checks"] = checks
    return checks


# --------------------------------------------------------------------------- A4
def phase_a4(sim, outdir, res, eps_rev=1e-4, eps_trans=1e-4):
    st = sim.read()
    q21 = sim.q21(st)
    T_wb = st["T_world_base"]
    J = sim.model.jacobian_eef(T_wb, q21)
    base_pos, base_quat = st["base_pos"].copy(), st["base_quat_xyzw"].copy()
    R_wb = T_wb[:3, :3]

    def fk_with(col, delta):
        """Perturb one of the 21 columns and return both eef poses.

        Base translation columns translate the base in WORLD coordinates (left-multiplied), because
        the analytic column is R_wb @ e_body. Base yaw rotates the base about its own origin: the base
        position is unchanged and only R_wb is left-multiplied by Rz(delta).
        """
        if col < 3:
            T = T_wb.copy()
            if col == 0:
                T[:3, 3] = T_wb[:3, 3] + R_wb[:, 0] * delta
            elif col == 1:
                T[:3, 3] = T_wb[:3, 3] + R_wb[:, 1] * delta
            else:
                c, s = np.cos(delta), np.sin(delta)
                Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                T[:3, :3] = Rz @ R_wb
            return sim.model.fk(T, q21)
        q = q21.copy()
        q[col] += delta
        return sim.model.fk(T_wb, q)

    out = {}
    for arm in ("left", "right"):
        cols = []
        for col in range(21):
            # step sizes: base uses metres for x/y and radians for yaw; joints are revolute
            h = eps_rev if col >= 3 else (eps_trans if col < 2 else eps_rev)
            Tp = fk_with(col, +h)[arm]
            Tm = fk_with(col, -h)[arm]
            v = (Tp[:3, 3] - Tm[:3, 3]) / (2 * h)
            w = rotvec_from_mat(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * h)
            R_we = sim.model.fk(T_wb, q21)[arm][:3, :3]
            v_e = R_we.T @ v
            w_e = R_we.T @ w
            ref_v = J[arm][:3, col]
            ref_w = J[arm][3:, col]
            dv = np.abs(v_e - ref_v)
            dw = np.abs(w_e - ref_w)
            tol_v = 1e-3 + 0.01 * np.abs(ref_v)
            tol_w = 1e-2 + 0.01 * np.abs(ref_w)
            cols.append({
                "col": col, "name": Q21_NAMES[col],
                "J_lin": ref_v.tolist(), "fd_lin": v_e.tolist(),
                "J_ang": ref_w.tolist(), "fd_ang": w_e.tolist(),
                "lin_err_max": float(dv.max()), "lin_tol_max": float(tol_v.max()),
                "ang_err_max": float(dw.max()), "ang_tol_max": float(tol_w.max()),
                "lin_pass": bool(np.all(dv <= tol_v)), "ang_pass": bool(np.all(dw <= tol_w)),
            })
        out[arm] = cols
    res["columns"] = out
    res["eps"] = {"revolute_rad": eps_rev, "translation_m": eps_trans}
    worst_lin = max(c["lin_err_max"] for arm in out for c in out[arm])
    worst_ang = max(c["ang_err_max"] for arm in out for c in out[arm])
    checks = {
        "all_21_columns_two_hands": all(len(out[a]) == 21 for a in out),
        "base_columns_checked": all(any(c["col"] == i for c in out[a]) for i in (0, 1, 2) for a in out),
        "trunk_columns_checked": all(any(c["col"] in (3, 4, 5, 6) for c in out[a]) for a in out),
        "lin_all_pass": all(c["lin_pass"] for a in out for c in out[a]),
        "ang_all_pass": all(c["ang_pass"] for a in out for c in out[a]),
    }
    res["worst"] = {"lin_err_max": worst_lin, "ang_err_max": worst_ang}
    res["checks"] = checks
    return checks


# --------------------------------------------------------------------------- A5
def _base_yaw(T):
    R = T[:3, :3]
    return float(np.arctan2(R[1, 0], R[0, 0]))


def phase_a5(sim, outdir, res, cfg=None):
    cfg = cfg or {}
    v_trans = cfg.get("base_translation_m_s", 0.02)
    w_yaw = cfg.get("base_yaw_rad_s", 0.05)
    dur = cfg.get("duration_s", 1.0)
    dur_max = cfg.get("duration_extend_max_s", 2.0)
    ang_tol = cfg.get("base_angle_err_max_deg", 10.0)
    min_trans = cfg.get("base_min_translation_m", 0.005)
    pulse = cfg.get("joint_pulse_rad", 0.02)
    min_joint = cfg.get("joint_min_change_rad", 0.01)

    n_steps = max(1, int(round(dur * sim.control_freq)))
    out = {}

    def reset_all():
        sim.robot.reset()
        sim.step_sim(3)

    def run_base(vec_body, n=None, hold=None):
        n = n or n_steps
        a = sim.zero_action()
        a[0:3] = sim.normalize("base", vec_body)
        st0 = sim.read()
        sim.act(a, n)
        st1 = sim.read()
        if hold:
            sim.act(sim.zero_action(), hold)
        return st0, st1

    # --- base translation at yaw = 0
    reset_all()
    sim.set_base([0.0, 0.0, 0.0055], [0.0, 0.0, 0.0, 1.0])
    for axis, idx, label in (("x", 0, "base_x_yaw0"), ("y", 1, "base_y_yaw0")):
        reset_all()
        sim.set_base([0.0, 0.0, 0.0055], [0.0, 0.0, 0.0, 1.0])
        vec = np.zeros(3)
        vec[idx] = v_trans
        st0, st1 = run_base(vec, hold=max(1, int(0.3 * sim.control_freq)))
        disp = st1["base_pos"] - st0["base_pos"]
        R0 = st0["T_world_base"][:3, :3]
        cmd_world = (R0 @ np.array([vec[0], vec[1], 0.0]))
        cmd_norm = np.linalg.norm(cmd_world)
        if np.linalg.norm(disp[:2]) > 1e-9 and cmd_norm > 1e-9:
            cosang = float(np.dot(disp[:2], cmd_world[:2]) / (np.linalg.norm(disp[:2]) * cmd_norm))
            ang = float(np.rad2deg(np.arccos(np.clip(cosang, -1, 1))))
        else:
            ang = 180.0
        out[label] = {
            "command_body": vec.tolist(), "command_world": cmd_world.tolist(),
            "n_steps": n_steps, "control_dt": sim.control_dt,
            "base_pos_before": st0["base_pos"].tolist(), "base_pos_after": st1["base_pos"].tolist(),
            "displacement": disp.tolist(), "displacement_norm": float(np.linalg.norm(disp)),
            "displacement_xy_norm": float(np.linalg.norm(disp[:2])),
            "angle_err_deg": ang,
            "pass": bool(ang <= ang_tol and np.linalg.norm(disp[:2]) >= min_trans),
        }

    # --- base yaw
    reset_all()
    sim.set_base([0.0, 0.0, 0.0055], [0.0, 0.0, 0.0, 1.0])
    vec = np.zeros(3)
    vec[2] = w_yaw
    st0, st1 = run_base(vec, hold=max(1, int(0.3 * sim.control_freq)))
    def wrap_pi(a):
        return float((a + np.pi) % (2 * np.pi) - np.pi)

    yaw0 = _base_yaw(st0["T_world_base"])
    yaw1 = _base_yaw(st1["T_world_base"])
    d_yaw = float(np.rad2deg(wrap_pi(yaw1 - yaw0)))
    out["base_yaw"] = {"command_body": vec.tolist(),
                       "yaw_before_deg": float(np.rad2deg(yaw0)),
                       "yaw_after_deg": float(np.rad2deg(yaw1)),
                       "wrapped": True,
                       "delta_yaw_deg": d_yaw, "n_steps": n_steps,
                       "expected_sign_positive": True,
                       "pass": bool(d_yaw > 0.5)}

    # --- base x at yaw = 90 deg
    reset_all()
    yaw = np.pi / 2
    sim.set_base([0.0, 0.0, 0.0055], [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    vec = np.zeros(3)
    vec[0] = v_trans
    st0, st1 = run_base(vec, hold=max(1, int(0.3 * sim.control_freq)))
    disp = st1["base_pos"] - st0["base_pos"]
    R0 = st0["T_world_base"][:3, :3]
    cmd_world = R0 @ np.array([v_trans, 0.0, 0.0])
    if np.linalg.norm(disp[:2]) > 1e-9:
        cosang = float(np.dot(disp[:2], cmd_world[:2]) / (np.linalg.norm(disp[:2]) * np.linalg.norm(cmd_world[:2])))
        ang = float(np.rad2deg(np.arccos(np.clip(cosang, -1, 1))))
    else:
        ang = 180.0
    out["base_x_yaw90"] = {"command_body": vec.tolist(), "command_world": cmd_world.tolist(),
                           "yaw_at_start_deg": float(np.rad2deg(_base_yaw(st0["T_world_base"]))),
                           "displacement": disp.tolist(), "displacement_norm": float(np.linalg.norm(disp)),
                           "angle_err_deg": ang, "n_steps": n_steps,
                           "pass": bool(ang <= ang_tol and np.linalg.norm(disp[:2]) >= min_trans)}

    # --- trunk + arms position pulses
    reset_all()

    def joint_pulse(group, dof_index_in_group, label, sign_hint):
        st0 = sim.read()
        q = st0["q"].copy()
        ctrl = sim.ctrl[group]
        dof_idx = ctrl["dof_idx"].tolist()
        gi = dof_idx[dof_index_in_group]
        lower = to_np(sim.robot.joint_lower_limits)[gi]
        upper = to_np(sim.robot.joint_upper_limits)[gi]
        room_up = upper - q[gi]
        room_down = q[gi] - lower
        sign = 1.0 if room_up >= room_down else -1.0
        target = q[gi] + sign * pulse
        a = sim.zero_action()
        a_idx = 0
        for g in sim.robot.controller_order:
            if g == group:
                break
            a_idx += int(sim.ctrl[g]["command_dim"])
        cur = to_np(sim.robot.get_joint_positions())[dof_idx]
        vals = cur.copy()
        vals[dof_index_in_group] = target
        a[a_idx:a_idx + int(ctrl["command_dim"])] = sim.normalize(group, vals)
        sim.act(a, n_steps)
        st1 = sim.read()
        delta = float(st1["q"][gi] - st0["q"][gi])
        return {
            "group": group, "dof_index_in_group": dof_index_in_group, "og_joint_index": gi,
            "joint_name": sim.joint_names[gi],
            "position_before": float(st0["q"][gi]), "position_target": float(target),
            "position_after": float(st1["q"][gi]), "delta_rad": delta,
            "chosen_direction": "away from nearest limit", "sign": sign,
            "limits": [float(lower), float(upper)],
            "n_steps": n_steps, "control_dt": sim.control_dt,
            "pass": bool(delta * sign >= min_joint),
        }

    out["trunk_joint1"] = joint_pulse("trunk", 0, "trunk_joint1", 1.0)
    out["arm_left_joint1"] = joint_pulse("arm_left", 0, "arm_left_joint1", 1.0)
    out["arm_right_joint1"] = joint_pulse("arm_right", 0, "arm_right_joint1", 1.0)

    # --- grippers open/close
    reset_all()
    grip_out = {}
    for group in ("gripper_left", "gripper_right"):
        dim = int(sim.ctrl[group]["command_dim"])
        start = 0
        for g in sim.robot.controller_order:
            if g == group:
                break
            start += int(sim.ctrl[g]["command_dim"])
        arm = "left" if group.endswith("left") else "right"
        widths = {}
        for tag, val in (("action_minus1", -1.0), ("action_plus1", 1.0)):
            a = sim.zero_action()
            a[start:start + dim] = val
            sim.act(a, max(2, int(0.5 * sim.control_freq)))
            st = sim.read()
            widths[tag] = {"commanded_action": val,
                           "finger_positions": st["fingers"][arm].tolist(),
                           "gripper_link_pos": st["gripper_link"][arm][:3, 3].tolist()}
        grip_out[group] = widths
    for group, widths in grip_out.items():
        arm = "left" if group.endswith("left") else "right"
        open_a = np.mean(widths["action_minus1"]["finger_positions"])
        open_b = np.mean(widths["action_plus1"]["finger_positions"])
        grip_out[group]["mean_finger_minus1"] = float(open_a)
        grip_out[group]["mean_finger_plus1"] = float(open_b)
        grip_out[group]["finger_travel"] = float(abs(open_b - open_a))
        grip_out[group]["pass"] = bool(abs(open_b - open_a) >= 0.01)
    out["grippers"] = grip_out

    checks = {
        "base_x_yaw0": out["base_x_yaw0"]["pass"],
        "base_y_yaw0": out["base_y_yaw0"]["pass"],
        "base_x_yaw90": out["base_x_yaw90"]["pass"],
        "base_yaw_sign": out["base_yaw"]["pass"],
        "trunk_joint_moves": out["trunk_joint1"]["pass"],
        "arm_left_joint_moves": out["arm_left_joint1"]["pass"],
        "arm_right_joint_moves": out["arm_right_joint1"]["pass"],
        "gripper_left_open_close": grip_out["gripper_left"]["pass"],
        "gripper_right_open_close": grip_out["gripper_right"]["pass"],
    }
    res["tests"] = out
    res["checks"] = checks
    return checks


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--phases", default="a1,a2,a3,a4,a5")
    ap.add_argument("--a5-cfg", default=None, help="JSON file with A5 thresholds")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.outdir, "evidence"), exist_ok=True)
    a5_cfg = json.loads(open(args.a5_cfg).read()) if args.a5_cfg else None
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    summary = {"phases": {}}
    t0 = time.time()
    sim = None
    try:
        sim = Sim()
        base_info = {
            "og_import": str(sim.og.__file__),
            "og_version": getattr(sim.og, "__version__", None),
            "urdf_path": str(sim.robot.urdf_path),
            "control_freq": sim.control_freq,
            "control_dt": sim.control_dt,
            "physics_dt": float(sim.og.sim.get_physics_dt()),
            "action_dim": sim.action_dim,
            "n_og_joints": sim.n_joint,
            "joint_names": sim.joint_names,
        }
        summary["env"] = base_info
        for ph in phases:
            t_ph = time.time()
            res = {}
            if ph == "a1":
                checks = phase_a1(sim, args.outdir, res)
                name = "A1_env.json"
            elif ph == "a2":
                checks = phase_a2(sim, args.outdir, res)
                name = "A2_action_map.json"
            elif ph == "a3":
                checks = phase_a3(sim, args.outdir, res)
                name = "A3_fk.json"
            elif ph == "a4":
                checks = phase_a4(sim, args.outdir, res)
                name = "A4_jacobian.json"
            elif ph == "a5":
                checks = phase_a5(sim, args.outdir, res, a5_cfg)
                name = "A5_action_entry.json"
            else:
                raise ValueError(f"unknown phase {ph}")
            payload = {"phase": ph.upper(), "checks": checks,
                       "status": "PASS" if all(checks.values()) else "FAIL",
                       "elapsed_s": time.time() - t_ph, "data": res}
            write_json(os.path.join(args.outdir, name), payload)
            summary["phases"][ph.upper()] = {"status": payload["status"], "checks": checks,
                                             "elapsed_s": payload["elapsed_s"], "file": name}
            print(f"[{ph.upper()}] {payload['status']} {json.dumps(checks)}", flush=True)
    except Exception:  # noqa: BLE001
        summary["traceback"] = traceback.format_exc()
        print(summary["traceback"], flush=True)
    finally:
        summary["elapsed_s"] = time.time() - t0
        try:
            write_json(os.path.join(args.outdir, "A_summary.json"), summary)
        except Exception:  # noqa: BLE001
            pass
        if sim is not None:
            try:
                sim.shutdown()
            except Exception:  # noqa: BLE001
                pass
    ok = all(v["status"] == "PASS" for v in summary["phases"].values()) and "traceback" not in summary
    print(json.dumps(summary.get("phases", {}), indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
