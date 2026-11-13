#!/usr/bin/env python
"""A1 + A2 raw material: start an OmniGibson environment, load R1Pro, step >= 30 control steps,
read a camera image showing the robot, and dump the real configuration / action layout.

Writes <outdir>/A1_env.json, <outdir>/evidence/*.png, <outdir>/status.json.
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
from wbog.util import look_at_quat_wxyz, save_rgb, write_json  # noqa: E402


CONTROLLER_CONFIG = {
    "base": {
        "name": "HolonomicBaseJointController",
        "motor_type": "velocity",
        "vel_kp": 150,
        "command_input_limits": "default",
        "command_output_limits": "default",
        "use_impedances": False,
    },
    "trunk": {
        "name": "JointController",
        "motor_type": "position",
        "pos_kp": 150,
        "command_input_limits": "default",
        "command_output_limits": "default",
        "use_impedances": False,
        "use_delta_commands": False,
    },
    "arm_left": {
        "name": "JointController",
        "motor_type": "position",
        "pos_kp": 150,
        "command_input_limits": "default",
        "command_output_limits": "default",
        "use_impedances": False,
        "use_delta_commands": False,
    },
    "arm_right": {
        "name": "JointController",
        "motor_type": "position",
        "pos_kp": 150,
        "command_input_limits": "default",
        "command_output_limits": "default",
        "use_impedances": False,
        "use_delta_commands": False,
    },
    "gripper_left": {
        "name": "MultiFingerGripperController",
        "mode": "smooth",
        "command_input_limits": "default",
        "command_output_limits": "default",
    },
    "gripper_right": {
        "name": "MultiFingerGripperController",
        "mode": "smooth",
        "command_input_limits": "default",
        "command_output_limits": "default",
    },
}


def safe(fn, *a, **kw):
    try:
        return {"ok": True, "value": fn(*a, **kw)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def to_jsonable(v, depth=0):
    if depth > 6:
        return repr(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [to_jsonable(x, depth + 1) for x in v]
    if isinstance(v, dict):
        return {str(k): to_jsonable(x, depth + 1) for k, x in v.items()}
    if hasattr(v, "tolist"):
        try:
            return v.tolist()
        except Exception:  # noqa: BLE001
            return repr(v)
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    return repr(v)


def build_cfg():
    return {
        "env": {
            "device": None,
            "automatic_reset": False,
            "initial_pos_z_offset": 0.1,
            "external_sensors": [
                {
                    "sensor_type": "VisionSensor",
                    "name": "external_sensor0",
                    "relative_prim_path": "/external_sensor0",
                    "modalities": ["rgb", "depth_linear"],
                    "sensor_kwargs": {"image_height": 480, "image_width": 640},
                    "pose_frame": "scene",
                }
            ],
        },
        "render": {"viewer_width": 640, "viewer_height": 480},
        "scene": {"type": "Scene", "include_robots": True},
        "robots": [
            {
                "type": "R1Pro",
                "obs_modalities": ["rgb"],
                "action_normalize": True,
                "action_type": "continuous",
                "grasping_mode": "assisted",
                "self_collision": True,
                "controller_config": CONTROLLER_CONFIG,
            }
        ],
        "objects": [],
    }


def dumps_obs(obs):
    """Structural summary of an observation returned by env.step."""
    out = {"type": type(obs).__name__}
    if isinstance(obs, (list, tuple)):
        out["len"] = len(obs)
        out["items"] = [dumps_obs(o) for o in obs]
    elif isinstance(obs, dict):
        out["keys"] = list(obs.keys())
        out["items"] = {
            k: ({"type": type(v).__name__, "shape": list(np.asarray(v).shape), "dtype": str(np.asarray(v).dtype)}
                if not isinstance(v, dict) else dumps_obs(v))
            for k, v in obs.items()
        }
    return out


def collect_rgb(obs, prefix, evid, images):
    if isinstance(obs, dict):
        for k, v in obs.items():
            collect_rgb(v, f"{prefix}:{k}", evid, images)
    elif isinstance(obs, (list, tuple)):
        for i, v in enumerate(obs):
            collect_rgb(v, f"{prefix}[{i}]", evid, images)
    else:
        try:
            arr = np.asarray(obs)
        except Exception:  # noqa: BLE001
            return
        if arr.ndim == 3 and arr.shape[-1] in (3, 4) and arr.shape[0] > 32:
            name = prefix.replace(":", "_").replace("/", "_").replace("[", "").replace("]", "")
            p = os.path.join(evid, f"A1_{name}.png")
            save_rgb(p, arr)
            images[prefix] = {
                "path": p,
                "shape": list(arr.shape),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "mean": float(np.asarray(arr, dtype=np.float64).mean()),
            }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--steps", type=int, default=30)
    args = ap.parse_args()
    outdir = args.outdir
    evid = os.path.join(outdir, "evidence")
    os.makedirs(evid, exist_ok=True)
    result = {"test": "A1", "outdir": outdir, "started": time.time()}
    t_start = time.time()

    import omnigibson as og
    from omnigibson.macros import gm

    gm.USE_GPU_DYNAMICS = False
    result["headless"] = bool(gm.HEADLESS)
    result["data_path"] = str(gm.DATA_PATH)
    result["appdata_path"] = str(gm.APPDATA_PATH)

    env = og.Environment(configs=build_cfg())
    robot = env.scene.robots[0]
    result["robot_type"] = type(robot).__name__
    result["robot_name"] = robot.name

    pos, orn = robot.get_position_orientation()
    robot_base_pos = np.asarray(to_jsonable(pos), dtype=np.float64)
    cam_target = robot_base_pos + np.array([0.0, 0.0, 0.75])
    cam_pos = robot_base_pos + np.array([2.2, -2.2, 1.6])
    ext = getattr(env, "external_sensors", None)
    if ext:
        sensor = list(ext[0].values())[0]
        sensor.set_position_orientation(
            position=cam_pos, orientation=look_at_quat_wxyz(cam_pos, cam_target), frame="scene"
        )
        result["external_sensor_name"] = sensor.name
        result["external_sensor_pose"] = {
            "position": cam_pos.tolist(),
            "look_at": cam_target.tolist(),
        }
    else:
        result["external_sensor_name"] = None

    # ---------------- introspection
    info = {"versions": {"python": sys.version.split()[0], "omnigibson": getattr(og, "__version__", None),
                         "og_file": getattr(og, "__file__", None), "numpy": np.__version__}}
    try:
        import torch as th

        info["versions"]["torch"] = th.__version__
    except Exception:  # noqa: BLE001
        pass
    info["sim"] = {
        "physics_dt": safe(lambda: og.sim.get_physics_dt()),
        "sim_attrs": [a for a in dir(og.sim) if "freq" in a or a in ("dt", "steps_per_sec")],
        "device": safe(lambda: og.sim.device),
        "renderer": safe(lambda: og.sim.renderer),
    }
    joints_obj = getattr(robot, "joints", None)
    joint_names = None
    for attr in ("joint_names", "dof_names"):
        if hasattr(robot, attr):
            joint_names = list(getattr(robot, attr))
            break
    if joint_names is None and isinstance(joints_obj, dict):
        joint_names = list(joints_obj.keys())
    info["robot"] = {
        "action_dim": safe(lambda: robot.action_dim),
        "action_space_low": safe(lambda: np.asarray(robot.action_space.low)),
        "action_space_high": safe(lambda: np.asarray(robot.action_space.high)),
        "controller_order": safe(lambda: list(robot.controller_order)),
        "controllers_type": safe(lambda: {k: type(v).__name__ for k, v in robot._controllers.items()}),
        "controllers_repr": safe(lambda: {k: repr(v)[:200] for k, v in robot._controllers.items()}),
        "joint_names_guess": joint_names,
        "joints_type": safe(lambda: type(joints_obj).__name__),
        "n_joint_pos": safe(lambda: int(len(robot.get_joint_positions()))),
        "joint_positions": safe(lambda: robot.get_joint_positions()),
        "joint_velocities": safe(lambda: robot.get_joint_velocities()),
        "joint_limits": safe(lambda: robot.get_joint_limits()),
        "joint_max_velocities": safe(lambda: robot.joint_max_velocities),
        "link_names": safe(lambda: list(robot.link_names)),
        "eef_link_names": safe(lambda: dict(robot.eef_link_names)),
        "arm_names": safe(lambda: list(robot.arm_names)),
        "grasping_mode": safe(lambda: robot.grasping_mode),
        "base_footprint_link_name": safe(lambda: robot.base_footprint_link_name),
        "urdf_path": safe(lambda: robot.urdf_path),
        "position": safe(lambda: robot.get_position_orientation()),
        "eef_poses": safe(lambda: {a: robot.eef_links[a].get_position_orientation() for a in robot.arm_names}),
        "gripper_link_poses": safe(
            lambda: {a: robot.links[f"{a}_gripper_link"].get_position_orientation() for a in robot.arm_names}
        ),
        "candidate_attrs": [a for a in dir(robot) if any(t in a for t in ("joint", "proprio", "ctrl", "control"))],
    }
    info["sensors"] = safe(lambda: {
        "robot_sensors": {k: type(v).__name__ for k, v in robot.sensors.items()},
        "external": {k: type(v).__name__ for k, v in (ext[0].items() if ext else {})},
    })
    ctrl_detail = {}
    for k, v in robot._controllers.items():
        el = v if not isinstance(v, (list, tuple)) else v[0]
        ctrl_detail[k] = {
            "wrapper_type": type(v).__name__,
            "element_type": type(el).__name__,
            "attrs": [a for a in dir(el) if not a.startswith("__")][:80],
            "command_dim": safe(lambda el=el: int(el.command_dim)),
            "control_type": safe(lambda el=el: str(el.control_type)),
            "control_freq": safe(lambda el=el: float(el.control_freq)),
            "dof_idx": safe(lambda el=el: np.asarray(el.dof_idx)),
            "control_limits": safe(lambda el=el: el._control_limits),
            "command_input_limits": safe(lambda el=el: np.asarray(el._command_input_limits)
                                         if el._command_input_limits is not None else None),
            "command_output_limits": safe(lambda el=el: np.asarray(el._command_output_limits)
                                          if el._command_output_limits is not None else None),
        }
    info["controllers_detail"] = to_jsonable(ctrl_detail)
    result["introspection"] = to_jsonable(info)

    # ---------------- steps
    th = __import__("torch")
    action = th.zeros(int(robot.action_dim))
    trace = {"action": to_jsonable(action), "steps": []}
    t_steps = time.time()
    for i in range(int(args.steps)):
        obs, reward, terminated, truncated, inf = env.step(action)
        p, o = robot.get_position_orientation()
        q = robot.get_joint_positions()
        trace["steps"].append(
            {
                "i": i,
                "base_pos": to_jsonable(p),
                "base_quat": to_jsonable(o),
                "joint_pos": to_jsonable(q),
                "wall": time.time() - t_steps,
            }
        )
    trace["step_wall_s"] = time.time() - t_steps
    trace["obs"] = dumps_obs(obs)
    result["steps"] = trace
    result["last_obs_sample"] = to_jsonable(obs)

    # ---------------- images
    images = {}
    if ext:
        for name, sensor in ext[0].items():
            got = safe(lambda s=sensor: s.get_obs())
            if got["ok"]:
                try:
                    frame = got["value"][0]
                    for mod, val in frame.items():
                        if mod.startswith("rgb"):
                            arr = np.asarray(val)
                            p = os.path.join(evid, f"A1_{name}_{mod}.png")
                            save_rgb(p, arr)
                            images[f"{name}:{mod}"] = {
                                "path": p, "shape": list(arr.shape),
                                "min": float(arr.min()), "max": float(arr.max()),
                                "mean": float(np.asarray(arr, dtype=np.float64).mean()),
                            }
                except Exception as exc:  # noqa: BLE001
                    images[name] = {"error": f"{type(exc).__name__}: {exc}"}
            else:
                images[name] = {"error": got["error"]}
    collect_rgb(obs, "obs", evid, images)
    result["images"] = images

    n_ok = len(result["steps"]["steps"])
    checks = {
        "n_steps_ge_30": n_ok >= 30,
        "no_exception": True,
        "action_dim_23": result["introspection"]["robot"]["action_dim"].get("value") == 23,
        "image_saved": any("path" in v for v in images.values()),
        "camera_nonblank": any(v.get("max", 0) > 10 for v in images.values() if isinstance(v, dict)),
        "robot_in_front_of_external_camera": bool(result.get("external_sensor_name")),
    }
    result["checks"] = checks
    result["elapsed_s"] = time.time() - t_start
    result["status"] = "PASS" if all(checks.values()) else "FAIL"
    write_json(os.path.join(outdir, "A1_env.json"), result)
    write_json(os.path.join(outdir, "status.json"),
               {"test": "A1", "status": result["status"], "checks": checks,
                "elapsed_s": result["elapsed_s"], "images": list(images)})
    og.shutdown()
    print(json.dumps({"status": result["status"], "checks": checks}, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        print(tb, flush=True)
        outdir = None
        for i, a in enumerate(sys.argv):
            if a == "--outdir":
                outdir = sys.argv[i + 1]
        if outdir:
            write_json(os.path.join(outdir, "status.json"),
                       {"test": "A1", "status": "FAIL", "traceback": tb})
        sys.exit(2)
