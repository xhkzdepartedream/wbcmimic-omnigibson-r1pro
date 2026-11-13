#!/usr/bin/env python
"""Probe 4: does the external camera render ANY geometry (cube), and what do the robot cameras see?"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wbog.util import save_rgb, usd_look_at_quat_wxyz  # noqa: E402


def main(outdir):
    import omnigibson as og
    from omnigibson.macros import gm

    gm.USE_GPU_DYNAMICS = False
    evid = os.path.join(outdir, "evidence")
    os.makedirs(evid, exist_ok=True)
    cfg = {
        "env": {"device": None, "automatic_reset": False, "initial_pos_z_offset": 0.1,
                "external_sensors": [{"sensor_type": "VisionSensor", "name": "external_sensor0",
                                      "relative_prim_path": "/external_sensor0",
                                      "modalities": ["rgb", "depth_linear", "seg_instance_id"],
                                      "sensor_kwargs": {"image_height": 480, "image_width": 640},
                                      "pose_frame": "scene"}]},
        "render": {"viewer_width": 640, "viewer_height": 480},
        "scene": {"type": "Scene", "include_robots": True},
        "robots": [{"model": "r1pro", "obs_modalities": ["rgb", "depth_linear"], "action_normalize": True,
                    "grasping_mode": "assisted"}],
        "objects": [{"type": "PrimitiveObject", "name": "cube", "primitive_type": "Cube",
                     "size": 1.0, "scale": [0.3, 0.3, 0.3], "rgba": [1.0, 0.0, 0.0, 1.0],
                     "position": [1.5, 0.0, 0.6], "orientation": [0, 0, 0, 1]}],
    }
    env = og.Environment(configs=cfg)
    robot = env.scene.robots[0]
    info = {"objects": [o.name for o in env.scene.objects]}
    th = __import__("torch")
    sensor = list(env.external_sensors[0].values())[0]
    cam_pos = np.array([3.2, -2.2, 1.6])
    target = np.array([0.6, 0.0, 0.6])
    q = usd_look_at_quat_wxyz(cam_pos, target)
    sensor.set_position_orientation(position=th.tensor(cam_pos, dtype=th.float32),
                                   orientation=th.tensor(q, dtype=th.float32), frame="scene")
    og.sim.step()
    og.sim.step()
    frame = sensor.get_obs()[0]
    out = {}
    for mod, val in frame.items():
        arr = np.asarray(val)
        if mod.startswith("rgb"):
            p = os.path.join(evid, f"p4_ext_{mod}.png")
            save_rgb(p, arr)
            out[mod] = {"path": p, "mean": float(arr.astype(np.float64).mean())}
        else:
            out[mod] = {"finite_frac": float(np.isfinite(arr).mean()) if arr.dtype.kind == "f" else None,
                        "min": float(np.nanmin(arr)) if arr.dtype.kind == "f" else int(arr.min()),
                        "max": float(np.nanmax(arr)) if arr.dtype.kind == "f" else int(arr.max()),
                        "unique": int(len(np.unique(arr)))}
    info["external"] = out
    # robot camera
    rob_out = {}
    for name, sens in robot.sensors.items():
        try:
            f = sens.get_obs()[0]
            entry = {}
            for mod, v in f.items():
                a = np.asarray(v)
                if mod.startswith("rgb"):
                    p = os.path.join(evid, f"p4_rob_{name.split(':')[-3]}_{mod}.png")
                    save_rgb(p, a)
                    entry[mod] = {"path": p, "mean": float(a.astype(np.float64).mean())}
                else:
                    entry[mod] = {"finite_frac": float(np.isfinite(a).mean()) if a.dtype.kind == "f" else None,
                                  "unique": int(len(np.unique(a)))}
            rob_out[name] = entry
        except Exception as exc:  # noqa: BLE001
            rob_out[name] = {"error": f"{type(exc).__name__}: {exc}"}
    info["robot_cameras"] = rob_out
    with open(os.path.join(outdir, "probe4.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    og.shutdown()
    print(json.dumps({k: v for k, v in out.items()}, default=str)[:400])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
