#!/usr/bin/env python
"""Probe: find an external-camera placement that shows R1Pro."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wbog.util import look_at_quat_wxyz, save_rgb, usd_look_at_quat_wxyz  # noqa: E402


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
                                      "modalities": ["rgb"],
                                      "sensor_kwargs": {"image_height": 480, "image_width": 640},
                                      "pose_frame": "scene"}]},
        "render": {"viewer_width": 640, "viewer_height": 480},
        "scene": {"type": "Scene", "include_robots": True},
        "robots": [{"model": "r1pro", "obs_modalities": ["proprio"], "action_normalize": True,
                    "grasping_mode": "assisted"}],
        "objects": [],
    }
    env = og.Environment(configs=cfg)
    robot = env.scene.robots[0]
    p, o = robot.get_position_orientation()
    base = np.asarray(p.detach().cpu() if hasattr(p, "detach") else p, dtype=np.float64)
    aabb_lo, aabb_hi = robot.aabb
    aabb_lo = np.asarray(aabb_lo, dtype=np.float64)
    aabb_hi = np.asarray(aabb_hi, dtype=np.float64)
    info = {"base_pos": base.tolist(), "aabb_lo": aabb_lo.tolist(), "aabb_hi": aabb_hi.tolist(),
            "robot_prim_path": str(getattr(robot, "prim_path", None))}
    center = (aabb_lo + aabb_hi) / 2.0
    info["aabb_center"] = center.tolist()
    info["aabb_size"] = (aabb_hi - aabb_lo).tolist()
    sensor = list(env.external_sensors[0].values())[0]
    quats = {}
    for tag, q in (("usd", usd_look_at_quat_wxyz), ("rob", look_at_quat_wxyz)):
        quats[tag] = np.asarray(q(center + np.array([2.5, -1.5, 1.2]), center))
    corners = {
        "identity": np.array([1.0, 0.0, 0.0, 0.0]),
        "z90": np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]),
        "z180": np.array([0.0, 0.0, 0.0, 1.0]),
        "z270": np.array([np.cos(3 * np.pi / 4), 0, 0, np.sin(3 * np.pi / 4)]),
    }
    images = {}
    th = __import__("torch")
    for tag, q in list(quats.items()) + list(corners.items()):
        cam_pos = center + np.array([2.5, -1.5, 1.2])
        sensor.set_position_orientation(position=th.tensor(cam_pos, dtype=th.float32),
                                       orientation=th.tensor(q, dtype=th.float32), frame="scene")
        og.sim.step()
        frame = sensor.get_obs()[0]
        arr = np.asarray(frame["rgb"])
        pth = os.path.join(evid, f"probe_{tag}.png")
        save_rgb(pth, arr)
        images[tag] = {"path": pth, "mean": float(arr.astype(np.float64).mean())}
    info["images"] = images
    with open(os.path.join(outdir, "probe.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    og.shutdown()
    print(json.dumps(info["aabb_lo"]), json.dumps(info["aabb_hi"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
