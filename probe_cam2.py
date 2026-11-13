#!/usr/bin/env python
"""Probe 2: is the robot rendered at all by the external sensor? Diff with robot hidden."""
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
                                      "modalities": ["rgb", "depth_linear"],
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
    lo, hi = robot.aabb
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    center = (lo + hi) / 2.0
    sensor = list(env.external_sensors[0].values())[0]
    th = __import__("torch")
    info = {"aabb_lo": lo.tolist(), "aabb_hi": hi.tolist(), "center": center.tolist(),
            "robot_visible": bool(getattr(robot, "visible", True)),
            "robot_prim_path": str(getattr(robot, "prim_path", None)),
            "link_prims": {k: str(v.prim_path) for k, v in list(robot.links.items())[:4]}}
    shots = {}
    cam_pos = center + np.array([1.8, -1.2, 0.6])
    q = usd_look_at_quat_wxyz(cam_pos, center)
    for tag, visible in (("robot_on", True), ("robot_off", False)):
        robot.visible = visible
        sensor.set_position_orientation(position=th.tensor(cam_pos, dtype=th.float32),
                                       orientation=th.tensor(q, dtype=th.float32), frame="scene")
        og.sim.step()
        frame = sensor.get_obs()[0]
        rgb = np.asarray(frame["rgb"])[:, :, :3].astype(np.int16)
        rgbp = os.path.join(evid, f"diff_{tag}.png")
        save_rgb(rgbp, np.asarray(frame["rgb"]))
        depth = np.asarray(frame["depth_linear"])
        shots[tag] = {"path": rgbp, "rgb_mean": float(rgb.mean()), "depth_min": float(depth.min()),
                      "depth_max": float(depth.max()), "files": rgbp}
        np.save(os.path.join(evid, f"rgb_{tag}.npy"), rgb)
    d = np.abs(np.load(os.path.join(evid, "rgb_robot_on.npy")) - np.load(os.path.join(evid, "rgb_robot_off.npy")))
    info["diff"] = {"max": int(d.max()), "mean": float(d.mean()),
                    "n_pixels_gt20": int((d.sum(axis=2) > 20).sum())}
    info["shots"] = shots
    robot.visible = True
    with open(os.path.join(outdir, "probe2.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    og.shutdown()
    print(json.dumps(info["diff"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
