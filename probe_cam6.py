#!/usr/bin/env python
"""Probe 6: make the robot appear in its own cameras by pitching the trunk."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wbog.util import save_rgb  # noqa: E402


def main(outdir):
    import omnigibson as og
    from omnigibson.macros import gm

    gm.USE_GPU_DYNAMICS = False
    evid = os.path.join(outdir, "evidence")
    os.makedirs(evid, exist_ok=True)
    cfg = {
        "env": {"device": None, "automatic_reset": False, "initial_pos_z_offset": 0.1},
        "render": {"viewer_width": 640, "viewer_height": 480},
        "scene": {"type": "Scene", "include_robots": True},
        "robots": [{"model": "r1pro", "obs_modalities": ["rgb", "depth_linear"], "action_normalize": True,
                    "grasping_mode": "assisted"}],
        "objects": [],
    }
    env = og.Environment(configs=cfg)
    robot = env.scene.robots[0]
    th = __import__("torch")
    names = list(robot.joints.keys())
    trunk_idx = [names.index(f"torso_joint{i}") for i in range(1, 5)]
    out = {"trunk_idx": trunk_idx, "images": {}}
    for tag, trunk in (("default", None),
                       ("pitch_down_a", [0.9, 0.0, 0.0, 0.0]),
                       ("pitch_down_b", [1.2, -0.6, 0.0, 0.0])):
        q = np.asarray(robot.get_joint_positions().detach().cpu()
                       if hasattr(robot.get_joint_positions(), "detach") else robot.get_joint_positions(),
                       dtype=np.float64).copy()
        if trunk is not None:
            for i, v in zip(trunk_idx, trunk):
                q[i] = v
            robot.set_joint_positions(th.tensor(q, dtype=th.float32))
        og.sim.step()
        og.sim.step()
        for name, sens in robot.sensors.items():
            f = sens.get_obs()[0]
            rgb = np.asarray(f["rgb"])
            depth = np.asarray(f["depth_linear"]) if "depth_linear" in f else None
            short = name.split(":")[-3]
            p = os.path.join(evid, f"p6_{tag}_{short}.png")
            save_rgb(p, rgb)
            out["images"][f"{tag}:{short}"] = {
                "path": p, "mean": float(rgb.astype(np.float64).mean()),
                "depth_finite_frac": float(np.isfinite(depth).mean()) if depth is not None else None,
                "depth_min": float(np.nanmin(depth)) if depth is not None and np.isfinite(depth).any() else None,
            }
    with open(os.path.join(outdir, "probe6.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    og.shutdown()
    print(json.dumps({k: (v["mean"], v["depth_min"]) for k, v in out["images"].items()}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
