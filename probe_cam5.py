#!/usr/bin/env python
"""Probe 5: does og.sim.viewer_camera render scene geometry (robot visible)?"""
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
        "env": {"device": None, "automatic_reset": False, "initial_pos_z_offset": 0.1},
        "render": {"viewer_width": 640, "viewer_height": 480},
        "scene": {"type": "Scene", "include_robots": True},
        "robots": [{"model": "r1pro", "obs_modalities": ["proprio"], "action_normalize": True,
                    "grasping_mode": "assisted"}],
        "objects": [],
    }
    env = og.Environment(configs=cfg)
    robot = env.scene.robots[0]
    lo, hi = robot.aabb
    center = (np.asarray(lo) + np.asarray(hi)) / 2.0
    th = __import__("torch")
    cam_pos = center + np.array([2.3, -1.6, 0.55])
    q = usd_look_at_quat_wxyz(cam_pos, center)
    out = {}
    vc = og.sim.viewer_camera
    out["viewer_attrs"] = [a for a in dir(vc) if "modality" in a or "obs" in a or "position" in a][:20]
    vc.set_position_orientation(position=th.tensor(cam_pos, dtype=th.float32),
                                orientation=th.tensor(q, dtype=th.float32))
    og.sim.step()
    og.sim.step()
    frame = vc.get_obs()[0]
    for mod, val in frame.items():
        arr = np.asarray(val)
        if mod.startswith("rgb"):
            p = os.path.join(evid, f"p5_viewer_{mod}.png")
            save_rgb(p, arr)
            out[mod] = {"path": p, "mean": float(arr.astype(np.float64).mean())}
        else:
            out[mod] = {"finite_frac": float(np.isfinite(arr).mean()) if arr.dtype.kind == "f" else None,
                        "unique": int(len(np.unique(arr)))}
    out["cam_pos"] = cam_pos.tolist()
    out["center"] = center.tolist()
    with open(os.path.join(outdir, "probe5.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    og.shutdown()
    print(json.dumps({k: v for k, v in out.items() if isinstance(v, dict)}, default=str)[:500])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
