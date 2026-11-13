#!/usr/bin/env python
"""Probe 3: why does the external sensor see no geometry? Test render-product recreation."""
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
    center = (np.asarray(lo) + np.asarray(hi)) / 2.0
    sensor = list(env.external_sensors[0].values())[0]
    th = __import__("torch")
    cam_pos = center + np.array([1.8, -1.2, 0.6])
    q = usd_look_at_quat_wxyz(cam_pos, center)
    info = {"center": center.tolist(), "cam_pos": cam_pos.tolist(), "quat": np.asarray(q).tolist(),
            "has_recreate": hasattr(sensor, "_recreate_render_product"),
            "viewport": str(getattr(sensor, "_viewport", None)),
            "render_product_type": type(getattr(sensor, "_render_product", None)).__name__}
    steps = {}

    def shot(tag):
        frame = sensor.get_obs()[0]
        rgb = np.asarray(frame["rgb"])
        depth = np.asarray(frame["depth_linear"])
        p = os.path.join(evid, f"p3_{tag}.png")
        save_rgb(p, rgb)
        steps[tag] = {"path": p, "depth_finite_frac": float(np.isfinite(depth).mean()),
                      "depth_min": float(np.nanmin(depth)) if np.isfinite(depth).any() else None,
                      "rgb_mean": float(rgb.astype(np.float64).mean())}

    sensor.set_position_orientation(position=th.tensor(cam_pos, dtype=th.float32),
                                   orientation=th.tensor(q, dtype=th.float32), frame="scene")
    og.sim.step()
    shot("after_move")
    if hasattr(sensor, "_recreate_render_product"):
        sensor._recreate_render_product(640, 480)
        og.sim.step()
        shot("after_recreate")
    # also try the simulator viewer camera if it exists
    try:
        vc = og.sim.viewer_camera
        vc.set_position_orientation(position=th.tensor(cam_pos, dtype=th.float32),
                                    orientation=th.tensor(q, dtype=th.float32))
        og.sim.step()
        frame = vc.get_obs()[0]
        rgb = np.asarray(frame["rgb"])
        p = os.path.join(evid, "p3_viewer.png")
        save_rgb(p, rgb)
        steps["viewer"] = {"path": p, "rgb_mean": float(rgb.astype(np.float64).mean())}
    except Exception as exc:  # noqa: BLE001
        steps["viewer"] = {"error": f"{type(exc).__name__}: {exc}"}
    info["steps"] = steps
    with open(os.path.join(outdir, "probe3.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    og.shutdown()
    print(json.dumps({k: v.get("depth_finite_frac", v.get("error")) for k, v in steps.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
