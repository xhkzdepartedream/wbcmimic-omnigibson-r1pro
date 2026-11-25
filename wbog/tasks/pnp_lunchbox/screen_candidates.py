"""PnP 纯几何候选筛查（离线，不启动仿真）。

从场景几何 JSON 与源路径数组出发：在砧板足迹内按栅格撒候选中心，用 ``build_delta_profile``
构造与执行同口径的逐帧变换，筛掉与盒子 AABB 相交、以及相对源抓取基座超出臂展的候选，
最后挑一个合法位移写 candidates JSON，供 ``run_augmented`` 的 ``--candidates`` 使用。
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .controller import build_delta_profile

BOX_MARGIN = 0.02
"""手／物体与盒子 AABB 的安全余量，单位 m。"""

REACH_EXTRA = 0.02
"""可达容差：相对源抓取帧右臂水平臂展的额外余量，单位 m。"""

GRID = 0.01
"""砧板足迹内候选中心栅格步长，单位 m。"""


def delta_profile(dxy, n, gstep, rstep):
    """按 ``build_delta_profile`` 复算逐帧平移向量。

    算法与依据:
      · 候选与源只在水平面平移且无旋转，故物体位姿增量为纯平移，``build_delta_profile``
        返回的 D(k) 旋转部分恒为单位阵，这里只取其平移列。
    输入:
      · dxy: 形状 (2,) 的水平位移向量，单位 m。
      · n: 源路径帧数。
      · gstep: 源抓取步序号。
      · rstep: 源释放步序号。
    输出: 形状 (n, 3) 的逐帧平移向量，不修改输入。
    """
    source_pose = np.eye(4)
    candidate_pose = np.eye(4)
    candidate_pose[:2, 3] = np.asarray(dxy, dtype=float)
    transforms, _ = build_delta_profile(source_pose, candidate_pose, gstep, rstep, n)
    return transforms[:, :3, 3]


def point_in_box(point, box_min, box_max, margin=BOX_MARGIN):
    """判断三维点是否落在盒子 AABB 外扩 ``margin`` 后的区域内。"""
    return bool(np.all(point >= box_min - margin) and np.all(point <= box_max + margin))


def footprint_hits_box(xy, foot_xy, sand_min, sand_max, box_min, box_max):
    """判断物体足迹在水平面内是否与盒子 AABB 的 XY 投影相交。"""
    lo = np.array([xy[0], xy[1], sand_min[2]])
    hi = np.array([xy[0], xy[1], sand_max[2]])
    lo[:2] = xy - foot_xy / 2
    hi[:2] = xy + foot_xy / 2
    return bool(np.all(lo <= box_max) and np.all(hi >= box_min))


def screen(geometry, source_path, log=print):
    """在砧板足迹内筛查合法候选并返回 candidates JSON 载荷。

    输入:
      · geometry: 场景几何字典，含物体、砧板、盒子的 ``aabb_min``/``aabb_max`` 等字段。
      · source_path: ``np.load`` 得到的源路径数组，需含 targets/base_pose/grasp_step/release_step。
      · log: 进度打印函数。
    输出: candidates JSON 载荷字典，字段与历史筛查脚本一致。
    失败行为: 无合法候选时抛 ``SystemExit(1)``。
    """
    board = geometry["chopping_board_211"]
    box = geometry["packing_box_210"]
    sand = geometry["club_sandwich_209"]

    bmin = np.array(board["aabb_min"])
    bmax = np.array(board["aabb_max"])
    box_min = np.array(box["aabb_min"])
    box_max = np.array(box["aabb_max"])
    sand_min = np.array(sand["aabb_min"])
    sand_max = np.array(sand["aabb_max"])
    src_obj = np.array(sand["pos"])
    foot_xy = (sand_max - sand_min)[:2]
    board_top_z = bmax[2]

    targets = source_path["targets"]
    base_pose = source_path["base_pose"]
    grasp_step = int(source_path["grasp_step"])
    release_step = int(source_path["release_step"])
    count = targets.shape[0]

    obj_z = float(src_obj[2])
    src_base_g = base_pose[grasp_step][:3, 3]
    src_tgt_g = targets[grasp_step][1][:3, 3]
    arm_reach = float(np.linalg.norm(src_tgt_g[:2] - src_base_g[:2]))
    log(
        f"source grasp: base_xy={np.round(src_base_g[:2], 3)} target_xy={np.round(src_tgt_g[:2], 3)} "
        f"arm_reach_xy={arm_reach:.3f} board_top_z={board_top_z:.4f} "
        f"reach_thresh={arm_reach + REACH_EXTRA:.3f}"
    )

    x_lo = bmin[0] + foot_xy[0] / 2 + 0.005
    x_hi = bmax[0] - foot_xy[0] / 2 - 0.005
    y_lo = bmin[1] + foot_xy[1] / 2 + 0.005
    y_hi = bmax[1] - foot_xy[1] / 2 - 0.005
    log(f"board center range x[{x_lo:.3f},{x_hi:.3f}] y[{y_lo:.3f},{y_hi:.3f}]")

    results = []
    for x in np.arange(x_lo, x_hi + 1e-9, GRID):
        for y in np.arange(y_lo, y_hi + 1e-9, GRID):
            xy = np.array([x, y])
            dxy = xy - np.array(src_obj[:2])
            disp = float(np.linalg.norm(dxy))
            if footprint_hits_box(xy, foot_xy, sand_min, sand_max, box_min, box_max):
                continue
            tvec = delta_profile(dxy, count, grasp_step, release_step)
            hit = False
            for k in range(0, min(grasp_step + 10, count)):
                for arm in (0, 1):
                    if point_in_box(targets[k][arm][:3, 3] + tvec[k], box_min, box_max):
                        hit = True
                        break
                if hit:
                    break
            if hit:
                continue
            grasp_tgt = targets[grasp_step][1][:3, 3] + tvec[grasp_step]
            reach = float(np.linalg.norm(grasp_tgt[:2] - src_base_g[:2]))
            if reach > arm_reach + REACH_EXTRA:
                continue
            results.append((disp, reach, float(x), float(y)))

    results.sort()
    log(f"valid candidates: {len(results)}")
    mid = [r for r in results if 0.10 <= r[0] <= 0.30]
    pick = max(mid, key=lambda r: r[0]) if mid else (max(results, key=lambda r: r[0]) if results else None)
    if pick is None:
        log("NO VALID CANDIDATE")
        raise SystemExit(1)
    disp, reach, x, y = pick
    log("PICK disp=%.3f reach=%.3f xy=(%.4f, %.4f) z=%.4f" % (disp, reach, x, y, obj_z))
    log(
        "top displacements:",
        [(round(r[0], 3), round(r[1], 3), round(r[2], 3), round(r[3], 3)) for r in results[-8:]],
    )

    return {
        "proposals": [
            {
                "tag": "cand_board_00",
                "proposal_xy": [x, y],
                "proposal_z": obj_z,
                "distance_m": disp,
                "note": "on chopping_board_211, box-clear, reachable",
            }
        ],
        "support_analysis": {
            "source_support_object": "chopping_board_211",
            "under_support_object": "countertop_kelker_0",
            "board_aabb_min": bmin.tolist(),
            "board_aabb_max": bmax.tolist(),
            "box_aabb_min": box_min.tolist(),
            "box_aabb_max": box_max.tolist(),
        },
    }


def main(argv=None):
    """命令行入口：读几何与源路径，筛查后写 candidates JSON。"""
    parser = argparse.ArgumentParser(description="PnP 纯几何候选筛查（离线，不启动仿真）")
    parser.add_argument("--geom", required=True, help="场景几何 JSON 路径")
    parser.add_argument("--source-path", required=True, help="源路径 npz（含 targets/base_pose 等）路径")
    parser.add_argument("--out", required=True, help="candidates JSON 输出路径")
    args = parser.parse_args(argv)

    with open(args.geom, encoding="utf-8") as handle:
        geometry = json.load(handle)
    with np.load(args.source_path) as loaded:
        source_path = {key: loaded[key] for key in loaded.files}
    payload = screen(geometry, source_path)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print("WROTE " + args.out)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
