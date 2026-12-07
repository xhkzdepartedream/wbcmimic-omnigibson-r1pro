"""PnP 纯几何候选筛查（离线，不启动仿真）。

从场景几何 JSON 与源路径数组出发：在砧板足迹内按栅格撒候选中心，用 ``build_delta_profile``
构造与执行同口径的逐帧变换，筛掉与盒子 AABB 相交、以及相对源抓取基座超出臂展的候选，
并用两阶段 OBB 预筛（接近段盒实心+新三明治、搬运段盒 4 面侧壁+随动三明治）补强碰撞检查，
最后按确定性最远点采样挑若干合法位移写 candidates JSON，供 ``run_augmented`` 的 ``--candidates`` 使用。
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from wbog.core.geometry.oriented_boxes import (
    Obb,
    obb_from_aabb,
    obb_from_pose,
    obb_intersects,
    obb_sweep_intersects,
    open_top_box_walls,
    poses_aabb_bounds,
)
from wbog.core.geometry.end_effector_targets import build_delta_profile
from wbog.evaluation.collision_assessment import (
    BOX_WALL_THICKNESS_M,
    GRIPPER_HALF_EXTENTS_M,
    GRIPPER_LOCAL_OFFSET_M,
    PRE_GRASP_EXEMPT_FRAMES,
)

BOX_MARGIN = 0.02
"""手／物体与盒子 AABB 的安全余量，单位 m。"""

Sequence3 = np.ndarray | tuple[float, float, float] | list[float]

REACH_EXTRA = 0.02
"""可达容差：相对源抓取帧右臂水平臂展的额外余量，单位 m。"""

GRID = 0.01
"""砧板足迹内候选中心栅格步长，单位 m。"""

SWEEP_STEP_M = 0.02
"""帧间 OBB 扫掠的最大平移步长，单位 m。"""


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


def _obb_radius(obb: Obb) -> float:
    """返回 OBB 的外接球半径，供廉价距离预筛。"""
    return float(np.linalg.norm(obb.half_extents))


def _shift_pose_translation(poses: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """把逐帧平移增量加到位姿平移列，旋转保持不变。"""
    out = np.array(poses, dtype=float, copy=True)
    out[:, :3, 3] += translation
    return out


def _sweep_poses_hit_any(poses, indices, half_extents, local_offset, obstacles, radius_by_name):
    """逐帧忠实检测位姿序列是否撞到任一障碍，必要时为大步补扫中间段。

    算法与依据:
      · 先用 ``poses_aabb_bounds`` 批量求世界 AABB，与障碍 AABB 做紧预筛得到 near 帧；
      · near 帧逐帧用 ``obb_intersects`` 测真实位姿，绝不把弯曲轨迹合并拉直
        （近邻帧拉直会跳过中段下探碰撞，是已实证的高危漏检）；
      · 仅相邻帧平移超过 ``SWEEP_STEP_M`` 或转角超过 0.1 rad 时，才用
        ``obb_sweep_intersects`` 补扫两帧之间，兼顾速度与连续碰撞完整性。
    输入:
      · poses: (T, 4, 4) 位姿序列。
      · indices: 参与检测的执行帧下标序列。
      · half_extents / local_offset: 夹爪 OBB 半尺寸与局部偏移。
      · obstacles: 障碍名到 Obb 的映射。
      · radius_by_name: 保留参数以兼容调用方；当前用更紧的 AABB 预筛，不用外接球。
    输出: 首个命中的障碍名；未命中返回 None。
    """
    obstacle_names = list(obstacles)
    if not obstacle_names:
        return None
    idx = np.asarray(indices, dtype=int)
    if idx.size == 0:
        return None
    pose_lo, pose_hi = poses_aabb_bounds(poses[idx], half_extents, local_offset)
    for name in obstacle_names:
        obstacle = obstacles[name]
        half = np.asarray(obstacle.half_extents, dtype=float)
        axes = np.asarray(obstacle.axes, dtype=float)
        obstacle_extent = (np.abs(axes[:, 0]) * half[0]
                           + np.abs(axes[:, 1]) * half[1]
                           + np.abs(axes[:, 2]) * half[2])
        obstacle_lo = np.asarray(obstacle.center) - obstacle_extent
        obstacle_hi = np.asarray(obstacle.center) + obstacle_extent
        near_positions = np.where(
            np.all(pose_hi > obstacle_lo, axis=1)
            & np.all(pose_lo < obstacle_hi, axis=1)
        )[0]
        for position in near_positions:
            i = int(idx[position])
            frame_obb = obb_from_pose(poses[i], half_extents, local_offset)
            if obb_intersects(frame_obb, obstacle):
                return name
            if position == 0:
                continue
            previous = int(idx[position - 1])
            if previous >= i:
                continue
            translation = float(np.linalg.norm(poses[i][:3, 3] - poses[previous][:3, 3]))
            cos_theta = float(
                (np.trace(poses[previous][:3, :3].T @ poses[i][:3, :3]) - 1.0) / 2.0)
            rotation_delta = float(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
            if translation <= SWEEP_STEP_M and rotation_delta <= 0.1:
                continue
            if obb_sweep_intersects(
                    poses[previous], poses[i], half_extents, local_offset,
                    {name: obstacle}, SWEEP_STEP_M) is not None:
                return name
    return None


def _two_stage_hit(geometry: dict, source_path: dict, dxy: np.ndarray,
                   tvec: np.ndarray, obstacles: dict | None = None) -> str | None:
    """两阶段几何预筛：接近段不撞实心盒与新三明治，搬运段不撞盒四壁。

    输入:
      · obstacles: 可选预构建障碍字典，由 ``_build_obstacles`` 在候选循环外生成；
        缺省时按 geometry 现构建，供单测与直接调用使用。
    """
    targets = source_path["targets"]
    count = len(targets)
    grasp_step = int(source_path["grasp_step"])
    release_step = int(source_path["release_step"])
    close_start = int(source_path["close_start"]) if source_path.get("close_start") is not None \
        else max(0, grasp_step - 10)
    if obstacles is None:
        obstacles = _build_obstacles(geometry)
    solid_by_name, solid_radius, wall_by_name, wall_radius = (
        obstacles[key] for key in ("solid", "solid_radius", "walls", "wall_radius"))
    sand_half = obstacles["sand_half"]
    sand_center = obstacles["sand_center"]

    stage1_box = [i for i in range(0, min(grasp_step, count))]
    sand_cut = min(max(0, close_start - PRE_GRASP_EXEMPT_FRAMES), max(0, grasp_step))
    stage1_sand = list(range(0, sand_cut))
    stage2 = list(range(grasp_step, min(release_step + 1, count)))
    gripper_poses = [
        _shift_pose_translation(targets[:, arm], tvec) for arm in (0, 1)]

    for arm_name, poses in zip(("left", "right"), gripper_poses):
        hit = _sweep_poses_hit_any(
            poses, stage1_box, GRIPPER_HALF_EXTENTS_M, GRIPPER_LOCAL_OFFSET_M,
            solid_by_name, solid_radius)
        if hit is not None:
            return f"stage1:{arm_name}_gripper_hits_{hit}"
        new_sand = obb_from_pose(_sand_pose(_candidate_sand_center(sand_center, dxy)), sand_half)
        sand_by_name = {"club_sandwich_209": new_sand}
        sand_radius = {"club_sandwich_209": _obb_radius(new_sand)}
        hit = _sweep_poses_hit_any(
            poses, stage1_sand, GRIPPER_HALF_EXTENTS_M, GRIPPER_LOCAL_OFFSET_M,
            sand_by_name, sand_radius)
        if hit is not None:
            return f"stage1:{arm_name}_gripper_hits_new_sandwich"
        hit = _sweep_poses_hit_any(
            poses, stage2, GRIPPER_HALF_EXTENTS_M, GRIPPER_LOCAL_OFFSET_M,
            wall_by_name, wall_radius)
        if hit is not None:
            return f"stage2:{arm_name}_gripper_hits_{hit}"

    if "object_pose" in source_path:
        carried = np.einsum(
            "tij,tjk->tik", _delta_transforms(tvec), source_path["object_pose"])
    else:
        # 三明治中心随抓取帧的 tvec 平移；_sand_pose 用源中心，避免再叠加 dxy。
        carried = np.repeat(_sand_pose(sand_center)[None], count, axis=0)
        carried[:, :3, 3] += tvec
    # 搬运段随动三明治：先用世界 AABB 与墙 AABB 做紧预筛，再做 OBB/墙逐面判定。
    # 只拦截候选引入的新碰撞：若源示范三明治本来就与该壁相交（末段 tvec 归零回到源位姿），
    # 该接触属于源示范固有，不能据此否决候选。
    stage2_arr = np.asarray(stage2, dtype=int)
    carried_lo, carried_hi = poses_aabb_bounds(carried[stage2_arr], sand_half)
    if "object_pose" in source_path:
        source_object = np.asarray(source_path["object_pose"])
    else:
        source_object = np.repeat(_sand_pose(sand_center)[None], count, axis=0)
    source_lo, source_hi = poses_aabb_bounds(source_object[stage2_arr], sand_half)
    for name, wall in wall_by_name.items():
        w_half = np.asarray(wall.half_extents, dtype=float)
        w_lo = wall.center - w_half
        w_hi = wall.center + w_half
        near = np.where(np.all(carried_hi > w_lo, axis=1)
                        & np.all(carried_lo < w_hi, axis=1))[0]
        if near.size == 0:
            continue
        intrinsic = np.all(source_hi[near] > w_lo, axis=1) & np.all(source_lo[near] < w_hi, axis=1)
        for local_index, is_intrinsic in zip(near, intrinsic):
            if is_intrinsic:
                continue
            i = int(stage2_arr[local_index])
            if obb_intersects(obb_from_pose(carried[i], sand_half), wall):
                return f"stage2:object_hits_{name}"
    return None


def _build_obstacles(geometry: dict) -> dict:
    """按几何 JSON 预构建两阶段所需的 OBB 与外接球，供候选循环复用。"""
    box_min = np.asarray(geometry["packing_box_210"]["aabb_min"])
    box_max = np.asarray(geometry["packing_box_210"]["aabb_max"])
    sand_min = np.asarray(geometry["club_sandwich_209"]["aabb_min"])
    sand_max = np.asarray(geometry["club_sandwich_209"]["aabb_max"])
    sand_center = np.asarray(geometry["club_sandwich_209"]["pos"])
    sand_half = (sand_max - sand_min) / 2.0
    solid_box = obb_from_aabb(box_min, box_max, BOX_MARGIN)
    walls = {name: wall for name, wall in
             open_top_box_walls(box_min, box_max, BOX_WALL_THICKNESS_M).items()
             if name != "bottom"}
    wall_by_name = {f"packing_box_210.{name}": wall for name, wall in walls.items()}
    return {
        "solid": {"packing_box_210": solid_box},
        "solid_radius": {"packing_box_210": _obb_radius(solid_box)},
        "walls": wall_by_name,
        "wall_radius": {name: _obb_radius(wall) for name, wall in wall_by_name.items()},
        "sand_half": sand_half,
        "sand_center": sand_center,
    }


def _sand_pose(center: np.ndarray) -> np.ndarray:
    """由三明治中心与单位旋转构造 4x4 位姿。"""
    pose = np.eye(4)
    pose[:3, 3] = np.asarray(center, dtype=float)
    return pose


def _candidate_sand_center(sand_center: np.ndarray, dxy: np.ndarray) -> np.ndarray:
    """把源三明治中心按二维水平位移搬到候选位置，保持 z 不变。

    输入:
      · sand_center: 源三明治三维中心，形状 (3,)。
      · dxy: 水平位移，形状 (2,)，与 ``delta_profile`` 的输入同口径。
    输出: 候选三明治三维中心，不修改输入。
    """
    center = np.asarray(sand_center, dtype=float).copy()
    center[:2] += np.asarray(dxy, dtype=float)
    return center


def _delta_transforms(translation: np.ndarray) -> np.ndarray:
    """由逐帧平移数组恢复旋转为单位阵的 D(k)。"""
    count = len(translation)
    out = np.repeat(np.eye(4)[None], count, axis=0)
    out[:, :3, 3] = translation
    return out


def _pick_single(results):
    """按历史单候选规则从合法结果中挑一个：优先 0.10~0.30 m 最大位移，否则全量最大位移。"""
    mid = [r for r in results if 0.10 <= r[0] <= 0.30]
    return max(mid, key=lambda r: r[0]) if mid else (max(results, key=lambda r: r[0]) if results else None)


def _horizontal_distance(a, b):
    """返回两个结果元组的水平（xy）距离，单位 m。"""
    return float(np.linalg.norm(np.asarray(a[2:4]) - np.asarray(b[2:4])))


def _select_fps(results, count, min_spacing):
    """确定性最远点采样：首点沿用单候选规则，其后挑与已选集合最远且满足间距的点。"""
    first = _pick_single(results)
    if first is None:
        return []
    selected = [first]
    while len(selected) < count:
        candidates = []
        for r in results:
            if any(_horizontal_distance(r, s) < min_spacing for s in selected):
                continue
            nearest = min(_horizontal_distance(r, s) for s in selected)
            # 平局按 disp 降序，再按 (x, y) 字典序（max 时取 -x, -y 较大者）。
            candidates.append((nearest, r[0], -r[2], -r[3], r))
        if not candidates:
            break
        selected.append(max(candidates, key=lambda item: item[:4])[4])
    return selected


def screen(geometry, source_path, log=print, *, count=1, min_spacing=0.10):
    """在砧板足迹内筛查合法候选并返回 candidates JSON 载荷。

    输入:
      · geometry: 场景几何字典，含物体、砧板、盒子的 ``aabb_min``/``aabb_max`` 等字段。
      · source_path: ``np.load`` 得到的源路径数组，需含 targets/base_pose/grasp_step/release_step。
      · log: 进度打印函数。
      · count: 期望输出候选个数，必须 >= 1；为 1 时完全保持历史单候选选择逻辑。
      · min_spacing: 多候选间最小水平间距（米），必须 >= 0。
    过程:
      · 栅格撒点后依次做足迹、可达、AABB 与两阶段 OBB 预筛；
      · count>1 时用确定性最远点采样挑选多个彼此满足间距的候选，无全局随机状态。
    输出: 含 ``proposals`` 与 ``support_analysis`` 的字典，并附 ``selection_summary``。
    失败行为: 无合法候选时抛 ``SystemExit(1)``；count/min_spacing 非法时抛 ``ValueError``。
    """
    if int(count) < 1:
        raise ValueError("count 必须 >= 1")
    if float(min_spacing) < 0:
        raise ValueError("min_spacing 必须 >= 0")
    count = int(count)
    min_spacing = float(min_spacing)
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
    count_frames = targets.shape[0]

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
    obstacles = _build_obstacles(geometry)
    grasp_target = targets[grasp_step][1][:3, 3]
    for x in np.arange(x_lo, x_hi + 1e-9, GRID):
        for y in np.arange(y_lo, y_hi + 1e-9, GRID):
            xy = np.array([x, y])
            dxy = xy - np.array(src_obj[:2])
            disp = float(np.linalg.norm(dxy))
            if footprint_hits_box(xy, foot_xy, sand_min, sand_max, box_min, box_max):
                continue
            reach = float(np.linalg.norm((grasp_target[:2] + dxy) - src_base_g[:2]))
            if reach > arm_reach + REACH_EXTRA:
                continue
            tvec = delta_profile(dxy, count_frames, grasp_step, release_step)
            hit = False
            for k in range(0, min(grasp_step + 10, count_frames)):
                for arm in (0, 1):
                    if point_in_box(targets[k][arm][:3, 3] + tvec[k], box_min, box_max):
                        hit = True
                        break
                if hit:
                    break
            if hit:
                continue
            if _two_stage_hit(geometry, source_path, dxy, tvec, obstacles) is not None:
                continue
            results.append((disp, reach, float(x), float(y)))

    results.sort()
    log(f"valid candidates: {len(results)}")
    selected = _select_fps(results, count, min_spacing)
    if not selected:
        log("NO VALID CANDIDATE")
        raise SystemExit(1)
    for index, (disp, reach, x, y) in enumerate(selected):
        log("PICK[%02d] disp=%.3f reach=%.3f xy=(%.4f, %.4f) z=%.4f"
            % (index, disp, reach, x, y, obj_z))

    proposals = [
        {
            "tag": f"cand_board_{index:02d}",
            "proposal_xy": [r[2], r[3]],
            "proposal_z": obj_z,
            "distance_m": r[0],
            "note": "on chopping_board_211, box-clear, reachable",
        }
        for index, r in enumerate(selected)
    ]
    return {
        "proposals": proposals,
        "support_analysis": {
            "source_support_object": "chopping_board_211",
            "under_support_object": "countertop_kelker_0",
            "board_aabb_min": bmin.tolist(),
            "board_aabb_max": bmax.tolist(),
            "box_aabb_min": box_min.tolist(),
            "box_aabb_max": box_max.tolist(),
        },
        "selection_summary": {
            "requested_count": count,
            "selected_count": len(proposals),
            "min_spacing_m": min_spacing,
            "total_valid_candidates": len(results),
        },
    }


def main(argv=None):
    """命令行入口：读几何与源路径，筛查后写 candidates JSON。"""
    parser = argparse.ArgumentParser(description="PnP 纯几何候选筛查（离线，不启动仿真）")
    parser.add_argument("--geom", required=True, help="场景几何 JSON 路径")
    parser.add_argument("--source-path", required=True, help="源路径 npz（含 targets/base_pose 等）路径")
    parser.add_argument("--out", required=True, help="candidates JSON 输出路径")
    parser.add_argument("--count", type=int, default=1, help="期望输出候选个数（默认 1）")
    parser.add_argument("--min-spacing", type=float, default=0.10,
                        help="多候选间最小水平间距，单位 m（默认 0.10）")
    args = parser.parse_args(argv)

    with open(args.geom, encoding="utf-8") as handle:
        geometry = json.load(handle)
    with np.load(args.source_path) as loaded:
        source_path = {key: loaded[key] for key in loaded.files}
    payload = screen(geometry, source_path, count=args.count,
                     min_spacing=args.min_spacing)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print("WROTE " + args.out)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
