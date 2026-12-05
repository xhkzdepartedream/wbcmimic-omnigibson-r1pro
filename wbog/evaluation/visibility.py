"""三视角视锥可见性：R1Pro 相机真源、OpenGL 投影与离线在框率统计。

这一层是纯 NumPy 的离线几何：不 import omnigibson、不建环境、不读运行目录，
只把 D0 实测出来的三路相机真源固化成常量，并提供「世界点 → 像素」的投影原语
与整段轨迹的在框率统计。渲染期的 ``seg_instance`` 掩码统计也在这里，便于把
纯 CPU 投影结果与真实自遮挡做像素级对照。

设计口径:
  · 相机约定与 ``omnigibson`` 渲染管线一致（OpenGL 式：光轴朝 -Z、+Y 向上、
    图像行号自下而上），改这一条会让所有投影结果左右/上下镜像。
  · 内参按传感器实际分辨率给出，不做隐式缩放；换分辨率必须换一份内参。
  · 只依赖 numpy，可离线单测，也可在没装 omnigibson 的机器上跑。
"""
from __future__ import annotations

import json

import numpy as np

SENSORS_FORMAT = "wbog.sensors.v1"

#: D0 实测：三路相机在 320x180 下的共用内参（fx=fy=17/20.995*320）。
DEFAULT_INTRINSICS: dict[str, float] = {
    "fx": 259.109297,
    "fy": 259.109297,
    "cx": 160.0,
    "cy": 90.0,
    "width": 320.0,
    "height": 180.0,
}

#: 三视角真源：传感器键名、父连杆、``T_link_cam``（URDF link 系到相机系）。
#: 平移单位米，旋转为行主序 3x3；相机系与父连杆系的差异来自 USD 相机 prim 的固定偏移。
R1PRO_TRIVIEW_SPECS: dict[str, dict] = {
    "head": {
        "sensor_key": "r1pro:zed_link:Camera:0",
        "parent_link": "zed_link",
        "t_link_cam": [
            [1.0, 0.0, 0.0, 0.060],
            [0.0, -1.0, 0.0, 0.000],
            [0.0, 0.0, -1.0, 0.010],
            [0.0, 0.0, 0.0, 1.0],
        ],
    },
    "left_wrist": {
        "sensor_key": "r1pro:left_realsense_link:Camera:0",
        "parent_link": "left_realsense_link",
        "t_link_cam": [
            [0.0, -1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    },
    "right_wrist": {
        "sensor_key": "r1pro:right_realsense_link:Camera:0",
        "parent_link": "right_realsense_link",
        "t_link_cam": [
            [0.0, -1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    },
}

TRIVIEW_NAMES = ("head", "left_wrist", "right_wrist")


def intrinsics_matrix(intrinsics: dict | None = None) -> np.ndarray:
    """把内参字典转成 3x3 相机矩阵。

    输入: intrinsics 缺省时用 ``DEFAULT_INTRINSICS``。
    输出: ``(3, 3)`` float64 数组，形如 ``[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]``。
    失败行为: 缺 fx/fy/cx/cy 任一键时抛 KeyError。
    """
    data = DEFAULT_INTRINSICS if intrinsics is None else intrinsics
    return np.array(
        [[float(data["fx"]), 0.0, float(data["cx"])],
         [0.0, float(data["fy"]), float(data["cy"])],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def project_points_opengl(points_world, cam_pose_world, intrinsics: dict | None = None,
                          *, min_forward_m: float = 0.05):
    """按 OpenGL 相机约定把世界点投到像素平面。

    约定: 相机光轴朝 -Z、+Y 向上，前向距离取 ``-z_c``（正值即在镜前）；
      像素 ``u = cx + fx * x_c / forward``、``v = cy - fy * y_c / forward``，
      即图像行号自下而上（与 omnigibson 渲染结果一致）。

    输入:
      · points_world: ``(N, 3)`` 世界坐标点。
      · cam_pose_world: ``(4, 4)`` 相机到世界的位姿 ``T_world_cam``；也接受 ``(N, 4, 4)``
        的逐点位姿（如多相机或多帧时批量投影）。
      · intrinsics: 内参字典，缺省用 ``DEFAULT_INTRINSICS``。
      · min_forward_m: 小于该前向距离视为「在镜后或贴脸」，判为不可见。
    输出: ``(uv, forward, in_frame)``；``uv`` 为 ``(N, 2)``，``forward`` 为 ``(N,)``，
      ``in_frame`` 为 ``(N,)`` 布尔数组（镜前且落在 ``[0, width) x [0, height)`` 内）。
    失败行为: 位姿或点形状不符时抛 ValueError。
    """
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    pose = np.asarray(cam_pose_world, dtype=np.float64)
    data = DEFAULT_INTRINSICS if intrinsics is None else intrinsics
    k = intrinsics_matrix(data)
    if pose.ndim == 3:
        if pose.shape[1:] != (4, 4) or pose.shape[0] != pts.shape[0]:
            raise ValueError(f"逐点位姿应为 (N, 4, 4) 且 N 与点数一致，实际 {pose.shape} / {pts.shape}")
        rot = np.transpose(pose[:, :3, :3], (0, 2, 1))
        cam = np.einsum("nij,nj->ni", rot, pts - pose[:, :3, 3])
    elif pose.shape == (4, 4):
        rot, trans = pose[:3, :3], pose[:3, 3]
        cam = (pts - trans) @ rot  # 等价于 R^T (p - t)
    else:
        raise ValueError(f"cam_pose_world 必须是 4x4 或 (N, 4, 4)，实际 {pose.shape}")
    forward = -cam[:, 2]
    safe = np.where(np.abs(forward) < 1e-9, 1e-9, forward)
    u = k[0, 0] * cam[:, 0] / safe + k[0, 2]
    v = k[1, 2] - k[1, 1] * cam[:, 1] / safe
    width, height = float(data["width"]), float(data["height"])
    in_frame = (forward > float(min_forward_m)) & (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
    return np.stack([u, v], axis=1), forward, in_frame


def _box_corners(center, half_extents) -> np.ndarray:
    """返回以 center 为中心、half_extents 为半边的 8 个角点。"""
    offsets = np.array([[sx, sy, sz]
                        for sx in (-1.0, 1.0)
                        for sy in (-1.0, 1.0)
                        for sz in (-1.0, 1.0)], dtype=np.float64)
    return np.asarray(center, dtype=np.float64).reshape(1, 3) + offsets * np.asarray(half_extents, dtype=np.float64)


def _window_slice(windows, name, frames):
    """把窗口名解析成 ``slice``；缺省返回全段。"""
    if not windows or name not in windows:
        return slice(0, frames)
    span = windows[name]
    start, end = int(span[0]), int(span[1])
    return slice(max(0, start), min(frames, end))


def evaluate_triview_frustum_visibility(camera_poses_by_view, target_positions, *,
                                        intrinsics_by_view=None,
                                        target_half_extents=None,
                                        target_rotations=None,
                                        include_corners: bool = True,
                                        windows=None,
                                        min_any_view_ratio: float = 0.5,
                                        min_edge_margin_px: float = 0.0) -> dict:
    """纯 CPU 统计目标在三视角视锥内的可见率。

    口径说明（D3 Z-buffer 自遮挡标定正式口径）:
      · 给定 ``target_half_extents`` 且 ``include_corners=True``（默认）时，采用
        ``center ∪ OBB 8 角点`` 并集：只要目标中心或 8 个包围盒角点中任意一点落在某视角
        视锥内（且满足 ``min_edge_margin_px``），该帧在该视角即判可见，避免大物体边缘在框而中心
        出框、或超近距抓握时 8 角点顶出画幅而中心在框两类漏报；
      · 未给 ``target_half_extents`` 或 ``include_corners=False`` 时，退化为单中心点口径。

    输入:
      · camera_poses_by_view: 视角名到 ``(T, 4, 4)`` 相机到世界位姿序列的映射。
      · target_positions: ``(T, 3)`` 目标中心世界坐标序列。
      · intrinsics_by_view: 视角名到内参字典；缺省全部用 ``DEFAULT_INTRINSICS``。
      · target_half_extents: ``(3,)`` 目标半尺寸，给出时统计 8 角点覆盖率并与中心取并集。
      · target_rotations: 可选 ``(T, 3, 3)`` 目标旋转矩阵序列；给定后 8 角点按真实 OBB 朝向旋转。
      · include_corners: 为真且给出 ``target_half_extents`` 时启用 ``center ∪ corners`` 正式口径。
      · windows: 窗口名到 ``(start, end)`` 帧区间，如 ``{"pre_grasp": (0, 120)}``；
        每帧都会额外进入 ``all`` 窗口统计。
      · min_any_view_ratio: 三路联合可见率通过线。
      · min_edge_margin_px: 投影点距画面边界的最小像素余量，0 表示只要在框内即可。
    输出: JSON 友好字典，含 ``mode`` / ``frames`` / ``windows`` / ``per_view`` /
      ``any_view_frame_ratio`` / ``center_any_view_frame_ratio`` / ``passed``。
    失败行为: 位姿或目标数组长度不一致时抛 ValueError；视角集合为空时抛 ValueError。
    """
    if not camera_poses_by_view:
        raise ValueError("camera_poses_by_view 不能为空")
    targets = np.asarray(target_positions, dtype=np.float64).reshape(-1, 3)
    frames = targets.shape[0]
    names = list(camera_poses_by_view)
    poses = {name: np.asarray(camera_poses_by_view[name], dtype=np.float64) for name in names}
    for name, seq in poses.items():
        if seq.shape != (frames, 4, 4):
            raise ValueError(f"视角 {name} 的位姿形状应为 {(frames, 4, 4)}，实际 {seq.shape}")
    intr = intrinsics_by_view or {}
    data = {name: (intr.get(name) or DEFAULT_INTRINSICS) for name in names}
    corners = _box_corners(np.zeros(3), target_half_extents) if target_half_extents is not None else None
    corner_world = None
    if corners is not None and frames:
        if target_rotations is not None:
            rots = np.asarray(target_rotations, dtype=np.float64)
            if rots.shape != (frames, 3, 3):
                raise ValueError(f"target_rotations 形状应为 {(frames, 3, 3)}，实际 {rots.shape}")
            corner_world = targets[:, None, :] + np.einsum("tij,kj->tki", rots, corners)
        else:
            corner_world = targets[:, None, :] + corners[None, :, :]
    use_union = bool(include_corners and corners is not None)
    margin_min = float(min_edge_margin_px)

    window_slices = {"all": slice(0, frames)}
    for name in (windows or {}):
        window_slices[name] = _window_slice(windows, name, frames)

    per_view: dict = {}
    visible_by_view: dict[str, np.ndarray] = {}
    in_frame_any = np.zeros(frames, dtype=bool)
    center_in_frame_any = np.zeros(frames, dtype=bool)
    for name in names:
        uv, forward, in_frame = project_points_opengl(targets, poses[name], data[name])
        width = float(data[name]["width"])
        height = float(data[name]["height"])
        margin = np.minimum.reduce([uv[:, 0], uv[:, 1], width - 1.0 - uv[:, 0], height - 1.0 - uv[:, 1]])
        center_visible = in_frame & (margin >= margin_min)
        center_in_frame_any |= center_visible
        visible = center_visible.copy()
        entry = {
            "intrinsics": {k: float(data[name][k]) for k in ("fx", "fy", "cx", "cy", "width", "height")},
            "center_in_frame_ratio": float(center_visible.mean()) if frames else 0.0,
            "mean_forward_m": float(np.mean(forward[center_visible])) if center_visible.any() else None,
            "min_forward_m": float(np.min(forward[center_visible])) if center_visible.any() else None,
            "min_edge_margin_px": float(np.min(margin[center_visible])) if center_visible.any() else None,
        }
        if corners is not None:
            if frames:
                corner_uv, corner_forward, corner_in = project_points_opengl(
                    corner_world.reshape(-1, 3),
                    np.repeat(poses[name], corners.shape[0], axis=0), data[name])
                corner_margin = np.minimum.reduce([
                    corner_uv[:, 0], corner_uv[:, 1],
                    width - 1.0 - corner_uv[:, 0], height - 1.0 - corner_uv[:, 1],
                ])
                corner_vis = (corner_in & (corner_margin >= margin_min)).reshape(frames, corners.shape[0])
                any_corner_vis = corner_vis.any(axis=1)
                entry["corner_ratio"] = float(corner_vis.mean())
                entry["any_corner_in_frame_ratio"] = float(any_corner_vis.mean())
                entry["all_corners_frames_ratio"] = float(corner_vis.all(axis=1).mean())
                entry["corner_forward_min_m"] = float(np.min(corner_forward))
                if use_union:
                    visible = center_visible | any_corner_vis
            else:
                entry["corner_ratio"] = 0.0
                entry["any_corner_in_frame_ratio"] = 0.0
                entry["all_corners_frames_ratio"] = 0.0
                entry["corner_forward_min_m"] = None
        entry["in_frame_ratio"] = float(visible.mean()) if frames else 0.0
        visible_by_view[name] = visible
        in_frame_any |= visible
        per_view[name] = entry

    window_report: dict = {}
    for label, span in window_slices.items():
        span_any = in_frame_any[span]
        ratios = {
            name: (float(visible_by_view[name][span].mean()) if visible_by_view[name][span].size else 0.0)
            for name in names
        }
        window_report[label] = {
            "frame_range": [int(span.start), int(span.stop)],
            "frames": int(max(0, span.stop - span.start)),
            "per_view_ratio": ratios,
            "any_view_ratio": float(span_any.mean()) if span_any.size else 0.0,
        }

    any_ratio = float(in_frame_any.mean()) if frames else 0.0
    center_any_ratio = float(center_in_frame_any.mean()) if frames else 0.0
    return {
        "mode": "center_union_corners" if use_union else "center_only",
        "frames": int(frames),
        "views": names,
        "per_view": per_view,
        "windows": window_report,
        "any_view_frame_ratio": any_ratio,
        "center_any_view_frame_ratio": center_any_ratio,
        "min_any_view_ratio": float(min_any_view_ratio),
        "passed": bool(any_ratio >= float(min_any_view_ratio)),
    }


def intrinsics_from_sensors_json(sensors_payload: dict | None) -> dict[str, dict[str, float]]:
    """从 ``sensors.json`` 提取各视角内参字典，缺失或无内参矩阵的视角自动跳过。

    输入: sensors_payload: ``read_sensors_json`` 返回的字典或 ``None``。
    输出: 视角名（``head``/``left_wrist``/``right_wrist``）到内参字典的映射。
    失败行为: 非法条目跳过，不抛异常。
    """
    if not isinstance(sensors_payload, dict):
        return {}
    sensors = sensors_payload.get("sensors")
    if not isinstance(sensors, dict):
        return {}
    key_to_view = {spec["sensor_key"]: view for view, spec in R1PRO_TRIVIEW_SPECS.items()}
    parent_to_view = {spec["parent_link"]: view for view, spec in R1PRO_TRIVIEW_SPECS.items()}
    out: dict[str, dict[str, float]] = {}
    for key, entry in sensors.items():
        if not isinstance(entry, dict):
            continue
        view = key_to_view.get(str(key)) or parent_to_view.get(str(entry.get("parent_link") or ""))
        if view is None and str(key) in R1PRO_TRIVIEW_SPECS:
            view = str(key)
        mat = entry.get("intrinsics_matrix")
        width = entry.get("width")
        height = entry.get("height")
        if view is None or not isinstance(mat, list) or len(mat) != 3 or not width or not height:
            continue
        try:
            out[view] = {
                "fx": float(mat[0][0]),
                "fy": float(mat[1][1]),
                "cx": float(mat[0][2]),
                "cy": float(mat[1][2]),
                "width": float(width),
                "height": float(height),
            }
        except (IndexError, TypeError, ValueError):
            continue
    return out


def assess_run_visibility(
    run_dir: str,
    *,
    pose_provider,
    target_half_extents=None,
    min_any_view_ratio: float = 0.5,
    min_edge_margin_px: float = 0.0,
    include_corners: bool = True,
) -> dict:
    """离线评估单个运行目录的三视角可见性，不启动仿真、零 omnigibson 依赖。

    算法与依据:
      · 从 ``trajectory.npz`` 读 ``base_pose``/``object_pose``，从 ``posture.npz`` 读 ``q21``；
      · 调用外部传入的 ``pose_provider(base_poses, q21)`` 计算三视角外参（保持本模块不反向导入 runtime）；
      · 若目录含 ``record.json`` 且记录了 ``grasp_step``/``release_step``，自动切片 ``pre_grasp``/``carry`` 窗口；
      · 若目录含 ``sensors.json``，优先采用其真值内参，否则回落到 ``DEFAULT_INTRINSICS``。
    输入:
      · run_dir: 含 ``trajectory.npz`` 与 ``posture.npz`` 的运行子目录。
      · pose_provider: 可调用对象 ``(base_poses, q21) -> dict[view, (T, 4, 4)]``。
      · target_half_extents: 可选 ``(3,)`` 目标半尺寸（米）；给定后启用 ``center ∪ OBB 8 角点`` 正式口径。
      · min_any_view_ratio / min_edge_margin_px / include_corners: 透传给 ``evaluate_triview_frustum_visibility``。
    输出: JSON 友好评估字典（附 ``target_half_extents_m`` 与 ``intrinsics_source``）。
    失败行为: 缺少 ``trajectory.npz`` / ``posture.npz`` 或必要数组字段时抛 ``FileNotFoundError`` / ``ValueError``。
    """
    import os

    traj_path = os.path.join(run_dir, "trajectory.npz")
    posture_path = os.path.join(run_dir, "posture.npz")
    if not os.path.isfile(traj_path):
        raise FileNotFoundError(f"运行目录缺少 trajectory.npz: {traj_path}")
    if not os.path.isfile(posture_path):
        raise FileNotFoundError(f"运行目录缺少 posture.npz: {posture_path}")

    with np.load(traj_path, allow_pickle=False) as traj:
        for key in ("base_pose", "object_pose"):
            if key not in traj:
                raise ValueError(f"trajectory.npz 缺少 {key}: {traj_path}")
        base_poses = np.asarray(traj["base_pose"], dtype=np.float64)
        object_poses = np.asarray(traj["object_pose"], dtype=np.float64)
    with np.load(posture_path, allow_pickle=False) as posture:
        if "q21" not in posture:
            raise ValueError(f"posture.npz 缺少 q21: {posture_path}")
        q21 = np.asarray(posture["q21"], dtype=np.float64)

    count = min(int(base_poses.shape[0]), int(object_poses.shape[0]), int(q21.shape[0]))
    base_poses = base_poses[:count]
    object_poses = object_poses[:count]
    q21 = q21[:count]

    windows: dict[str, tuple[int, int]] = {}
    record_path = os.path.join(run_dir, "record.json")
    if os.path.isfile(record_path):
        with open(record_path, encoding="utf-8") as handle:
            record = json.load(handle)
        wbc = record.get("wbc") if isinstance(record, dict) and isinstance(record.get("wbc"), dict) else record
        if isinstance(wbc, dict):
            grasp = wbc.get("grasp_step")
            release = wbc.get("release_step")
            if isinstance(grasp, int) and 0 < grasp <= count:
                windows["pre_grasp"] = (0, grasp)
                end_carry = int(release) if isinstance(release, int) and grasp < release <= count else count
                if end_carry > grasp:
                    windows["carry"] = (grasp, end_carry)

    intrinsics_by_view = None
    intrinsics_source = "default_320x180"
    sensors_path = os.path.join(run_dir, "sensors.json")
    if os.path.isfile(sensors_path):
        try:
            parsed = intrinsics_from_sensors_json(read_sensors_json(sensors_path))
            if parsed:
                intrinsics_by_view = parsed
                intrinsics_source = "sensors.json"
        except (OSError, ValueError):
            pass

    half_extents = None
    if target_half_extents is not None:
        arr = np.asarray(target_half_extents, dtype=np.float64).reshape(-1)
        if arr.shape != (3,) or not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError(f"target_half_extents 需为 3 个非负有限数，实际 {target_half_extents!r}")
        half_extents = arr

    camera_poses = pose_provider(base_poses, q21)
    report = evaluate_triview_frustum_visibility(
        camera_poses,
        object_poses[:, :3, 3],
        intrinsics_by_view=intrinsics_by_view,
        target_half_extents=half_extents,
        target_rotations=object_poses[:, :3, :3] if half_extents is not None else None,
        include_corners=include_corners,
        windows=windows or None,
        min_any_view_ratio=min_any_view_ratio,
        min_edge_margin_px=min_edge_margin_px,
    )
    report["target_half_extents_m"] = None if half_extents is None else [float(v) for v in half_extents]
    report["intrinsics_source"] = intrinsics_source
    return report


def summarize_seg_instance_visibility(seg_map, id_to_name, target_names) -> dict:
    """统计 ``seg_instance`` 掩码里各目标物体的像素数、占比与 2D 质心。

    输入:
      · seg_map: ``(H, W)`` 的实例 id 数组（``int32`` 即可，会被转成数组）。
      · id_to_name: 实例 id（int 或 str）到物体名的映射。
      · target_names: 关心哪些物体名。
    输出: 每个目标名一项，含 ``pixels`` / ``pixel_ratio`` / ``centroid_uv`` /
      ``instance_ids``；未出现在画面里的目标 ``centroid_uv`` 为 ``None``。
    失败行为: ``seg_map`` 不是二维时抛 ValueError。
    """
    grid = np.asarray(seg_map)
    if grid.ndim != 2:
        raise ValueError(f"seg_map 必须是二维，实际 {grid.shape}")
    inverse: dict = {}
    for raw_id, name in (id_to_name or {}).items():
        try:
            key = int(raw_id)
        except (TypeError, ValueError):
            continue
        inverse.setdefault(str(name), []).append(key)
    total = float(grid.size)
    out: dict = {}
    for name in target_names:
        ids = inverse.get(str(name), [])
        mask = np.isin(grid, ids) if ids else np.zeros(grid.shape, dtype=bool)
        pixels = int(mask.sum())
        entry = {
            "pixels": pixels,
            "pixel_ratio": float(pixels / total) if total else 0.0,
            "centroid_uv": None,
            "instance_ids": sorted(ids),
        }
        if pixels:
            rows, cols = np.nonzero(mask)
            entry["centroid_uv"] = [float(cols.mean()), float(rows.mean())]
            entry["bbox_uv"] = [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())]
        out[str(name)] = entry
    return out


def write_sensors_json(path: str, payload: dict) -> dict:
    """把传感器元数据写成 ``sensors.json`` 并返回写盘内容。

    输入: path 目标文件路径；payload 至少含 ``sensors`` 映射。
    输出: 实际写入的字典（已补 ``format`` 字段）。
    失败行为: 目录不存在或不可写时抛 OSError。
    """
    data = dict(payload or {})
    data.setdefault("format", SENSORS_FORMAT)
    data.setdefault("sensors", {})
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=1, sort_keys=True)
        handle.write("\n")
    return data


def read_sensors_json(path: str) -> dict:
    """读取 ``sensors.json``；文件缺失或格式不符时抛 ValueError/OSError。

    输入: path 文件路径。
    输出: 解析后的字典；``format`` 字段与 ``wbog.sensors.v1`` 不一致时仍返回，由调用方判断。
    失败行为: 文件不存在抛 OSError；JSON 非法抛 ValueError。
    """
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or "sensors" not in data:
        raise ValueError(f"{path} 不是 sensors.json 结构")
    return data
