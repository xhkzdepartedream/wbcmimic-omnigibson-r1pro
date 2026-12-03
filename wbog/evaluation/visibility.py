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
                                        windows=None,
                                        min_any_view_ratio: float = 0.5,
                                        min_edge_margin_px: float = 0.0) -> dict:
    """纯 CPU 统计目标在三视角视锥内的可见率。

    输入:
      · camera_poses_by_view: 视角名到 ``(T, 4, 4)`` 相机到世界位姿序列的映射。
      · target_positions: ``(T, 3)`` 目标中心世界坐标序列。
      · intrinsics_by_view: 视角名到内参字典；缺省全部用 ``DEFAULT_INTRINSICS``。
      · target_half_extents: ``(3,)`` 目标半尺寸，给出时额外统计 8 角点覆盖率与边界余量。
      · windows: 窗口名到 ``(start, end)`` 帧区间，如 ``{"pre_grasp": (0, 120)}``；
        每帧都会额外进入 ``all`` 窗口统计。
      · min_any_view_ratio: 三路联合可见率通过线。
      · min_edge_margin_px: 中心点距画面边界的最小像素余量，0 表示只要在框内即可。
    输出: JSON 友好字典，含 ``frames`` / ``windows`` / ``per_view`` / ``any_view`` /
      ``any_view_visible_ratio`` / ``passed``。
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

    window_slices = {"all": slice(0, frames)}
    for name in (windows or {}):
        window_slices[name] = _window_slice(windows, name, frames)

    per_view: dict = {}
    in_frame_any = np.zeros(frames, dtype=bool)
    for name in names:
        uv, forward, in_frame = project_points_opengl(targets, poses[name], data[name])
        width = float(data[name]["width"])
        height = float(data[name]["height"])
        margin = np.minimum.reduce([uv[:, 0], uv[:, 1], width - 1.0 - uv[:, 0], height - 1.0 - uv[:, 1]])
        visible = in_frame & (margin >= float(min_edge_margin_px))
        in_frame_any |= visible
        entry = {
            "intrinsics": {k: float(data[name][k]) for k in ("fx", "fy", "cx", "cy", "width", "height")},
            "in_frame_ratio": float(visible.mean()) if frames else 0.0,
            "mean_forward_m": float(np.mean(forward[visible])) if visible.any() else None,
            "min_forward_m": float(np.min(forward[visible])) if visible.any() else None,
            "min_edge_margin_px": float(np.min(margin[visible])) if visible.any() else None,
        }
        if corners is not None:
            corner_uv, corner_forward, corner_in = project_points_opengl(
                (targets[:, None, :] + corners[None, :, :]).reshape(-1, 3),
                np.repeat(poses[name], corners.shape[0], axis=0), data[name])
            corner_in = corner_in.reshape(frames, corners.shape[0])
            entry["corner_ratio"] = float(corner_in.mean()) if frames else 0.0
            entry["all_corners_frames_ratio"] = float(corner_in.all(axis=1).mean()) if frames else 0.0
            entry["corner_forward_min_m"] = (float(np.min(corner_forward)) if corner_forward.size else None)
        per_view[name] = entry

    window_report: dict = {}
    for label, span in window_slices.items():
        span_any = in_frame_any[span]
        ratios: dict = {}
        for name in names:
            if label == "all":
                ratios[name] = per_view[name]["in_frame_ratio"]
                continue
            _, _, sub = project_points_opengl(targets[span], poses[name][span], data[name])
            ratios[name] = float(sub.mean()) if sub.size else 0.0
        window_report[label] = {
            "frame_range": [int(span.start), int(span.stop)],
            "frames": int(max(0, span.stop - span.start)),
            "per_view_ratio": ratios,
            "any_view_ratio": float(span_any.mean()) if span_any.size else 0.0,
        }

    any_ratio = float(in_frame_any.mean()) if frames else 0.0
    return {
        "frames": int(frames),
        "views": names,
        "per_view": per_view,
        "windows": window_report,
        "any_view_frame_ratio": any_ratio,
        "min_any_view_ratio": float(min_any_view_ratio),
        "passed": bool(any_ratio >= float(min_any_view_ratio)),
    }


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
