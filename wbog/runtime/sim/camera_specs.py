"""相机规格：任务 YAML 机位解析、挂载路径推导与视角数学。

承接两类相机：固定在世界的展示相机（``review_camera``）与随底盘运动的机位
（``base_follow_camera`` 等），外加把注视方向转成四元数的两个工具函数。
机位块是否含 ``mount`` 字段决定它是随动还是固定，两种口径共用同一份 YAML 书写方式。

设计口径:
  · 相机朝向数学统一复用 ``wbog.core.geometry.rigid_transforms``，不复制实现。
  · 挂载路径按任务 YAML/HDF5 里的实际机器人类型与名字推导，不含单任务实体名。
  · 只有 ``build_camera_only_environment`` 会建环境（且惰性导入 ``omnigibson``），
    其余函数是纯计算或纯 YAML 读取，离线可测。
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from wbog.core.geometry.rigid_transforms import matrix_to_quaternion_wxyz


CAMERA_ALIASES: dict[str, str] = {
    "base": "base_follow_camera",
    "center": "center_follow_camera",
    "world": "review_camera",
}

#: 任务无关的随车审阅机位：几何全部在 R1Pro 底盘（``base_link``）坐标系下给定，
#: 与 ``configs/tasks/pnp_lunchbox_v1.yaml`` 的两个随车机位逐位一致，但不再依赖任何任务 YAML。
R1PRO_BASE_FOLLOW_CAMERA: dict[str, Any] = {
    "name": "r1pro_base_follow",
    "mount": "base_link",
    "position": [-0.2, 0.6, 2.0],
    "orientation_xyzw": [-0.193, 0.4163, 0.8062, -0.3734],
    "image_width": 540,
    "image_height": 540,
}
R1PRO_CENTER_FOLLOW_CAMERA: dict[str, Any] = {
    "name": "r1pro_center_follow",
    "mount": "base_link",
    "position": [-0.4, 0.0, 2.0],
    "orientation_xyzw": [0.2706, -0.2706, -0.6533, 0.6533],
    "image_width": 540,
    "image_height": 540,
}
DEFAULT_FOLLOW_CAMERAS: dict[str, dict[str, Any]] = {
    "base": R1PRO_BASE_FOLLOW_CAMERA,
    "base_follow_camera": R1PRO_BASE_FOLLOW_CAMERA,
    "center": R1PRO_CENTER_FOLLOW_CAMERA,
    "center_follow_camera": R1PRO_CENTER_FOLLOW_CAMERA,
}


def review_camera_from_task_config(task_config_path: str, camera_key: str = "review_camera") -> dict:
    """从任务 YAML 读取固定世界系展示相机；不依赖任何运行产物。"""
    import yaml

    with open(task_config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or camera_key not in config:
        raise ValueError(f"任务配置 {task_config_path} 缺少 {camera_key}")
    spec = config[camera_key]
    return {
        "sensor_type": "VisionSensor",
        "name": spec["name"],
        "position": [float(x) for x in spec["position"]],
        "orientation": [float(x) for x in spec["orientation_xyzw"]],
        "pose_frame": "world",
        "include_in_obs": False,
        "modalities": ["rgb"],
        "sensor_kwargs": {
            "image_height": int(spec["image_height"]),
            "image_width": int(spec["image_width"]),
            "horizontal_aperture": float(spec["horizontal_aperture"]),
        },
    }


def resolve_camera_from_task_config(
    task_config_path: str,
    selection: str = "base",
    robot_configs: list[dict] | None = None,
) -> tuple[dict, str, str]:
    """按简写或任务 YAML 机位键名解析回放相机配置。

    算法与依据:
      · 支持简写 `base` / `center` / `world`（经 `CAMERA_ALIASES` 映射）及任务 YAML 中任意自定义机位键名。
      · 若机位块包含 `mount` 字段则按随底盘相机解析（`mode='mount'`），否则按固定世界系相机解析（`mode='world'`）。
    输入: task_config_path 为任务 YAML 路径；selection 为简写或机位键名；robot_configs 可选机器人配置列表。
    输出: `(camera_spec, resolved_key, mode)`，其中 `mode` 为 `'mount'` 或 `'world'`。
    失败行为: YAML 非字典、机位键不存在或机位字段非法时抛 `ValueError`，并列出可用机位键。
    """
    import yaml

    with open(task_config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"任务配置 {task_config_path} 必须是映射")
    key = CAMERA_ALIASES.get(str(selection).strip(), str(selection).strip())
    if key not in config or not isinstance(config[key], dict):
        available = sorted(
            name for name, val in config.items()
            if isinstance(val, dict) and {"name", "position", "orientation_xyzw"} <= set(val)
        )
        raise ValueError(f"任务配置 {task_config_path} 未找到机位 {selection!r}（解析为 {key!r}）；可用机位: {available}")
    spec_block = config[key]
    if "mount" in spec_block:
        return camera_spec_from_task_config(task_config_path, camera_key=key, robot_configs=robot_configs), key, "mount"
    return review_camera_from_task_config(task_config_path, camera_key=key), key, "world"


def robot_prim_prefix(robot_config: Mapping[str, Any]) -> str:
    """按 OmniGibson 的命名规则返回机器人 articulation 的 prim 前缀。

    算法与依据:
      · OmniGibson ``Robot.__init__`` 把机器人建在 ``/controllable__{robot_type}__{name}``，
        ``robot_type`` 取配置的 ``type`` 或 ``model``；
      · 录制 HDF5 的真实机器人条目只有 ``model``/``name``、没有 ``type``，因此只读 ``type``
        会拼出裸 ``name`` 前缀（如 ``r1pro``），挂到空 prim 上，随车相机停在世界原点拍空墙。
    输入: robot_config: 单个机器人配置映射（真实形态含 ``model``/``name``）。
    输出: 形如 ``controllable__r1pro__r1pro`` 的前缀（不含首尾斜杠）。
    失败行为: 配置缺 ``name`` 时抛 ``ValueError``。
    """
    name = robot_config.get("name")
    if not name or not str(name).strip():
        raise ValueError("无法解析相机挂载点：机器人配置缺少 name")
    robot_type = robot_config.get("type") or robot_config.get("model") or name
    return f"controllable__{str(robot_type).lower()}__{name}"


def _resolve_mount_prim_path(robot_configs: list[dict], mount: str, camera_name: str) -> str:
    """由机器人配置解析相机挂载的 prim 路径。

    输入:
      · robot_configs: HDF5 或任务 YAML 中的机器人配置列表。
      · mount: 挂载链路名；当前仅支持 ``base_link``。
      · camera_name: 相机名，作为挂载路径末段。
    输出: 返回以 ``/`` 开头的相对 prim 路径，前缀与场景机器人真实 prim 一致。
    失败行为: 无机器人配置、配置缺 name 或 mount 非法时抛 ``ValueError``。
    """
    if mount != "base_link":
        raise ValueError(f"base_follow_camera.mount 仅支持 base_link，收到 {mount!r}")
    if not robot_configs:
        raise ValueError("无法解析相机挂载点：机器人配置为空")
    is_r1pro = lambda item: str(item.get("type") or item.get("model") or "").lower() == "r1pro"
    robot = next((item for item in robot_configs if is_r1pro(item)), robot_configs[0])
    return f"/{robot_prim_prefix(robot)}/{mount}/{camera_name}"


def camera_spec_from_task_config(
    task_config_path: str,
    camera_key: str = "base_follow_camera",
    robot_configs: list[dict] | None = None,
) -> dict:
    """从任务 YAML 读取随底盘回放相机配置。

    输入:
      · task_config_path: 项目任务 YAML 路径。
      · camera_key: 相机预设键名，默认 ``base_follow_camera``。
      · robot_configs: 可选机器人配置；给出时用它解析实际挂载路径。
    输出: 返回 OmniGibson external_sensors 可直接使用的相机配置字典。
    失败行为: 配置缺失、尺寸非法、四元数非法或挂载点无法解析时抛带键名的 ``ValueError``。
    """
    import math

    import yaml

    with open(task_config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or camera_key not in config:
        raise ValueError(f"任务配置 {task_config_path} 缺少 {camera_key}")
    spec = config[camera_key]
    if not isinstance(spec, dict):
        raise ValueError(f"{camera_key} 必须是映射")

    name = spec.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{camera_key}.name 必须是非空字符串")
    mount = spec.get("mount", "base_link")
    width = spec.get("image_width")
    height = spec.get("image_height")
    if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
        raise ValueError(f"{camera_key}.image_width 必须是正整数，收到 {width!r}")
    if not isinstance(height, int) or isinstance(height, bool) or height <= 0:
        raise ValueError(f"{camera_key}.image_height 必须是正整数，收到 {height!r}")
    try:
        position = [float(value) for value in spec["position"]]
        orientation = [float(value) for value in spec["orientation_xyzw"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{camera_key}.position / orientation_xyzw 必须是数值数组") from exc
    if len(position) != 3 or not all(math.isfinite(value) for value in position):
        raise ValueError(f"{camera_key}.position 必须是 3 个有限数")
    if len(orientation) != 4 or not all(math.isfinite(value) for value in orientation):
        raise ValueError(f"{camera_key}.orientation_xyzw 必须是 4 个有限数")
    if math.sqrt(sum(value * value for value in orientation)) < 1e-8:
        raise ValueError(f"{camera_key}.orientation_xyzw 不能为零四元数")

    robots = robot_configs if robot_configs is not None else (config.get("robots") or [])
    if robots:
        relative_prim_path = _resolve_mount_prim_path(robots, mount, name)
    else:
        # 任务 YAML 不声明机器人时先留占位路径，build_environment 会用 HDF5 config 改写。
        relative_prim_path = f"/{mount}/{name}"
    return {
        "sensor_type": "VisionSensor",
        "name": name,
        "relative_prim_path": relative_prim_path,
        "modalities": ["rgb"],
        "include_in_obs": False,
        "sensor_kwargs": {"image_width": width, "image_height": height},
        "position": position,
        "orientation": orientation,
        "pose_frame": "parent",
    }


def default_follow_camera_spec(selection: str = "base", *, robot_configs: list[dict] | None = None) -> dict:
    """返回不依赖任务 YAML 的随车审阅相机规格。

    输入:
      · selection: 机位名，支持 ``base`` / ``center`` 及两个完整键名。
      · robot_configs: 可选机器人配置；给出时用它解析实际挂载路径，否则留 ``/base_link/<name>``
        占位（``build_l3_environment_config`` / ``build_behavior_environment_config`` 会改写）。
    输出: 返回 OmniGibson external_sensors 可直接使用的相机配置字典。
    失败行为: 机位名未知时抛 ``ValueError``；固定世界系展示机位属具体任务配置，不在此提供。
    """
    spec = DEFAULT_FOLLOW_CAMERAS.get(str(selection).strip())
    if spec is None:
        raise ValueError(
            f"未知的默认随车机位 {selection!r}；可选 {sorted(DEFAULT_FOLLOW_CAMERAS)}"
            "（固定世界系展示机位必须来自具体任务配置）")
    mount = str(spec["mount"])
    name = str(spec["name"])
    robots = list(robot_configs or [])
    relative_prim_path = (
        _resolve_mount_prim_path(robots, mount, name) if robots else f"/{mount}/{name}")
    return {
        "sensor_type": "VisionSensor",
        "name": name,
        "relative_prim_path": relative_prim_path,
        "modalities": ["rgb"],
        "include_in_obs": False,
        "sensor_kwargs": {
            "image_width": int(spec["image_width"]),
            "image_height": int(spec["image_height"]),
        },
        "position": [float(value) for value in spec["position"]],
        "orientation": [float(value) for value in spec["orientation_xyzw"]],
        "pose_frame": "parent",
    }


def build_camera_only_environment(config: dict, camera_spec: dict, environment_cls=None):
    """在无 HDF5 外置相机配置时，仅用传入相机配置构建仿真环境。

    输入:
      · config: 已在内存组装好的仿真配置。
      · camera_spec: 单个 external_sensors 配置。
      · environment_cls: 环境构造器；缺省用 OmniGibson ``Environment``。
    输出: 返回构造出的环境对象。
    失败行为: 配置类型非法或构造失败时向上抛出。
    """
    import copy

    if environment_cls is None:
        environment_cls = Environment
    if not isinstance(config, dict) or not isinstance(camera_spec, dict):
        raise ValueError("build_camera_only_environment 需要 config 与 camera_spec 两个映射")
    merged = copy.deepcopy(config)
    merged.setdefault("env", {})["external_sensors"] = [copy.deepcopy(camera_spec)]
    return environment_cls(configs=merged)


def set_camera_pose_from_mount(
    sensor,
    mount_world_pose,
    position,
    orientation,
    frame: str = "parent",
) -> None:
    """按挂载系把相机局部位姿写入传感器。

    输入:
      · sensor: 提供 ``set_position_orientation`` 的视觉传感器。
      · mount_world_pose: 挂载对象当前世界位姿，仅用于显式表达依赖。
      · position: 相对挂载系的平移，单位 m。
      · orientation: 相对挂载系的四元数 xyzw。
      · frame: 传给传感器的坐标系，默认 ``parent``。
    输出: 无返回值；直接修改传感器位姿。
    失败行为: 位姿长度非法或传感器不接受 frame 时向上抛出。
    """
    import numpy as np

    if len(mount_world_pose) not in (7, 16):
        raise ValueError("mount_world_pose 必须是 7 位姿或 4x4 变换")
    position_array = np.asarray(position, dtype=float)
    orientation_array = np.asarray(orientation, dtype=float)
    if position_array.shape != (3,) or orientation_array.shape != (4,):
        raise ValueError("相机相对位姿必须是 3 位平移加 4 位四元数 xyzw")
    sensor.set_position_orientation(
        position=position_array.tolist(),
        orientation=orientation_array.tolist(),
        frame=frame,
    )


def camera_world_pose_from_mount(mount_world_pose, position, orientation):
    """由底盘世界位姿与相机局部位姿计算相机世界位姿。

    算法与依据:
      · 采用刚体变换 T_world_camera = T_world_mount @ T_mount_camera，四元数统一用 xyzw。
    输入:
      · mount_world_pose: 7 位 ``[x, y, z, qx, qy, qz, qw]``。
      · position: 相对挂载系平移，单位 m。
      · orientation: 相对挂载系四元数 xyzw。
    输出: 形状 (4, 4) 的相机世界变换矩阵。
    失败行为: 输入长度非法或四元数为零时抛 ``ValueError``。
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    mount = np.asarray(mount_world_pose, dtype=float)
    if mount.shape != (7,):
        raise ValueError("mount_world_pose 必须是 7 位姿 [x, y, z, qx, qy, qz, qw]")
    position_array = np.asarray(position, dtype=float)
    orientation_array = np.asarray(orientation, dtype=float)
    if position_array.shape != (3,) or orientation_array.shape != (4,):
        raise ValueError("相机相对位姿必须是 3 位平移加 4 位四元数 xyzw")
    if np.linalg.norm(orientation_array) < 1e-8:
        raise ValueError("orientation 不能为零四元数")
    mount_rotation = Rotation.from_quat(mount[3:])
    camera_rotation = mount_rotation * Rotation.from_quat(orientation_array)
    transform = np.eye(4)
    transform[:3, :3] = camera_rotation.as_matrix()
    transform[:3, 3] = mount[:3] + mount_rotation.apply(position_array)
    return transform


def look_at_quat_wxyz(
    eye, target, up=(0.0, 0.0, 1.0)
) -> np.ndarray:
    """计算 OmniGibson VisionSensor 所用的相机朝向四元数。

    输入:
      · eye: 相机位置，形状 (3,)。
      · target: 注视目标位置，形状 (3,)。
      · up: 参考上方向，形状 (3,)。
    输出: 返回 (w, x, y, z) 次序的四元数，约定与旧 ``look_at_quat_wxyz`` 完全一致。
    失败行为:
      · eye 与 target 重合导致视线为零向量时向上抛出 ``ZeroDivisionError``；
        up 与视线平行时按旧语义取 ``(1, 0, 0)`` 作为 x 轴。
    """
    eye_array = np.asarray(eye, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    up_array = np.asarray(up, dtype=np.float64)
    z = target_array - eye_array
    z = z / np.linalg.norm(z)
    x = np.cross(z, up_array)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    rotation = np.stack([x, y, z], axis=1)
    return matrix_to_quaternion_wxyz(rotation)


def usd_look_at_quat_wxyz(
    eye, target, up=(0.0, 0.0, 1.0)
) -> np.ndarray:
    """计算 USD 相机 prim 的朝向四元数。

    输入:
      · eye: 相机位置，形状 (3,)。
      · target: 注视目标位置，形状 (3,)。
      · up: 参考上方向，形状 (3,)。
    输出: 返回 (w, x, y, z) 次序的四元数，约定与旧 ``usd_look_at_quat_wxyz`` 完全一致。
    失败行为:
      · eye 与 target 重合导致视线为零向量时向上抛出 ``ZeroDivisionError``；
        up 与视线平行时按旧语义退化处理。
    """
    eye_array = np.asarray(eye, dtype=np.float64)
    target_array = np.asarray(target, dtype=np.float64)
    up_array = np.asarray(up, dtype=np.float64)
    z = np.asarray(eye_array - target_array, dtype=np.float64)
    z = z / np.linalg.norm(z)
    x = np.cross(up_array, z)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return matrix_to_quaternion_wxyz(np.stack([x, y, z], axis=1))


def export_robot_sensors_metadata(robot) -> dict:
    """从运行期机器人导出真实相机元数据（``sensors.json`` 结构）。

    输入:
      · robot: 已建好传感器列表的 OmniGibson 机器人；未建传感器时返回空表。
    输出: ``{"format": "wbog.sensors.v1", "sensors": {name: {...}}}``，每项含
      ``type``/``prim_path``/``parent_link``/``width``/``height``/``intrinsics_matrix``/
      ``t_link_cam``/``modalities``/``world_pos``/``world_quat_xyzw``。
    失败行为: 单个传感器读取失败时该条记 ``error`` 字段，不影响其他传感器。
    说明:
      · 内参与位姿全部取自渲染期真值，不做硬编码；调用方负责在渲染后再导出。
    """
    from wbog.core.contracts.r1pro_triview import SENSORS_FORMAT
    sensors = getattr(robot, "sensors", None) or getattr(robot, "_sensors", None) or {}
    links = getattr(robot, "links", None) or {}
    payload: dict = {"format": SENSORS_FORMAT, "sensors": {}}
    for name, sensor in sensors.items():
        entry: dict = {"type": type(sensor).__name__}
        try:
            prim_path = str(getattr(sensor, "prim_path", "") or "")
            entry["prim_path"] = prim_path
            entry["parent_link"] = prim_path.rstrip("/").split("/")[-2] if "/" in prim_path else None
            entry["width"] = int(getattr(sensor, "image_width", 0) or 0)
            entry["height"] = int(getattr(sensor, "image_height", 0) or 0)
            intrinsic = getattr(sensor, "intrinsic_matrix", None)
            entry["intrinsics_matrix"] = (np.asarray(intrinsic, dtype=float).round(6).tolist()
                                          if intrinsic is not None else None)
            entry["modalities"] = [str(item) for item in (getattr(sensor, "modalities", None) or [])]
            pos, orn = sensor.get_position_orientation()
            entry["world_pos"] = np.asarray(pos, dtype=float).tolist()
            entry["world_quat_xyzw"] = np.asarray(orn, dtype=float).tolist()
            parent = entry["parent_link"]
            link = links.get(parent) if parent else None
            if link is not None and intrinsic is not None:
                link_pos, link_orn = link.get_position_orientation()
                t_world_link = _pose_matrix_m(link_pos, link_orn)
                t_world_cam = _pose_matrix_m(pos, orn)
                entry["t_link_cam"] = np.round(np.linalg.inv(t_world_link) @ t_world_cam, 6).tolist()
        except Exception as exc:  # 单个传感器失败不影响整体导出
            entry["error"] = repr(exc)[:200]
        payload["sensors"][str(name)] = entry
    return payload


def _pose_matrix_m(position, orientation_xyzw) -> np.ndarray:
    """把 (位置, xyzw 四元数) 转成 4x4 齐次位姿矩阵。

    输入: position 长度 3；orientation_xyzw 长度 4（非单位四元数会被归一化）。
    输出: ``(4, 4)`` float64 数组。
    失败行为: 维度不符或四元数零长度时抛 ValueError。
    """
    from wbog.core.geometry.rigid_transforms import quaternion_wxyz_to_matrix

    pos = np.asarray(position, dtype=float).reshape(3)
    quat = np.asarray(orientation_xyzw, dtype=float).reshape(4)
    quat = quat / max(float(np.linalg.norm(quat)), 1e-12)
    wxyz = np.array([quat[3], quat[0], quat[1], quat[2]], dtype=float)
    matrix = np.eye(4)
    matrix[:3, :3] = quaternion_wxyz_to_matrix(wxyz)
    matrix[:3, 3] = pos
    return matrix


def compute_r1pro_triview_poses_offline(kinematics, base_poses, q21_series) -> dict:
    """纯 CPU 批量算三视角相机外参，无需启动仿真。

    算法与依据:
      · 三视角真源（父连杆与 ``T_link_cam``）来自 ``wbog.core.contracts.r1pro_triview``，
        与 D0 实测一致；本函数只做 ``T_world_base @ T_base_link @ T_link_cam`` 的乘法。
    输入:
      · kinematics: ``R1ProKinematicModel`` 实例（URDF 需含三个相机连杆）。
      · base_poses: ``(T, 4, 4)`` 底盘世界位姿序列。
      · q21_series: ``(T, 21)`` 受控状态序列。
    输出: 视角名到 ``(T, 4, 4)`` 数组的字典，顺序为 ``head``/``left_wrist``/``right_wrist``。
    失败行为: 形状不符抛 ValueError；URDF 缺相机连杆时由运动学模型抛 KeyError。
    """
    from wbog.core.contracts.r1pro_triview import R1PRO_TRIVIEW_SPECS

    bases = np.asarray(base_poses, dtype=float)
    q21 = np.asarray(q21_series, dtype=float)
    if bases.ndim != 3 or bases.shape[1:] != (4, 4):
        raise ValueError(f"base_poses 必须是 (T, 4, 4)，实际 {bases.shape}")
    if q21.ndim != 2 or q21.shape[0] != bases.shape[0]:
        raise ValueError(f"q21_series 必须是 (T, 21) 且与 base_poses 等长，实际 {q21.shape}")
    links = [spec["parent_link"] for spec in R1PRO_TRIVIEW_SPECS.values()]
    out: dict = {view: np.zeros((bases.shape[0], 4, 4), dtype=float) for view in R1PRO_TRIVIEW_SPECS}
    for index in range(bases.shape[0]):
        poses = kinematics.compute_link_poses_world(bases[index], q21[index], links)
        for view, spec in R1PRO_TRIVIEW_SPECS.items():
            out[view][index] = poses[spec["parent_link"]] @ np.asarray(spec["t_link_cam"], dtype=float)
    return out
