"""PnP 增广共用环境构建：按 HDF5 自带 config + 官方 schema 对齐建物理环境。

负责 OmniGibson 环境创建与外部相机装配：世界系展示相机（``review_camera``）
与随底盘相机（``base_follow_camera``）都在此处解析、挂载与取句柄。
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass

import h5py

sys.path.insert(0, "/home/binjie/BEHAVIOR-1K/OmniGibson/scripts/learning")
import replay_obs as RO  # noqa: E402

from omnigibson.envs import Environment  # noqa: E402
from omnigibson.envs.data_wrapper import (  # noqa: E402
    _add_recorded_non_kin_states_to_scene_file,
    _align_scene_object_states_with_recorded_schema,
)
from omnigibson.utils.data_utils import merge_scene_files  # noqa: E402

from wbog.core.observability.phase_profile import phase  # noqa: E402


CAMERA_ALIASES: dict[str, str] = {
    "base": "base_follow_camera",
    "center": "center_follow_camera",
    "world": "review_camera",
}


def pnp_review_camera_from_config(task_config_path: str, camera_key: str = "review_camera") -> dict:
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


def resolve_pnp_camera_from_config(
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
        return pnp_camera_spec_from_config(task_config_path, camera_key=key, robot_configs=robot_configs), key, "mount"
    return pnp_review_camera_from_config(task_config_path, camera_key=key), key, "world"


def _resolve_mount_prim_path(robot_configs: list[dict], mount: str, camera_name: str) -> str:
    """由机器人配置解析相机挂载的 prim 路径。

    输入:
      · robot_configs: HDF5 或任务 YAML 中的机器人配置列表。
      · mount: 挂载链路名；当前仅支持 ``base_link``。
      · camera_name: 相机名，作为挂载路径末段。
    输出: 返回以 ``/`` 开头的相对 prim 路径。
    失败行为: 无机器人配置、配置缺 name 或 mount 非法时抛 ``ValueError``。
    """
    if mount != "base_link":
        raise ValueError(f"base_follow_camera.mount 仅支持 base_link，收到 {mount!r}")
    if not robot_configs:
        raise ValueError("无法解析相机挂载点：机器人配置为空")
    robot = next(
        (item for item in robot_configs if str(item.get("type", "")).lower() == "r1pro"),
        robot_configs[0],
    )
    robot_name = robot.get("name")
    if not robot_name:
        raise ValueError("无法解析相机挂载点：R1Pro 配置缺少 name")
    robot_type = robot.get("type")
    prefix = f"controllable__{str(robot_type).lower()}__{robot_name}" if robot_type else str(robot_name)
    return f"/{prefix}/{mount}/{camera_name}"


def pnp_camera_spec_from_config(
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


@dataclass(frozen=True)
class PnpEnvironmentConfig:
    """建环境所需的配置与派生标识。

    字段:
      · config: 已改写好、可直接传给 ``Environment(configs=...)`` 的字典。
      · task_id: 由 HDF5 demo id 反推的任务标识。
      · task_name: 任务名。
      · recorded_scene: HDF5 里记录的原始场景字典，供 schema 对齐使用。
    """

    config: dict
    task_id: str
    task_name: str
    recorded_scene: dict


def build_environment_config(hdf5_path: str, review_camera: dict | None = None, camera_specs: list[dict] | None = None):
    """按 HDF5 自带 config 与官方 schema 装配好建环境配置（不创建仿真）。

    输入:
      · hdf5_path: BEHAVIOR 示范 HDF5，含 ``data`` 的 config 与 scene_file 属性。
      · review_camera: 旧式单个/多个相机配置，``camera_specs`` 为 None 时生效。
      · camera_specs: 项目 YAML 解析出的相机列表；``[]`` 表示纯物理零渲染。
    输出:
      · ``PnpEnvironmentConfig``，含 config 字典、任务标识、任务名与录制场景字典。
    失败行为:
      · HDF5 缺字段或场景合并失败时向上抛出。
    说明:
      · 拆出本函数是为了让配置装配可离线单测，也便于分段实测冷启动耗时。
    """
    with phase("pnp_env.hdf5_config"):
        with h5py.File(hdf5_path, "r") as f:
            config = json.loads(f["data"].attrs["config"])
            recorded_scene = json.loads(f["data"].attrs["scene_file"])
    demo_id = int(os.path.basename(hdf5_path).split("_")[-1].split(".")[0])
    task_id = RO._infer_task_id_from_demo_id(demo_id)
    task_name = RO._get_task_name_from_task_id(task_id)
    scene_model = RO._load_challenge_available_tasks()[task_name][0]["scene_model"]
    full_scene = RO._find_full_scene_file(task_name, scene_model)
    rooms = RO._load_room_instances(task_name)

    with phase("pnp_env.scene_merge"):
        merged = merge_scene_files(
            scene_a=json.load(open(full_scene, encoding="utf-8")),
            scene_b=recorded_scene,
            keep_robot_from="b",
        )
        _add_recorded_non_kin_states_to_scene_file(scene_file=merged, recorded_scene_files=[recorded_scene])

    with phase("pnp_env.config_rewrite"):
        config = _rewrite_config_for_environment(
            config, merged=merged, rooms=rooms, review_camera=review_camera, camera_specs=camera_specs)
    return PnpEnvironmentConfig(
        config=config, task_id=task_id, task_name=task_name, recorded_scene=recorded_scene)


def _rewrite_config_for_environment(
    config: dict,
    *,
    merged: dict,
    rooms: list,
    review_camera: dict | None,
    camera_specs: list[dict] | None,
) -> dict:
    """把官方 config 改写成本仓的纯物理/相机口径（原地修改后返回）。

    输入:
      · config: HDF5 自带 config 字典。
      · merged: 合并后的场景字典。
      · rooms: 需要加载的房间实例列表。
      · review_camera: 旧式相机配置。
      · camera_specs: 项目 YAML 相机列表；``[]`` 表示不挂任何相机。
    输出:
      · 同一个 config 字典（原地修改）。
    失败行为:
      · 相机挂载路径解析失败时向上抛出 ``ValueError``。
    """
    config["scene"]["scene_file"] = merged
    config["scene"]["load_room_types"] = None
    config["scene"]["load_room_instances"] = rooms
    config["objects"] = []
    config["env"]["flatten_obs_space"] = True
    config["task"]["include_obs"] = False
    if config["task"]["type"] == "BehaviorTask":
        config["task"]["online_object_sampling"] = False
        config["task"]["use_presampled_robot_pose"] = False
    for robot_cfg in config["robots"]:
        robot_cfg["obs_modalities"] = []
        robot_cfg["sensor_config"] = {}
    # 外部相机默认 modalities=[]，显式打开 rgb 以便导出关键帧。
    # camera_specs=[] 是纯物理零渲染模式，必须清空 HDF5 config 中的相机配置。
    if camera_specs == []:
        config["env"]["external_sensors"] = []
    for sensor_cfg in config["env"].get("external_sensors") or []:
        if not sensor_cfg.get("modalities"):
            sensor_cfg["modalities"] = ["rgb"]
    if camera_specs:
        # 项目 YAML 的相机优先；按 HDF5 实际机器人类型与名字改写挂载路径。
        cameras = [dict(spec) for spec in camera_specs]
        for spec in cameras:
            relative = spec.get("relative_prim_path", "")
            if relative.startswith("/base_link/"):
                spec["relative_prim_path"] = _resolve_mount_prim_path(
                    config.get("robots") or [], "base_link", relative.split("/")[-1])
        config["env"]["external_sensors"] = cameras
    elif review_camera is not None:
        cameras = review_camera if isinstance(review_camera, list) else [review_camera]
        config["env"]["external_sensors"] = cameras
    return config


def build_environment(hdf5_path: str, review_camera: dict | None = None, camera_specs: list[dict] | None = None):
    """按 HDF5 自带 config + 官方 schema 对齐建物理环境（控制器启用，30/120 Hz）。

    输入:
      · hdf5_path: BEHAVIOR 示范 HDF5，含 ``data`` 的 config 与 scene_file 属性。
      · review_camera: 旧式单个/多个相机配置，``camera_specs`` 为 None 时生效。
      · camera_specs: 项目 YAML 解析出的相机列表；``[]`` 表示纯物理零渲染。
    输出:
      · (env, task_id, task_name, recorded_scene)。
    失败行为:
      · HDF5 缺字段或场景合并失败时向上抛出；仿真内部异常原样透传。
    说明:
      · 分段计时由 ``WBOG_PHASE_PROFILE`` 开关控制，关闭时无额外开销。
    """
    built = build_environment_config(hdf5_path, review_camera=review_camera, camera_specs=camera_specs)
    with phase("pnp_env.environment_init"):
        env = Environment(configs=built.config)
    with phase("pnp_env.schema_align"):
        _align_scene_object_states_with_recorded_schema(
            scene=env.scene, recorded_scene_file=built.recorded_scene)
    return env, built.task_id, built.task_name, built.recorded_scene


def external_cameras(env):
    """返回全部可用外部相机（名称 -> 传感器），失败返回空字典。"""
    try:
        return {n: s for n, s in env._external_sensors[0].items() if s is not None}
    except Exception:  # noqa: BLE001 - 相机是可选诊断能力
        return {}
