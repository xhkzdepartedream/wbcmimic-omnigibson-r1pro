"""种子 episode 清单与环境配置装配。

本模块是从 YAML 读取种子清单与环境配置的唯一入口。``SeedManifest`` 完整承载一个
episode 的源信息（格式、控制周期、parquet、zed 视频、起始秒、里程碑帧、默认片段）
以及场景信息（默认源回放、任务配置、OmniGibson 环境装配所需的全部字段）；
``load_seed_manifest`` 只按 ``configs/seeds/*.yaml`` 读取，不含任何 episode 白名单；
``build_behavior_environment_config`` 由清单中的 ``environment`` 段装配环境配置，
结果与旧 ``seed_scene.configuration`` 逐字段一致。

平台路径（BEHAVIOR 安装根）来自 ``configs/platform/omnigibson_paths.yaml``，
路径解析以工程根或显式平台根为准，不依赖进程工作目录。本模块只装配配置字典，
不创建环境、不导入 OmniGibson、不读取 parquet 或视频。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from wbog.data.config.project_paths import PROJECT

#: 平台路径 yaml 的工程内相对位置。
PLATFORM_PATHS_RELATIVE = "configs/platform/omnigibson_paths.yaml"
#: 种子清单 yaml 的工程内相对目录。
SEEDS_RELATIVE = "configs/seeds"
#: 默认种子清单的 episode；不传 --seed 的 CLI 入口仍解析为 ep543。
DEFAULT_SEED_EPISODE = 543

#: 装配环境配置所需的 ``environment`` 子字段；缺失即视为清单非法。
_REQUIRED_ENVIRONMENT_FIELDS = (
    "backend",
    "scene_model",
    "activity_name",
    "activity_definition_id",
    "activity_instance_id",
    "restore_mode",
    "robot_config",
    "collection_base_mass_kg",
    "camera",
)
#: 环境配置里旧实现固定、无需由 yaml 承载的 env 段。
_LEGACY_ENV_CONFIG = {
    "automatic_reset": False,
    "action_frequency": 30,
    "rendering_frequency": 30,
    "physics_frequency": 120,
    "num_envs": 1,
}


@dataclass(frozen=True)
class SeedManifest:
    """一个已校验的种子 episode 清单，完整承载源信息与场景信息。

    属性:
      · seed_id: 清单标识，例如 ``ep543``。
      · episode: episode 编号。
      · source_format: 源数据格式标识。
      · control_dt_s: 源数据控制周期，单位 s。
      · data: LeRobot parquet 数据文件绝对路径。
      · video: zed 视频文件绝对路径。
      · video_start_s: 该 episode 在视频中的起始秒。
      · milestone_frames: 里程碑帧元组。
      · default_start_frame: 默认片段起始帧（含）。
      · default_end_frame: 默认片段结束帧（不含）。
      · default_source_run: 已验收的保留区源回放路径。
      · task_config: 任务清单 yaml 的工程内相对路径。
      · environment: 环境装配配置（来自清单 ``environment`` 段的只读映射）。

    与旧 ``SourceEpisode`` 逐字段对应，并额外携带源格式、默认片段与场景配置。
    """

    episode: int
    instance_id: int
    data: Path
    video: Path
    video_start_s: float
    milestone_frames: tuple[int, ...]
    default_start_frame: int
    default_end_frame: int
    # 以下字段由 yaml 清单装配；给出缺省值以兼容仅用旧字段直接构造的调用方。
    seed_id: str = ""
    source_format: str = ""
    control_dt_s: float = 0.0
    default_source_run: Path | None = None
    task_config: Path | None = None
    environment: Mapping[str, Any] | None = None

    def tro_state_path(self, behavior_root: str | Path) -> Path:
        """Resolve this seed's TRO state path from its own scene, activity and instance.

        Input: behavior_root: BEHAVIOR data root.
        Output: path to the instance's TRO state json.
        Failure: falls back to the project defaults when ``environment`` is absent
        (legacy callers), or raises ``BehaviorScenarioError`` when the file is missing.
        """
        # Module globals SCENE_NAME/TASK_NAME/resolve_tro_state_path are defined below.

        environment = self.environment if isinstance(self.environment, Mapping) else {}
        scene_name = str(environment.get("scene_model", SCENE_NAME))
        task_name = str(environment.get("activity_name", TASK_NAME))
        return resolve_tro_state_path(
            behavior_root, int(environment.get("activity_instance_id", self.instance_id)),
            scene_name=scene_name, task_name=task_name,
        )


class SeedManifestError(ValueError):
    """种子清单缺字段、字段类型错误或环境配置非法时抛出。"""


def _load_yaml(path: Path) -> dict[str, Any]:
    """读取并轻量校验一个 YAML 映射文件。

    输入: path: YAML 文件绝对路径。
    输出: 返回顶层为字典的 YAML 内容。
    失败行为: 文件不存在、YAML 解析失败或顶层不是映射时抛 ``SeedManifestError``。
    """
    if not path.is_file():
        raise SeedManifestError(f"Seed manifest not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SeedManifestError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SeedManifestError(f"Seed manifest root must be a mapping: {path}")
    return data


def _resolve_data_path(value: object, project_root: Path, field_name: str) -> Path:
    """把清单里的路径解析成绝对路径。

    输入:
      · value: YAML 中的路径字符串。
      · project_root: 工程根，用于解析相对路径。
      · field_name: 字段名，用于错误信息。
    输出: 返回绝对路径；相对路径按工程根解析。
    失败行为: value 不是非空字符串时抛 ``SeedManifestError``。
    """
    if not isinstance(value, str) or not value.strip():
        raise SeedManifestError(f"{field_name} must be a nonempty path string")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def load_seed_manifest(
    path_or_id: int | str | Path = DEFAULT_SEED_EPISODE,
    project_root: str | Path | None = None,
) -> SeedManifest:
    """按 episode 编号或显式 yaml 路径构造种子清单。

    输入:
      · path_or_id: episode 编号（对应 ``configs/seeds/ep<id>.yaml``）、相对工程根的
        yaml 路径或绝对路径；默认 ep543。
      · project_root: 工程根；None 时使用本包推导的 ``PROJECT``。
    输出: 返回已校验的 ``SeedManifest``；episode 取自清单的 ``episode_index``。
    失败行为: 未找到对应 seed 的 yaml（报“未找到 seed 配置”）、清单缺字段或字段类型错误时 抛 ``SeedManifestError``。
    """
    root = Path(project_root).expanduser().resolve() if project_root is not None else PROJECT
    if isinstance(path_or_id, (str, Path)):
        given = Path(path_or_id).expanduser()
        path = given if given.is_absolute() else root / given
    else:
        path = root / SEEDS_RELATIVE / f"ep{int(path_or_id)}.yaml"
    path = path.resolve()
    if not path.is_file():
        raise SeedManifestError(f"未找到 seed 配置: {path_or_id} ({path})")
    data = _load_yaml(path)
    try:
        seed = data["seed"]
        environment = data["environment"]
        seed_id = str(seed["seed_id"])
        episode = int(seed["episode_index"])
        source_format = str(seed["source_format"])
        control_dt_s = float(seed["control_dt_s"])
        instance_id = int(seed["instance_id"])
        data_path = _resolve_data_path(seed["source_data"], root, "seed.source_data")
        video_path = _resolve_data_path(seed["source_video"], root, "seed.source_video")
        video_start_s = float(seed["source_video_start_s"])
        milestones = tuple(int(frame) for frame in seed["milestone_frames"])
        default_clip = seed["default_segment"]
        default_start = int(default_clip["start_frame"])
        default_end = int(default_clip["end_frame"])
        default_source_run = _resolve_data_path(
            seed["default_source_run"], root, "seed.default_source_run"
        )
        task_config = _resolve_data_path(seed["task_config"], root, "seed.task_config")
    except (KeyError, TypeError, ValueError) as exc:
        raise SeedManifestError(f"Invalid seed manifest {path}: {exc}") from exc
    if len(milestones) != 4 or not default_start < default_end:
        raise SeedManifestError(f"Invalid milestones or default segment in {path}")
    if control_dt_s <= 0:
        raise SeedManifestError(f"Invalid control_dt_s in {path}")
    missing = [name for name in _REQUIRED_ENVIRONMENT_FIELDS if name not in environment]
    if missing:
        raise SeedManifestError(f"Invalid seed manifest {path}: environment lacks {missing}")
    return SeedManifest(
        seed_id=seed_id,
        episode=episode,
        instance_id=instance_id,
        source_format=source_format,
        control_dt_s=control_dt_s,
        data=data_path,
        video=video_path,
        video_start_s=video_start_s,
        milestone_frames=milestones,
        default_start_frame=default_start,
        default_end_frame=default_end,
        default_source_run=default_source_run,
        task_config=task_config,
        environment=dict(environment),
    )


def load_platform_paths(project_root: str | Path | None = None) -> dict[str, Path]:
    """从平台路径 yaml 读取 OmniGibson/BEHAVIOR 的基础路径。

    输入: project_root: 工程根；None 时使用本包推导的 ``PROJECT``。
    输出: 返回键到绝对路径的映射，至少含 ``behavior_root``。
    失败行为: 文件缺失、顶层不是映射或路径字段非法时抛 ``SeedManifestError``。
    """
    root = Path(project_root).expanduser().resolve() if project_root is not None else PROJECT
    data = _load_yaml(root / PLATFORM_PATHS_RELATIVE)
    paths = data.get("paths")
    if not isinstance(paths, Mapping):
        raise SeedManifestError(f"{PLATFORM_PATHS_RELATIVE} lacks 'paths' mapping")
    resolved: dict[str, Path] = {}
    for name, value in paths.items():
        resolved[str(name)] = _resolve_data_path(value, root, f"paths.{name}")
    if "behavior_root" not in resolved:
        raise SeedManifestError(f"{PLATFORM_PATHS_RELATIVE} lacks 'behavior_root'")
    return resolved


def build_behavior_environment_config(
    resolution: int = 256,
    instance_id: int = 188,
    project_root: str | Path | None = None,
    platform_paths: Mapping[str, Path] | None = None,
    manifest: SeedManifest | None = None,
) -> dict[str, object]:
    """按种子清单的 environment 段装配 OmniGibson env/scene/robot/task 配置。

    输入:
      · resolution: 相机图像高宽，单位像素。
      · instance_id: 活动实例号；``manifest`` 为 None 时作为默认实例号。
      · project_root: 工程根；None 时使用本包推导的 ``PROJECT``。
      · platform_paths: 已解析的平台路径；None 时从 yaml 读取。
      · manifest: 种子清单；给定时从清单读取场景/活动/实例、底盘质量、相机等配置。
    输出: 返回与旧 ``seed_scene.configuration`` 逐字段一致的配置字典。
    失败行为: ``resolution`` 非正、平台 yaml 缺失、r1pro.yaml 不可解析或清单 environment 字段非法时抛 ``SeedManifestError``。
    """
    if resolution <= 0:
        raise SeedManifestError("resolution must be positive")
    root = Path(project_root).expanduser().resolve() if project_root is not None else PROJECT
    paths = dict(platform_paths) if platform_paths is not None else load_platform_paths(root)
    behavior_root = paths["behavior_root"]

    # manifest 给定时全部由 yaml 驱动；backend/restore_mode 由清单承载并交给调用方，
    # collection_base_mass_kg 由恢复流程消费，不进入 OmniGibson 配置字典。
    backend = "omnigibson"
    scene_model = "house_double_floor_lower"
    activity_name = "putting_away_Halloween_decorations"
    definition_id = 0
    restore_mode = "tro_state"
    robot_root = "behavior"
    robot_path = "OmniGibson/omnigibson/eval/r1pro.yaml"
    aperture = 40.0
    head_sensor = "zed_link:Camera:0"
    aperture_key = "horizontal_aperture"
    mass = 250.0
    if manifest is not None:
        environment = manifest.environment
        if not isinstance(environment, Mapping):
            raise SeedManifestError("manifest.environment must be a mapping")
        backend = str(environment["backend"])
        scene_model = str(environment["scene_model"])
        activity_name = str(environment["activity_name"])
        definition_id = int(environment["activity_definition_id"])
        instance_id = int(environment["activity_instance_id"])
        restore_mode = str(environment["restore_mode"])
        robot_config = environment["robot_config"]
        if not isinstance(robot_config, Mapping):
            raise SeedManifestError("environment.robot_config must be a mapping")
        robot_root = str(robot_config["root"])
        robot_path = str(robot_config["path"])
        mass = float(environment["collection_base_mass_kg"])
        if mass <= 0:
            raise SeedManifestError("collection_base_mass_kg must be positive")
        camera = environment["camera"]
        if not isinstance(camera, Mapping):
            raise SeedManifestError("environment.camera must be a mapping")
        aperture = float(camera["head_camera_horizontal_aperture_deg"])
        head_sensor = str(camera["head_camera_sensor"])
        aperture_key = str(camera["aperture_config_key"])

    robot_base = behavior_root if robot_root == "behavior" else root / robot_root
    spec_path = robot_base / robot_path
    if not spec_path.is_file():
        raise SeedManifestError(f"r1pro.yaml not found: {spec_path}")
    try:
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SeedManifestError(f"Invalid r1pro.yaml: {exc}") from exc
    spec.pop("eval", None)
    spec["obs_modalities"] = ["proprio", "rgb"]
    spec["sensor_config"]["VisionSensor"]["sensor_kwargs"].update(
        image_height=resolution, image_width=resolution
    )
    spec["sensor_config"][head_sensor] = {
        "sensor_kwargs": {
            aperture_key: aperture,
            "image_height": resolution,
            "image_width": resolution,
        },
        "modalities": ["rgb"],
    }
    instance_dir = (
        behavior_root
        / f"datasets/2026-challenge-task-instances/scenes/{scene_model}/json"
    )
    return {
        "env": dict(_LEGACY_ENV_CONFIG),
        "scene": {
            "type": "InteractiveTraversableScene",
            "scene_model": scene_model,
            "scene_instance": None,
            "scene_file": str(
                instance_dir / f"{scene_model}_task_{activity_name}_0_0_template.json"
            ),
            "load_room_types": None,
            "load_room_instances": None,
            "include_robots": False,
        },
        "robots": [spec],
        "task": {
            "type": "BehaviorTask",
            "activity_name": activity_name,
            "activity_definition_id": definition_id,
            "activity_instance_id": instance_id,
            "online_object_sampling": False,
            "debug_object_sampling": False,
            "use_presampled_robot_pose": True,
            "randomize_presampled_pose": False,
            "highlight_task_relevant_objects": False,
            "termination_config": {"max_steps": 20000},
            "reward_config": {"r_potential": 1.0},
            "include_obs": False,
        },
    }


#: 本工程采集与回放使用的 BEHAVIOR 场景名。
SCENE_NAME = "house_double_floor_lower"

#: 本工程采集与回放使用的 BEHAVIOR 活动名。
TASK_NAME = "putting_away_Halloween_decorations"

#: 挑战赛实例目录相对 BEHAVIOR 根路径的前缀。
INSTANCE_RELATIVE_ROOT = "datasets/2026-challenge-task-instances/scenes"


class BehaviorScenarioError(FileNotFoundError):
    """TRO 状态文件不存在或场景实例目录缺失时抛出。"""


def instance_directory(behavior_root: str | Path,
                       scene_name: str = SCENE_NAME) -> Path:
    """返回指定场景的实例 json 目录。

    输入:
      · behavior_root: BEHAVIOR 数据根目录的绝对路径。
      · scene_name: 场景名，默认当前工程使用值。
    输出:
      · 返回 ``<root>/datasets/.../scenes/<scene_name>/json``。
    失败行为:
      · 路径不可拼接时抛 ``TypeError``。
    """
    return Path(behavior_root) / INSTANCE_RELATIVE_ROOT / scene_name / "json"


def resolve_tro_state_path(behavior_root: str | Path, instance_id: int,
                           scene_name: str = SCENE_NAME, task_name: str = TASK_NAME) -> Path:
    """解析某个实例的 TRO 状态文件路径。

    输入:
      · behavior_root: BEHAVIOR 数据根目录的绝对路径。
      · instance_id: 场景实例编号。
      · scene_name: 场景名，默认当前工程使用值。
      · task_name: 活动名，默认当前工程使用值。
    输出:
      · 返回存在的 TRO 状态文件绝对路径。
    失败行为:
      · 文件不存在时抛 ``BehaviorScenarioError``，消息含期望路径。
    """
    path = (
        instance_directory(behavior_root, scene_name) / f"{scene_name}_task_{task_name}_instances"
        / f"{scene_name}_task_{task_name}_0_{int(instance_id)}_template-tro_state.json"
    )
    if not path.is_file():
        raise BehaviorScenarioError(f"TRO 状态文件不存在: {path}")
    return path


def resolve_instance_template_path(behavior_root: str | Path, instance_id: int,
                                   scene_name: str = SCENE_NAME,
                                   task_name: str = TASK_NAME) -> Path:
    """解析某个实例的模板 json 路径。

    输入:
      · behavior_root: BEHAVIOR 数据根目录的绝对路径。
      · instance_id: 场景实例编号。
      · scene_name: 场景名，默认当前工程使用值。
      · task_name: 活动名，默认当前工程使用值。
    输出:
      · 返回存在的实例模板 json 绝对路径。
    失败行为:
      · 文件不存在时抛 ``BehaviorScenarioError``，消息含期望路径。
    """
    path = (
        instance_directory(behavior_root, scene_name) / f"{scene_name}_task_{task_name}_instances"
        / f"{scene_name}_task_{task_name}_0_{int(instance_id)}_template.json"
    )
    if not path.is_file():
        raise BehaviorScenarioError(f"实例模板不存在: {path}")
    return path
