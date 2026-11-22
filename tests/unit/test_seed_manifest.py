"""种子清单 YAML 加载与环境配置装配的单元测试。

覆盖：三个 seed 逐字段解析、移除白名单后任意 episode 可读、缺失字段拒绝、
环境配置逐字段与旧 seed_scene.configuration 一致、默认 CLI 种子保持 ep543、
alternate scene 清单可由同一加载器构造环境配置。
环境配置测试用临时构造的 BEHAVIOR 根与 r1pro.yaml，不依赖本机 BEHAVIOR 安装。
"""
import copy
import tempfile
import unittest
from pathlib import Path

import yaml

from wbog.data.config import seed_manifest as sm
from wbog.data.config.project_paths import CONFIGS

SOURCE_FORMAT = "behavior_r1pro_23_action_61_state"
CONTROL_DT = 0.03333333333333333
TASK_CONFIG = "configs/tasks/close_drawer_r05.yaml"

EXPECTED = {
    543: {
        "seed_id": "ep543",
        "instance_id": 188,
        "source_data": "data/behavior/ep543/data/chunk-002/file-009.parquet",
        "source_video": "data/behavior/ep543/videos/observation.rgb.zed_link_camera_0/chunk-002/file-026.mp4",
        "source_video_start_s": 1909.5,
        "milestone_frames": (4451, 4641, 4793, 4919),
        "default_segment": (4451, 4919),
        "default_source_run": "outputs/retained/ep543/source",
    },
    577: {
        "seed_id": "ep577",
        "instance_id": 241,
        "source_data": "data/behavior/ep577/data/chunk-002/file-011.parquet",
        "source_video": "data/behavior/ep577/videos/observation.rgb.zed_link_camera_0/chunk-002/file-032.mp4",
        "source_video_start_s": 1495.0333333333333,
        "milestone_frames": (6690, 6930, 7130, 7197),
        "default_segment": (6900, 7111),
        "default_source_run": "outputs/retained/ep577/source",
    },
}


def _environment(instance_id, scene="house_double_floor_lower",
                 activity="putting_away_Halloween_decorations", definition=0):
    """构造一份 environment 段。
    输入: instance_id 及可选场景/活动/定义号。
    输出: 环境配置字典。
    失败行为: 无外部 I/O，正常输入不抛异常。
    """
    return {
        "backend": "omnigibson",
        "scene_model": scene,
        "activity_name": activity,
        "activity_definition_id": definition,
        "activity_instance_id": instance_id,
        "restore_mode": "tro_state",
        "robot_config": {
            "root": "behavior",
            "path": "OmniGibson/omnigibson/eval/r1pro.yaml",
        },
        "collection_base_mass_kg": 250.0,
        "camera": {
            "head_camera_sensor": "zed_link:Camera:0",
            "head_camera_horizontal_aperture_deg": 40.0,
            "aperture_config_key": "horizontal_aperture",
        },
    }


def _manifest_dict(episode, expected):
    """构造一份完整 manifest 字典。
    输入: episode 编号与期望字段映射。
    输出: 包含 seed 与 environment 的字典。
    失败行为: 无外部 I/O，正常输入不抛异常。
    """
    return {
        "seed": {
            "seed_id": expected["seed_id"],
            "episode_index": episode,
            "source_format": SOURCE_FORMAT,
            "control_dt_s": CONTROL_DT,
            "instance_id": expected["instance_id"],
            "source_data": expected["source_data"],
            "source_video": expected["source_video"],
            "source_video_start_s": expected["source_video_start_s"],
            "milestone_frames": list(expected["milestone_frames"]),
            "default_segment": {
                "start_frame": expected["default_segment"][0],
                "end_frame": expected["default_segment"][1],
            },
            "default_source_run": expected["default_source_run"],
            "task_config": TASK_CONFIG,
        },
        "environment": _environment(expected["instance_id"]),
    }


def _fake_project_root(base: Path) -> Path:
    """在临时目录里构造含种子 yaml 与平台 yaml 的假工程根。
    输入: base 临时目录。
    输出: 同一 base 路径，已写入 configs/seeds 与 configs/platform。
    失败行为: 输入非法或写文件失败抛异常。
    """
    for episode, expected in EXPECTED.items():
        path = base / "configs" / "seeds" / f"ep{episode}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(_manifest_dict(episode, expected)), encoding="utf-8"
        )
    (base / "configs" / "platform").mkdir(parents=True, exist_ok=True)
    return base


def _prepare_fake_behavior(root: Path, r1pro_spec):
    """在假工程根里建 behavior 根、r1pro.yaml 与平台路径 yaml。
    输入: root 假工程根，r1pro_spec 机器人配置。
    输出: behavior 根路径。
    失败行为: 写文件失败抛异常。
    """
    behavior = root / "behavior"
    spec_path = behavior / "OmniGibson/omnigibson/eval/r1pro.yaml"
    spec_path.parent.mkdir(parents=True)
    spec_path.write_text(yaml.safe_dump(r1pro_spec), encoding="utf-8")
    platform = root / "configs" / "platform" / "omnigibson_paths.yaml"
    platform.write_text(yaml.safe_dump({"paths": {"behavior_root": str(behavior)}}))
    return behavior


def _r1pro_spec():
    """返回测试用的最小 r1pro.yaml 内容。
    输出: r1pro 配置字典。
    失败行为: 无。
    """
    return {
        "eval": {"should_be_removed": True},
        "obs_modalities": ["proprio"],
        "sensor_config": {
            "VisionSensor": {"sensor_kwargs": {"image_height": 1, "image_width": 1}}
        },
        "action_normalization": {"enabled": True},
    }


def _legacy_configuration(resolution, instance_id, behavior,
                          scene="house_double_floor_lower",
                          activity="putting_away_Halloween_decorations", definition=0):
    """复刻旧 seed_scene.configuration 的逐字段输出，用作对照基准。
    输入: 分辨率、实例号、behavior 根与可选场景/活动/定义号。
    输出: 旧语义的环境配置字典。
    失败行为: r1pro.yaml 缺失或解析失败时抛异常。
    """
    spec = yaml.safe_load(
        (behavior / "OmniGibson/omnigibson/eval/r1pro.yaml").read_text()
    )
    spec.pop("eval", None)
    spec["obs_modalities"] = ["proprio", "rgb"]
    spec["sensor_config"]["VisionSensor"]["sensor_kwargs"].update(
        image_height=resolution, image_width=resolution
    )
    spec["sensor_config"]["zed_link:Camera:0"] = {
        "sensor_kwargs": {
            "horizontal_aperture": 40.0,
            "image_height": resolution,
            "image_width": resolution,
        },
        "modalities": ["rgb"],
    }
    instance_dir = (
        behavior
        / f"datasets/2026-challenge-task-instances/scenes/{scene}/json"
    )
    return {
        "env": {
            "automatic_reset": False, "action_frequency": 30,
            "rendering_frequency": 30, "physics_frequency": 120, "num_envs": 1,
        },
        "scene": {
            "type": "InteractiveTraversableScene", "scene_model": scene,
            "scene_instance": None,
            "scene_file": str(
                instance_dir / f"{scene}_task_{activity}_0_0_template.json"
            ),
            "load_room_types": None, "load_room_instances": None,
            "include_robots": False,
        },
        "robots": [spec],
        "task": {
            "type": "BehaviorTask", "activity_name": activity,
            "activity_definition_id": definition,
            "activity_instance_id": instance_id,
            "online_object_sampling": False, "debug_object_sampling": False,
            "use_presampled_robot_pose": True, "randomize_presampled_pose": False,
            "highlight_task_relevant_objects": False,
            "termination_config": {"max_steps": 20000},
            "reward_config": {"r_potential": 1.0}, "include_obs": False,
        },
    }


def _instance_id_and_manifest(root, episode):
    """构造 (实例号, 清单) 供环境装配对照。
    输入: root 假工程根，episode 编号。
    输出: (instance_id, SeedManifest) 元组。
    失败行为: 清单非法时抛异常。
    """
    manifest = sm.load_seed_manifest(episode, project_root=root)
    return EXPECTED[episode]["instance_id"], manifest


class SeedManifestTests(unittest.TestCase):
    """种子清单与环境配置装配测试，全部走临时文件，不启动仿真。"""

    def test_both_seeds_match_baseline_field_by_field(self):
        """两个 seed 的路径、instance、起点、里程碑、默认片段逐字段等于基线。
        输入: 临时假工程根。
        输出: 全部字段断言成立。
        失败行为: 任一字段漂移时断言失败。
        """
        with tempfile.TemporaryDirectory() as directory:
            root = _fake_project_root(Path(directory))
            for episode, expected in EXPECTED.items():
                with self.subTest(episode=episode):
                    manifest = sm.load_seed_manifest(episode, project_root=root)
                    self.assertEqual(manifest.seed_id, expected["seed_id"])
                    self.assertEqual(manifest.episode, episode)
                    self.assertEqual(manifest.source_format, SOURCE_FORMAT)
                    self.assertAlmostEqual(manifest.control_dt_s, CONTROL_DT)
                    self.assertEqual(manifest.instance_id, expected["instance_id"])
                    self.assertEqual(manifest.data, root / expected["source_data"])
                    self.assertEqual(manifest.video, root / expected["source_video"])
                    self.assertAlmostEqual(manifest.video_start_s, expected["source_video_start_s"])
                    self.assertEqual(manifest.milestone_frames, expected["milestone_frames"])
                    self.assertEqual(
                        (manifest.default_start_frame, manifest.default_end_frame),
                        expected["default_segment"],
                    )
                    self.assertEqual(manifest.default_source_run, root / expected["default_source_run"])
                    self.assertEqual(manifest.task_config, root / TASK_CONFIG)
                    self.assertEqual(manifest.environment["collection_base_mass_kg"], 250.0)

    def test_no_hardcoded_seed_whitelist(self):
        """任意 episode（如 9999）的清单都能被同一加载器读出，无 543/577 白名单。
        输入: 临时构造的 episode_index=9999 的 yaml。
        输出: 清单加载成功，字段解析正确。
        失败行为: 旧白名单实现会因不支持该 episode 而失败。
        """
        with tempfile.TemporaryDirectory() as directory:
            root = _fake_project_root(Path(directory))
            expected = {
                "seed_id": "ep9999", "instance_id": 999,
                "source_data": "data/behavior/ep9999/data/chunk-000/file-000.parquet",
                "source_video": "data/behavior/ep9999/videos/observation.rgb.zed_link_camera_0/chunk-000/file-000.mp4",
                "source_video_start_s": 1.25,
                "milestone_frames": (1, 2, 3, 4),
                "default_segment": (1, 4),
                "default_source_run": "outputs/retained/ep9999/source",
            }
            path = root / "configs" / "seeds" / "ep9999.yaml"
            path.write_text(yaml.safe_dump(_manifest_dict(9999, expected)), encoding="utf-8")
            manifest = sm.load_seed_manifest(9999, project_root=root)
            self.assertEqual(manifest.episode, 9999)
            self.assertEqual(manifest.instance_id, 999)
            self.assertEqual(manifest.milestone_frames, (1, 2, 3, 4))

    def test_unknown_seed_reports_not_found(self):
        """未找到 seed yaml 时报“未找到 seed 配置”，不是“不支持的 episode”。
        输入: 临时假工程根与不存在的 episode 1234。
        输出: 抛 SeedManifestError 且消息包含“未找到 seed 配置”。
        失败行为: 消息不符时断言失败。
        """
        with tempfile.TemporaryDirectory() as directory:
            root = _fake_project_root(Path(directory))
            with self.assertRaises(sm.SeedManifestError) as ctx:
                sm.load_seed_manifest(1234, project_root=root)
            self.assertIn("未找到 seed 配置", str(ctx.exception))

    def test_alternate_scene_manifest_loads(self):
        """读取 test_alternate_scene.yaml，断言场景/活动/实例与 ep543 不同且能装配环境。
        输入: 仓库内 configs/seeds/test_alternate_scene.yaml 与临时假 BEHAVIOR 根。
        输出: 清单可加载，环境配置由 yaml 驱动（不同 scene/activity/instance）。
        失败行为: 字段与 ep543 相同、加载失败或装配失败时断言失败。
        """
        with tempfile.TemporaryDirectory() as directory:
            root = _fake_project_root(Path(directory))
            behavior = _prepare_fake_behavior(root, _r1pro_spec())
            alt = sm.load_seed_manifest(
                "configs/seeds/test_alternate_scene.yaml", project_root=CONFIGS.parent
            )
            ep543 = sm.load_seed_manifest(543, project_root=CONFIGS.parent)
            self.assertNotEqual(alt.environment["scene_model"], ep543.environment["scene_model"])
            self.assertNotEqual(alt.environment["activity_name"], ep543.environment["activity_name"])
            self.assertNotEqual(
                alt.environment["activity_instance_id"],
                ep543.environment["activity_instance_id"],
            )
            config = sm.build_behavior_environment_config(
                resolution=128, project_root=root, manifest=alt
            )
            self.assertEqual(config["scene"]["scene_model"], alt.environment["scene_model"])
            self.assertEqual(config["task"]["activity_name"], alt.environment["activity_name"])
            self.assertEqual(
                config["task"]["activity_instance_id"],
                alt.environment["activity_instance_id"],
            )
            self.assertTrue(config["scene"]["scene_file"].endswith(
                f"{alt.environment['scene_model']}_task_{alt.environment['activity_name']}_0_0_template.json"
            ))
            self.assertEqual(
                config["robots"][0]["sensor_config"]["zed_link:Camera:0"]["sensor_kwargs"],
                {"horizontal_aperture": 40.0, "image_height": 128, "image_width": 128},
            )

    def test_ep543_environment_fields_match_legacy(self):
        """ep543 的环境配置逐字段等于旧 seed_scene.configuration() 输出。
        输入: 临时假工程根与 r1pro.yaml。
        输出: 未传 manifest 与传 ep543 manifest 两条路径都逐字段一致。
        失败行为: 任一字段漂移时断言失败。
        """
        with tempfile.TemporaryDirectory() as directory:
            root = _fake_project_root(Path(directory))
            behavior = _prepare_fake_behavior(root, _r1pro_spec())
            instance_id, manifest = _instance_id_and_manifest(root, 543)
            legacy = _legacy_configuration(256, instance_id, behavior)
            built = sm.build_behavior_environment_config(
                resolution=256, instance_id=instance_id, project_root=root
            )
            self.assertEqual(built, legacy)
            built_from_manifest = sm.build_behavior_environment_config(
                resolution=256, project_root=root, manifest=manifest
            )
            self.assertEqual(built_from_manifest, legacy)

    def test_ep577_environment_fields_match_legacy(self):
        """ep577 的环境配置逐字段等于旧 seed_scene.configuration(instance_id=241) 输出。
        输入: 临时假工程根与 r1pro.yaml。
        输出: 传 ep577 manifest 时逐字段一致。
        失败行为: 任一字段漂移时断言失败。
        """
        with tempfile.TemporaryDirectory() as directory:
            root = _fake_project_root(Path(directory))
            behavior = _prepare_fake_behavior(root, _r1pro_spec())
            instance_id, manifest = _instance_id_and_manifest(root, 577)
            self.assertEqual(instance_id, 241)
            legacy = _legacy_configuration(256, instance_id, behavior)
            built = sm.build_behavior_environment_config(
                resolution=256, project_root=root, manifest=manifest
            )
            self.assertEqual(built, legacy)

    def test_default_cli_seed_remains_ep543(self):
        """不传 seed 时 load_seed_manifest() 的解析结果与 ep543 一致。
        输入: 临时假工程根。
        输出: 默认 episode 与 ep543 显式加载一致，DEFAULT_SEED_EPISODE 为 543。
        失败行为: 默认种子漂移时断言失败。
        """
        with tempfile.TemporaryDirectory() as directory:
            root = _fake_project_root(Path(directory))
            self.assertEqual(sm.DEFAULT_SEED_EPISODE, 543)
            default = sm.load_seed_manifest(project_root=root)
            ep543 = sm.load_seed_manifest(543, project_root=root)
            self.assertEqual(default, ep543)
            self.assertEqual(default.episode, 543)
            self.assertEqual(default.default_start_frame, 4451)
            self.assertEqual(default.default_end_frame, 4919)
            self.assertEqual(default.default_source_run, root / EXPECTED[543]["default_source_run"])

    def test_missing_field_rejected(self):
        """清单缺 seed 字段抛 SeedManifestError。
        输入: 删除 video_start_s 的临时清单。
        输出: 抛 SeedManifestError。
        失败行为: 未抛异常时断言失败。
        """
        with tempfile.TemporaryDirectory() as directory:
            root = _fake_project_root(Path(directory))
            manifest_path = root / "configs" / "seeds" / "ep543.yaml"
            data = yaml.safe_load(manifest_path.read_text())
            del data["seed"]["source_video_start_s"]
            manifest_path.write_text(yaml.safe_dump(data))
            with self.assertRaises(sm.SeedManifestError):
                sm.load_seed_manifest(543, project_root=root)

    def test_missing_required_field_raises(self):
        """删除 environment.scene_model 等必需字段时报配置错误。
        输入: 删除 environment.scene_model 的临时清单。
        输出: 抛 SeedManifestError，消息指出缺失字段。
        失败行为: 未抛异常或消息不符时断言失败。
        """
        with tempfile.TemporaryDirectory() as directory:
            root = _fake_project_root(Path(directory))
            manifest_path = root / "configs" / "seeds" / "ep543.yaml"
            data = yaml.safe_load(manifest_path.read_text())
            del data["environment"]["scene_model"]
            manifest_path.write_text(yaml.safe_dump(data))
            with self.assertRaises(sm.SeedManifestError) as ctx:
                sm.load_seed_manifest(543, project_root=root)
            self.assertIn("scene_model", str(ctx.exception))

    def test_environment_config_matches_old_semantics(self):
        """装配结果与旧 configuration 的 env/scene/robot/task 逐字段一致。
        输入: 临时假工程根与 r1pro.yaml。
        输出: 关键字段断言成立。
        失败行为: 字段漂移时断言失败。
        """
        r1pro_spec = _r1pro_spec()
        with tempfile.TemporaryDirectory() as directory:
            root = _fake_project_root(Path(directory))
            _prepare_fake_behavior(root, r1pro_spec)
            config = sm.build_behavior_environment_config(
                resolution=256, instance_id=241, project_root=root
            )
            self.assertEqual(config["env"], {
                "automatic_reset": False, "action_frequency": 30,
                "rendering_frequency": 30, "physics_frequency": 120, "num_envs": 1,
            })
            self.assertEqual(config["scene"]["scene_model"], "house_double_floor_lower")
            self.assertEqual(config["scene"]["scene_instance"], None)
            self.assertTrue(str(config["scene"]["scene_file"]).endswith(
                "house_double_floor_lower_task_putting_away_Halloween_decorations_0_0_template.json"
            ))
            self.assertEqual(config["task"]["activity_instance_id"], 241)
            self.assertEqual(config["task"]["activity_name"], "putting_away_Halloween_decorations")
            robot = config["robots"][0]
            self.assertNotIn("eval", robot)
            self.assertEqual(robot["obs_modalities"], ["proprio", "rgb"])
            self.assertEqual(
                robot["sensor_config"]["VisionSensor"]["sensor_kwargs"],
                {"image_height": 256, "image_width": 256},
            )
            self.assertEqual(
                robot["sensor_config"]["zed_link:Camera:0"],
                {
                    "sensor_kwargs": {
                        "horizontal_aperture": 40.0,
                        "image_height": 256, "image_width": 256,
                    },
                    "modalities": ["rgb"],
                },
            )
            self.assertEqual(robot["action_normalization"], {"enabled": True})

    def test_invalid_resolution_rejected(self):
        """非正分辨率抛 SeedManifestError。
        输入: resolution=0。
        输出: 抛 SeedManifestError。
        失败行为: 未抛异常时断言失败。
        """
        with self.assertRaises(sm.SeedManifestError):
            sm.build_behavior_environment_config(resolution=0)

    def test_platform_yaml_default_behavior_root(self):
        """仓库平台 yaml 的 behavior_root 必须是真实安装根 BEHAVIOR-1K。
        输入: 读取仓库内 configs/platform/omnigibson_paths.yaml。
        输出: behavior_root 等于 /home/binjie/BEHAVIOR-1K。
        失败行为: 默认值漂移时断言失败。
        """
        paths = sm.load_platform_paths(CONFIGS.parent)
        self.assertEqual(paths["behavior_root"], Path("/home/binjie/BEHAVIOR-1K"))

    def test_alternate_scene_tro_path_uses_seed_identity(self):
        """备用场景的 TRO 路径必须由该 seed 的场景/活动/实例构造，而非默认场景常量。
        输入: test_alternate_scene.yaml 与临时 BEHAVIOR 根下的正确 TRO 文件。
        输出: seed.tro_state_path 指向备用场景文件；默认场景路径不存在。
        失败行为: 路径仍用默认 scene/task 名时断言失败。
        """
        with tempfile.TemporaryDirectory() as directory:
            alt = sm.load_seed_manifest("configs/seeds/test_alternate_scene.yaml",
                                        project_root=CONFIGS.parent)
            behavior = Path(directory)
            scene = alt.environment["scene_model"]
            activity = alt.environment["activity_name"]
            instance = int(alt.environment["activity_instance_id"])
            rel = (Path(sm.INSTANCE_RELATIVE_ROOT) / scene / "json"
                   / f"{scene}_task_{activity}_instances"
                   / f"{scene}_task_{activity}_0_{instance}_template-tro_state.json")
            correct = behavior / rel
            correct.parent.mkdir(parents=True)
            correct.write_text("{}", encoding="utf-8")
            self.assertEqual(alt.tro_state_path(behavior), correct)
            wrong = (behavior / Path(sm.INSTANCE_RELATIVE_ROOT) / sm.SCENE_NAME / "json"
                     / f"{sm.SCENE_NAME}_task_{sm.TASK_NAME}_instances"
                     / f"{sm.SCENE_NAME}_task_{sm.TASK_NAME}_0_{instance}_template-tro_state.json")
            self.assertFalse(wrong.exists())


if __name__ == "__main__":
    unittest.main()
