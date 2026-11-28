"""种子清单 YAML 加载与环境配置装配测试：全部走临时文件，不启动仿真。"""
import tempfile
import unittest
from pathlib import Path

import yaml

from wbog.data.config import seed_manifest as sm
from wbog.data.config.project_paths import CONFIGS

SOURCE_FORMAT = "behavior_r1pro_23_action_61_state"
CONTROL_DT = 1 / 30
TASK_CONFIG = "configs/tasks/close_drawer_r05.yaml"
SCENE = "house_double_floor_lower"
ACTIVITY = "putting_away_Halloween_decorations"
EXPECTED = {
    543: {"seed_id": "ep543", "instance_id": 188, "start_s": 1909.5, "milestones": (4451, 4641, 4793, 4919),
          "chunks": ("chunk-002/file-009.parquet", "chunk-002/file-026.mp4"), "segment": (4451, 4919)},
    577: {"seed_id": "ep577", "instance_id": 241, "start_s": 1495.0333333333333, "milestones": (6690, 6930, 7130, 7197),
          "chunks": ("chunk-002/file-011.parquet", "chunk-002/file-032.mp4"), "segment": (6900, 7111)},
}
ENVIRONMENT = {
    "backend": "omnigibson", "scene_model": SCENE, "activity_name": ACTIVITY,
    "activity_definition_id": 0, "restore_mode": "tro_state",
    "robot_config": {"root": "behavior", "path": "OmniGibson/omnigibson/eval/r1pro.yaml"},
    "collection_base_mass_kg": 250.0, "camera": {"head_camera_sensor": "zed_link:Camera:0",
               "head_camera_horizontal_aperture_deg": 40.0,
               "aperture_config_key": "horizontal_aperture"},
}


def _manifest_dict(episode, expected):
    """构造一份完整 seed 清单字典，episode 号只写进 seed 段与录制路径。"""
    data, video = expected["chunks"]
    return {"seed": {
        "seed_id": expected["seed_id"], "episode_index": episode, "source_format": SOURCE_FORMAT,
        "control_dt_s": CONTROL_DT, "instance_id": expected["instance_id"],
        "source_data": f"data/behavior/ep{episode}/data/{data}",
        "source_video": f"data/behavior/ep{episode}/videos/observation.rgb.zed_link_camera_0/{video}",
        "source_video_start_s": expected["start_s"], "milestone_frames": list(expected["milestones"]),
        "default_segment": {"start_frame": expected["segment"][0], "end_frame": expected["segment"][1]},
        "default_source_run": f"outputs/retained/ep{episode}/source", "task_config": TASK_CONFIG,
    }, "environment": dict(ENVIRONMENT, activity_instance_id=expected["instance_id"])}


def _project_root(base):
    """在临时目录写两个 seed 清单、r1pro.yaml 与平台路径 yaml，返回 (工程根, 假 BEHAVIOR 根)。"""
    for episode, expected in EXPECTED.items():
        path = base / "configs" / "seeds" / f"ep{episode}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(_manifest_dict(episode, expected)), encoding="utf-8")
    behavior = base / "behavior"
    spec = behavior / "OmniGibson/omnigibson/eval/r1pro.yaml"
    spec.parent.mkdir(parents=True)
    spec.write_text(yaml.safe_dump({"eval": {"should_be_removed": True}, "obs_modalities": ["proprio"],
                                    "sensor_config": {"VisionSensor": {"sensor_kwargs": {"image_height": 1,
                                                                                     "image_width": 1}}},
                                    "action_normalization": {"enabled": True}}), encoding="utf-8")
    platform = base / "configs" / "platform" / "omnigibson_paths.yaml"
    platform.parent.mkdir(parents=True, exist_ok=True)
    platform.write_text(yaml.safe_dump({"paths": {"behavior_root": str(behavior)}}), encoding="utf-8")
    return base, behavior

class SeedManifestTests(unittest.TestCase):
    """种子清单与环境配置装配测试。"""

    def test_seeds_match_baseline_and_default_is_ep543(self):
        """两个 seed 的录制路径、instance、起点、里程碑、片段逐字段等于基线；不传 seed 取 ep543。"""
        with tempfile.TemporaryDirectory() as directory:
            root, _ = _project_root(Path(directory))
            for episode, expected in EXPECTED.items():
                with self.subTest(episode=episode):
                    manifest = sm.load_seed_manifest(episode, project_root=root)
                    self.assertEqual((manifest.seed_id, manifest.episode, manifest.source_format, manifest.instance_id,
                                      manifest.milestone_frames, manifest.control_dt_s),
                                     (expected["seed_id"], episode, SOURCE_FORMAT, expected["instance_id"],
                                      expected["milestones"], CONTROL_DT))
                    self.assertAlmostEqual(manifest.video_start_s, expected["start_s"])
                    data, video = expected["chunks"]
                    self.assertEqual((manifest.data, manifest.video, manifest.default_source_run, manifest.task_config,
                                      manifest.default_start_frame, manifest.default_end_frame),
                                     (root / f"data/behavior/ep{episode}/data/{data}",
                                      root / f"data/behavior/ep{episode}/videos/observation.rgb.zed_link_camera_0/{video}",
                                      root / f"outputs/retained/ep{episode}/source", root / TASK_CONFIG,
                                      expected["segment"][0], expected["segment"][1]))
            default = sm.load_seed_manifest(project_root=root)
            self.assertEqual((sm.DEFAULT_SEED_EPISODE, default.episode, sm.load_platform_paths(CONFIGS.parent)["behavior_root"]),
                             (543, 543, Path("/home/binjie/BEHAVIOR-1K")))

    def test_any_episode_loads_and_bad_inputs_are_rejected(self):
        """任意 episode 都能被同一加载器读出；缺字段、不存在的 episode、非正分辨率均报 SeedManifestError。"""
        with tempfile.TemporaryDirectory() as directory:
            root, _ = _project_root(Path(directory))
            path = root / "configs" / "seeds" / "ep9999.yaml"
            path.write_text(yaml.safe_dump(_manifest_dict(9999, EXPECTED[543])), encoding="utf-8")
            manifest = sm.load_seed_manifest(9999, project_root=root)
            self.assertEqual((manifest.seed_id, manifest.episode, manifest.instance_id), ("ep543", 9999, 188))
            with self.assertRaises(sm.SeedManifestError) as ctx:
                sm.load_seed_manifest(1234, project_root=root)
            self.assertIn("未找到 seed 配置", str(ctx.exception))
            original = yaml.safe_load(path.read_text())
            for section, field in (("seed", "source_video_start_s"), ("environment", "scene_model")):
                with self.subTest(field=field):
                    data = yaml.safe_load(path.read_text())
                    del data[section][field]
                    path.write_text(yaml.safe_dump(data), encoding="utf-8")
                    with self.assertRaises(sm.SeedManifestError) as ctx:
                        sm.load_seed_manifest(9999, project_root=root)
                    self.assertIn(field, str(ctx.exception))
                    path.write_text(yaml.safe_dump(original), encoding="utf-8")
            with self.assertRaises(sm.SeedManifestError):
                sm.build_behavior_environment_config(resolution=0)

    def test_environment_config_keeps_frozen_semantics(self):
        """装配结果固定 env 频率、场景文件、任务身份与机器人传感器裁剪（剥离 eval、补 256 方形）。"""
        with tempfile.TemporaryDirectory() as directory:
            root, _ = _project_root(Path(directory))
            config = sm.build_behavior_environment_config(
                resolution=256, instance_id=241, project_root=root)
            self.assertEqual(config, sm.build_behavior_environment_config(
                resolution=256, project_root=root, manifest=sm.load_seed_manifest(577, project_root=root)))
            self.assertEqual([config["env"][key] for key in ("action_frequency", "physics_frequency", "num_envs")], [30, 120, 1])
            self.assertTrue(config["scene"]["scene_file"].endswith(f"{SCENE}_task_{ACTIVITY}_0_0_template.json"))
            self.assertEqual((config["task"]["activity_instance_id"],
                              config["task"]["activity_name"]), (241, ACTIVITY))
            robot = config["robots"][0]
            self.assertEqual(("eval" in robot, robot["obs_modalities"]), (False, ["proprio", "rgb"]))
            self.assertEqual(robot["sensor_config"]["zed_link:Camera:0"],
                             {"sensor_kwargs": {"horizontal_aperture": 40.0, "image_height": 256,
                                                "image_width": 256}, "modalities": ["rgb"]})

    def test_alternate_scene_manifest_drives_scene_and_tro_path(self):
        """备用场景清单由 yaml 驱动场景/活动/实例，TRO 状态路径由该 seed 身份构造。"""
        with tempfile.TemporaryDirectory() as directory:
            root, behavior = _project_root(Path(directory))
            alt = sm.load_seed_manifest("configs/seeds/test_alternate_scene.yaml", project_root=CONFIGS.parent)
            scene, activity = alt.environment["scene_model"], alt.environment["activity_name"]
            self.assertNotEqual((scene, activity), (SCENE, ACTIVITY))
            self.assertEqual(sm.build_behavior_environment_config(resolution=128, project_root=root,
                                                                 manifest=alt)["scene"]["scene_model"], scene)
            tro_state = (behavior / sm.INSTANCE_RELATIVE_ROOT / scene / "json"
                         / f"{scene}_task_{activity}_instances"
                         / f"{scene}_task_{activity}_0_{alt.environment['activity_instance_id']}_template-tro_state.json")
            tro_state.parent.mkdir(parents=True)
            tro_state.write_text("{}", encoding="utf-8")
            self.assertEqual(alt.tro_state_path(behavior), tro_state)


if __name__ == "__main__":
    unittest.main()
