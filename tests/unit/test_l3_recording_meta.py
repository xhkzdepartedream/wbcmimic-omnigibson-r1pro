"""L3 录制自带场景声明的解析与配置改写单测。

用合成 HDF5 覆盖「属性为 JSON 文本」「根组 data 下挂 demo 组」的真实结构，校验元信息解析、
旧绝对路径诊断字段、内嵌 scene 自合并后的配置改写（不改写录制、不保留旧路径）、以及缺件时的失败路径。
涉及 `merge_scene_files` 的用例在 omnigibson 不可导入时跳过。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from unittest import mock
from pathlib import Path

import h5py
import numpy as np

from wbog.runtime.sim.environment import (
    CAMERA_MOUNT_MAX_DISTANCE_M,
    build_l3_environment_config,
    camera_mount_distance,
    assert_cameras_mounted_near_robot,
    read_l3_recording_scene,
)

SCENE = {
    "versions": {"omnigibson": {"version": "3.9.3"}},
    "metadata": {"scene_model": "TestScene_int"},
    "init_info": {
        "class_module": "omnigibson.scenes.interactive_traversable_scene",
        "class_name": "InteractiveTraversableScene",
        "args": {"scene_model": "TestScene_int", "scene_file": "/old/abs/TestScene_int_task.json"},
    },
    "objects_info": {
        "init_info": {
            "Robot": {"class_module": "omnigibson.robots.robot", "class_name": "Robot",
                      "args": {"name": "r1pro", "model": "r1pro", "fixed_base": True, "scale": [1.0, 1.0, 1.0]}},
            "countertop_x": {"class_module": "omnigibson.objects", "class_name": "DatasetObject",
                             "args": {"name": "countertop_x", "category": "countertop",
                                      "model": "abcx", "in_rooms": ["kitchen"], "scale": [1.0, 1.0, 1.0]}},
            "task_plate": {"class_module": "omnigibson.objects", "class_name": "DatasetObject",
                           "args": {"name": "task_plate"}},
        }
    },
    "state": {"pos": [0.0, 0.0, 0.0], "ori": [0.0, 0.0, 0.0, 1.0],
              "registry": {"system_registry": {}, "object_registry": {}}},
}

# 真实序列化 scene 的每个物体都在 state.registry.object_registry 里带一份状态，
# merge_scene_files 的 validate_merged_scene 会强校验这一点。
SCENE["state"]["registry"]["object_registry"] = {
    name: {
        "is_asleep": False,
        "root_link": {"pos": [0.0, 0.0, 0.0], "ori": [0.0, 0.0, 0.0, 1.0]},
        "non_kin": {},
    }
    for name in SCENE["objects_info"]["init_info"]
}

CONFIG = {
    "env": {
        "action_frequency": 30,
        "physics_frequency": 120,
        "external_sensors": [{"sensor_type": "VisionSensor", "name": "head"}],
    },
    "scene": {"scene_model": "TestScene_int", "scene_file": "/old/abs/TestScene_int_task.json"},
    "robots": [{"model": "r1pro", "name": "r1pro", "fixed_base": True}],
    "objects": {"task_plate": {"type": "DatasetObject", "name": "task_plate"}},
    "task": {"type": "DummyTask"},
}


def _write_recording(path: Path, *, frames: int = 6, drop_attrs: tuple[str, ...] = (),
                     demo: str = "demo_0", action_dim: int = 23, state_dim: int = 1949,
                     scene: dict | None = None, config: dict | None = None) -> None:
    """写出一段结构等价于真实 L3 录制的最小 HDF5（``scene``/``config`` 可替换内嵌声明）。"""
    with h5py.File(path, "w") as handle:
        data = handle.create_group("data")
        for name, payload in (("scene_file", SCENE if scene is None else scene),
                              ("config", CONFIG if config is None else config)):
            if name not in drop_attrs:
                data.attrs[name] = json.dumps(payload)
        data.attrs["n_episodes"] = 1
        data.attrs["n_steps"] = frames
        group = data.create_group(demo)
        group.create_dataset("action", data=np.zeros((frames, action_dim), dtype=np.float32))
        group.create_dataset("state", data=np.zeros((frames, state_dim), dtype=np.float32))
        group.create_dataset("state_size", data=np.array([1930] * (frames // 2) + [1949] * (frames - frames // 2)))
        group.attrs["num_samples"] = frames


class ReadRecordingTests(unittest.TestCase):
    """录制元信息的解析口径。"""

    def test_reads_embedded_scene_and_config(self):
        """属性中的 JSON 文本被解析，形状、场景名、旧路径、物体清单均如实报告。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recording.hdf5"
            _write_recording(path, frames=6)
            meta = read_l3_recording_scene(path)
        summary = meta.summary()
        self.assertEqual(meta.demo, "demo_0")
        self.assertEqual((meta.frames, meta.action_dim, meta.state_dim), (6, 23, 1949))
        self.assertEqual(meta.state_size_values, (1930, 1949))
        self.assertEqual(meta.scene_model, "TestScene_int")
        self.assertEqual(meta.legacy_scene_file, "/old/abs/TestScene_int_task.json")
        self.assertEqual(meta.robot_models, ("r1pro",))
        self.assertEqual(meta.config_objects, ("task_plate",))
        self.assertEqual(meta.scene_object_names, ("Robot", "countertop_x", "task_plate"))
        self.assertEqual(summary["scene_objects"], 3)
        self.assertEqual(meta.scene["init_info"]["args"]["scene_model"], "TestScene_int")

    def test_missing_demo_rejected(self):
        """演示组名不存在时明确报错，而不是返回空轨迹。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recording.hdf5"
            _write_recording(path, demo="demo_1")
            with self.assertRaises(ValueError):
                read_l3_recording_scene(path, demo="demo_0")

    def test_missing_scene_attr_rejected(self):
        """缺少内嵌 scene 属性时无法重建环境，必须报错。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recording.hdf5"
            _write_recording(path, drop_attrs=("scene_file",))
            with self.assertRaises(ValueError):
                read_l3_recording_scene(path)

    def test_missing_config_attr_rejected(self):
        """缺少配置属性时无法改写环境参数，必须报错。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recording.hdf5"
            _write_recording(path, drop_attrs=("config",))
            with self.assertRaises(ValueError):
                read_l3_recording_scene(path)


class BuildConfigGuardTests(unittest.TestCase):
    """内嵌 scene 缺必需键时在导入 omnigibson 之前就报错。"""

    def test_scene_without_required_keys_rejected(self):
        """内嵌 scene 缺 metadata 等必需键时给出可读报错。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recording.hdf5"
            _write_recording(path)
            meta = read_l3_recording_scene(path)
        broken = replace(meta, scene={k: v for k, v in meta.scene.items() if k != "metadata"})
        with self.assertRaises(ValueError) as ctx:
            build_l3_environment_config(broken)
        self.assertIn("metadata", str(ctx.exception))


class BuildConfigTests(unittest.TestCase):
    """内嵌 scene 整理后的环境配置改写（不依赖 omnigibson）。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "recording.hdf5"
        _write_recording(self.path)

    def test_camera_specs_go_to_env_external_sensors(self):
        """非空相机列表写进 env.external_sensors，并补 rgb 模态、不做挂载路径改写。"""
        meta = read_l3_recording_scene(self.path)
        spec = {"sensor_type": "VisionSensor", "name": "probe_cam",
                "position": [0.0, 0.0, 1.5], "orientation": [0.0, 0.0, 0.0, 1.0],
                "pose_frame": "world", "modalities": [],
                "sensor_kwargs": {"image_width": 16, "image_height": 16}}
        config = build_l3_environment_config(meta, camera_specs=[spec])
        cameras = config["env"]["external_sensors"]
        self.assertEqual([item["name"] for item in cameras], ["probe_cam"])
        self.assertEqual(cameras[0]["modalities"], ["rgb"])
        # 世界系机位没有 relative_prim_path，不应被派生出挂载路径
        self.assertNotIn("relative_prim_path", cameras[0])
        self.assertNotIn("camera_specs", config)

    def test_robot_sensor_resolution_written_to_sensor_config(self):
        """给了分辨率就把 ``VisionSensor`` 的 width/height 写进机器人条目的 sensor_config。"""
        meta = read_l3_recording_scene(self.path)
        config = build_l3_environment_config(
            meta, robot_obs_modalities=["rgb"], robot_sensor_resolution=(320, 180))
        entries = [item for item in config.get("robots") or [] if item]
        self.assertTrue(entries, "配置里应当有机器人条目")
        self.assertEqual(entries[0]["obs_modalities"], ["rgb"])
        self.assertEqual(
            entries[0]["sensor_config"]["VisionSensor"]["sensor_kwargs"],
            {"image_width": 320, "image_height": 180})

    def test_robot_sensor_settings_default_to_untouched(self):
        """两项都不给时不动机器人观测声明。"""
        meta = read_l3_recording_scene(self.path)
        baseline = read_l3_recording_scene(self.path).config
        config = build_l3_environment_config(meta)
        before = (baseline.get("robots") or [{}])[0]
        after = (config.get("robots") or [{}])[0]
        self.assertEqual(after.get("obs_modalities"), before.get("obs_modalities"))
        self.assertEqual(after.get("sensor_config"), before.get("sensor_config"))

    def test_mount_spec_rewritten_from_robot_config(self):
        """``/base_link/`` 挂载路径按真实机器人 prim 规则改写（model 字段也算 robot_type）。"""
        meta = read_l3_recording_scene(self.path)
        spec = {"sensor_type": "VisionSensor", "name": "pnp_base_follow",
                "pose_frame": "parent", "relative_prim_path": "/base_link/pnp_base_follow",
                "sensor_kwargs": {"image_width": 16, "image_height": 16}}
        config = build_l3_environment_config(meta, camera_specs=[spec])
        cameras = config["env"]["external_sensors"]
        # 真实机器人 prim 是 /controllable__r1pro__r1pro（robot.py:330），model=type；
        # 夹具 config.robots 只有 model 没有 type，仍须拼出完整前缀，不能回退成裸 name。
        self.assertEqual(
            cameras[0]["relative_prim_path"],
            "/controllable__r1pro__r1pro/base_link/pnp_base_follow")
        self.assertEqual(cameras[0]["modalities"], ["rgb"])

    def test_mount_spec_real_shape_with_type_field(self):
        """含 type 字段的真实形态回归：type 优先、拼出的前缀与 scene 机器人 prim 一致。"""
        from wbog.runtime.sim.camera_specs import robot_prim_prefix

        # 真实 L3 recording 的 config.robots[0] 只有 model（探针实测），但旧式含 type 的配置也要兼容。
        self.assertEqual(
            robot_prim_prefix({"type": "r1pro", "name": "r1pro", "model": "r1pro"}),
            "controllable__r1pro__r1pro")
        self.assertEqual(
            robot_prim_prefix({"model": "r1pro", "name": "r1pro"}),
            "controllable__r1pro__r1pro")
        # 只有 name、既无 type 也无 model 时，退回 name 作为 robot_type。
        self.assertEqual(robot_prim_prefix({"name": "solo"}), "controllable__solo__solo")
        with self.assertRaises(ValueError):
            robot_prim_prefix({"model": "r1pro"})

    def test_legacy_path_replaced_and_objects_cleared(self):
        """旧绝对路径被内嵌 scene 字典替换，配置自带物体清空，相机默认关闭。"""
        meta = read_l3_recording_scene(self.path)
        config = build_l3_environment_config(meta, camera_specs=[])
        self.assertIsInstance(config["scene"]["scene_file"], dict)
        self.assertEqual(config["scene"]["scene_model"], "TestScene_int")
        self.assertEqual(config["objects"], [])
        self.assertEqual(config["env"]["external_sensors"], [])
        self.assertEqual([robot["model"] for robot in config["robots"]], ["r1pro"])
        # 内嵌 scene 保留机器人，避免与配置里的 robots 重复创建
        names = sorted(config["scene"]["scene_file"]["objects_info"]["init_info"])
        self.assertIn("Robot", names)

    def test_scene_sanitized_like_merge_scene_files(self):
        """房间过滤参数清空、state 位姿归零、机器人 class_name 归一成 Robot。"""
        meta = read_l3_recording_scene(self.path)
        scene = build_l3_environment_config(meta)["scene"]["scene_file"]
        args = scene["init_info"]["args"]
        self.assertIsNone(args["load_room_types"])
        self.assertIsNone(args["load_room_instances"])
        self.assertTrue(args["include_robots"])
        self.assertEqual(scene["state"]["pos"], [0.0, 0.0, 0.0])
        self.assertEqual(scene["state"]["ori"], [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(scene["objects_info"]["init_info"]["Robot"]["class_name"], "Robot")
        self.assertEqual(sorted(scene["state"]["registry"]["object_registry"]),
                         ["Robot", "countertop_x", "task_plate"])
        # 真实录制里 task_plate 这类条目缺 category/model/in_rooms，整理时不得依赖这些键
        self.assertNotIn("category", scene["objects_info"]["init_info"]["task_plate"]["args"])

    def test_robot_dropped_when_config_owns_it(self):
        """keep_scene_robots=False 时内嵌 scene 去掉机器人，改由配置创建。"""
        meta = read_l3_recording_scene(self.path)
        scene = build_l3_environment_config(meta, keep_scene_robots=False)["scene"]["scene_file"]
        self.assertNotIn("Robot", scene["objects_info"]["init_info"])
        self.assertNotIn("Robot", scene["state"]["registry"]["object_registry"])
        self.assertFalse(scene["init_info"]["args"]["include_robots"])

    def test_recording_untouched(self):
        """配置改写不影响录制解析出的快照本身。"""
        meta = read_l3_recording_scene(self.path)
        build_l3_environment_config(meta)
        self.assertEqual(meta.config["scene"]["scene_file"], "/old/abs/TestScene_int_task.json")
        self.assertEqual(meta.config["objects"], {"task_plate": {"type": "DatasetObject", "name": "task_plate"}})


def _scene_with_missing_class() -> dict:
    """造一份带缺失物体类的 scene：``dishwasher_x`` 指向本机不存在的 ``mmb_sim``。

    输入: 无。
    输出: 独立深拷贝的 scene 字典，其余字段与 ``SCENE`` 一致。
    失败行为: 不抛异常。
    """
    scene = json.loads(json.dumps(SCENE))
    scene["objects_info"]["init_info"]["dishwasher_x"] = {
        "class_module": "mmb_sim.scenes.dishwasher",
        "class_name": "R05XlmierDishwasher",
        "args": {"name": "dishwasher_x", "category": "dishwasher", "model": "xlmier",
                 "in_rooms": ["kitchen"], "fixed_base": True, "scale": [1.0, 1.0, 1.0]},
    }
    scene["state"]["registry"]["object_registry"]["dishwasher_x"] = {
        "is_asleep": False,
        "root_link": {"pos": [0.0, 0.0, 0.0], "ori": [0.0, 0.0, 0.0, 1.0]},
        "non_kin": {},
    }
    return scene


def _fake_importable(available: set[str]):
    """造一个只认给定模块名的 ``_module_importable`` 替身。

    输入: available: 视为可导入的模块名集合。
    输出: 接受单个模块名、返回布尔值的函数。
    失败行为: 不抛异常。
    """
    def _probe(module: str) -> bool:
        return str(module) in available
    return _probe


BASE_AVAILABLE = {"omnigibson.objects", "omnigibson.robots.robot",
                  "omnigibson.objects.dataset_object"}


class MissingObjectClassTests(unittest.TestCase):
    """缺失物体类的探测与 opt-in 替换。"""

    def test_missing_object_classes_lists_unimportable(self) -> None:
        from wbog.runtime.sim import environment as module

        scene = _scene_with_missing_class()
        with mock.patch.object(module, "_module_importable", _fake_importable(BASE_AVAILABLE)):
            missing = module.missing_object_classes(scene)
        self.assertEqual(missing, {"dishwasher_x": "mmb_sim.scenes.dishwasher"})

    def test_missing_object_classes_empty_when_all_available(self) -> None:
        from wbog.runtime.sim import environment as module

        scene = _scene_with_missing_class()
        available = BASE_AVAILABLE | {"mmb_sim.scenes.dishwasher"}
        with mock.patch.object(module, "_module_importable", _fake_importable(available)):
            self.assertEqual(module.missing_object_classes(scene), {})

    def test_sanitize_substitutes_missing_class(self) -> None:
        from wbog.runtime.sim import environment as module

        scene = _scene_with_missing_class()
        with mock.patch.object(module, "_module_importable", _fake_importable(BASE_AVAILABLE)):
            clean = module._sanitize_scene_file(scene, include_robots=True,
                                               substitute_missing_classes=True)
        entry = clean["objects_info"]["init_info"]["dishwasher_x"]
        self.assertEqual(entry["class_module"], module.DATASET_OBJECT_CLASS_MODULE)
        self.assertEqual(entry["class_name"], module.DATASET_OBJECT_CLASS_NAME)
        self.assertEqual(entry["args"]["model"], "xlmier")
        kept = clean["objects_info"]["init_info"]["countertop_x"]
        self.assertEqual(kept["class_module"], "omnigibson.objects")
        self.assertIn("dishwasher_x", clean["state"]["registry"]["object_registry"])

    def test_sanitize_keeps_missing_class_by_default(self) -> None:
        from wbog.runtime.sim import environment as module

        scene = _scene_with_missing_class()
        with mock.patch.object(module, "_module_importable", _fake_importable(BASE_AVAILABLE)):
            clean = module._sanitize_scene_file(scene, include_robots=True)
        entry = clean["objects_info"]["init_info"]["dishwasher_x"]
        self.assertEqual(entry["class_module"], "mmb_sim.scenes.dishwasher")

    def test_sanitize_requires_fallback_available(self) -> None:
        from wbog.runtime.sim import environment as module

        scene = _scene_with_missing_class()
        with mock.patch.object(module, "_module_importable",
                               _fake_importable({"omnigibson.objects"})):
            with self.assertRaises(ValueError):
                module._sanitize_scene_file(scene, include_robots=True,
                                            substitute_missing_classes=True)

    def test_build_environment_config_substitutes(self) -> None:
        scene = _scene_with_missing_class()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recording.hdf5"
            _write_recording(path, scene=scene)
            meta = read_l3_recording_scene(path)
            from wbog.runtime.sim import environment as module

            with mock.patch.object(module, "_module_importable",
                                   _fake_importable(BASE_AVAILABLE)):
                config = build_l3_environment_config(meta, camera_specs=[],
                                                     substitute_missing_classes=True)
        embedded = config["scene"]["scene_file"]
        entry = embedded["objects_info"]["init_info"]["dishwasher_x"]
        self.assertEqual(entry["class_module"], "omnigibson.objects.dataset_object")
        self.assertEqual(sorted(embedded["objects_info"]["init_info"]),
                         sorted(scene["objects_info"]["init_info"]))
        self.assertEqual(embedded["objects_info"]["init_info"]["Robot"]["class_name"], "Robot")

    def test_flat_floor_scene_fallback_and_ground_plane(self) -> None:
        from wbog.runtime.sim import environment as module

        scene = json.loads(json.dumps(SCENE))
        scene["init_info"]["class_module"] = "mmb_sim.scenes.flat_floor"
        scene["init_info"]["class_name"] = "FlatFloorTraversableScene"
        cfg = json.loads(json.dumps(CONFIG))
        cfg["scene"]["type"] = "FlatFloorTraversableScene"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recording.hdf5"
            _write_recording(path, scene=scene, config=cfg)
            meta = read_l3_recording_scene(path)
            self.assertTrue(module.needs_flat_ground_plane(meta))
            with mock.patch.object(module, "_module_importable",
                                   _fake_importable(BASE_AVAILABLE)):
                self.assertEqual(module.missing_scene_class(meta.scene), "mmb_sim.scenes.flat_floor")
                built = build_l3_environment_config(meta, camera_specs=[], substitute_missing_classes=True)
        self.assertEqual(built["scene"]["type"], "InteractiveTraversableScene")
        self.assertEqual(built["scene"]["scene_file"]["init_info"]["class_name"], "InteractiveTraversableScene")

        calls: list[str] = []

        class _FakeSim:
            floor_plane = None
            _playing = True

            def is_playing(self):
                return self._playing

            def stop(self):
                self._playing = False
                calls.append("stop")

            def play(self):
                self._playing = True
                calls.append("play")

            def add_ground_plane(self, floor_plane_visible=True):
                calls.append(f"add:{floor_plane_visible}")
                self.floor_plane = object()

        import types

        fake_og = types.SimpleNamespace(sim=_FakeSim())
        res = module.ensure_invisible_ground_plane(fake_og)
        self.assertTrue(res["added"])
        self.assertTrue(res["floor_plane_exists"])
        self.assertEqual(calls, ["stop", "add:False", "play"])
        res2 = module.ensure_invisible_ground_plane(fake_og)
        self.assertFalse(res2["added"])
        self.assertTrue(res2["already_present"])


class PhysicalRuntimeHelpersTests(unittest.TestCase):
    """纯逻辑校验物理夹爪、刚体质量缩放与关节锁定辅助。"""

    def test_scale_object_mass_and_lock_joints(self) -> None:
        import types
        from wbog.runtime.sim.scene_probe import lock_object_joints, scale_object_mass

        class _Link:
            def __init__(self, mass: float):
                self.mass = mass

        class _Joint:
            def __init__(self):
                self.lower_limit = 0.0
                self.upper_limit = 2.9

        class _Obj:
            name = "box"

            def __init__(self):
                self.links = {"base": _Link(0.15), "lid": _Link(0.03), "meta": _Link(1e-8)}
                self.joints = {"j0": _Joint(), "j1": _Joint()}

        obj = _Obj()
        fake_og = types.SimpleNamespace(sim=None)
        res = scale_object_mass(fake_og, obj, 1.8)
        self.assertAlmostEqual(res["after_total_kg"], 1.8, places=5)
        self.assertAlmostEqual(obj.links["base"].mass, 1.5, places=5)
        self.assertAlmostEqual(obj.links["meta"].mass, 1e-8, places=10)
        locked = lock_object_joints(fake_og, obj, 0.0)
        self.assertEqual(locked["locked_joints"]["j0"], {"lower": 0.0, "upper": 1e-3})

    def test_apply_physical_gripper_skips_non_physical_and_validates(self) -> None:
        import types
        from wbog.runtime.sim.r1pro_robot_runtime import apply_physical_gripper

        non_phys = types.SimpleNamespace(grasping_mode="assisted")
        self.assertFalse(apply_physical_gripper(None, non_phys, static_friction=10.0,
                                                dynamic_friction=8.0, max_effort_n=240.0)["applied"])
        phys = types.SimpleNamespace(grasping_mode="physical")
        with self.assertRaises(ValueError):
            apply_physical_gripper(None, phys, static_friction=2.0, dynamic_friction=5.0, max_effort_n=240.0)


class CameraMountGuardTests(unittest.TestCase):
    """随车相机挂载距离防呆（纯函数 + 假对象，不依赖 omnigibson）。"""

    def test_camera_mount_distance_real_shape(self):
        """真实形态：相机随机器人移动时距离恒定约 2 m；挂到世界原点则 6 m 以上。"""
        robot_pos = [-1.06, 5.85, 0.005]
        mounted_cam = [robot_pos[0] - 0.4, robot_pos[1], robot_pos[2] + 2.0]
        world_origin_cam = [-0.4, 0.0, 2.0]  # 探针实测的错误挂点
        near = camera_mount_distance(mounted_cam, robot_pos)
        far = camera_mount_distance(world_origin_cam, robot_pos)
        self.assertAlmostEqual(near, 2.04, places=1)
        self.assertGreater(far, CAMERA_MOUNT_MAX_DISTANCE_M)
        self.assertLess(near, CAMERA_MOUNT_MAX_DISTANCE_M)

    def test_camera_mount_distance_rejects_bad_shapes(self):
        with self.assertRaises(ValueError):
            camera_mount_distance([1.0, 2.0], [0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            camera_mount_distance([1.0, float("nan"), 0.0], [0.0, 0.0, 0.0])

    def test_guard_raises_on_far_camera_and_passes_on_near(self):
        """挂偏（世界原点）相机触发 RuntimeError，近距离相机返回实测距离字典。"""
        from unittest import mock

        class _Robot:
            def get_position_orientation(self):
                return ([-1.06, 5.85, 0.005], [0.0, 0.0, 0.0, 1.0])

        class _Sensor:
            def __init__(self, pos):
                self._pos = pos

            def get_position_orientation(self):
                return (self._pos, [0.0, 0.0, 0.0, 1.0])

        far_sensor = _Sensor([-0.4, 0.0, 2.0])
        near_sensor = _Sensor([-1.46, 5.85, 2.005])
        with mock.patch.object(
            __import__("wbog.runtime.sim.environment", fromlist=["external_cameras"]),
            "external_cameras", return_value={"center": far_sensor}):
            with self.assertRaises(RuntimeError) as ctx:
                assert_cameras_mounted_near_robot(object(), _Robot())
            self.assertIn("center", str(ctx.exception))
            self.assertIn("挂载距离", str(ctx.exception))
        with mock.patch.object(
            __import__("wbog.runtime.sim.environment", fromlist=["external_cameras"]),
            "external_cameras", return_value={"center": near_sensor}):
            distances = assert_cameras_mounted_near_robot(object(), _Robot())
        self.assertLess(distances["center"], CAMERA_MOUNT_MAX_DISTANCE_M)


if __name__ == "__main__":
    unittest.main()
