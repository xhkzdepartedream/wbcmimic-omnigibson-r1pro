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
from pathlib import Path

import h5py
import numpy as np

from wbog.runtime.sim.l3_recording_env import (
    build_l3_environment_config,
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
                     demo: str = "demo_0", action_dim: int = 23, state_dim: int = 1949) -> None:
    """写出一段结构等价于真实 L3 录制的最小 HDF5。"""
    with h5py.File(path, "w") as handle:
        data = handle.create_group("data")
        for name, payload in (("scene_file", SCENE), ("config", CONFIG)):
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



if __name__ == "__main__":
    unittest.main()
