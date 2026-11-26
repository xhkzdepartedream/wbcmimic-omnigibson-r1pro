"""PnP 回放相机配置的纯逻辑测试：项目 YAML 读出随底盘机位，且 HDF5 无外置相机也能建环境。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.tasks.pnp_lunchbox.setup import env as pnp_env


class _FakeRobot:
    """最小底盘替身：给出当前机器人基座的真实世界位姿。"""

    def __init__(self, base):
        self.base = np.asarray(base, dtype=float)

    def get_position_orientation(self):
        return self.base[:3], self.base[3:]


class _FakeScene:
    """最小场景替身：仅暴露机器人列表。"""

    def __init__(self, robot):
        self.robots = [robot]


class _FakeEnv:
    """最小环境替身：仅暴露场景。"""

    def __init__(self, robot):
        self.scene = _FakeScene(robot)


class _FakeSensor:
    """记录 set_position_orientation 调用的相机替身。"""

    def __init__(self):
        self.pose_calls = []

    def set_position_orientation(self, position=None, orientation=None, frame=None):
        self.pose_calls.append((np.asarray(position, dtype=float),
                                np.asarray(orientation, dtype=float), frame))


class PnpCameraConfigTests(unittest.TestCase):
    """相机 YAML 解析、挂载点解析与无 external_sensors 的构建路径。"""

    def test_base_follow_camera_from_yaml(self):
        """默认随底盘相机必须是 540×540、base_link 相对位姿与 RGB。"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.yaml"
            path.write_text("""
base_follow_camera:
  name: pnp_base_follow
  mount: base_link
  position: [-0.2, 0.6, 2.0]
  orientation_xyzw: [-0.193, 0.4163, 0.8062, -0.3734]
  image_width: 540
  image_height: 540
""", encoding="utf-8")
            spec = pnp_env.pnp_camera_spec_from_config(str(path), "base_follow_camera")
        self.assertEqual(spec["name"], "pnp_base_follow")
        self.assertEqual(spec["modalities"], ["rgb"])
        self.assertEqual(spec["pose_frame"], "parent")
        self.assertEqual(spec["sensor_kwargs"]["image_width"], 540)
        self.assertEqual(spec["sensor_kwargs"]["image_height"], 540)
        self.assertNotIn("horizontal_aperture", spec["sensor_kwargs"])
        self.assertTrue(spec["relative_prim_path"].endswith("/base_link/pnp_base_follow"))

    def test_invalid_camera_config_is_locatable(self):
        """尺寸、挂载或四元数非法时报错必须点出配置键。"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.yaml"
            path.write_text("""
base_follow_camera:
  name: pnp_base_follow
  mount: base_link
  position: [-0.2, 0.6, 2.0]
  orientation_xyzw: [-0.193, 0.4163, 0.8062, -0.3734]
  image_width: 0
  image_height: 540
""", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "image_width"):
                pnp_env.pnp_camera_spec_from_config(str(path), "base_follow_camera")

    def test_build_environment_without_external_sensors(self):
        """HDF5 配置缺失 external_sensors 时，显式传入的相机仍进入环境配置。"""
        captured = {}
        fake_env = _FakeEnv(_FakeRobot([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))

        def fake_environment(configs):
            captured["config"] = configs
            return fake_env

        spec = {
            "sensor_type": "VisionSensor",
            "name": "pnp_base_follow",
            "relative_prim_path": "/robot_r1/base_link/pnp_base_follow",
            "pose_frame": "parent",
            "position": [-0.2, 0.6, 2.0],
            "orientation": [-0.193, 0.4163, 0.8062, -0.3734],
            "sensor_kwargs": {"image_width": 540, "image_height": 540},
            "modalities": ["rgb"],
        }
        env = pnp_env.build_camera_only_environment(
            {"robots": [{"name": "robot_r1"}], "env": {}}, spec, fake_environment)
        self.assertIs(env, fake_env)
        self.assertEqual(captured["config"]["env"]["external_sensors"], [spec])

    def test_world_pose_follows_base(self):
        """底盘世界位姿变化时相机世界位姿随之变化，且相对 mount 的局部位姿不变。"""
        base0 = np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        base1 = np.array([5.15, 0.05, 0.0, 0.0, 0.0, np.sin(0.05), np.cos(0.05)])
        sensor = _FakeSensor()
        mount0 = np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        mount1 = np.array([5.15, 0.05, 0.0, 0.0, 0.0, np.sin(0.05), np.cos(0.05)])
        for mount in (mount0, mount1):
            pnp_env.set_camera_pose_from_mount(sensor, mount, [-0.2, 0.6, 2.0],
                                               [-0.193, 0.4163, 0.8062, -0.3734])
        self.assertEqual(len(sensor.pose_calls), 2)
        for position, orientation, frame in sensor.pose_calls:
            np.testing.assert_allclose(position, [-0.2, 0.6, 2.0])
            np.testing.assert_allclose(orientation, [-0.193, 0.4163, 0.8062, -0.3734])
            self.assertEqual(frame, "parent")
        world0 = pnp_env.camera_world_pose_from_mount(
            base0, [-0.2, 0.6, 2.0], [-0.193, 0.4163, 0.8062, -0.3734])
        world1 = pnp_env.camera_world_pose_from_mount(
            base1, [-0.2, 0.6, 2.0], [-0.193, 0.4163, 0.8062, -0.3734])
        self.assertGreater(np.linalg.norm(world1[:3, 3] - world0[:3, 3]), 0.05)


if __name__ == "__main__":
    unittest.main()
