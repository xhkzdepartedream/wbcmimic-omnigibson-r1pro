"""任意连杆 FK 与世界系线速度雅可比的离线单测（合成 URDF + 数值差分）。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.runtime.robots.r1pro_kinematics import (
    Q21_NAMES,
    R1ProKinematicModel,
    default_guard_spheres,
    resolve_guard_spheres,
)

_SYNTHETIC_URDF = """<?xml version="1.0"?>
<robot name="synthetic_r1pro">
  <joint name="left_arm_joint1" type="revolute">
    <parent link="base_link"/><child link="left_link1"/>
    <origin xyz="0.0 0.25 0.45" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" velocity="2.0"/>
  </joint>
  <joint name="left_arm_joint2" type="revolute">
    <parent link="left_link1"/><child link="left_link2"/>
    <origin xyz="0.06 0.0 0.3" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" velocity="2.0"/>
  </joint>
  <joint name="left_arm_joint3" type="revolute">
    <parent link="left_link2"/><child link="left_gripper_link"/>
    <origin xyz="0.1 0.02 0.25" rpy="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-2.0" upper="2.0" velocity="2.0"/>
  </joint>
  <joint name="right_arm_joint1" type="revolute">
    <parent link="base_link"/><child link="right_link1"/>
    <origin xyz="0.0 -0.25 0.45" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" velocity="2.0"/>
  </joint>
  <joint name="right_arm_joint2" type="revolute">
    <parent link="right_link1"/><child link="right_gripper_link"/>
    <origin xyz="0.12 0.0 0.3" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" velocity="2.0"/>
  </joint>
</robot>
"""


def _yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class LinkKinematicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        path = Path(cls._tmp.name) / "synthetic.urdf"
        path.write_text(_SYNTHETIC_URDF, encoding="utf-8")
        identity = np.eye(4)
        cls.model = R1ProKinematicModel(str(path), eef_offsets={"left": identity, "right": identity.copy()})

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _state(self, base_xyz=(0.3, -0.2, 0.0), yaw=0.4, joints=None):
        q = np.zeros(len(Q21_NAMES))
        q[0], q[1], q[2] = base_xyz[0], base_xyz[1], yaw
        q[3:7] = 0.0
        for name, value in (joints or {"left_arm_joint1": 0.4, "left_arm_joint2": -0.3,
                                       "left_arm_joint3": 0.9, "right_arm_joint1": -0.5,
                                       "right_arm_joint2": 0.6}).items():
            q[Q21_NAMES.index(name)] = value
        T = np.eye(4)
        T[:3, :3] = _yaw(yaw)
        T[:3, 3] = [base_xyz[0], base_xyz[1], 0.0]
        return T, q

    def _pose_with(self, link, index, delta, T, q):
        if index >= 3:
            q2 = q.copy()
            q2[index] += delta
            T2 = T
        else:
            T2 = T.copy()
            q2 = q
            rotation = T[:3, :3]
            if index in (0, 1):
                T2[:3, 3] = T2[:3, 3] + rotation[:, index] * delta
            else:
                T2[:3, :3] = _yaw(delta) @ T2[:3, :3]
        return self.model.compute_link_poses_world(T2, q2, [link])[link][:3, 3]

    def test_link_pose_matches_cached_chain(self):
        """同一 link 连续两次查询命中链缓存且位姿一致。"""
        T, q = self._state()
        first = self.model.compute_link_poses_world(T, q, ["left_link2", "left_gripper_link"])
        second = self.model.compute_link_poses_world(T, q, ["left_link2", "left_gripper_link"])
        for link in first:
            np.testing.assert_allclose(first[link], second[link], atol=0.0)
            self.assertIn(link, self.model.__dict__["_link_chains"])

    def test_linear_jacobian_matches_finite_difference(self):
        """所有 21 列的线速度雅可比与中心差分一致（含底盘三列）。"""
        T, q = self._state()
        link = "left_gripper_link"
        jac = self.model.compute_link_linear_jacobians_world(T, q, [link])[link]
        self.assertEqual(jac.shape, (3, len(Q21_NAMES)))
        eps = 1e-6
        for column in range(len(Q21_NAMES)):
            plus = self._pose_with(link, column, eps, T, q)
            minus = self._pose_with(link, column, -eps, T, q)
            numeric = (plus - minus) / (2.0 * eps)
            np.testing.assert_allclose(jac[:, column], numeric, atol=2e-5, err_msg=f"列 {Q21_NAMES[column]}")

    def test_linear_jacobian_consistent_with_end_effector_jacobian(self):
        """gripper link 的 3x21 线速度雅可比等于 6x21 末端雅可比旋转回世界系的前三行。"""
        T, q = self._state()
        link = "right_gripper_link"
        full = self.model.compute_end_effector_jacobians(T, q)["right"]
        jac = self.model.compute_link_linear_jacobians_world(T, q, [link])[link]
        T_world_link = self.model.compute_link_poses_world(T, q, [link])[link]
        np.testing.assert_allclose(jac, T_world_link[:3, :3] @ full[:3, :], atol=1e-9)

    def test_unknown_link_raises(self):
        """不存在的连杆名由链构造器抛错，而不是静默返回空。"""
        T, q = self._state()
        with self.assertRaises(Exception):
            self.model.compute_link_poses_world(T, q, ["not_a_link"])

    def test_resolve_guard_spheres_filters_unknown(self):
        """未知 link 的球体规格被丢弃并如实返回名称，保留项是副本、不改动原字典。

        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        specs = [{"name": "ok", "link": "left_gripper_link", "radius": 0.05},
                 {"name": "bad", "link": "not_a_link", "radius": 0.05}]
        kept, skipped = resolve_guard_spheres(self.model, specs)
        self.assertEqual([item["name"] for item in kept], ["ok"])
        self.assertEqual(skipped, ["not_a_link"])
        self.assertEqual(kept[0], specs[0])
        self.assertIsNot(kept[0], specs[0])


if __name__ == "__main__":
    unittest.main()


class GuardSphereScaleTest(unittest.TestCase):
    """保护球默认半径与半径乘数。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        path = Path(cls._tmp.name) / "synthetic.urdf"
        path.write_text(_SYNTHETIC_URDF, encoding="utf-8")
        identity = np.eye(4)
        cls.model = R1ProKinematicModel(
            str(path), eef_offsets={"left": identity, "right": identity.copy()})

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_default_spheres_are_chunky(self):
        specs = default_guard_spheres()
        self.assertEqual(len(specs), 8)
        radii = {item["name"].split("_", 1)[1]: item["radius"] for item in specs}
        self.assertGreaterEqual(radii["hand_back"], 0.08)
        self.assertGreaterEqual(radii["elbow"], 0.10)

    def test_radius_scale_multiplies(self):
        specs = [{"name": "a", "link": "left_gripper_link",
                  "offset": (0.0, 0.0, 0.0), "radius": 0.06}]
        kept, _ = resolve_guard_spheres(self.model, specs, radius_scale=1.5)
        self.assertAlmostEqual(kept[0]["radius"], 0.09)
        with self.assertRaises(ValueError):
            resolve_guard_spheres(self.model, specs, radius_scale=0.0)


if __name__ == "__main__":
    unittest.main()
