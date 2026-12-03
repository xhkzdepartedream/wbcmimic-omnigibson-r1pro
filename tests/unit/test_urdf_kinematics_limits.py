"""URDF 限位解析与串联链 FK 缓存的离线单测（合成 URDF，零仿真依赖）。

覆盖两件事：
  · parse_urdf_joints 按关节类型决定 limit 是必需还是有则校验，缺失时抛 UrdfFormatError；
  · KinematicChain 的 1-entry FK 缓存不改变数值、随 q 失效、且返回值可被调用方随意修改。
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.runtime.robots.urdf_kinematics import (
    KinematicChain,
    UrdfFormatError,
    parse_urdf_joints,
)

_HEADER = """<?xml version="1.0"?>
<robot name="limits_probe">
"""

_FOOTER = """</robot>
"""


def _joint(name, jtype, limit=None, parent="base_link", child=None, axis="0 0 1"):
    child = child or f"{name}_link"
    body = f'  <joint name="{name}" type="{jtype}">\n'
    body += f'    <parent link="{parent}"/><child link="{child}"/>\n'
    body += f'    <origin xyz="0.1 0 0.2" rpy="0 0 0"/><axis xyz="{axis}"/>\n'
    if limit is not None:
        body += f'    <limit {limit}/>\n'
    body += "  </joint>\n"
    return body


class _UrdfFixture(unittest.TestCase):
    """把拼好的 URDF 片段写进临时文件，供各用例解析。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)

    def _parse(self, body):
        path = Path(self._tmp.name) / "probe.urdf"
        path.write_text(_HEADER + body + _FOOTER, encoding="utf-8")
        return parse_urdf_joints(str(path))


class UrdfLimitParseTest(_UrdfFixture):
    """revolute/prismatic 必须有完整限位，continuous/fixed 不强制。"""

    def test_format_error_is_value_error(self):
        self.assertTrue(issubclass(UrdfFormatError, ValueError))

    def test_revolute_with_full_limit_parses(self):
        joints = self._parse(_joint("j1", "revolute", 'lower="-1.0" upper="1.5" velocity="2.0"'))
        self.assertEqual((joints["j1"].lower, joints["j1"].upper, joints["j1"].velocity),
                         (-1.0, 1.5, 2.0))

    def test_revolute_without_limit_raises(self):
        with self.assertRaises(UrdfFormatError) as ctx:
            self._parse(_joint("j1", "revolute"))
        self.assertIn("j1", str(ctx.exception))

    def test_revolute_missing_velocity_raises(self):
        with self.assertRaises(UrdfFormatError) as ctx:
            self._parse(_joint("j1", "revolute", 'lower="-1.0" upper="1.0"'))
        self.assertIn("velocity", str(ctx.exception))

    def test_prismatic_missing_upper_raises(self):
        with self.assertRaises(UrdfFormatError) as ctx:
            self._parse(_joint("j1", "prismatic", 'lower="0.0" velocity="0.5"'))
        self.assertIn("upper", str(ctx.exception))

    def test_prismatic_negative_velocity_raises(self):
        with self.assertRaises(UrdfFormatError):
            self._parse(_joint("j1", "prismatic", 'lower="0.0" upper="0.2" velocity="-1"'))

    def test_non_numeric_limit_raises(self):
        with self.assertRaises(UrdfFormatError):
            self._parse(_joint("j1", "revolute", 'lower="a" upper="1.0" velocity="1.0"'))

    def test_upper_below_lower_raises(self):
        with self.assertRaises(UrdfFormatError):
            self._parse(_joint("j1", "revolute", 'lower="1.0" upper="0.0" velocity="1.0"'))

    def test_continuous_without_limit_parses_as_zero(self):
        joints = self._parse(_joint("wheel", "continuous"))
        self.assertEqual((joints["wheel"].lower, joints["wheel"].upper), (0.0, 0.0))
        self.assertEqual(joints["wheel"].velocity, 0.0)

    def test_continuous_with_velocity_only_parses(self):
        joints = self._parse(_joint("wheel", "continuous", 'velocity="30.0"'))
        self.assertEqual(joints["wheel"].velocity, 30.0)

    def test_fixed_without_limit_parses(self):
        joints = self._parse(_joint("mount", "fixed"))
        self.assertFalse(joints["mount"].movable)

    def test_r1pro_shape_mixture_parses(self):
        """真实 R1Pro 的四种关节形态同时出现时全部解析通过。"""
        body = "".join([
            _joint("arm_joint1", "revolute", 'lower="-2.9" upper="2.9" velocity="4.0"'),
            _joint("torso_joint1", "prismatic", 'lower="0.0" upper="0.35" velocity="0.1"',
                   parent="arm_joint1_link"),
            _joint("wheel_motor_joint1", "continuous", parent="torso_joint1_link"),
            '<joint name="zed_joint" type="fixed">',
            '  <parent link="wheel_motor_joint1_link"/><child link="zed_link"/>',
            '  <origin xyz="0 0 0" rpy="0 0 0"/>',
            '</joint>',
        ])
        joints = self._parse(body)
        self.assertEqual(sorted(joints), ["arm_joint1", "torso_joint1", "wheel_motor_joint1", "zed_joint"])
        self.assertEqual(joints["torso_joint1"].upper, 0.35)
        self.assertEqual(joints["wheel_motor_joint1"].type, "continuous")

    @unittest.skipUnless(os.environ.get("WBOG_R1PRO_URDF"), "未提供 WBOG_R1PRO_URDF，跳过真实 URDF 解析")
    def test_real_r1pro_urdf_parses(self):
        """对真实 R1Pro URDF 解析：21 revolute + 4 prismatic + 3 continuous + 7 fixed。"""
        joints = parse_urdf_joints(os.environ["WBOG_R1PRO_URDF"])
        by_type = {}
        for joint in joints.values():
            by_type[joint.type] = by_type.get(joint.type, 0) + 1
        self.assertEqual(by_type, {"revolute": 21, "prismatic": 4, "continuous": 3, "fixed": 7})
        for joint in joints.values():
            if joint.type in ("revolute", "prismatic"):
                self.assertGreater(abs(joint.upper - joint.lower), 0.0, msg=joint.name)
            if joint.type == "continuous":
                self.assertEqual((joint.lower, joint.upper), (0.0, 0.0))


class FkCacheTest(unittest.TestCase):
    """1-entry 缓存：命中不改变数值、q 变更失效、返回值可随意修改。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        path = Path(cls._tmp.name) / "chain.urdf"
        body = "".join([
            _joint("j1", "revolute", 'lower="-3" upper="3" velocity="2"'),
            _joint("j2", "revolute", 'lower="-3" upper="3" velocity="2"',
                   parent="j1_link", axis="0 1 0"),
            _joint("j3", "prismatic", 'lower="0" upper="0.3" velocity="0.2"',
                   parent="j2_link", axis="1 0 0"),
        ])
        path.write_text(_HEADER + body + _FOOTER, encoding="utf-8")
        cls.joints = parse_urdf_joints(str(path))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _chain(self):
        return KinematicChain(self.joints, "base_link", "j3_link")

    def test_second_call_reuses_cache(self):
        chain = self._chain()
        q = {"j1": 0.3, "j2": -0.4, "j3": 0.12}
        first = chain.fk(q)
        cache_after_first = chain._fk_cache
        second = chain.fk(q)
        np.testing.assert_array_equal(first, second)
        self.assertIs(chain._fk_cache, cache_after_first)

    def test_cache_invalidated_by_q_change(self):
        chain = self._chain()
        first = chain.fk({"j1": 0.0, "j2": 0.0, "j3": 0.0})
        second = chain.fk({"j1": 0.5, "j2": 0.0, "j3": 0.0})
        self.assertFalse(np.array_equal(first, second))
        self.assertEqual(chain._fk_cache[0], (0.5, 0.0, 0.0))

    def test_mutating_return_does_not_pollute_cache(self):
        chain = self._chain()
        q = {"j1": 0.1, "j2": 0.2, "j3": 0.02}
        expected = self._chain().fk(q).copy()
        polluted = chain.fk(q)
        polluted[:3, 3] = 999.0
        np.testing.assert_array_equal(chain.fk(q), expected)

    def test_mutating_joint_frames_does_not_pollute_cache(self):
        chain = self._chain()
        q = {"j1": 0.1, "j2": 0.2, "j3": 0.02}
        _, frames_first = chain.fk(q, want_joint_frames=True)
        expected_axis = frames_first[0]["axis_root"].copy()
        expected_origin = frames_first[0]["origin_root"].copy()
        frames_first[0]["axis_root"][:] = 42.0
        frames_first[0]["origin_root"][:] = 42.0
        _, frames_second = chain.fk(q, want_joint_frames=True)
        np.testing.assert_array_equal(frames_second[0]["axis_root"], expected_axis)
        np.testing.assert_array_equal(frames_second[0]["origin_root"], expected_origin)

    def test_cached_result_matches_uncached_bitwise(self):
        q = {"j1": -0.7, "j2": 0.35, "j3": 0.2}
        cached = self._chain()
        cached.fk(q)
        cached.fk(q)
        uncached = self._chain()
        np.testing.assert_array_equal(cached.fk(q), uncached.fk(q))
        j_cached, t_cached = cached.jacobian(q)
        j_uncached, t_uncached = uncached.jacobian(q)
        np.testing.assert_array_equal(j_cached, j_uncached)
        np.testing.assert_array_equal(t_cached, t_uncached)

    def test_jacobian_reuses_fk_cache(self):
        chain = self._chain()
        q = {"j1": 0.2, "j2": 0.1, "j3": 0.05}
        chain.fk(q)
        cache_before = chain._fk_cache
        chain.jacobian(q)
        self.assertIs(chain._fk_cache, cache_before)


if __name__ == "__main__":
    unittest.main()
