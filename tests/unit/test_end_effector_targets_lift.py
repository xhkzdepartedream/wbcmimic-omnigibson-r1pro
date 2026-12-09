"""末端目标投影、水平偏移引入系数与候选双臂目标的离线单测。"""
from __future__ import annotations

import unittest

import numpy as np

from wbog.core.geometry.end_effector_targets import horizontal_offset_ramp


class HorizontalOffsetRampTest(unittest.TestCase):
    def test_zero_below_and_one_above(self):
        """低于安全高度线为 0，越过过渡带后为 1，过渡带中点约 0.5。"""
        heights = np.array([0.90, 0.95, 1.00, 1.025, 1.05, 1.10])
        ramp = horizontal_offset_ramp(heights, 1.00, ramp_m=0.05)
        self.assertEqual(float(ramp[0]), 0.0)
        self.assertAlmostEqual(float(ramp[2]), 0.0, places=12)
        self.assertAlmostEqual(float(ramp[3]), 0.5, places=12)
        self.assertAlmostEqual(float(ramp[4]), 1.0, places=12)
        self.assertAlmostEqual(float(ramp[5]), 1.0, places=12)

    def test_monotone_after_descent(self):
        """抬起后再次下探到低处时系数保持 1，不回退。"""
        heights = np.array([0.9, 1.2, 1.2, 1.0, 0.95, 0.9])
        ramp = horizontal_offset_ramp(heights, 1.0, ramp_m=0.05)
        np.testing.assert_allclose(ramp, np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0]), atol=1e-12)
        self.assertTrue(np.all(np.diff(ramp) >= 0.0))

    def test_never_reaches_line_keeps_zero(self):
        """全程低于安全高度线时始终为 0（保持原示范安全路径）。"""
        ramp = horizontal_offset_ramp(np.array([0.85, 0.9, 0.95]), 1.0, ramp_m=0.05)
        np.testing.assert_allclose(ramp, np.zeros(3), atol=0.0)

    def test_invalid_inputs_raise(self):
        """空曲线、非有限高度与非正过渡宽度都抛 ValueError。"""
        with self.assertRaises(ValueError):
            horizontal_offset_ramp(np.array([]), 1.0)
        with self.assertRaises(ValueError):
            horizontal_offset_ramp(np.array([0.9, np.nan]), 1.0)
        with self.assertRaises(ValueError):
            horizontal_offset_ramp(np.array([0.9, 1.1]), 1.0, ramp_m=0.0)

    def test_accepts_list_input(self):
        """普通列表输入同样可用，返回 ndarray。"""
        ramp = horizontal_offset_ramp([1.1, 1.1], 1.0)
        self.assertIsInstance(ramp, np.ndarray)
        np.testing.assert_allclose(ramp, [1.0, 1.0])


class BaseLocalHoldTest(unittest.TestCase):
    """闲置臂底盘局部系收姿的语义：只随底盘走，不被活动臂旋转甩飞。"""

    def test_reference_is_measured_idle_pose_in_base_frame(self):
        import numpy as np
        from wbog.core.geometry.end_effector_targets import base_local_hold_reference
        base = np.eye(4)
        base[:3, 3] = [1.0, -2.0, 0.0]
        idle = np.eye(4)
        idle[:3, 3] = [1.4, -2.1, 0.9]
        reference = base_local_hold_reference(base, idle)
        np.testing.assert_allclose(reference[:3, 3], [0.4, -0.1, 0.9], atol=1e-9)
        np.testing.assert_allclose(reference[:3, :3], np.eye(3), atol=1e-9)

    def test_projection_moves_with_base_only(self):
        import numpy as np
        from wbog.core.geometry.end_effector_targets import (
            base_local_hold_reference,
            project_base_local,
        )
        base0 = np.eye(4)
        idle0 = np.eye(4)
        idle0[:3, 3] = [0.3, 0.0, 0.9]
        reference = base_local_hold_reference(base0, idle0)
        moved = np.eye(4)
        rng = np.random.default_rng(0)
        yaw = 0.6
        rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0.0],
                             [np.sin(yaw), np.cos(yaw), 0.0],
                             [0.0, 0.0, 1.0]])
        moved[:3, :3] = rotation
        moved[:3, 3] = rng.normal(scale=0.5, size=3)
        projected = project_base_local(reference, moved)
        expected = moved @ reference
        np.testing.assert_allclose(projected, expected, atol=1e-9)
        # 回到首帧底盘位姿时应与实测首帧完全重合（证明参考未掺入任何指令目标）。
        np.testing.assert_allclose(project_base_local(reference, base0), idle0, atol=1e-9)

    def test_active_arm_rotation_does_not_leak_into_idle(self):
        """活动臂旋转不得污染闲置臂目标：闲置臂只随底盘做刚体运动。"""
        import math

        from wbog.core.geometry.end_effector_targets import (
            base_local_hold_reference,
            project_base_local,
        )
        base0 = np.eye(4)
        idle0 = np.eye(4)
        idle0[:3, 3] = [0.2, -0.3, 0.85]
        reference = base_local_hold_reference(base0, idle0)
        # 活动臂手腕绕自身 x 轴转 90°；它与闲置臂参考不存在任何耦合通道。
        angle = math.pi / 2.0
        active_rotation = np.array([[1.0, 0.0, 0.0, 0.0],
                                    [0.0, math.cos(angle), -math.sin(angle), 0.0],
                                    [0.0, math.sin(angle), math.cos(angle), 0.0],
                                    [0.0, 0.0, 0.0, 1.0]])
        # 底盘平移 0.5 m 并绕 z 轴转 90°，闲置臂必须随之做刚体运动。
        yaw90 = np.array([[0.0, -1.0, 0.0, 0.5],
                          [1.0, 0.0, 0.0, 0.1],
                          [0.0, 0.0, 1.0, 0.0],
                          [0.0, 0.0, 0.0, 1.0]])
        projected = project_base_local(reference, yaw90)

        expected_position = yaw90[:3, :3] @ idle0[:3, 3] + yaw90[:3, 3]
        np.testing.assert_allclose(projected[:3, 3], expected_position, atol=1e-9)
        # 闲置臂自身姿态仍是单位阵，投影后应恰为底盘姿态，不含活动臂旋转。
        np.testing.assert_allclose(projected[:3, :3], yaw90[:3, :3], atol=1e-9)
        leaked = yaw90[:3, :3] @ active_rotation[:3, :3]
        self.assertFalse(np.allclose(projected[:3, :3], leaked),
                         "闲置臂目标混入了活动臂旋转")

    def test_invalid_pose_raises(self):
        import numpy as np
        from wbog.core.geometry.end_effector_targets import (
            base_local_hold_reference,
            project_base_local,
        )
        with self.assertRaises(ValueError):
            base_local_hold_reference(np.eye(3), np.eye(4))
        with self.assertRaises(ValueError):
            project_base_local(np.eye(4), np.eye(2))


class CandidateTargetTests(unittest.TestCase):
    """候选双臂目标：左右臂都跟随 D(k) 平移。"""

    def test_both_arms_follow_transform(self):
        # 编排模块会拉起 QP 求解链（osqp），故在用例内导入，避免污染本文件其余纯几何用例。
        from wbog.tasks.pnp_lunchbox.orchestration import build_candidate_targets

        count = 5
        targets = np.repeat(np.eye(4)[None, None], count, axis=0).repeat(2, axis=1)
        targets[:, 0, 0, 3] = 3.0
        targets[:, 1, 0, 3] = 4.0
        transforms = np.repeat(np.eye(4)[None], count, axis=0)
        transforms[:, :3, 3] = np.array([2.0, 0.0, 0.0])

        result = build_candidate_targets(targets, transforms)

        np.testing.assert_allclose(result[0, 0, :3, 3], np.array([5.0, 0.0, 0.0]))
        np.testing.assert_allclose(result[0, 1, :3, 3], np.array([6.0, 0.0, 0.0]))


class CarryClearanceCurveTest(unittest.TestCase):
    """``carry_clearance_z_m`` 搬运拱高：默认零、中段恒定、入槽单调降回。"""

    COUNT = 240
    GRASP = 40
    RELEASE = 200

    def _profile(self, **kwargs) -> np.ndarray:
        from wbog.core.geometry.end_effector_targets import build_delta_profile

        pose = np.eye(4)
        transforms, _ = build_delta_profile(
            pose, pose, self.GRASP, self.RELEASE, self.COUNT, **kwargs)
        return transforms[:, 2, 3]

    def test_default_zero_matches_legacy_bitwise(self):
        """默认 0.0 时竖直分量逐位为零（与旧行为一致）。"""
        z = self._profile(pick_end_step=90, place_start_step=150)
        np.testing.assert_allclose(z, np.zeros(self.COUNT), atol=0.0)

    def test_arch_plateau_and_descent(self):
        """抓前 0、抓取段抬升、搬运中段恒为幅值、入槽段单调降回 0。"""
        z = self._profile(
            pick_end_step=90, place_start_step=150, carry_clearance_z_m=0.11)
        amplitude = 0.11
        np.testing.assert_allclose(z[: self.GRASP + 1], np.zeros(self.GRASP + 1), atol=0.0)
        self.assertAlmostEqual(float(z[90]), amplitude, places=12)
        np.testing.assert_allclose(z[90:151], np.full(151 - 90, amplitude), atol=1e-12)
        self.assertAlmostEqual(float(z[150]), amplitude, places=12)
        self.assertLess(float(z[175]), amplitude)
        self.assertGreater(float(z[175]), 0.0)
        np.testing.assert_allclose(z[self.RELEASE:], np.zeros(self.COUNT - self.RELEASE), atol=0.0)
        self.assertTrue(np.all(np.diff(z[150: self.RELEASE + 1]) <= 1e-12))
        self.assertLessEqual(float(z.max()), amplitude + 1e-12)

    def test_arch_defaults_to_quarter_boundaries(self):
        """未给两段边界时按释放段 1/4 与 3/4 抬升与下放。"""
        z = self._profile(carry_clearance_z_m=0.2)
        span = self.RELEASE - self.GRASP
        rise_end = self.GRASP + span // 4
        fall_start = self.GRASP + 3 * span // 4
        self.assertAlmostEqual(float(z[rise_end]), 0.2, places=12)
        self.assertAlmostEqual(float(z[fall_start]), 0.2, places=12)
        self.assertAlmostEqual(float(z[fall_start - 1]), 0.2, places=12)
        self.assertLess(float(z[(fall_start + self.RELEASE) // 2]), 0.2)
        np.testing.assert_allclose(z[self.RELEASE:], np.zeros(self.COUNT - self.RELEASE), atol=0.0)


if __name__ == "__main__":
    unittest.main()
