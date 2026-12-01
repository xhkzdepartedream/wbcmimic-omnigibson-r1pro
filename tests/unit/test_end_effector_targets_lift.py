"""水平偏移引入系数 ``horizontal_offset_ramp`` 的离线单测。"""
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
        import numpy as np
        from wbog.core.geometry.end_effector_targets import (
            base_local_hold_reference,
            project_base_local,
        )
        base0 = np.eye(4)
        idle0 = np.eye(4)
        idle0[:3, 3] = [0.2, -0.3, 0.85]
        reference = base_local_hold_reference(base0, idle0)
        # 活动臂手腕旋转 90° 与底盘静止无关，投影必须保持原样。
        np.testing.assert_allclose(project_base_local(reference, base0), idle0, atol=1e-9)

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


if __name__ == "__main__":
    unittest.main()
