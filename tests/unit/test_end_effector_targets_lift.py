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


if __name__ == "__main__":
    unittest.main()
