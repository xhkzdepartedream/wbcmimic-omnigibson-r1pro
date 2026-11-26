"""PnP 源阶段检测的纯逻辑测试。"""
import unittest

import numpy as np

from wbog.tasks.pnp_lunchbox.setup.phases import detect_phase_steps


class DetectPhaseStepsTests(unittest.TestCase):
    def test_detects_close_latch_release(self):
        gripper = np.array([
            [1., 1.], [1., 1.], [1., -1.], [1., -1.], [1., 1.],
        ])
        held = np.array([False, False, False, True, True])
        self.assertEqual(detect_phase_steps(gripper, held), (2, 3, 4))

    def test_missing_boundaries_raise(self):
        gripper = np.ones((4, 2))
        held = np.array([False, False, True, True])
        with self.assertRaises(ValueError):
            detect_phase_steps(gripper, held)
        gripper = np.tile([1., -1.], (3, 1))
        with self.assertRaises(ValueError):
            detect_phase_steps(gripper, np.array([False, False, True]))


if __name__ == "__main__":
    unittest.main()
