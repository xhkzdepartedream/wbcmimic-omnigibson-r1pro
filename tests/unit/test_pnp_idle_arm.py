"""PnP 候选编排的纯逻辑测试：左右臂都跟随 D(k) 变换后的轨迹。"""
import unittest

import numpy as np

from wbog.tasks.pnp_lunchbox.execution.orchestration import build_candidate_targets


class CandidateTargetTests(unittest.TestCase):
    def test_both_arms_follow_transform(self):
        """候选双臂目标：左右臂都被 D(k) 平移。"""
        count = 5
        targets = np.repeat(np.eye(4)[None, None], count, axis=0).repeat(2, axis=1)
        targets[:, 0, 0, 3] = 3.0
        targets[:, 1, 0, 3] = 4.0
        transforms = np.repeat(np.eye(4)[None], count, axis=0)
        transforms[:, :3, 3] = np.array([2.0, 0.0, 0.0])

        result = build_candidate_targets(targets, transforms)

        np.testing.assert_allclose(result[0, 0, :3, 3], np.array([5.0, 0.0, 0.0]))
        np.testing.assert_allclose(result[0, 1, :3, 3], np.array([6.0, 0.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
