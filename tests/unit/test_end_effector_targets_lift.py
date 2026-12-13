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

    def test_build_candidate_targets_supports_independent_per_arm_transforms(self):
        """分臂独立增广：仅对右臂施加盘子变换时，左臂逐帧保持原位零漂移。"""
        from wbog.core.geometry.end_effector_targets import build_candidate_targets

        count = 5
        targets = np.repeat(np.eye(4)[None, None], count, axis=0).repeat(2, axis=1)
        targets[:, 0, :3, 3] = np.array([5.6, 11.5, 0.88])
        targets[:, 1, :3, 3] = np.array([6.05, 12.2, 0.60])
        plate_tf = np.repeat(np.eye(4)[None], count, axis=0)
        plate_tf[:, :3, 3] = np.array([0.10, -0.05, 0.0])

        result = build_candidate_targets(targets, arm_transforms={"right": plate_tf})
        np.testing.assert_allclose(result[:, 0], targets[:, 0], atol=0.0)
        np.testing.assert_allclose(result[:, 1, :3, 3], targets[:, 1, :3, 3] + np.array([0.10, -0.05, 0.0]))

        # 两臂也可各自施加完全不同的变换。
        door_tf = np.repeat(np.eye(4)[None], count, axis=0)
        door_tf[:, :3, 3] = np.array([-0.03, 0.02, 0.0])
        both = build_candidate_targets(targets, arm_transforms={"left": door_tf, "right": plate_tf})
        np.testing.assert_allclose(both[:, 0, :3, 3], targets[:, 0, :3, 3] + np.array([-0.03, 0.02, 0.0]))
        np.testing.assert_allclose(both[:, 1, :3, 3], targets[:, 1, :3, 3] + np.array([0.10, -0.05, 0.0]))

        with self.assertRaises(ValueError):
            build_candidate_targets(targets)
        with self.assertRaises(ValueError):
            build_candidate_targets(targets, arm_transforms={"middle": plate_tf})
        with self.assertRaises(ValueError):
            build_candidate_targets(targets, arm_transforms={"left": door_tf, 0: plate_tf})


class PiecewiseOffsetProfileTest(unittest.TestCase):
    """``piecewise_offset_profile``：端点保持、余弦平滑、严格校验。"""

    COUNT = 240

    def _profile(self, keyframes):
        from wbog.core.geometry.end_effector_targets import piecewise_offset_profile

        return piecewise_offset_profile(keyframes, self.COUNT)

    def test_holds_end_values_and_smooths_between_keyframes(self):
        """首帧前恒取首值、末帧后恒取末值，相邻关键帧之间余弦单调过渡。"""
        profile = self._profile([
            (40, (0.0, 0.0, 0.0)),
            (90, (0.0, 0.0, 0.11)),
            (150, (0.0, 0.0, 0.11)),
            (200, (0.0, 0.0, 0.0)),
        ])
        np.testing.assert_allclose(profile[: 41], np.zeros((41, 3)), atol=0.0)
        np.testing.assert_allclose(profile[90:151, 2], np.full(61, 0.11), atol=1e-12)
        np.testing.assert_allclose(profile[200:], np.zeros((self.COUNT - 200, 3)), atol=0.0)
        self.assertAlmostEqual(float(profile[65, 2]), 0.055, places=12)
        self.assertTrue(np.all(np.diff(profile[40:91, 2]) >= -1e-12))
        self.assertTrue(np.all(np.diff(profile[150:201, 2]) <= 1e-12))
        self.assertLessEqual(float(profile[:, 2].max()), 0.11 + 1e-12)

    def test_holds_before_first_and_after_last_keyframe(self):
        """关键帧不覆盖首末时，区间外取端点值而非零。"""
        profile = self._profile([(50, (1.0, 2.0, 3.0)), (60, (1.0, 2.0, 4.0))])
        np.testing.assert_allclose(profile[: 51], np.repeat([[1.0, 2.0, 3.0]], 51, axis=0), atol=0.0)
        np.testing.assert_allclose(profile[60:], np.repeat([[1.0, 2.0, 4.0]], 180, axis=0), atol=0.0)
        self.assertTrue(np.all(np.diff(profile[:, 2]) >= -1e-12))

    def test_rejects_invalid_keyframes(self):
        """空序列、步号非严格递增或越界、偏置维度错误时抛 ValueError。"""
        with self.assertRaises(ValueError):
            self._profile([])
        with self.assertRaises(ValueError):
            self._profile([(10, (0.0, 0.0, 0.0)), (10, (0.0, 0.0, 1.0))])
        with self.assertRaises(ValueError):
            self._profile([(self.COUNT, (0.0, 0.0, 1.0))])
        with self.assertRaises(ValueError):
            self._profile([(-1, (0.0, 0.0, 1.0))])
        with self.assertRaises(ValueError):
            self._profile([(10, (0.0, 1.0))])
        with self.assertRaises(ValueError):
            self._profile([(10, (0.0, 0.0, float("nan")))])


class OffsetKeyframesDeltaProfileTest(unittest.TestCase):
    """``build_delta_profile(offset_keyframes=...)`` 在既有走廊偏移上叠加分段偏置。"""

    COUNT = 240
    GRASP = 40
    RELEASE = 200

    def _transforms(self, **kwargs) -> np.ndarray:
        from wbog.core.geometry.end_effector_targets import build_delta_profile

        pose = np.eye(4)
        transforms, _ = build_delta_profile(
            pose, pose, self.GRASP, self.RELEASE, self.COUNT, **kwargs)
        return transforms

    def test_adds_profile_on_top_of_corridor_offsets(self):
        """关键帧偏置与两段走廊偏移相加，且默认 None 时逐位为旧行为。"""
        from wbog.core.geometry.end_effector_targets import piecewise_offset_profile

        baseline = self._transforms(
            place_delta=(0.0, 0.24, 0.0), pick_end_step=90, place_start_step=150)
        keyframes = [(90, (0.0, 0.0, 0.0)), (150, (0.0, 0.0, 0.12))]
        combined = self._transforms(
            place_delta=(0.0, 0.24, 0.0), pick_end_step=90, place_start_step=150,
            offset_keyframes=keyframes)
        expected = baseline[:, :3, 3] + piecewise_offset_profile(keyframes, self.COUNT)
        np.testing.assert_allclose(combined[:, :3, 3], expected, atol=1e-12)
        self.assertAlmostEqual(float(combined[200, 2, 3]), 0.12, places=12)
        np.testing.assert_allclose(combined[0, :3, 3], baseline[0, :3, 3], atol=0.0)


if __name__ == "__main__":
    unittest.main()
