"""PnP 候选筛查的纯逻辑测试：位移剖面与执行同口径，足迹与 AABB 判定边界正确。"""
import unittest

import numpy as np

from wbog.core.geometry.end_effector_targets import build_delta_profile
from wbog.tasks.pnp_lunchbox.screen import (
    _horizontal_distance,
    _pick_single,
    _select_fps,
    delta_profile,
    footprint_hits_box,
    point_in_box,
    screen,
)


class DeltaProfileTest(unittest.TestCase):
    """筛查用逐帧平移必须与执行侧 D(k) 剖面逐元素一致。"""

    def test_matches_build_delta_profile(self):
        dxy = np.array([0.30, -0.14])
        count, grasp_step, release_step = 652, 289, 613
        source_pose = np.eye(4)
        candidate_pose = np.eye(4)
        candidate_pose[:2, 3] = dxy
        transforms, _ = build_delta_profile(source_pose, candidate_pose, grasp_step, release_step, count)
        expected = transforms[:, :3, 3]
        actual = delta_profile(dxy, count, grasp_step, release_step)
        self.assertEqual(actual.shape, expected.shape)
        self.assertLess(float(np.max(np.abs(actual - expected))), 1e-12)

    def test_constant_until_grasp_then_decays(self):
        dxy = np.array([0.2, 0.1])
        profile = delta_profile(dxy, 30, 10, 20)
        np.testing.assert_allclose(profile[:11, :2], np.repeat(dxy[None], 11, axis=0), atol=1e-15)
        self.assertTrue(np.all(np.linalg.norm(profile[11:20, :2], axis=1) <= np.linalg.norm(dxy) + 1e-15))
        np.testing.assert_allclose(profile[20:, :], 0.0, atol=1e-15)

    def test_z_axis_untouched(self):
        profile = delta_profile(np.array([0.1, 0.0]), 20, 5, 10)
        np.testing.assert_allclose(profile[:, 2], 0.0, atol=0.0)

    def test_small_candidate_tilt_far_from_origin_has_no_lever_arm_z_drift(self):
        """远离世界原点的候选发生微小沉降倾斜时，纯平移剖面不得引入杠杆伪平移。"""
        source_pose = np.eye(4)
        source_pose[:3, 3] = np.array([4.35, 0.15, 0.972])
        angle = np.deg2rad(0.5)
        rot_y = np.array([
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ])
        candidate_pose = np.eye(4)
        candidate_pose[:3, :3] = rot_y
        candidate_pose[:3, 3] = np.array([4.49, 0.01, 0.972])

        transforms, delta = build_delta_profile(source_pose, candidate_pose, 10, 20, 30)
        expected_t = candidate_pose[:3, 3] - source_pose[:3, 3]
        np.testing.assert_allclose(delta[:3, :3], np.eye(3), atol=1e-15)
        np.testing.assert_allclose(delta[:3, 3], expected_t, atol=1e-15)
        np.testing.assert_allclose(transforms[0, :3, 3], expected_t, atol=1e-15)
        self.assertAlmostEqual(float(transforms[0, 2, 3]), 0.0, places=12)


class BoxTests(unittest.TestCase):
    """AABB 与足迹判定覆盖边值。"""

    box_min = np.array([4.086, -0.604, 0.912])
    box_max = np.array([4.334, -0.305, 1.050])

    def test_point_inside_and_outside(self):
        center = (self.box_min + self.box_max) / 2
        self.assertTrue(point_in_box(center, self.box_min, self.box_max))
        far = self.box_max + 1.0
        self.assertFalse(point_in_box(far, self.box_min, self.box_max))

    def test_margin_widens_box(self):
        just_outside = self.box_max + 0.015
        self.assertFalse(point_in_box(just_outside, self.box_min, self.box_max, margin=0.01))
        self.assertTrue(point_in_box(just_outside, self.box_min, self.box_max, margin=0.02))

    def test_footprint_overlap(self):
        foot_xy = np.array([0.14, 0.30])
        sand_min = np.array([0.0, 0.0, 0.94])
        sand_max = np.array([0.14, 0.30, 0.98])
        box_center = (self.box_min[:2] + self.box_max[:2]) / 2
        self.assertTrue(
            footprint_hits_box(box_center, foot_xy, sand_min, sand_max, self.box_min, self.box_max)
        )
        far_xy = box_center + np.array([2.0, 2.0])
        self.assertFalse(
            footprint_hits_box(far_xy, foot_xy, sand_min, sand_max, self.box_min, self.box_max)
        )


class ScreenFixtureTest(unittest.TestCase):
    """合成几何只放一个合法点，筛查必须选中它。"""

    def test_screen_returns_reachable_clear_candidate(self):
        geometry = {
            "chopping_board_211": {
                "aabb_min": [3.88, -0.21, 0.887],
                "aabb_max": [4.72, 0.55, 0.953],
            },
            "packing_box_210": {
                "aabb_min": [4.086, -0.604, 0.912],
                "aabb_max": [4.334, -0.305, 1.050],
            },
            "club_sandwich_209": {
                "aabb_min": [4.20, -0.42, 0.945],
                "aabb_max": [4.34, -0.12, 0.985],
                "pos": [4.27, -0.27, 0.965],
            },
        }
        count, grasp_step, release_step = 40, 20, 30
        targets = np.repeat(np.eye(4)[None, None], count * 2, axis=0).reshape(count, 2, 4, 4)
        targets[:, :, :3, 3] = np.array([4.36, 0.17, 0.98])
        base_pose = np.repeat(np.eye(4)[None], count, axis=0)
        base_pose[:, :3, 3] = np.array([5.08, -0.21, 0.0])
        source_path = {
            "targets": targets,
            "base_pose": base_pose,
            "grasp_step": np.int64(grasp_step),
            "release_step": np.int64(release_step),
        }

        logs = []
        payload = screen(geometry, source_path, log=lambda *args: logs.append(args))

        proposal = payload["proposals"][0]
        self.assertEqual(proposal["tag"], "cand_board_00")
        self.assertGreater(proposal["distance_m"], 0.0)
        arm_reach = float(np.linalg.norm(np.array([4.36, 0.17]) - np.array([5.08, -0.21])))
        grasp_xy = np.array([4.36, 0.17]) + (np.array(proposal["proposal_xy"]) - np.array([4.27, -0.27]))
        self.assertLessEqual(float(np.linalg.norm(grasp_xy - np.array([5.08, -0.21]))), arm_reach + 0.02 + 1e-9)
        self.assertFalse(
            footprint_hits_box(
                np.array(proposal["proposal_xy"]),
                np.array([0.14, 0.30]),
                np.array(geometry["club_sandwich_209"]["aabb_min"]),
                np.array(geometry["club_sandwich_209"]["aabb_max"]),
                np.array(geometry["packing_box_210"]["aabb_min"]),
                np.array(geometry["packing_box_210"]["aabb_max"]),
            )
        )
        self.assertEqual(payload["support_analysis"]["source_support_object"], "chopping_board_211")
        self.assertTrue(any("valid candidates" in str(line) for line in logs))


class MultiCandidateSelectionTest(unittest.TestCase):
    """多候选 FPS 选择：count=1 兼容旧行为，多候选确定性与间距硬判据正确。"""

    def test_select_fps_spacing_and_determinism(self):
        results = [
            (0.10, 0.78, 4.10, 0.00),
            (0.15, 0.79, 4.25, 0.00),
            (0.20, 0.80, 4.40, 0.00),
            (0.25, 0.81, 4.55, 0.00),
            (0.30, 0.82, 4.70, 0.00),
        ]
        selected = _select_fps(results, count=3, min_spacing=0.10)
        self.assertEqual(len(selected), 3)
        for i in range(len(selected)):
            for j in range(i + 1, len(selected)):
                self.assertGreaterEqual(_horizontal_distance(selected[i], selected[j]), 0.10 - 1e-9)
        self.assertEqual(selected, _select_fps(results, count=3, min_spacing=0.10))

    def test_select_fps_stops_when_spacing_cannot_be_met(self):
        results = [(0.10, 0.78, 4.10, 0.00), (0.15, 0.79, 4.15, 0.00)]
        self.assertEqual(len(_select_fps(results, count=2, min_spacing=0.10)), 1)

    def test_pick_single_keeps_legacy_preference(self):
        results = [(0.31, 0.80, 4.1, 0.0), (0.20, 0.81, 4.2, 0.0), (0.25, 0.82, 4.3, 0.0)]
        self.assertEqual(_pick_single(results)[0], 0.25)

    def test_screen_rejects_invalid_arguments(self):
        geometry = {
            "chopping_board_211": {"aabb_min": [0, 0, 0], "aabb_max": [1, 1, 1]},
            "packing_box_210": {"aabb_min": [10, 10, 0], "aabb_max": [11, 11, 1]},
            "club_sandwich_209": {"aabb_min": [0, 0, 0], "aabb_max": [0.1, 0.1, 0.1], "pos": [0.05, 0.05, 0.05]},
        }
        source_path = {
            "targets": np.zeros((4, 2, 4, 4)),
            "base_pose": np.zeros((4, 4, 4)),
            "grasp_step": np.int64(1),
            "release_step": np.int64(2),
        }
        with self.assertRaises(ValueError):
            screen(geometry, source_path, log=lambda *args: None, count=0)
        with self.assertRaises(ValueError):
            screen(geometry, source_path, log=lambda *args: None, min_spacing=-0.01)

    def test_build_delta_profile_corridor_window_preserves_mid_centerline(self):
        from wbog.core.geometry.end_effector_targets import build_delta_profile

        src = np.eye(4)
        cand = np.eye(4)
        cand[:3, 3] = [0.05, -0.04, 0.0]
        place = np.array([0.0, 0.22, 0.06])
        transforms, _ = build_delta_profile(
            src, cand, grasp_step=10, release_step=40, count=50,
            place_delta=place, pick_end_step=20, place_start_step=30)
        np.testing.assert_allclose(transforms[0, :3, 3], [0.05, -0.04, 0.0])
        np.testing.assert_allclose(transforms[10, :3, 3], [0.05, -0.04, 0.0])
        # 中段走廊 (20..30) 严格归零，不把起终点偏移带入窄过道
        np.testing.assert_allclose(transforms[20:31, :3, 3], 0.0, atol=1e-12)
        np.testing.assert_allclose(transforms[40, :3, 3], place)
        np.testing.assert_allclose(transforms[49, :3, 3], place)


if __name__ == "__main__":
    unittest.main()
