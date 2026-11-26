"""单元测试：平面避障净空与底盘线速度半空间不等式。

覆盖点外距离、点内负距离、退化矩形除零保护、影响距离过滤、零速度恒可行、
底盘旋转后的法向一致性，以及非法输入拒绝。
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from wbog.core.geometry.planar_clearance import (
    PlanarObstacle2D,
    build_base_obstacle_inequalities,
    compute_planar_obstacle_clearance,
)


def _pose(x: float, y: float, yaw: float) -> np.ndarray:
    """构造底盘世界位姿，yaw 绕 z 轴旋转。"""
    pose = np.eye(4)
    pose[0, 0] = math.cos(yaw)
    pose[0, 1] = -math.sin(yaw)
    pose[1, 0] = math.sin(yaw)
    pose[1, 1] = math.cos(yaw)
    pose[0, 3] = x
    pose[1, 3] = y
    return pose


class PlanarClearanceTests(unittest.TestCase):
    """验证净空闭式解与不等式构造。"""

    def test_clearance_outside_returns_distance_and_outward_normal(self) -> None:
        obstacle = PlanarObstacle2D(name="wall", min_xy=(1.0, -1.0), max_xy=(2.0, 1.0))
        distance, normal = compute_planar_obstacle_clearance((0.0, 0.0), obstacle)
        self.assertAlmostEqual(distance, 1.0, places=9)
        np.testing.assert_allclose(normal, (-1.0, 0.0), atol=1e-12)

    def test_clearance_inside_returns_negative_distance_and_nearest_edge_normal(self) -> None:
        obstacle = PlanarObstacle2D(name="block", min_xy=(0.0, 0.0), max_xy=(1.0, 1.0))
        distance, normal = compute_planar_obstacle_clearance((0.9, 0.5), obstacle)
        self.assertAlmostEqual(distance, -0.1, places=9)
        np.testing.assert_allclose(normal, (1.0, 0.0), atol=1e-12)

    def test_clearance_degenerate_rectangle_does_not_divide_by_zero(self) -> None:
        obstacle = PlanarObstacle2D(name="point", min_xy=(0.5, 0.5), max_xy=(0.5, 0.5))
        distance, normal = compute_planar_obstacle_clearance((0.5, 0.5), obstacle)
        self.assertTrue(np.isfinite(distance))
        self.assertTrue(np.all(np.isfinite(normal)))
        self.assertAlmostEqual(float(np.linalg.norm(normal)), 1.0, places=12)

    def test_inequalities_skip_obstacles_beyond_influence_distance(self) -> None:
        obstacles = [
            PlanarObstacle2D(name="near", min_xy=(-1.0, -1.0), max_xy=(-0.5, 1.0)),
            PlanarObstacle2D(name="far", min_xy=(3.0, -1.0), max_xy=(4.0, 1.0)),
        ]
        matrix, lower, upper, debug = build_base_obstacle_inequalities(
            _pose(0.0, 0.0, 0.0), obstacles,
            base_radius_m=0.3, margin_m=0.03, influence_distance_m=0.25, approach_gain=3.0)
        self.assertEqual(matrix.shape, (1, 21))
        self.assertTrue(np.all(matrix[:, 2:] == 0.0))
        self.assertEqual(debug[0]["name"], "near")
        self.assertTrue(debug[0]["active"])
        self.assertFalse(debug[1]["active"])
        self.assertTrue(np.all(np.isinf(upper)))

    def test_inequalities_are_feasible_at_zero_velocity(self) -> None:
        obstacles = [
            PlanarObstacle2D(name="left", min_xy=(-0.62, -2.0), max_xy=(-0.35, 2.0)),
            PlanarObstacle2D(name="right", min_xy=(0.35, -2.0), max_xy=(0.62, 2.0)),
            PlanarObstacle2D(name="front", min_xy=(-2.0, 0.35), max_xy=(2.0, 0.62)),
        ]
        matrix, lower, upper, _ = build_base_obstacle_inequalities(
            _pose(0.0, 0.0, 0.0), obstacles,
            base_radius_m=0.34, margin_m=0.03, influence_distance_m=5.0, approach_gain=3.0)
        self.assertEqual(matrix.shape[0], 3)
        zero = np.zeros(21)
        slack = matrix @ zero - lower
        self.assertTrue(np.all(slack >= -1e-12))
        self.assertTrue(np.all(lower <= 0.0))
        self.assertTrue(np.all(np.isinf(upper)))

    def test_inequalities_rotate_normal_into_base_frame(self) -> None:
        obstacle = PlanarObstacle2D(name="wall", min_xy=(1.0, -5.0), max_xy=(2.0, 5.0))
        straight = build_base_obstacle_inequalities(
            _pose(0.0, 0.0, 0.0), [obstacle],
            base_radius_m=0.3, margin_m=0.0, influence_distance_m=5.0)
        turned = build_base_obstacle_inequalities(
            _pose(0.0, 0.0, math.pi / 2.0), [obstacle],
            base_radius_m=0.3, margin_m=0.0, influence_distance_m=5.0)
        np.testing.assert_allclose(straight[0][0, :2], (-1.0, 0.0), atol=1e-12)
        np.testing.assert_allclose(turned[0][0, :2], (0.0, 1.0), atol=1e-12)

    def test_zero_clearance_blocks_approach_but_keeps_tangential_motion(self) -> None:
        obstacle = PlanarObstacle2D(name="cupboard", min_xy=(0.5, -2.0), max_xy=(1.5, 2.0))
        matrix, lower, upper, debug = build_base_obstacle_inequalities(
            _pose(0.0, 0.0, 0.0), [obstacle],
            base_radius_m=0.5, margin_m=0.0, influence_distance_m=0.25)
        self.assertAlmostEqual(debug[0]["clearance_m"], 0.0, places=12)
        self.assertAlmostEqual(lower[0], 0.0, places=12)
        row = matrix[0, :2]
        self.assertLess(float(row @ np.array([1.0, 0.0])), -1e-6)
        self.assertAlmostEqual(float(row @ np.array([0.0, 1.0])), 0.0, places=12)

    def test_invalid_inputs_are_rejected(self) -> None:
        obstacles = [PlanarObstacle2D(name="bad", min_xy=(1.0, 1.0), max_xy=(0.0, 0.0))]
        with self.assertRaises(ValueError):
            compute_planar_obstacle_clearance((0.0, 0.0), obstacles[0])
        with self.assertRaises(ValueError):
            build_base_obstacle_inequalities(np.eye(3), [], base_radius_m=0.3)
        with self.assertRaises(ValueError):
            build_base_obstacle_inequalities(np.eye(4), [], base_radius_m=-0.1)
        with self.assertRaises(ValueError):
            build_base_obstacle_inequalities(np.eye(4), [], base_radius_m=0.3,
                                             approach_gain=0.0)


if __name__ == "__main__":
    unittest.main()
