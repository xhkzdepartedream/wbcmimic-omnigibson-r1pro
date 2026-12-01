"""3D 球体-AABB 有向距离与速度屏障不等式的离线单测。"""
from __future__ import annotations

import unittest

import numpy as np

from wbog.core.geometry.spatial_clearance import (
    BASE_VELOCITY_DIM,
    build_spatial_clearance_inequalities,
    make_box_obstacle,
    sphere_aabb_clearances,
    sphere_aabb_signed_distance,
)


def _box(name="counter", low=(-1.0, -1.0, 0.0), high=(1.0, 1.0, 0.8)):
    return make_box_obstacle(name, low, high)


class SphereAabbDistanceTest(unittest.TestCase):
    def test_outside_distance_and_normal(self):
        """盒外侧：距离为正，法向由盒面指向球心。"""
        distance, normal = sphere_aabb_signed_distance((2.5, 0.0, 0.4), (-1, -1, 0), (1, 1, 0.8))
        self.assertAlmostEqual(distance, 1.5, places=9)
        np.testing.assert_allclose(normal, [1.0, 0.0, 0.0], atol=1e-12)

    def test_corner_distance(self):
        """角点外侧：距离走欧氏距离，法向为对角方向。"""
        distance, normal = sphere_aabb_signed_distance((2.0, 2.0, 0.4), (-1, -1, 0), (1, 1, 0.8))
        self.assertAlmostEqual(distance, np.sqrt(2.0), places=9)
        np.testing.assert_allclose(normal, [np.sqrt(0.5), np.sqrt(0.5), 0.0], atol=1e-12)

    def test_inside_uses_smallest_face_gap(self):
        """盒内侧：距离为负的最小面间距，法向指向最近的面。"""
        distance, normal = sphere_aabb_signed_distance((0.9, 0.0, 0.4), (-1, -1, 0), (1, 1, 0.8))
        self.assertAlmostEqual(distance, -0.1, places=9)
        np.testing.assert_allclose(normal, [1.0, 0.0, 0.0], atol=1e-12)
        distance, normal = sphere_aabb_signed_distance((0.0, 0.0, 0.05), (-1, -1, 0), (1, 1, 0.8))
        self.assertAlmostEqual(distance, -0.05, places=9)
        np.testing.assert_allclose(normal, [0.0, 0.0, -1.0], atol=1e-12)

    def test_vectorized_matches_scalar(self):
        """向量化结果与逐对调用完全一致（含半径扣除）。"""
        centers = np.array([[2.0, 0.0, 0.4], [0.9, 0.0, 0.4], [0.0, 0.0, 0.1]])
        obstacles = [_box(), _box("shelf", (-3.0, -3.0, 0.0), (-2.0, -2.0, 1.0))]
        clearance, normals = sphere_aabb_clearances(centers, obstacles, radii=0.05)
        for si, center in enumerate(centers):
            for oi, box in enumerate(obstacles):
                distance, normal = sphere_aabb_signed_distance(center, box.low, box.high)
                self.assertAlmostEqual(clearance[si, oi], distance - 0.05, places=9)
                np.testing.assert_allclose(normals[si, oi], normal, atol=1e-12)

    def test_empty_obstacles(self):
        """无障碍时返回 (S, 0) 形状，不抛错。"""
        clearance, normals = sphere_aabb_clearances(np.zeros((2, 3)), [], radii=0.02)
        self.assertEqual(clearance.shape, (2, 0))
        self.assertEqual(normals.shape, (2, 0, 3))


class SpatialInequalityTest(unittest.TestCase):
    def _jacobians(self, count):
        jac = np.zeros((3, BASE_VELOCITY_DIM))
        jac[0, 0] = 1.0
        jac[1, 1] = 1.0
        jac[2, 2] = 1.0
        return [jac.copy() for _ in range(count)]

    def test_row_matches_normal_and_gain(self):
        """约束行等于 n^T J，右端等于 -gain*clearance。"""
        centers = np.array([[2.0, 0.0, 0.4]])
        matrix, lower, upper, debug = build_spatial_clearance_inequalities(
            centers, self._jacobians(1), [_box()], 0.05,
            influence_distance_m=1.0, gain=2.0, sphere_names=["wrist_left"])
        self.assertEqual(matrix.shape, (1, BASE_VELOCITY_DIM))
        self.assertAlmostEqual(float(matrix[0, 0]), 1.0, places=9)
        self.assertAlmostEqual(float(lower[0]), -2.0 * (2.0 - 1.0 - 0.05), places=9)
        self.assertTrue(np.isinf(upper[0]))
        self.assertEqual(debug[0]["obstacle"], "counter")
        self.assertEqual(debug[0]["sphere"], "wrist_left")

    def test_zero_velocity_always_feasible(self):
        """u=0 必须满足所有约束（右端恒不大于 0），含穿入内侧的情形。"""
        centers = np.array([[0.9, 0.0, 0.4], [2.0, 0.0, 0.4]])
        matrix, lower, upper, debug = build_spatial_clearance_inequalities(
            centers, self._jacobians(2), [_box()], 0.05, influence_distance_m=1.5)
        self.assertEqual(matrix.shape[0], len(lower))
        self.assertTrue(np.all(lower <= 0.0))
        inside_rows = [item for item in debug if item["clearance_m"] < 0.0]
        self.assertTrue(inside_rows)
        for item in inside_rows:
            self.assertEqual(item["lower_bound"], 0.0)

    def test_inactive_pairs_skipped(self):
        """表面距离超过影响距离的球-盒对不生成约束。"""
        centers = np.array([[5.0, 0.0, 0.4]])
        matrix, lower, _upper, debug = build_spatial_clearance_inequalities(
            centers, self._jacobians(1), [_box()], 0.05, influence_distance_m=0.1)
        self.assertEqual(matrix.shape, (0, BASE_VELOCITY_DIM))
        self.assertEqual(lower.shape, (0,))
        self.assertEqual(debug, [])

    def test_exempt_masks_pairs(self):
        """豁免矩阵为 True 的球-盒对不参与约束。"""
        centers = np.array([[2.0, 0.0, 0.4]])
        exempt = np.array([[True]])
        matrix, lower, _upper, debug = build_spatial_clearance_inequalities(
            centers, self._jacobians(1), [_box()], 0.05,
            influence_distance_m=1.0, exempt=exempt)
        self.assertEqual(matrix.shape[0], 0)
        self.assertEqual(lower.shape[0], 0)
        self.assertEqual(debug, [])

    def test_empty_obstacles_shapes(self):
        """无障碍时返回形状正确的空约束。"""
        matrix, lower, upper, debug = build_spatial_clearance_inequalities(
            np.zeros((2, 3)), self._jacobians(2), [], 0.05)
        self.assertEqual(matrix.shape, (0, BASE_VELOCITY_DIM))
        self.assertEqual(lower.shape, (0,))
        self.assertEqual(upper.shape, (0,))
        self.assertEqual(debug, [])

    def test_shape_errors(self):
        """雅可比形状或数量不匹配时抛 ValueError。"""
        with self.assertRaises(ValueError):
            build_spatial_clearance_inequalities(
                np.zeros((2, 3)), self._jacobians(1), [_box()], 0.05)
        with self.assertRaises(ValueError):
            build_spatial_clearance_inequalities(
                np.zeros((1, 3)), [np.zeros((3, 5))], [_box()], 0.05)


if __name__ == "__main__":
    unittest.main()
