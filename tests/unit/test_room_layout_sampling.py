"""二维约束房间采样的离线测试。"""
from __future__ import annotations

import unittest

import numpy as np

from wbog.config.initialization_request import build_initialization_request
from wbog.contracts.task_hooks import INITIALIZATION_STRATEGIES
from wbog.geometry.room_layout_sampling import (
    Rect2D,
    sample_constrained_room_layout,
)


def _grid(size=8.0, step=0.25):
    """生成规则二维支撑点。

    输入:
      · size: 正方形边长，单位 m。
      · step: 栅格间距，单位 m。
    输出:
      · 返回 (N, 2) 世界坐标点。
    失败行为:
      · 无。
    """
    values = np.arange(-size / 2, size / 2 + step, step)
    return np.stack(np.meshgrid(values, values), axis=-1).reshape(-1, 2)


class TestRoomLayoutSampling(unittest.TestCase):
    """验证二维采样只使用显式支撑点、足迹和障碍。"""

    def test_layout_avoids_obstacle_and_asset(self):
        """采出的资产与机器人都避开静态障碍并互不重叠。"""
        points = _grid()
        obstacle = Rect2D(np.array([0.0, 0.0]), np.array([0.5, 0.5]))
        sample = sample_constrained_room_layout(
            points, points, [obstacle], np.array([0.2, 0.15]), np.array([0.15, 0.15]),
            np.array([-3.0, -3.0]), np.array([3.0, 3.0]), 1.0, 1.0,
            np.random.default_rng(4), object_attempts=100, robot_attempts_per_object=100,
        )
        self.assertGreaterEqual(np.linalg.norm(sample.object_xy_world_m - np.array([-3.0, -3.0])), 1.0)
        self.assertGreaterEqual(np.linalg.norm(sample.robot_xy_world_m - np.array([3.0, 3.0])), 1.0)
        self.assertGreaterEqual(
            np.linalg.norm(sample.robot_xy_world_m - sample.object_xy_world_m), 1.2
        )
        self.assertTrue(sample.stats["succeeded"])

    def test_same_seed_is_reproducible(self):
        """相同种子与输入生成同一布局。"""
        points = _grid()
        kwargs = dict(
            object_support_xy=points, robot_support_xy=points, obstacles=(),
            object_footprint_half_m=np.array([0.2, 0.15]),
            robot_footprint_half_m=np.array([0.15, 0.15]),
            object_source_xy=np.array([-3.0, -3.0]),
            robot_source_xy=np.array([3.0, 3.0]),
            min_source_distance_m=0.5, min_pair_distance_m=1.0,
        )
        first = sample_constrained_room_layout(rng=np.random.default_rng(11), **kwargs)
        second = sample_constrained_room_layout(rng=np.random.default_rng(11), **kwargs)
        np.testing.assert_allclose(first.object_xy_world_m, second.object_xy_world_m)
        np.testing.assert_allclose(first.robot_xy_world_m, second.robot_xy_world_m)
        self.assertEqual(first.object_yaw_rad, second.object_yaw_rad)

    def test_budget_exhaustion_is_explicit(self):
        """空间不足时抛错并给出尝试计数，不回退源位姿。"""
        points = np.array([[0.0, 0.0], [0.2, 0.0]])
        with self.assertRaises(ValueError) as raised:
            sample_constrained_room_layout(
                points, points, (), np.array([0.1, 0.1]), np.array([0.1, 0.1]),
                np.array([10.0, 0.0]), np.array([-10.0, 0.0]), 1.0, 10.0,
                np.random.default_rng(1), object_attempts=2, robot_attempts_per_object=2,
            )
        self.assertIn("预算耗尽", str(raised.exception))


class TestStrategyRegistration(unittest.TestCase):
    """验证新策略显式可用，旧策略请求契约不受影响。"""

    def test_constrained_strategy_registered(self):
        """二维约束策略进入初始化策略表。"""
        self.assertIn("constrained_room_task_poses", INITIALIZATION_STRATEGIES)

    def test_request_accepts_seed_only(self):
        """新策略只需要显式随机种子。"""
        request = build_initialization_request({
            "strategy_id": "constrained_room_task_poses",
            "random_seed": 61000,
        })
        self.assertEqual(request.strategy_id, "constrained_room_task_poses")
        self.assertEqual(request.random_seed, 61000)
        self.assertEqual(dict(request.parameters), {})
