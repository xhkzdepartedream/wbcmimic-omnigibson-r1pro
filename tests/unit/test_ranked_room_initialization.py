"""ranked_room_task_poses 策略的纯逻辑测试。

覆盖策略注册、请求校验、候选世界位姿到相对偏移的换算与元数据追溯，并确认旧策略常量不变。
不构造真实仿真，用注入的假 manifest 与 monkeypatch 捕获计划参数。
"""
from __future__ import annotations

import types
import unittest

import numpy as np

from wbog.config.initialization_request import build_initialization_request
from wbog.contracts.task_hooks import INITIALIZATION_STRATEGIES, InitializationBaseline
from wbog.tasks.close_drawer import initialization as init


def _yaw_pose(x: float, y: float, yaw: float) -> np.ndarray:
    """构造偏航世界位姿。

    输入:
      · x、y: 平移，单位 m。
      · yaw: 偏航，单位 rad。
    输出:
      · 形状 (4, 4) 的刚体变换。
    失败行为:
      · 无。
    """
    pose = np.eye(4)
    pose[:3, 3] = [x, y, 0.0]
    cos, sin = np.cos(yaw), np.sin(yaw)
    pose[:3, :3] = [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]
    return pose


class TestStrategyRegistration(unittest.TestCase):
    """测试新策略已注册且旧策略保留。"""

    def test_strategies_registered(self):
        """两个策略同时存在。"""
        self.assertIn("ranked_room_task_poses", INITIALIZATION_STRATEGIES)
        self.assertIn("random_room_task_poses", INITIALIZATION_STRATEGIES)
        self.assertEqual(init.STRATEGY_RANKED_ROOM_TASK_POSES, "ranked_room_task_poses")


class TestRankedRequest(unittest.TestCase):
    """测试排名策略的请求校验。"""

    def test_request_fields(self):
        """固定候选字段透传，种子保留。"""
        request = build_initialization_request({
            "strategy_id": "ranked_room_task_poses",
            "random_seed": 61027,
            "parameters": {
                "settle_steps": 60,
                "candidate_id": "c1",
                "candidate_object_xy_world_m": [1.2, 0.3],
                "candidate_object_yaw_world_rad": 0.1,
                "candidate_robot_xy_world_m": [2.5, -0.4],
                "candidate_robot_yaw_world_rad": -0.2,
                "candidate_score": -3.14,
                "candidate_rank": 0,
                "candidate_order": "ranked",
                "min_source_distance_m": 0.3,
            },
        })
        self.assertEqual(request.strategy_id, "ranked_room_task_poses")
        self.assertEqual(request.random_seed, 61027)
        self.assertEqual(request.parameters["candidate_id"], "c1")
        self.assertEqual(request.parameters["candidate_rank"], 0)
        self.assertEqual(request.parameters["settle_steps"], 60)


class TestRankedPlan(unittest.TestCase):
    """测试候选世界位姿到相对偏移的换算。"""

    def setUp(self) -> None:
        """构造源位姿与假 baseline。"""
        cabinet_source = _yaw_pose(1.0, 2.0, np.pi / 2)
        robot_source = _yaw_pose(-3.0, 4.0, 0.0)
        self.baseline = InitializationBaseline(
            root_poses_world={init.OPERATED_ROLE: cabinet_source,
                              init.CONTROLLED_ROLE: robot_source},
            joint_positions={}, contained_entities=(), external_overlaps=set(),
        )
        self.initializer = init.CloseDrawerInitializer(task_manifest=types.SimpleNamespace())
        self.captured: dict[str, object] = {}

        def fake_plan(baseline, offsets, parameters, strategy, extra_sampling=None):
            """捕获传给通用组计划的参数。

            输入:
              · baseline、offsets、parameters、strategy、extra_sampling: 计划参数。
            输出:
              · 返回标记字符串。
            失败行为:
              · 无。
            """
            self.captured.update(offsets=offsets, strategy=strategy,
                                 extra=extra_sampling, parameters=parameters)
            return "PLAN"

        self.initializer._plan_group_poses = fake_plan

    def test_world_pose_to_relative_offset(self):
        """世界 xy/yaw 减源位姿得到正确偏移，元数据可追溯。"""
        request = build_initialization_request({
            "strategy_id": "ranked_room_task_poses",
            "random_seed": 61027,
            "parameters": {
                "settle_steps": 60,
                "candidate_id": "c1",
                "candidate_object_xy_world_m": [1.5, 2.2],
                "candidate_object_yaw_world_rad": np.pi / 2 + 0.3,
                "candidate_robot_xy_world_m": [-2.5, 4.4],
                "candidate_robot_yaw_world_rad": -0.2,
                "candidate_score": -1.23,
                "candidate_rank": 2,
                "candidate_order": "ranked",
            },
        })
        result = self.initializer._plan_ranked_room_task_poses(
            self.baseline, request.parameters, request
        )
        offsets = self.captured["offsets"]
        self.assertEqual(result, "PLAN")
        np.testing.assert_allclose(offsets["object_translation_world_m"][:2], [0.5, 0.2], atol=1e-9)
        np.testing.assert_allclose(offsets["object_yaw_offset_rad"], 0.3, atol=1e-9)
        np.testing.assert_allclose(offsets["robot_translation_world_m"][:2], [0.5, 0.4], atol=1e-9)
        np.testing.assert_allclose(offsets["robot_yaw_offset_rad"], -0.2, atol=1e-9)
        meta = self.captured["extra"]["ranked_candidate"]
        self.assertEqual(meta["candidate_id"], "c1")
        self.assertEqual(meta["candidate_seed"], 61027)
        self.assertEqual(meta["candidate_rank"], 2)
        self.assertAlmostEqual(meta["candidate_score"], -1.23)

    def test_missing_candidate_field(self):
        """缺候选字段抛异常。"""
        request = build_initialization_request({
            "strategy_id": "ranked_room_task_poses",
            "random_seed": 61027,
            "parameters": {"settle_steps": 60},
        })
        with self.assertRaises(Exception):
            self.initializer._plan_ranked_room_task_poses(
                self.baseline, request.parameters, request
            )


if __name__ == "__main__":
    unittest.main()
