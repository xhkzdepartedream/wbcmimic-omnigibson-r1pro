"""房间级历史轨迹可回放性检查：清单身份与退役策略边界。

房间级米级搬运策略已退役并归档在 ``deprecated/``，但 ``outputs/retained/`` 里的历史轨迹仍要能读取、
离线判定与独立回放。回放只校验 ``task_id`` 与 ``artifact_layout_id``，不执行初始化；本测试锁定
``configs/tasks/close_drawer_room_replay.yaml`` 的这两个身份字段与退役清单一致，并确认它声明的
初始化策略仍在注册表里，避免清单悄悄失效或重新引入退役策略。
"""
from __future__ import annotations

import unittest

from wbog.data.config.task_manifest import load_task_manifest
from wbog.core.contracts.task_hooks import INITIALIZATION_STRATEGIES
from wbog.tasks.close_drawer import build_close_drawer_components

#: 退役的房间级清单身份；``outputs/retained/ep543/room_seed61027`` 等历史运行的 run_context 值。
RETIRED_TASK_ID = "close_drawer_room_placement"
RETIRED_ARTIFACT_LAYOUT = "close_drawer_legacy_v1"


class RoomReplayManifestTest(unittest.TestCase):
    """验证历史房间级轨迹仍有可维护的回放清单。"""

    def test_manifest_matches_retired_identity(self):
        """清单的 task_id 与 archive 布局和历史运行一致，回放身份校验才能通过。"""
        manifest = load_task_manifest("configs/tasks/close_drawer_room_replay.yaml")
        self.assertEqual(manifest.task_id, RETIRED_TASK_ID)
        self.assertEqual(manifest.artifact_layout_id, RETIRED_ARTIFACT_LAYOUT)
        self.assertEqual(manifest.task_type, "close_drawer_contact_following")

    def test_manifest_uses_supported_strategy_only(self):
        """清单只声明仍受支持的策略，不把退役策略带回注册表。"""
        manifest = load_task_manifest("configs/tasks/close_drawer_room_replay.yaml")
        self.assertEqual(manifest.initialization.strategy_id, "explicit_task_poses")
        self.assertIn(manifest.initialization.strategy_id, INITIALIZATION_STRATEGIES)
        for retired in (
            "random_room_task_poses",
            "ranked_room_task_poses",
            "constrained_room_task_poses",
        ):
            self.assertNotIn(retired, INITIALIZATION_STRATEGIES)

    def test_manifest_builds_task_components(self):
        """清单能装配任务组件，回放入口因此不需要归档初始化器。"""
        manifest = load_task_manifest("configs/tasks/close_drawer_room_replay.yaml")
        components = build_close_drawer_components(manifest)
        self.assertIsNotNone(components.initializer_factory(manifest))
        self.assertIn("controlled_robot", manifest.roles)


if __name__ == "__main__":
    unittest.main()
