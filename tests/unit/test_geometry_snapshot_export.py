"""几何快照导出的离线测试。

用注入假场景验证：随组盒相对组根反推、静态盒排除组实体、显式路径排除、
无碰撞 link 不当障碍，以及缺能力/空组的明确诊断。不启动 OG、不占用 GPU。
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from wbog.contracts.scene_entities import SceneEnumerationScope
from wbog.contracts.scene_geometry import SceneGeometryUnavailable
from wbog.contracts.task_hooks import InitializationBaseline
from wbog.sim.geometry_snapshot_export import export_geometry_snapshot
from wbog.tasks.close_drawer.placement_groups import placement_groups_from_baseline


def _yaw_pose(x: float, y: float) -> np.ndarray:
    """构造仅含平移的世界位姿。

    输入:
      · x、y: 平移。
    输出:
      · (4, 4) 变换。
    失败行为:
      · 无。
    """
    pose = np.eye(4)
    pose[:3, 3] = [x, y, 0.0]
    return pose


def _entity(name: str):
    """构造带对象名的假实体引用。

    输入:
      · name: 对象名。
    输出:
      · 假实体。
    失败行为:
      · 无。
    """
    return SimpleNamespace(object_name=name)


class _FakeGeometryScene:
    """假场景：按对象名返回刚体碰撞 AABB，并枚举全场景实体。"""

    def __init__(self, aabbs: dict[str, dict[str, tuple]], names: list[str]) -> None:
        """初始化假几何表。

        输入:
          · aabbs: 对象名到路径 AABB 的映射。
          · names: 全场景对象名。
        输出:
          · 无。
        失败行为:
          · 无。
        """
        self.aabbs = aabbs
        self.entities = tuple(_entity(name) for name in names)

    def read_entity_collision_aabbs(self, entity):
        """返回对象名对应的 AABB 表。

        输入:
          · entity: 假实体。
        输出:
          · 路径到 AABB 的映射。
        失败行为:
          · 无。
        """
        return self.aabbs.get(entity.object_name, {})

    def list_scene_entities(self, scope):
        """返回全场景实体。

        输入:
          · scope: 枚举范围。
        输出:
          · 假实体元组。
        失败行为:
          · 无。
        """
        assert isinstance(scope, SceneEnumerationScope)
        return self.entities


def _baseline() -> InitializationBaseline:
    """构造含柜体、Inside 成员与机器人的基线。

    输入:
      · 无。
    输出:
      · 假基线。
    失败行为:
      · 无。
    """
    cabinet, member, robot = _entity("cab"), _entity("member"), _entity("robot")
    return InitializationBaseline(
        root_poses_world={
            "operated_object": _yaw_pose(5, 0),
            "controlled_robot": _yaw_pose(-3, 4),
        },
        joint_positions={},
        contained_entities={"operated_object": (member,)},
        entities={"operated_object": cabinet, "controlled_robot": robot},
        external_overlaps={},
    )


class TestPlacementGroups(unittest.TestCase):
    """测试任务层组定义。"""

    def test_groups_share_root(self):
        """柜体组成员共用一个根位姿，机器人单独成组。"""
        groups = placement_groups_from_baseline(_baseline())
        self.assertEqual(set(groups), {"operated_object", "controlled_robot"})
        self.assertEqual(groups["operated_object"]["entity_names"], ("cab", "member"))
        self.assertEqual(groups["controlled_robot"]["entity_names"], ("robot",))
        np.testing.assert_allclose(groups["operated_object"]["root_pose"][:3, 3], [5, 0, 0])


class TestGeometrySnapshot(unittest.TestCase):
    """测试通用几何快照导出。"""

    def setUp(self) -> None:
        """构造假场景与组。

        输入:
          · 无。
        输出:
          · 无。
        失败行为:
          · 无。
        """
        self.groups = placement_groups_from_baseline(_baseline())
        self.scene = _FakeGeometryScene({
            "cab": {"/World/cab/base": ([4.5, -0.5, 0], [5.5, 0.5, 1])},
            "member": {"/World/member/base": ([5.2, -0.1, 0.5], [5.4, 0.1, 0.8])},
            "robot": {"/World/robot/base": ([-3.3, 3.7, 0], [-2.7, 4.3, 1])},
            "wall": {"/World/wall/base": ([1.9, -1, 0], [2.1, 1, 2])},
            "floor": {"/World/floor/base": ([-10, -10, -0.1], [10, 10, 0])},
        }, ["cab", "member", "robot", "wall", "floor"])

    def test_snapshot_structure(self):
        """组盒相对源根反推，静态只含非组实体。"""
        snapshot = export_geometry_snapshot(self.scene, self.groups)
        self.assertEqual(len(snapshot["group_boxes"]), 2)
        self.assertEqual(len(snapshot["group_boxes"][0]), 2)  # cab + member
        self.assertEqual(len(snapshot["group_boxes"][1]), 1)  # robot
        cab_local = np.asarray(snapshot["group_boxes"][0][0])
        np.testing.assert_allclose(cab_local[:, 0], [-0.5, -0.5, 0], atol=1e-9)
        np.testing.assert_allclose(cab_local[:, 1], [0.5, 0.5, 1], atol=1e-9)
        self.assertEqual(snapshot["static_paths"], ["/World/wall/base", "/World/floor/base"])
        np.testing.assert_allclose(np.asarray(snapshot["group_source_poses"][0])[:3, 3], [5, 0, 0])

    def test_exclude_paths(self):
        """显式排除的路径不出现在快照里。"""
        snapshot = export_geometry_snapshot(
            self.scene, self.groups, exclude_paths=["/World/floor/base"]
        )
        self.assertEqual(snapshot["static_paths"], ["/World/wall/base"])
        self.assertIn("/World/floor/base", snapshot["excluded_paths"])

    def test_degenerate_link_skipped(self):
        """零体积盒（无碰撞几何）不作为障碍。"""
        scene = _FakeGeometryScene({
            "cab": {"/World/cab/base": ([4.5, -0.5, 0], [5.5, 0.5, 1])},
            "member": {"/World/member/shadow": ([0, 0, 0], [0, 0, 0])},
            "robot": {"/World/robot/base": ([-3.3, 3.7, 0], [-2.7, 4.3, 1])},
        }, ["cab", "member", "robot"])
        snapshot = export_geometry_snapshot(scene, self.groups)
        self.assertEqual(len(snapshot["group_boxes"][0]), 1)  # member 的零体积盒被跳过
        self.assertEqual(snapshot["static_boxes"], [])

    def test_empty_group_diagnostic(self):
        """组无碰撞几何时抛明确诊断。"""
        scene = _FakeGeometryScene({"cab": {}}, ["cab"])
        groups = {"operated_object": self.groups["operated_object"]}
        with self.assertRaises(SceneGeometryUnavailable):
            export_geometry_snapshot(scene, groups)

    def test_missing_capability_diagnostic(self):
        """场景缺几何能力时抛明确诊断。"""
        with self.assertRaises(SceneGeometryUnavailable):
            export_geometry_snapshot(object(), self.groups)


class TestOGCollisionRead(unittest.TestCase):
    """测试 OG 场景适配器的碰撞几何读取逻辑（注入假 link，不加载 OG）。"""

    def test_only_collision_links(self):
        """只有 collision_meshes 的 link 被读取。"""
        from wbog.sim.omnigibson_scene_access import OmniGibsonSceneAccess

        solid = SimpleNamespace(
            prim_path="/World/cab/base", collision_meshes={"m": object()},
            aabb=(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])),
        )
        visual = SimpleNamespace(
            prim_path="/World/cab/visual", collision_meshes={},
            aabb=(np.array([0.0, 0.0, 0.0]), np.array([9.0, 9.0, 9.0])),
        )
        obj = SimpleNamespace(name="cab", links={"base": solid, "visual": visual})
        access = OmniGibsonSceneAccess(scene_objects={"cab": obj})
        result = access.read_entity_collision_aabbs(_entity("cab"))
        self.assertEqual(set(result), {"/World/cab/base"})
        np.testing.assert_allclose(result["/World/cab/base"][0], [1, 2, 3])
        np.testing.assert_allclose(result["/World/cab/base"][1], [4, 5, 6])


if __name__ == "__main__":
    unittest.main()
