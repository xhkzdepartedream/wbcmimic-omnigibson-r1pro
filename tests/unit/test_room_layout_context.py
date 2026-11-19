"""二维布局上下文构造的离线测试：按 link 足迹、高度区间与障碍筛选。

本测试不创建 OmniGibson 环境；用注入的假场景对象注册表与覆写的读取方法，验证真实
``prepare_room_layout_context`` 的坐标换算、接地判定与障碍规则。
"""
from __future__ import annotations

import unittest

import numpy as np

from wbog.contracts.scene_entities import EntityRef, FloorPlacementCandidates, TaskBindings
from wbog.geometry.room_layout_sampling import FootprintRect2D
from wbog.sim.omnigibson_scene_access import OmniGibsonSceneAccess
from wbog.tasks.close_drawer.initialization import _layout_footprint_rects, _layout_z_range


def _rot_z(yaw):
    """绕世界 z 轴旋转的 4x4 齐次变换。"""
    cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
    pose = np.eye(4)
    pose[:2, :2] = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])
    return pose


def _pose(yaw, translation):
    """构造带平移的平面刚体变换。"""
    pose = _rot_z(yaw)
    pose[:3, 3] = np.asarray(translation, dtype=np.float64)
    return pose


class _FakeObject:
    """假场景对象：只需要名字与房间归属标注。"""

    def __init__(self, name, in_rooms=None):
        """保存对象名与 ``in_rooms`` 标注，默认标注为目标的同类房间外。"""
        self.name = name
        self.in_rooms = list(in_rooms) if in_rooms is not None else []


class _LayoutScene(OmniGibsonSceneAccess):
    """只提供布局构造所需读取能力的假场景访问实现。"""

    def __init__(self, poses, boxes, support_xy, object_names):
        """保存角色位姿、碰撞包围盒、支撑点与场景对象表。"""
        super().__init__(scene_objects=dict(object_names))
        self._poses = poses
        self._boxes = boxes
        self._support_xy = np.asarray(support_xy, dtype=np.float64)

    def read_floor_placement_candidates(self, room_instance, clearance_m):
        """返回固定支撑点；`clearance_m` 只写入来源描述。"""
        return FloorPlacementCandidates(
            room_instance=str(room_instance),
            xy_world_m=self._support_xy.copy(),
            grid_resolution_m=0.1,
            clearance_m=float(clearance_m),
            source_description={"clearance_m": float(clearance_m)},
        )

    def read_frame_pose_world(self, frame):
        """按实体名返回固定根位姿；接受 FrameRef 或直接给 EntityRef。"""
        entity = getattr(frame, "entity", frame)
        return np.asarray(self._poses[entity.object_name], dtype=np.float64)

    def read_entity_collision_aabbs(self, entity):
        """按实体名返回固定的世界轴对齐包围盒表。"""
        return {
            path: (np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))
            for path, (lo, hi) in self._boxes[entity.object_name].items()
        }


def _layout_scene():
    """构造一个覆盖底座、抽屉、手臂与薄地板块的最小场景。"""
    cabinet_pose = _pose(np.pi, [6.26, 4.52, 0.214])
    robot_pose = _pose(-0.1103, [5.07, 5.08, 0.005])
    boxes = {
        "bottom_cabinet": {
            "/World/cabinet/base_link": ([6.066, 3.351, 0.0], [6.454, 5.691, 0.413]),
            "/World/cabinet/left_drawer": ([6.4, 3.9, 0.037], [6.8, 4.5, 0.393]),
        },
        "robot_r1": {
            "/World/robot_r1/base_link": ([4.7, 4.7, 0.005], [5.4, 5.5, 0.45]),
            "/World/robot_r1/left_arm_link7": ([5.4, 5.0, 0.9], [5.9, 5.5, 1.2]),
        },
        "coffee_table_koagbh_0": {
            "/World/coffee_table_koagbh_0/base_link": ([3.1, 4.45, 0.0], [3.94, 6.13, 0.42]),
        },
        "floors_abcde_0": {
            "/World/floors_abcde_0/base_link": ([-30.0, -30.0, 0.0], [30.0, 30.0, 0.01]),
        },
        "pumpkin_93": {
            "/World/pumpkin_93/base_link": ([6.2, 4.4, 0.2], [6.35, 4.55, 0.35]),
        },
        "paver_sekqqq_0": {
            "/World/paver_sekqqq_0/base_link": ([-14.0, -4.0, 0.0], [14.0, 10.0, 0.16]),
        },
    }
    support = np.stack(np.meshgrid(np.linspace(3.0, 7.0, 9), np.linspace(3.0, 7.0, 9)), axis=-1)
    return _LayoutScene(
        poses={"bottom_cabinet": cabinet_pose, "robot_r1": robot_pose},
        boxes=boxes,
        support_xy=support.reshape(-1, 2),
        object_names={
            "bottom_cabinet": _FakeObject("bottom_cabinet", ["living_room_0"]),
            "robot_r1": _FakeObject("robot_r1", None),
            "coffee_table_koagbh_0": _FakeObject("coffee_table_koagbh_0", ["living_room_0"]),
            "floors_abcde_0": _FakeObject("floors_abcde_0", ["living_room_0"]),
            "pumpkin_93": _FakeObject("pumpkin_93", ["living_room_0"]),
            "paver_sekqqq_0": _FakeObject("paver_sekqqq_0", ["garden_0"]),
        },
    )


def _bindings():
    """构造只有两个角色的假绑定。"""
    return TaskBindings(
        entities={
            "operated_object": EntityRef(object_name="bottom_cabinet"),
            "controlled_robot": EntityRef(object_name="robot_r1"),
        },
        frames={},
    )


class TestRoomLayoutContext(unittest.TestCase):
    """验证二维布局上下文只按真实 link 包围盒与高度构造。"""

    def test_footprints_are_per_link_and_conservative(self):
        """每个 link 一条足迹，且按源偏航变换回世界后与原包围盒一致。"""
        scene = _layout_scene()
        context = scene.prepare_room_layout_context(
            "living_room_0", _bindings(),
            object_clearance_m=0.25, robot_clearance_m=0.25,
            excluded_object_names=("pumpkin_93",),
        )
        object_links = [item["link"] for item in context.object_footprints]
        robot_links = [item["link"] for item in context.robot_footprints]
        self.assertEqual(object_links, ["base_link", "left_drawer"])
        self.assertEqual(robot_links, ["base_link", "left_arm_link7"])

        pose = scene.read_frame_pose_world(EntityRef(object_name="bottom_cabinet"))
        yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
        drawers = [item for item in context.object_footprints if item["link"] == "left_drawer"][0]
        rect = FootprintRect2D(
            np.asarray(drawers["center_local_m"], dtype=np.float64),
            np.asarray(drawers["half_extents_m"], dtype=np.float64),
        ).to_world(pose[:2, 3], yaw)
        low = np.array([6.4, 3.9])
        high = np.array([6.8, 4.5])
        world_low = rect.corners().min(axis=0)
        world_high = rect.corners().max(axis=0)
        self.assertTrue(np.allclose(world_low, low, atol=1e-9))
        self.assertTrue(np.allclose(world_high, high, atol=1e-9))

    def test_grounding_uses_height_not_link_name(self):
        """接地子集只保留高度下界贴地的 link，抽屉与手臂不参与支撑判断。"""
        context = _layout_scene().prepare_room_layout_context(
            "living_room_0", _bindings(),
            excluded_object_names=("pumpkin_93",),
        )
        self.assertEqual([item["link"] for item in context.object_ground_footprints], ["base_link"])
        self.assertEqual([item["link"] for item in context.robot_ground_footprints], ["base_link"])

    def test_obstacles_are_per_geometry_and_skip_flat_or_moving(self):
        """障碍逐条碰撞几何给出，跳过薄地板块、其它房间对象与随组搬移成员。"""
        context = _layout_scene().prepare_room_layout_context(
            "living_room_0", _bindings(),
            excluded_object_names=("pumpkin_93",),
        )
        names = {item["name"] for item in context.obstacles}
        self.assertEqual(names, {"coffee_table_koagbh_0"})
        self.assertIn("assigned only to other rooms", context.source_description["obstacle_rule"])
        table = context.obstacles[0]
        self.assertEqual(table["link"], "base_link")
        self.assertTrue(np.allclose(table["center_world_m"], [3.52, 5.29], atol=1e-9))
        self.assertTrue(np.allclose(table["half_extents_m"], [0.42, 0.84], atol=1e-9))
        self.assertEqual(table["z_range_m"][0], 0.0)
        self.assertAlmostEqual(table["z_range_m"][1], 0.42, places=9)
        self.assertIn("per collision geometry", context.source_description["obstacle_rule"])

    def test_missing_ground_footprint_is_reported(self):
        """全部 link 都离地时明确报错，不猜测支撑关系。"""
        scene = _layout_scene()
        boxes = dict(scene._boxes)
        boxes["robot_r1"] = {
            "/World/robot_r1/base_link": ([4.7, 4.7, 0.5], [5.4, 5.5, 0.9]),
        }
        scene._boxes = boxes
        with self.assertRaises(Exception):
            scene.prepare_room_layout_context(
                "living_room_0", _bindings(),
                excluded_object_names=("pumpkin_93",),
            )


class TestLayoutMetadataParsing(unittest.TestCase):
    """验证初始化层把布局元数据转成采样器输入时的校验。"""

    def test_footprint_metadata_carries_z_range(self):
        """高度区间与局部中心原样传给足迹矩形。"""
        rects = _layout_footprint_rects([
            {
                "link": "base_link",
                "center_local_m": [0.1, -0.2],
                "half_extents_m": [0.3, 0.4],
                "z_range_m": [0.0, 0.41],
            },
        ])
        self.assertEqual(len(rects), 1)
        self.assertTrue(np.allclose(rects[0].center_local_m, [0.1, -0.2]))
        self.assertEqual(rects[0].z_range_m, (0.0, 0.41))

    def test_bad_metadata_is_rejected(self):
        """缺字段、非有限数值、非正半长与反向高度区间都报错。"""
        cases = [
            [{"center_local_m": [0.0, 0.0]}],
            [{"center_local_m": [0.0, float("nan")], "half_extents_m": [0.1, 0.1]}],
            [{"center_local_m": [0.0, 0.0], "half_extents_m": [0.0, 0.1]}],
            [{"center_local_m": [0.0, 0.0], "half_extents_m": [0.1, 0.1], "z_range_m": [0.4, 0.1]}],
        ]
        for case in cases:
            with self.assertRaises(Exception):
                _layout_footprint_rects(case)
        self.assertIsNone(_layout_z_range(None))


if __name__ == "__main__":
    unittest.main()
