"""``wbog.runtime.sim.scene_probe`` 的单元测试。

用假环境对象覆盖筛选口径：固定/动态、类别排除、高度带、任务对象排除、
整房大壳子跳过、AABB 解析与缺失、显式底盘中心。
"""
from __future__ import annotations

import unittest

import numpy as np

from wbog.runtime.sim.scene_probe import (
    aabb_min_max,
    extract_planar_obstacles,
    extract_spatial_obstacles,
)


class _Obj:
    """假场景对象：只提供 AABB、类别与固定基座标记。"""

    def __init__(self, name, low, high, *, fixed_base=True, category="object",
                 aabb=None, visual_only=False):
        """按 AABB 下上界构造对象；aabb 参数可覆盖原始 AABB 值。"""
        self.name = name
        self.fixed_base = fixed_base
        self.category = category
        self.visual_only = visual_only
        self.aabb = np.array(list(low) + list(high), dtype=float) if aabb is None else aabb


class _Robot:
    """假机器人：只提供名字与底盘位置。"""

    def __init__(self, name="robot_r1", position=(5.0, 0.0, 0.0)):
        """记录名字与底盘位置。"""
        self.name = name
        self._position = np.asarray(position, dtype=float)

    def get_position(self):
        """返回底盘世界位置。"""
        return self._position


class _Scene:
    """假场景：只承载对象列表。"""

    def __init__(self, objects):
        """保存对象列表。"""
        self.objects = objects


class _Env:
    """假环境：只承载场景。"""

    def __init__(self, objects):
        """保存场景。"""
        self.scene = _Scene(objects)


class ExtractPlanarObstaclesTests(unittest.TestCase):
    """底盘高度层障碍提取的行为测试。"""

    def test_keeps_fixed_obstacle_in_band_and_skips_rest(self):
        """带内固定对象保留；动态、类别排除、带外与任务对象被跳过。"""
        env = _Env([
            _Obj("wall", (5.3, -0.5, 0.0), (5.4, 0.5, 2.0)),
            _Obj("sandwich", (4.2, 0.2, 0.94), (4.3, 0.3, 0.99), fixed_base=False),
            _Obj("ceiling_lamp", (5.0, 0.0, 1.5), (5.1, 0.1, 1.7)),
            _Obj("floor_patch", (0.0, 0.0, -0.1), (9.0, 9.0, 0.0)),
            _Obj("box", (4.0, -0.6, 0.9), (4.3, -0.3, 1.05)),
            _Obj("agent_body", (4.9, -0.4, 0.0), (5.2, 0.4, 1.0), category="Agent"),
        ])
        result = extract_planar_obstacles(env, robot=_Robot(), exclude_names=("box",))
        names = [item.name for item in result["obstacles"]]
        self.assertEqual(names, ["wall"])
        self.assertEqual(result["counts"]["skipped_dynamic"], 1)
        self.assertIn("box", result["skipped_by_name"])

    def test_enclosing_room_shell_is_skipped_and_recorded(self):
        """包含底盘中心且水平尺度超阈值的壳子被跳过并单独记录。"""
        env = _Env([
            _Obj("room_shell", (3.0, -3.0, 0.0), (7.0, 3.0, 3.0)),
            _Obj("cabinet", (4.3, -0.5, 0.1), (4.5, 0.5, 0.9)),
        ])
        result = extract_planar_obstacles(env, robot=_Robot(), enclosing_extent_m=2.0)
        self.assertEqual([item.name for item in result["obstacles"]], ["cabinet"])
        self.assertEqual(result["skipped_enclosing_objects"][0]["name"], "room_shell")

    def test_small_enclosing_box_is_kept(self):
        """包含底盘中心但尺度很小（低于阈值）的物体仍作为障碍保留。"""
        env = _Env([_Obj("post", (4.99, -0.01, 0.0), (5.01, 0.01, 1.0))])
        result = extract_planar_obstacles(env, robot=_Robot(), enclosing_extent_m=2.0)
        self.assertEqual([item.name for item in result["obstacles"]], ["post"])

    def test_initial_base_xy_overrides_robot_position(self):
        """显式底盘中心优先于机器人读数，用于恢复基线后立即提取。"""
        env = _Env([_Obj("w1", (0.9, -0.1, 0.0), (1.1, 0.1, 1.0))])
        result = extract_planar_obstacles(env, robot=_Robot(position=(9.0, 9.0, 0.0)),
                                          initial_base_xy=(1.0, 0.0))
        self.assertEqual(result["base_xy"], [1.0, 0.0])
        self.assertEqual([item.name for item in result["obstacles"]], ["w1"])

    def test_missing_or_invalid_aabb_is_ignored(self):
        """AABB 缺失或元素不足时对象被忽略，不抛异常。"""
        env = _Env([_Obj("bad", (0, 0, 0), (1, 1, 1), aabb=np.zeros(0)),
                    _Obj("short", (0, 0, 0), (1, 1, 1), aabb=np.zeros(3))])
        result = extract_planar_obstacles(env, robot=_Robot())
        self.assertEqual(result["obstacles"], [])
        self.assertIsNone(aabb_min_max(np.zeros(4)))

    def test_obstacle_rectangles_match_aabb_xy(self):
        """保留对象的矩形与 AABB 的 xy 投影一致。"""
        env = _Env([_Obj("table", (4.1, -0.7, 0.8), (4.6, 0.2, 0.85))])
        result = extract_planar_obstacles(env, robot=_Robot())
        obstacle = result["obstacles"][0]
        self.assertEqual(obstacle.min_xy, (4.1, -0.7))
        self.assertEqual(obstacle.max_xy, (4.6, 0.2))

    def test_visual_only_objects_are_skipped_in_planar_and_spatial(self):
        """仅视觉标记（如槽位贴片）无物理碰撞体，二维与三维障碍提取均自动跳过。"""
        env = _Env([
            _Obj("slot_marker", (5.2, -0.2, 0.78), (5.6, 0.2, 0.79), visual_only=True),
            _Obj("rack_lower", (5.2, -0.2, 0.09), (5.6, 0.2, 0.15)),
        ])
        planar = extract_planar_obstacles(env, robot=_Robot())
        spatial = extract_spatial_obstacles(env, robot=_Robot())
        self.assertEqual([item.name for item in planar["obstacles"]], ["rack_lower"])
        self.assertEqual([item.name for item in spatial["obstacles"]], ["rack_lower"])
        self.assertEqual(planar["counts"]["skipped_visual_only"], 1)
        self.assertEqual(spatial["counts"]["skipped_visual_only"], 1)

    def test_custom_height_band_excludes_cantilever_tabletop(self):
        """窄底盘高度带只保留落地底座，自动排除悬挑高台面。"""
        env = _Env([
            _Obj("pedestal", (4.5, 5.45, 0.0), (4.8, 5.54, 0.52)),
            _Obj("tabletop", (4.41, 5.47, 0.52), (4.89, 5.79, 0.58)),
        ])
        result = extract_planar_obstacles(
            env, robot=_Robot(position=(3.85, 5.63, 0.0)), height_band_m=(0.05, 0.45))
        self.assertEqual([item.name for item in result["obstacles"]], ["pedestal"])
        self.assertEqual(result["height_band_m"], [0.05, 0.45])


if __name__ == "__main__":
    unittest.main()
