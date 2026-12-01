"""静态 3D AABB 障碍提取的离线单测（假场景对象，无仿真依赖）。"""
from __future__ import annotations

import unittest

import numpy as np

from wbog.runtime.sim.scene_obstacles import extract_spatial_obstacles


class _Obj:
    """假场景对象：只提供 AABB、类别与固定基座标记。"""

    def __init__(self, name, low, high, *, fixed_base=True, category="object", aabb=None):
        """按 AABB 下上界构造对象；aabb 参数可覆盖原始 AABB 值。"""
        self.name = name
        self.fixed_base = fixed_base
        self.category = category
        self.aabb = np.array(list(low) + list(high), dtype=float) if aabb is None else aabb


class _Robot:
    """假机器人：只提供名字。"""

    def __init__(self, name="robot_r1"):
        """记录名字。"""
        self.name = name


class _Scene:
    """假场景：只承载对象列表。"""

    def __init__(self, objects):
        """保存对象列表。"""
        self.objects = objects


class _Env:
    """假环境：只承载 scene。"""

    def __init__(self, objects):
        """保存场景。"""
        self.scene = _Scene(objects)


class SpatialObstacleExtractionTest(unittest.TestCase):
    def _env(self):
        """构造覆盖各类跳过分支的场景。"""
        return _Env([
            _Obj("counter", (-1.0, -1.0, 0.0), (1.0, 1.0, 0.9)),
            _Obj("microwave", (1.2, -0.4, 0.9), (1.8, 0.4, 1.4)),
            _Obj("burnt_sandwich", (-0.1, -0.1, 0.9), (0.1, 0.1, 1.0), fixed_base=False),
            _Obj("floor_plane", (-5.0, -5.0, -0.05), (5.0, 5.0, 0.0), category="ground"),
            _Obj("room_shell", (-6.0, -6.0, -0.1), (6.0, 6.0, 3.0)),
            _Obj("robot_r1", (-0.3, -0.3, 0.0), (0.3, 0.3, 1.6), category="agent"),
            _Obj("box", (0.2, 0.2, 0.9), (0.5, 0.5, 1.1)),
            _Obj("no_aabb", (-1.0, -1.0, 0.0), (1.0, 1.0, 1.0), aabb=None),
        ])

    def test_keeps_3d_boxes_and_skips_per_category(self):
        """保留台面与微波炉等固定 3D 体积，剔除地面/整房壳/机器人/动态物。"""
        env = self._env()
        env.scene.objects[-1].aabb = None  # 无 AABB 的对象必须被静默跳过
        result = extract_spatial_obstacles(env, robot=_Robot(), exclude_names=("box",), initial_base_xy=(0.0, 0.0))
        names = [ob.name for ob in result["obstacles"]]
        self.assertEqual(names, ["counter", "microwave"])
        self.assertEqual(result["counts"]["kept"], 2)
        self.assertEqual(result["counts"]["skipped_enclosing"], 1)
        self.assertEqual(result["counts"]["skipped_by_name"], 1)
        self.assertGreaterEqual(result["counts"]["skipped_dynamic"], 2)
        counter = result["obstacles"][0]
        np.testing.assert_allclose(counter.low, [-1.0, -1.0, 0.0])
        np.testing.assert_allclose(counter.high, [1.0, 1.0, 0.9])

    def test_height_filter_is_opt_in(self):
        """不传 min_top_z_m 时保留低矮盒；传入后按顶面高度过滤。"""
        env = _Env([
            _Obj("counter", (-1.0, -1.0, 0.0), (1.0, 1.0, 0.9)),
            _Obj("low_curb", (-1.0, -1.0, 0.0), (1.0, 1.0, 0.05)),
        ])
        keep_all = extract_spatial_obstacles(env, robot=_Robot())
        self.assertEqual([ob.name for ob in keep_all["obstacles"]], ["counter", "low_curb"])
        filtered = extract_spatial_obstacles(env, robot=_Robot(), min_top_z_m=0.2)
        self.assertEqual([ob.name for ob in filtered["obstacles"]], ["counter"])
        self.assertEqual(filtered["counts"]["skipped_low"], 1)

    def test_boxes_payload_serializable(self):
        """``boxes`` 字段是可落盘的普通列表。"""
        result = extract_spatial_obstacles(_Env([_Obj("counter", (0, 0, 0), (1, 1, 1))]), robot=_Robot())
        self.assertEqual(result["boxes"][0]["name"], "counter")
        self.assertEqual(result["boxes"][0]["low"], [0.0, 0.0, 0.0])
        self.assertEqual(result["boxes"][0]["high"], [1.0, 1.0, 1.0])

    def test_far_and_large_boxes_filtered(self):
        """远场与超尺度盒子被剪掉，近场人尺度盒子保留。

        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        objects = [
            _Obj("near_cabinet", (0.6, -0.4, 0.0), (1.2, 0.4, 0.9)),
            _Obj("far_bush", (25.0, 25.0, 0.0), (26.0, 26.0, 1.6)),
            _Obj("huge_wall", (-10.0, -10.0, 0.0), (10.0, -9.8, 3.0)),
            _Obj("floor_slab", (-0.5, -0.5, -0.2), (0.5, 0.5, 0.0)),
        ]
        env = _Env(objects)
        out = extract_spatial_obstacles(
            env, robot=_Robot(), initial_base_xy=(0.0, 0.0),
            min_top_z_m=0.05, max_extent_m=2.0, max_distance_from_base_m=2.5)
        self.assertEqual([item.name for item in out["obstacles"]], ["near_cabinet"])
        self.assertEqual(out["counts"]["skipped_far"], 1)
        self.assertEqual(out["counts"]["skipped_large"], 1)
        self.assertEqual(out["counts"]["skipped_low"], 1)


if __name__ == "__main__":
    unittest.main()
