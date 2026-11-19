"""房间级摆放几何排序的纯逻辑测试。

覆盖 AABB 变换、多组打分、固定候选排序、场景几何适配器，以及不同布局/资产尺寸对排序的影响。
只构造小数组与假对象，不加载仿真、不启动子进程。
"""
from __future__ import annotations

import unittest

import numpy as np

from wbog.geometry.placement_scoring import (
    PlacementScoringError,
    score_group_sets,
    transform_box_pose,
)
from wbog.geometry.candidate_ranking import (
    CandidateRankingError,
    pose_from_xy_yaw,
    rank_fixed_candidates,
)
from wbog.sim.scene_collision_geometry_adapter import SceneCollisionGeometryAdapter


def _pose(x: float, y: float, yaw: float = 0.0) -> np.ndarray:
    """构造绕 z 偏航的世界位姿。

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


def _box(lo, hi) -> np.ndarray:
    """构造 (3, 2) 的 AABB。

    输入:
      · lo、hi: 各轴最小与最大值。
    输出:
      · 形状 (3, 2) 的盒。
    失败行为:
      · 无。
    """
    return np.stack([np.asarray(lo, dtype=np.float64),
                     np.asarray(hi, dtype=np.float64)], axis=1)


class _FakeLink:
    """假刚体 link，暴露 aabb 与 prim_path。"""

    def __init__(self, lo, hi, path: str) -> None:
        """记录世界 AABB 与路径。

        输入:
          · lo、hi: 世界 AABB 端点。
          · path: 刚体路径。
        输出:
          · 无。
        失败行为:
          · 无。
        """
        self.aabb = (np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))
        self.prim_path = path


class _FakeObject:
    """假对象，暴露 name 与 links 字典。"""

    def __init__(self, name: str, boxes: list[tuple[list[float], list[float]]]) -> None:
        """按盒列表构造 link。

        输入:
          · name: 对象名。
          · boxes: 世界 AABB 列表。
        输出:
          · 无。
        失败行为:
          · 无。
        """
        self.name = name
        self.links = {
            f"l{index}": _FakeLink(lo, hi, f"/World/{name}/l{index}")
            for index, (lo, hi) in enumerate(boxes)
        }


def _probe(link):
    """返回 link 的世界 AABB。

    输入:
      · link: 带 aabb 的对象。
    输出:
      · link.aabb。
    失败行为:
      · 无。
    """
    return link.aabb


class TestPlacementGeometry(unittest.TestCase):
    """测试 AABB 变换与多组打分。"""

    def test_transform_box_pose_yaw_and_translation(self):
        """绕 z 转 90 度再平移后取世界 AABB。"""
        box = _box([0, 0, 0], [1, 1, 1])
        world = transform_box_pose(box, _pose(2, 3, np.pi / 2))
        np.testing.assert_allclose(world[0], [1, 2], atol=1e-9)
        np.testing.assert_allclose(world[1], [3, 4], atol=1e-9)
        np.testing.assert_allclose(world[2], [0, 1], atol=1e-9)

    def test_score_group_sets_distinguishes_overlap(self):
        """组间重叠比远离得分低，且惩罚分项可追踪。"""
        far = np.array([_box([5, 0, 0], [6, 1, 1])])
        overlap = np.array([_box([0.5, 0, 0], [1.5, 1, 1])])
        base = np.array([_box([0, 0, 0], [1, 1, 1])])
        good = score_group_sets([base, far], np.empty((0, 3, 2)))
        bad = score_group_sets([base, overlap], np.empty((0, 3, 2)))
        self.assertGreater(good["score"], bad["score"])
        self.assertGreater(bad["group_pair_penalty"], 0.0)
        self.assertEqual(bad["static_penalty"], 0.0)

    def test_transform_rejects_bad_pose(self):
        """非法位姿抛明确异常。"""
        with self.assertRaises(PlacementScoringError):
            transform_box_pose(_box([0, 0, 0], [1, 1, 1]), np.eye(3))


class TestFixedCandidateRanking(unittest.TestCase):
    """测试固定候选排序：位姿不变，仅顺序变化。"""

    def setUp(self) -> None:
        """构造两组盒与一个静态障碍。"""
        self.boxes = [np.array([_box([-0.5, -0.5, 0], [0.5, 0.5, 1])]),
                      np.array([_box([-0.3, -0.3, 0], [0.3, 0.3, 1])])]
        self.sources = [_pose(0, 0), _pose(5, 0)]
        self.static = np.array([_box([1.9, -1, 0], [2.1, 1, 2])])
        self.candidates = [
            {"candidate_id": "near", "random_seed": 1,
             "group_xy_world": [[0, 0], [1.7, 0]], "group_yaw_world": [0, 0]},
            {"candidate_id": "far", "random_seed": 2,
             "group_xy_world": [[0, 0], [8, 0]], "group_yaw_world": [0, 0]},
            {"candidate_id": "mid", "random_seed": 3,
             "group_xy_world": [[0, 0], [5, 0]], "group_yaw_world": [0, 0]},
        ]

    def test_rank_and_pose_stability(self):
        """靠近静态障碍的排最后，位姿与原始顺序不变。"""
        result = rank_fixed_candidates(
            self.candidates, self.boxes, self.sources, self.static, clearance_m=0.1
        )
        self.assertEqual(result["ranked_order"][-1], "near")
        self.assertEqual(result["ranked_order"][0], "far")
        self.assertEqual(result["original_order"], ["near", "far", "mid"])
        by_id = {item["candidate_id"]: item for item in result["candidates"]}
        self.assertEqual(by_id["near"]["group_xy_world"][1], [1.7, 0.0])

    def test_pose_from_xy_yaw(self):
        """偏航构造正确的旋转矩阵。"""
        pose = pose_from_xy_yaw(self.sources[0], [3, 4], np.pi / 2)
        np.testing.assert_allclose(pose[:3, 3], [3, 4, 0])
        np.testing.assert_allclose(pose[:2, :2], [[0, -1], [1, 0]], atol=1e-9)

    def test_group_count_mismatch(self):
        """组数不一致抛异常。"""
        with self.assertRaises(CandidateRankingError):
            rank_fixed_candidates(self.candidates, self.boxes[:1], self.sources, self.static)


class TestSceneGeometryAdapter(unittest.TestCase):
    """测试可注入场景几何读取适配器。"""

    def test_read_and_exclude_group_from_static(self):
        """随组实体不重复计入静态盒，路径可追溯。"""
        objects = {
            "cab": _FakeObject("cab", [([-0.5, -0.5, 0], [0.5, 0.5, 1])]),
            "robot": _FakeObject("robot", [([4.7, -0.3, 0], [5.3, 0.3, 1])]),
            "wall": _FakeObject("wall", [([1.9, -1, 0], [2.1, 1, 2])]),
        }
        adapter = SceneCollisionGeometryAdapter(objects, _probe)
        group = {"operated": ("cab",), "controlled": ("robot",)}
        root_poses = {"cab": _pose(0, 0), "robot": _pose(5, 0)}
        geometry = adapter.read_collision_proxies(group, root_poses)
        self.assertEqual(geometry.group_boxes.shape[0], 2)
        self.assertEqual(geometry.static_boxes.shape[0], 1)
        self.assertTrue(any("cab" in path for path in geometry.group_paths))
        self.assertTrue(any("robot" in path for path in geometry.group_paths))

    def test_asset_size_changes_score(self):
        """更大的柜体资产改变局部盒并导致排序分数变化。"""
        small = _FakeObject("cab", [([-0.5, -0.5, 0], [0.5, 0.5, 1])])
        big = _FakeObject("cab", [([-2, -2, 0], [2, 2, 1])])
        robot = _FakeObject("robot", [([4.7, -0.3, 0], [5.3, 0.3, 1])])
        wall = _FakeObject("wall", [([1.9, -1, 0], [2.1, 1, 2])])
        root_poses = {"cab": _pose(0, 0), "robot": _pose(5, 0)}
        group = {"operated": ("cab",), "controlled": ("robot",)}
        candidates = [
            {"candidate_id": "near", "random_seed": 1,
             "group_xy_world": [[0, 0], [1.7, 0]], "group_yaw_world": [0, 0]},
            {"candidate_id": "far", "random_seed": 2,
             "group_xy_world": [[0, 0], [8, 0]], "group_yaw_world": [0, 0]},
        ]
        scores = []
        for cab in (small, big):
            geometry = SceneCollisionGeometryAdapter(
                {"cab": cab, "robot": robot, "wall": wall}, _probe
            ).read_collision_proxies(group, root_poses)
            ranked = rank_fixed_candidates(
                candidates, [geometry.group_boxes[:1], geometry.group_boxes[1:2]],
                [root_poses["cab"], root_poses["robot"]], geometry.static_boxes, clearance_m=0.1
            )
            scores.append([item["score"] for item in ranked["candidates"]])
        self.assertNotEqual(scores[0], scores[1])

    def test_missing_entity_raises(self):
        """未注册实体抛明确异常。"""
        adapter = SceneCollisionGeometryAdapter({}, _probe)
        with self.assertRaises(Exception):
            adapter.read_collision_proxies({"operated": ("ghost",)}, {})


if __name__ == "__main__":
    unittest.main()
