"""主台面大范围起终点随机增广采样器的离线单测。

验证台面可用区拆分、障碍物/台阶避让、显式随机种子可复现性、同向/反向采样与标准 candidates JSON 载荷契约。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.tasks.pnp_lunchbox.candidates import countertop_random as cr


def _mock_countertop_geometry() -> dict:
    """构造与 ep120020 主台面布局一致的精简几何字典。"""
    return {
        "frame": 400,
        "named": {
            "countertop_kelker_0": {
                "aabb_min": [3.8681, -2.2010, 0.8514],
                "aabb_max": [4.4945, 1.2106, 0.8875],
            },
            "countertop_kelzer_0": {
                "aabb_min": [4.4836, -2.3610, 0.8514],
                "aabb_max": [7.5303, -1.5847, 0.8875],
            },
            "burner_mjvqii_0": {
                "aabb_min": [3.9189, -0.9130, 0.8860],
                "aabb_max": [4.4225, -0.1004, 0.9120],
            },
            "packing_box_210": {
                "aabb_min": [4.0863, -0.6037, 0.9115],
                "aabb_max": [4.3340, -0.3047, 1.0496],
            },
            "chopping_board_211": {
                "aabb_min": [3.8824, -0.2108, 0.8875],
                "aabb_max": [4.7211, 0.5509, 0.9533],
            },
            "microwave_abzvij_0": {
                "aabb_min": [4.0254, 0.5384, 0.8849],
                "aabb_max": [4.6324, 1.0439, 1.1903],
            },
        },
        "area_objects": {
            "walls_ivezzr_0": {
                "aabb_min": [3.6557, -2.1956, -0.0013],
                "aabb_max": [3.8824, 0.9998, 3.0528],
            },
            "walls_udqkcs_0": {
                "aabb_min": [3.6482, -2.6148, -0.0013],
                "aabb_max": [4.6577, -2.1879, 3.0528],
            },
            "top_cabinet_lkxmne_0": {
                "aabb_min": [3.8837, -2.1820, 1.4915],
                "aabb_max": [4.2369, -1.0500, 2.0919],
            },
            "bottom_cabinet_no_top_gjeoer_0": {
                "aabb_min": [3.8683, -1.6134, 0.1200],
                "aabb_max": [4.4852, 1.2010, 0.8514],
            },
        },
    }


class CountertopRandomSamplerTests(unittest.TestCase):
    """覆盖台面随机采样器的几何避让、种子确定性与 CLI 落盘。"""

    def test_samples_are_deterministic_clear_of_obstacles_and_avoid_step_straddle(self):
        """相同种子输出完全一致；所有起终点避开墙/砧板/微波炉，且主台面候选不骑跨炉灶边。"""
        geom = _mock_countertop_geometry()
        src_start = [4.2740, -1.8819, 0.9302]
        src_end = [4.2102, -0.4542, 0.9544]

        first = cr.sample_countertop_start_end_candidates(
            geom, source_start_pos=src_start, source_end_pos=src_end,
            count=6, seed=12345, min_carry_m=0.45,
        )
        second = cr.sample_countertop_start_end_candidates(
            geom, source_start_pos=src_start, source_end_pos=src_end,
            count=6, seed=12345, min_carry_m=0.45,
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first["proposals"]), 6)
        # 地柜与吊柜与齐平侧台面不应误入台面障碍列表
        self.assertNotIn("top_cabinet_lkxmne_0", first["obstacles_considered"])
        self.assertNotIn("bottom_cabinet_no_top_gjeoer_0", first["obstacles_considered"])
        self.assertNotIn("countertop_kelzer_0", first["obstacles_considered"])
        self.assertIn("chopping_board_211", first["obstacles_considered"])
        self.assertIn("microwave_abzvij_0", first["obstacles_considered"])

        half_xy = np.asarray(first["object_half_xy_m"])
        board_y_min = geom["named"]["chopping_board_211"]["aabb_min"][1]
        burner_y_min = geom["named"]["burner_mjvqii_0"]["aabb_min"][1]
        for item in first["proposals"]:
            self.assertFalse(item["reversed_direction"])
            self.assertGreaterEqual(item["carry_distance_m"], 0.45)
            self.assertGreaterEqual(item["pick_shift_norm_m"], 0.15)
            self.assertGreaterEqual(item["place_shift_norm_m"], 0.15)
            # 起终点均不得碰砧板
            self.assertLessEqual(item["proposal_xy"][1] + half_xy[1], board_y_min)
            self.assertLessEqual(item["place_xy"][1] + half_xy[1], board_y_min)
            # 若落在主台面上，不得骑跨炉灶南边
            if item["start_surface"] == "countertop_kelker_0":
                self.assertLessEqual(item["proposal_xy"][1] + half_xy[1], burner_y_min)
            if item["place_surface"] == "countertop_kelker_0":
                self.assertLessEqual(item["place_xy"][1] + half_xy[1], burner_y_min)
                self.assertAlmostEqual(item["place_z"], 0.9302, places=3)
            else:
                self.assertAlmostEqual(item["place_z"], 0.9547, places=2)
            # place_delta_m 与 place_xy/place_z 一致
            expected_delta = np.array([
                item["place_xy"][0] - src_end[0],
                item["place_xy"][1] - src_end[1],
                item["place_z"] - src_end[2],
            ])
            np.testing.assert_allclose(item["place_delta_m"], expected_delta, atol=1e-4)

    def test_allow_reverse_and_cli_roundtrip(self):
        """allow_reverse 允许生成北→南反向候选，且 CLI 可直接读几何 JSON 并写标准 candidates JSON。"""
        geom = _mock_countertop_geometry()
        with tempfile.TemporaryDirectory() as directory:
            geom_path = Path(directory) / "geom.json"
            out_path = Path(directory) / "cands.json"
            geom_path.write_text(json.dumps(geom), encoding="utf-8")
            rc = cr.main([
                "--geom", str(geom_path),
                "--out", str(out_path),
                "--source-start", "4.2740", "-1.8819", "0.9302",
                "--source-end", "4.2102", "-0.4542", "0.9544",
                "--count", "4",
                "--seed", "99",
                "--allow-reverse",
                "--pick-y-window", "-0.80", "-0.35",
                "--place-y-window", "-2.00", "-1.15",
            ])
            self.assertEqual(rc, 0)
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["proposals"]), 4)
            self.assertTrue(all(item["reversed_direction"] for item in loaded["proposals"]))

    def test_aisle_reach_filter_excludes_l_corner_unreachable_pocket(self):
        """启用走廊可达半径过滤后，所有起终点到 L 拐角走廊的最短距离严格 <= max_reach_from_aisle_m。"""
        geom = _mock_countertop_geometry()
        res = cr.sample_countertop_start_end_candidates(
            geom,
            source_start_pos=[4.2740, -1.8819, 0.9302],
            source_end_pos=[4.2102, -0.4542, 0.9544],
            count=6,
            seed=20261201,
            min_carry_m=0.50,
            min_pick_shift_m=0.20,
            min_place_shift_m=0.20,
            aisle_x=4.925,
            aisle_y_range=(-1.155, 1.0),
            max_reach_from_aisle_m=1.12,
        )
        self.assertEqual(len(res["proposals"]), 6)
        for item in res["proposals"]:
            self.assertLessEqual(item["pick_aisle_reach_m"], 1.12)
            self.assertLessEqual(item["place_aisle_reach_m"], 1.12)
        # 实测失败的 L 拐角点 [4.091, -2.005] 距走廊 1.191 m，必然被剔除
        self.assertGreater(cr._distance_to_aisle_segment(np.array([4.091, -2.005]), 4.925, (-1.155, 1.0)), 1.15)


if __name__ == "__main__":
    unittest.main()
