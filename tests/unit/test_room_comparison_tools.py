"""房间级排序 CLI 与等预算对照汇总的离线测试。

用临时目录构造假运行产物，验证分层计数与元数据关联；不加载仿真、不启动子进程。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.tools.rank_room_candidates import (
    build_candidate_entries,
    fill_default_robot_poses,
    make_request,
)
from scripts.tools.run_room_comparison import build_command, ordered_requests
from scripts.tools.summarize_room_comparison import inspect_run, summarize


def _pose_list(x: float, y: float) -> list[list[float]]:
    """构造仅含平移的 4x4 位姿列表。

    输入:
      · x、y: 平移。
    输出:
      · 位姿的嵌套列表。
    失败行为:
      · 无。
    """
    return np.array([[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]]).tolist()


class TestRankingCLI(unittest.TestCase):
    """测试排序 CLI 的纯函数。"""

    def test_candidate_entries_and_requests(self):
        """候选规范化、默认机器人位姿补齐与请求生成正确。"""
        candidates = [
            {"candidate_id": "near", "random_seed": 1,
             "object_xy_world_m": [0, 0], "object_yaw_world_rad": 0,
             "robot_xy_world_m": [1.7, 0], "robot_yaw_world_rad": 0},
            {"candidate_id": "far", "random_seed": 2,
             "object_xy_world_m": [0, 0], "object_yaw_world_rad": 0},
        ]
        entries = build_candidate_entries(candidates)
        fill_default_robot_poses(entries, [np.eye(4), np.array(_pose_list(5, 0))])
        self.assertEqual(entries[1]["group_xy_world"][1], [5.0, 0.0])
        request = make_request(entries[0], 1, "ranked", {"settle_steps": 60})
        self.assertEqual(request["strategy_id"], "ranked_room_task_poses")
        self.assertEqual(request["parameters"]["candidate_id"], "near")
        self.assertEqual(request["parameters"]["candidate_rank"], 1)
        self.assertEqual(request["parameters"]["candidate_order"], "ranked")


class TestRunner(unittest.TestCase):
    """测试对照 runner 的命令构造与顺序解析。"""

    def test_build_command_and_order(self):
        """命令含源快照与请求，请求按给定顺序解析，缺文件报错。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request_dir = root / "requests"
            request_dir.mkdir()
            for name in ("a", "b"):
                (request_dir / f"{name}.json").write_text("{}")
            paths = ordered_requests(request_dir, ["b", "a"])
            self.assertEqual([p.stem for p in paths], ["b", "a"])
            command = build_command(
                "python", Path("launch.py"), root / "source.npz", None,
                paths[0], root / "out", ["--frame-stride", "2"],
            )
            self.assertIn("--initialization-request", command)
            self.assertIn(str(paths[0]), command)
            self.assertEqual(command[-2:], ["--frame-stride", "2"])
            with self.assertRaises(FileNotFoundError):
                ordered_requests(request_dir, ["missing"])


class TestComparisonSummary(unittest.TestCase):
    """测试等预算对照汇总。"""

    def _write_run(self, path: Path, valid: bool, reason: str, r05: bool, wall: float) -> None:
        """构造一次运行的产物。

        输入:
          · path: 运行目录。
          · valid: 初态是否合法。
          · reason: 拒绝原因。
          · r05: R05 是否通过。
          · wall: 生成耗时。
        输出:
          · 无。
        失败行为:
          · 无。
        """
        for sub in ("initialization", "generation", "replay"):
            (path / sub).mkdir(parents=True, exist_ok=True)
        (path / "initialization" / "initialization.json").write_text(json.dumps({
            "valid": valid, "reason": reason,
            "failure_stage": None if valid else "before_settling",
            "settle_steps_executed": 6 if valid else 0, "random_seed": 1,
            "sampled_offsets": {"ranked_candidate": {
                "candidate_id": path.name, "candidate_score": 0.0,
                "candidate_rank": 0, "candidate_order": "ranked", "candidate_seed": 1}},
        }))
        (path / "generation" / "summary.json").write_text(json.dumps({"wall_seconds": wall}))
        (path / "generation" / "acceptance.json").write_text(json.dumps({
            "recorded_generation_status": "COMPLETED" if valid else "FAILED",
            "overall": "PASS" if r05 else "FAIL"}))
        (path / "replay" / "summary.json").write_text(json.dumps({
            "status": "COMPLETED" if valid else "INCOMPLETE", "wall_seconds": wall + 1}))

    def test_equal_budget_counts(self):
        """统计尝试数、合法初态、生成/回放完成、R05 与拒绝原因。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label in ("sampled", "ranked"):
                self._write_run(root / label / "near", False, "NEW_EXTERNAL_OVERLAP", False, 5)
                self._write_run(root / label / "far", True, "ok", True, 10)
            sampled = summarize(["near", "far"], root / "sampled")
            ranked = summarize(["far", "near"], root / "ranked")
            self.assertEqual(sampled["attempted_physx"], 2)
            self.assertEqual(ranked["attempted_physx"], 2)
            self.assertEqual(sampled["valid_initial_states"], 1)
            self.assertEqual(ranked["r05_passed"], 1)
            self.assertEqual(sampled["generation_completed"], 1)
            self.assertEqual(sampled["rejection_reasons"]["NEW_EXTERNAL_OVERLAP"], 1)
            self.assertAlmostEqual(ranked["screening_wall_seconds"]["mean"], 10.0)
            detail = inspect_run(root / "ranked" / "far")
            self.assertEqual(detail["candidate_id"], "far")
            self.assertEqual(detail["order"], "ranked")


if __name__ == "__main__":
    unittest.main()
