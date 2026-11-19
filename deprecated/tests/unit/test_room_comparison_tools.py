"""房间级排序、runner 与对照汇总的离线测试。

用注入假进程验证一条可落盘的 生成→独立回放→离线判定 链，以及初始化拒绝与缺运行；
验证分层计数不用清单长度冒充 PhysX 裁决；验证两臂一致性与任务参数不被 CLI 默认值覆盖。
不启动仿真、不导入 OG、不占用 GPU。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.tools.rank_room_candidates import (
    build_candidate_entries,
    candidate_pool_digest,
    fill_default_robot_poses,
    make_request,
)
from scripts.tools.run_room_comparison import (
    EVAL_ASSESS,
    EVAL_FINALIZE,
    STAGES,
    WORKER_GENERATE,
    WORKER_REPLAY,
    build_stage_commands,
    ordered_requests,
    run_candidate,
)
from scripts.tools.summarize_room_comparison import (
    check_alignment,
    examine_run,
    summarize_arm,
)


def _pose_list(x: float, y: float) -> list[list[float]]:
    """构造仅含平移的 4x4 位姿列表。

    输入:
      · x、y: 平移。
    输出:
      · 嵌套列表形式的位姿。
    失败行为:
      · 无。
    """
    return np.array([[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]]).tolist()


def _json(path: Path, data: object) -> None:
    """写 JSON 文件。

    输入:
      · path、data: 路径与数据。
    输出:
      · 无。
    失败行为:
      · 无。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class TestRankCLI(unittest.TestCase):
    """测试排序 CLI 的纯函数。"""

    def test_screening_report_aliases(self):
        """筛查报告的 room_sampling 字段名可直接作为候选池。"""
        raw = [{
            "candidate_id": "r0", "random_seed": 61027,
            "sampled_offsets": {"room_sampling": {
                "object_xy_world": [7.0, 0.2], "object_yaw_rad": 0.5,
                "robot_xy_world": [-3.0, 4.0], "robot_yaw_rad": 0.0,
            }},
        }]
        entries = build_candidate_entries(raw)
        self.assertEqual(entries[0]["group_xy_world"][0], [7.0, 0.2])
        self.assertEqual(entries[0]["group_xy_world"][1], [-3.0, 4.0])
        self.assertAlmostEqual(entries[0]["group_yaw_world"][0], 0.5)

    def test_request_keeps_task_parameters_unset(self):
        """请求不写 settle/min_source 等任务级字段，避免覆盖生产配置。"""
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
        request = make_request(entries[0], 1, "ranked")
        self.assertEqual(request["strategy_id"], "ranked_room_task_poses")
        self.assertEqual(request["parameters"]["candidate_rank"], 1)
        for forbidden in ("settle_steps", "min_source_distance_m", "min_pair_distance_m",
                          "room_instance"):
            self.assertNotIn(forbidden, request["parameters"])
        digest_a = candidate_pool_digest(candidates)
        digest_b = candidate_pool_digest(list(reversed(candidates)))
        self.assertEqual(digest_a, digest_b)  # sort_keys 稳定
        self.assertEqual(len(digest_a), 64)


class TestRunnerContract(unittest.TestCase):
    """测试 runner 的命令构造与顺序解析。"""

    def test_stage_commands_use_official_modules(self):
        """命令调用正式 worker、带 --out/--input/任务配置与 timeout。"""
        commands = build_stage_commands(
            "python", Path("source.npz"), Path("task.yaml"), Path("req.json"),
            Path("gen"), Path("replay"), 900,
        )
        self.assertEqual(set(commands), set(STAGES))
        self.assertEqual(commands["generate"][0], "timeout")
        self.assertIn(WORKER_GENERATE, commands["generate"])
        self.assertIn(WORKER_REPLAY, commands["replay"])
        self.assertIn("--out", commands["generate"])
        self.assertIn("--input", commands["replay"])
        self.assertIn(EVAL_ASSESS, commands["assess_generation"])
        self.assertIn(EVAL_FINALIZE, commands["finalize"])

    def test_ordered_requests_missing(self):
        """缺请求文件时列出缺失项。"""
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "a.json").write_text("{}")
            self.assertEqual([p.stem for p in ordered_requests(directory, ["a"])], ["a"])
            with self.assertRaises(FileNotFoundError):
                ordered_requests(directory, ["missing"])


class TestRunnerChain(unittest.TestCase):
    """用注入假进程验证可落盘的完整链与跳过逻辑。"""

    def _commands(self, gen: Path, replay: Path, request: Path) -> dict[str, list[str]]:
        """构造假运行用的阶段命令。

        输入:
          · gen、replay、request: 路径。
        输出:
          · 阶段命令映射。
        失败行为:
          · 无。
        """
        return build_stage_commands(
            "python", Path("source.npz"), Path("task.yaml"), request,
            gen, replay, 900,
        )

    def _fake_runner(self, valid: bool = True, write_run: bool = True):
        """构造按命令内容落盘的假执行器。

        输入:
          · valid: 初始化裁决是否有效。
          · write_run: 是否写出生成/回放产物。
        输出:
          · ``(command) -> (0, 1.0)`` 的假执行器。
        失败行为:
          · 无。
        """

        def runner(command: list[str]) -> tuple[int, float]:
            """按阶段写假产物并返回成功。

            输入:
              · command: 阶段命令。
            输出:
              · (0, 1.0)。
            失败行为:
              · 无。
            """
            joined = " ".join(command)
            if WORKER_GENERATE in joined:
                gen = Path(command[command.index("--out") + 1])
                if write_run:
                    _json(gen / "initialization.json", {
                        "valid": valid, "reason": "ok" if valid else "NEW_EXTERNAL_OVERLAP",
                        "failure_stage": None if valid else "before_settling",
                        "settle_steps_executed": 6 if valid else 0,
                        "details": {"new_external_overlaps": [["/a/link", "/b/link"]]},
                    })
                    _json(gen / "summary.json", {"status": "COMPLETED"})
            elif WORKER_REPLAY in joined:
                replay = Path(command[command.index("--out") + 1])
                _json(replay / "summary.json", {"status": "COMPLETED"})
            elif EVAL_ASSESS in joined:
                target = Path(command[-1]) if Path(command[-1]).is_dir() else Path(command[3])
                for candidate in command:
                    path = Path(candidate)
                    if path.is_dir() and (path / "summary.json").is_file():
                        target = path
                        break
                _json(target / "contact_assessment.json", {"passed": True})
            elif EVAL_FINALIZE in joined:
                gen = Path(command[command.index("--generation") + 1])
                _json(gen / "acceptance.json", {"overall": "PASS"})
            return 0, 1.0

        return runner

    def test_full_chain_and_summary(self):
        """一条可落盘的生成→回放→判定链被正确执行与统计。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request = root / "req.json"
            _json(request, {"strategy_id": "ranked_room_task_poses"})
            gen, replay = root / "generation", root / "replay"
            progresses: list[dict[str, object]] = []
            record = run_candidate(
                "ranked", 0, request, self._commands(gen, replay, request),
                gen, replay, False, self._fake_runner(), progresses.append,
            )
            self.assertEqual(set(record["stages"]), set(STAGES))
            for stage in STAGES:
                self.assertEqual(record["stages"][stage]["status"], "completed")
            self.assertTrue(record["initialization_adjudicated"])
            self.assertTrue(record["generation_completed"])
            self.assertTrue(record["replay_completed"])
            self.assertTrue(any(p["stage"] == "finalize" for p in progresses))
            examined = examine_run(root)
            self.assertTrue(examined["generation_completed"])
            self.assertTrue(examined["replay_completed"])
            self.assertTrue(examined["generation_r05_passed"])
            self.assertTrue(examined["replay_r05_passed"])
            self.assertTrue(examined["acceptance_passed"])

    def test_initialization_rejection_skips_downstream(self):
        """初始化拒绝时回放与判定被跳过，不掩盖拒绝结果。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request = root / "req.json"
            _json(request, {})
            gen, replay = root / "generation", root / "replay"
            record = run_candidate(
                "sampled", 0, request, self._commands(gen, replay, request),
                gen, replay, False, self._fake_runner(valid=False), lambda _: None,
            )
            self.assertEqual(record["stages"]["generate"]["status"], "completed")
            self.assertEqual(record["stages"]["replay"]["status"],
                             "skipped_initialization_rejected")
            self.assertEqual(record["stages"]["finalize"]["status"],
                             "skipped_initialization_rejected")
            self.assertFalse(record["initialization_valid"])

    def test_missing_run_skips_downstream(self):
        """生成没有落盘时后续阶段按缺运行跳过。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request = root / "req.json"
            _json(request, {})
            gen, replay = root / "generation", root / "replay"
            record = run_candidate(
                "sampled", 0, request, self._commands(gen, replay, request),
                gen, replay, False, self._fake_runner(write_run=False), lambda _: None,
            )
            self.assertEqual(record["stages"]["replay"]["status"],
                             "skipped_no_initialization")
            self.assertFalse(record["initialization_adjudicated"])

    def test_dry_run_never_calls_stage_runner(self):
        """预览模式不调用执行器，绝不启动 GPU。"""

        def forbidden(_command):
            """预览时若被调用即失败。

            输入:
              · _command: 命令参数。
            输出:
              · 无。
            失败行为:
              · 直接断言失败。
            """
            raise AssertionError("dry-run 不应执行阶段命令")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request = root / "req.json"
            _json(request, {})
            record = run_candidate(
                "ranked", 0, request,
                self._commands(root / "generation", root / "replay", request),
                root / "generation", root / "replay", True, forbidden, lambda _: None,
            )
            self.assertTrue(all(info["status"] == "preview" for info in record["stages"].values()))


class TestSummaryCounts(unittest.TestCase):
    """测试分层计数与两臂一致性。"""

    def test_layered_counts_and_alignment(self):
        """清单长度、进入 worker、PhysX 裁决与完成数分别统计。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for candidate_id, valid in (("a", True), ("b", False), ("c", None)):
                run = root / "sampled" / candidate_id
                gen = run / "generation"
                _json(gen / "summary.json", {"status": "COMPLETED"})
                _json(gen / "acceptance.json", {"overall": "PASS" if valid else "FAIL"})
                _json(gen / "contact_assessment.json", {"passed": bool(valid)})
                replay = run / "replay"
                _json(replay / "summary.json", {"status": "COMPLETED"})
                _json(replay / "contact_assessment.json", {"passed": bool(valid)})
                if valid is not None:
                    _json(gen / "initialization.json", {
                        "valid": valid, "reason": "ok" if valid else "NEW_EXTERNAL_OVERLAP",
                        "failure_stage": None if valid else "before_settling",
                        "details": {"new_external_overlaps": [["/x/l", "/y/l"]]},
                    })
            arm = {
                "full_order": ["a", "b", "c", "d"],
                "selected_order": ["a", "b", "c"],
                "prefix_budget": 3,
            }
            result = summarize_arm("sampled", arm, root)
            self.assertEqual(result["scheduled"], 4)
            self.assertEqual(result["excluded_by_budget"], 1)
            self.assertEqual(result["entered_worker"], 3)
            self.assertEqual(result["physx_adjudicated"], 2)
            self.assertEqual(result["missing_or_unfinished_run"], 1)
            self.assertEqual(result["initialization_rejected"], 1)
            self.assertEqual(result["valid_initial_states"], 1)
            self.assertEqual(result["generation_completed"], 3)
            self.assertEqual(result["replay_completed"], 3)
            self.assertEqual(result["generation_r05_passed"], 1)
            self.assertEqual(result["replay_r05_passed"], 1)
            self.assertEqual(result["acceptance_passed"], 1)
            self.assertEqual(result["rejections"][0]["stage"], "before_settling")
            self.assertEqual(result["rejections"][0]["overlap_pairs"], [["/x/l", "/y/l"]])
            manifest = {
                "candidate_pool_sha256": "abc", "task_config": "task.yaml",
                "source": "src.npz", "poses_by_id": {"a": {"random_seed": 1}},
                "arms": {"sampled": {"selected_order": ["a"]},
                         "ranked": {"selected_order": ["a"]}},
            }
            self.assertTrue(check_alignment(manifest)["arms_aligned"])
            manifest["arms"]["ranked"]["selected_order"] = ["b"]
            self.assertFalse(check_alignment(manifest)["arms_aligned"])


if __name__ == "__main__":
    unittest.main()
