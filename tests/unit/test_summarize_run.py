"""通用运行汇总、抽关键帧、按需导视频与单包归档工具的离线单测。"""
from __future__ import annotations

import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from scripts.tools import summarize_run as sr


def _write_mock_run(run_dir: Path, *, tag: str, legal: bool = True, failure: str | None = None,
                    grasp: int | None = 328, release: int | None = 662,
                    err: float = 0.015, tilt: float = 0.8, pitch_min: float = -2.1,
                    collision: dict | None = None,
                    grasping_mode: str = "assisted") -> None:
    """构造最小标准运行子目录（record.json + posture.json + 帧目录）。

    ``collision`` 非 None 时额外落盘 ``collision_assessment.json``，用于验证
    汇总与碰撞裁判的口径联动。
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "tag": tag,
        "status": "EXECUTED",
        "initial_state_legal": legal,
        "final_error_vs_goal_m": err,
        "wbc": {
            "executed_actions": 791 if legal else 0,
            "planned_actions": 791,
            "failure": failure,
            "grasp_step": grasp,
            "release_step": release,
            "grasp_triggered": grasp is not None,
            "held_at_end": False,
            "grasping_mode": grasping_mode,
            "object_displacement_m": 0.80 if grasp is not None else 0.0,
            "max_left_position_error_m": 0.25,
            "max_right_position_error_m": 0.12,
            "base_obstacle_active_steps": 700,
        },
    }
    (run_dir / "record.json").write_text(json.dumps(record), encoding="utf-8")
    posture = {
        "chest_pitch_deg": {"start": 7.5, "min": pitch_min, "max": 20.3, "end": -1.8},
        "base": {"tilt_max_deg": tilt},
        "groups": {
            "waist": {"joints": {"torso_joint1": {"peak_to_peak": 0.5}, "torso_joint2": {"min": -0.7, "peak_to_peak": 1.1}}},
            "arm_left": {"joints": {"j1": {"peak_to_peak": 4.2}}},
            "arm_right": {"joints": {"j1": {"peak_to_peak": 2.3}}},
        },
    }
    (run_dir / "posture.json").write_text(json.dumps(posture), encoding="utf-8")
    cam_dir = run_dir / "frames" / "cam_center"
    cam_dir.mkdir(parents=True, exist_ok=True)
    for idx in (0, 328, 662):
        (cam_dir / f"{idx:05d}.png").write_bytes(b"PNG_STUB")
    if collision is not None:
        (run_dir / "collision_assessment.json").write_text(
            json.dumps(collision), encoding="utf-8")


class SummarizeRunTests(unittest.TestCase):
    """覆盖汇总判定、代表性视频抽样、关键帧复制与 tar.gz 打包。"""

    def test_summarize_multi_candidate_run_with_representative_videos_and_tar_bundle(self):
        """多候选目录汇总正确分类 passed/boundary/failed，按需导代表性视频并打单包。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "batch_run"
            root.mkdir()
            _write_mock_run(root / "c0", tag="c0", err=0.011)
            _write_mock_run(root / "c1", tag="c1", err=0.018)
            _write_mock_run(root / "c2", tag="c2", err=0.022)
            _write_mock_run(root / "c3_boundary", tag="c3_boundary", err=0.062)
            _write_mock_run(root / "c4_fail", tag="c4_fail", grasp=None, release=None, err=0.55, tilt=18.5)
            comparison = {
                "candidates": [
                    {"tag": name} for name in ("c0", "c1", "c2", "c3_boundary", "c4_fail")
                ]
            }
            (root / "comparison.json").write_text(json.dumps(comparison), encoding="utf-8")

            exported_calls: list[str] = []

            def fake_export(source, *, camera=None, out=None, overwrite=False):
                out_path = Path(out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(b"FAKE_MP4")
                exported_calls.append(Path(source).name)
                return {"path": str(out_path), "bytes": 8, "md5": "0" * 32}

            bundle_dst = Path(directory) / "out.tar.gz"
            payload = sr.summarize_run(
                root,
                keyframes=[328, 662],
                export_videos="representative",
                max_success_videos=2,
                bundle_path=bundle_dst,
                video_exporter=fake_export,
            )
            self.assertEqual(payload["counts"], {"passed": 3, "boundary": 1, "failed": 1})
            # representative: 全部 failed/boundary (2) + 最多 2 个 passed = 4 条视频
            self.assertEqual(exported_calls, ["c3_boundary", "c4_fail", "c0", "c2"])
            self.assertEqual(len(payload["keyframes"]), 10)
            self.assertTrue(bundle_dst.is_file())
            with tarfile.open(bundle_dst, "r:gz") as tar:
                names = set(tar.getnames())
            self.assertIn("report_summary.json", names)
            self.assertIn("videos/c4_fail.mp4", names)
            self.assertIn("keyframes/c0_s00328.png", names)
            table = sr.format_markdown_table(payload["rows"])
            self.assertIn("c4_fail", table)
            self.assertIn("boundary", table)


class CollisionVerdictLinkageTest(unittest.TestCase):
    """汇总口径必须与碰撞裁判联动：有评估 JSON 时以它为准判 failed。"""

    def _summarize(self, run_dir: Path) -> dict:
        """对单个运行子目录做扁平汇总。"""
        return sr.summarize_single_run("c0", run_dir)

    def test_collision_failure_overrides_clean_metrics(self):
        """精度与倾角都达标但碰撞判定 failed 时，verdict 必须为 failed。"""
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "c0"
            _write_mock_run(run_dir, tag="c0", collision={
                "passed": False,
                "first_collision": {"stage": "stage2", "reason": "robot_box_contact",
                                    "step": 640},
            })
            row = self._summarize(run_dir)
        self.assertIs(row["collision_passed"], False)
        self.assertEqual(row["collision_first_reason"], "robot_box_contact")
        self.assertEqual(row["verdict"], "failed")

    def test_collision_pass_and_absent_file_keep_legacy_verdict(self):
        """passed=true 或缺文件时 verdict 与旧口径一致。"""
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "c0"
            _write_mock_run(run_dir, tag="c0", collision={"passed": True})
            passing = self._summarize(run_dir)
        self.assertIs(passing["collision_passed"], True)
        self.assertIsNone(passing["collision_first_reason"])
        self.assertEqual(passing["verdict"], "passed")

        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "c1"
            _write_mock_run(run_dir, tag="c1")
            legacy = self._summarize(run_dir)
        self.assertIsNone(legacy["collision_passed"])
        self.assertIsNone(legacy["collision_first_reason"])
        self.assertIsNone(legacy["visibility_passed"])
        self.assertEqual(legacy["verdict"], "passed")
        self.assertEqual(legacy["grasping_mode"], "assisted")

    def test_physical_mode_skips_grasp_gate_in_summary(self) -> None:
        """纯物理模式无辅助抓取边沿时汇总仍判 passed 并透传模式。"""
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "phys"
            _write_mock_run(run_dir, tag="phys", grasp=None, release=None,
                            grasping_mode="physical")
            row = self._summarize(run_dir)
        self.assertEqual(row["grasping_mode"], "physical")
        self.assertIsNone(row["grasp_step"])
        self.assertEqual(row["verdict"], "passed")

    def test_malformed_collision_file_is_ignored(self):
        """评估 JSON 损坏时按缺失处理，不中断汇总。"""
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "c0"
            _write_mock_run(run_dir, tag="c0")
            (run_dir / "collision_assessment.json").write_text("{not json", encoding="utf-8")
            row = self._summarize(run_dir)
        self.assertIsNone(row["collision_passed"])
        self.assertEqual(row["verdict"], "passed")


class VisibilityVerdictLinkageTest(unittest.TestCase):
    """汇总口径必须与三视角可见性评估联动：visibility_assessment.json 失败时翻 failed。"""

    def test_visibility_failure_overrides_clean_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "c0"
            _write_mock_run(run_dir, tag="c0", collision={"passed": True})
            (run_dir / "visibility_assessment.json").write_text(
                json.dumps({"passed": False, "any_view_frame_ratio": 0.25}), encoding="utf-8")
            row = sr.summarize_single_run("c0", run_dir)
        self.assertIs(row["visibility_passed"], False)
        self.assertAlmostEqual(row["visibility_any_view_ratio"], 0.25)
        self.assertEqual(row["verdict"], "failed")

    def test_visibility_pass_adds_column_in_markdown_table(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "c0"
            _write_mock_run(run_dir, tag="c0", collision={"passed": True})
            (run_dir / "visibility_assessment.json").write_text(
                json.dumps({"passed": True, "any_view_frame_ratio": 0.9978}), encoding="utf-8")
            row = sr.summarize_single_run("c0", run_dir)
            table = sr.format_markdown_table([row])
        self.assertIs(row["visibility_passed"], True)
        self.assertEqual(row["verdict"], "passed")
        self.assertIn("vis(%)", table)
        self.assertIn("99.8", table)

    def test_malformed_visibility_file_is_ignored(self):
        """可见性 JSON 损坏时按缺失处理，不中断汇总。"""
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "c0"
            _write_mock_run(run_dir, tag="c0")
            (run_dir / "visibility_assessment.json").write_text("{broken", encoding="utf-8")
            row = sr.summarize_single_run("c0", run_dir)
        self.assertIsNone(row["visibility_passed"])
        self.assertIsNone(row["visibility_any_view_ratio"])
        self.assertEqual(row["verdict"], "passed")


if __name__ == "__main__":
    unittest.main()
