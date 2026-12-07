"""R06 双杯托盘左手装杯任务的纯逻辑离线单测（不启动 OmniGibson / 不依赖 osqp）。"""
from __future__ import annotations

import contextlib
import inspect
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from wbog.core.geometry.rigid_transforms import (
    aabb_xy_margin,
    fit_delta_in_box as fit_delta_in_box_shared,
)
from wbog.tasks import r06_tray
from wbog.tasks.task_registry import registered_assess_tasks, registered_run_tasks


class R06PerturbationSuiteTest(unittest.TestCase):
    """校验 R06 三维 12 轨确定性扰动套件与约束边界。"""

    def test_suite_deterministic_and_grouped(self):
        s1 = r06_tray.build_r06_perturbation_suite(seed=7)
        s2 = r06_tray.build_r06_perturbation_suite(seed=7)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 12)
        groups = [item.group for item in s1]
        self.assertEqual(groups.count("pick_only"), 4)
        self.assertEqual(groups.count("place_only"), 4)
        self.assertEqual(groups.count("combo"), 4)
        for item in s1:
            self.assertGreaterEqual(item.base_delta_xy_yaw[0], 0.0)

    def test_negative_base_x_rejected(self):
        suite = list(r06_tray.build_r06_perturbation_suite(seed=0))
        bad = r06_tray.R06Perturbation(
            suite[-1].tag, "combo", suite[-1].pick_delta_m, suite[-1].place_delta_m,
            (-0.05, 0.0, 0.0),
        )
        suite[-1] = bad
        with self.assertRaises(ValueError):
            r06_tray.validate_r06_perturbation_suite(suite)


class R06GeometryAndStateSliceTest(unittest.TestCase):
    """校验直立倾角、托盘余量、边界缩放与变长 HDF5 状态切片。"""

    def test_upright_tilt_deg(self):
        self.assertAlmostEqual(r06_tray.upright_tilt_deg([0.0, 0.0, 0.0, 1.0]), 0.0, places=6)
        # 绕 x 轴转 90° → 四元数 xyzw = [sin(45°), 0, 0, cos(45°)]
        s = float(np.sin(np.pi / 4.0))
        self.assertAlmostEqual(r06_tray.upright_tilt_deg([s, 0.0, 0.0, s]), 90.0, places=5)

    def test_tray_footprint_and_fit_delta(self):
        lo, hi = np.array([-2.336, 5.792]), np.array([-2.029, 6.229])
        self.assertGreater(r06_tray.tray_footprint_margin([-2.15, 6.00], lo, hi), 0.1)
        self.assertLess(r06_tray.tray_footprint_margin([-1.90, 6.00], lo, hi), 0.0)
        applied, scale = r06_tray.fit_delta_in_box([0.0, 0.50, 0.0], [-2.15, 5.95], lo, hi, keep_margin_m=0.05)
        self.assertLess(scale, 1.0)
        self.assertAlmostEqual(-2.15 + applied[0], -2.15, places=6)
        self.assertAlmostEqual(5.95 + applied[1], hi[1] - 0.05, places=6)

    def test_slice_recording_states_handles_variable_lengths(self):
        raw = np.arange(3 * 10, dtype=np.float32).reshape(3, 10)
        sliced = r06_tray.slice_recording_states(raw, [6, 10, 8], scene_len=8)
        self.assertEqual([len(x) for x in sliced], [6, 8, 8])
        np.testing.assert_array_equal(sliced[0], raw[0, :6])
        np.testing.assert_array_equal(sliced[1], raw[1, :8])


class R06RegistrationAndCliTest(unittest.TestCase):
    """校验 R06 在任务注册表的双注册与 --dry-run 纯离线执行。"""

    def test_registered_in_run_and_assess(self):
        self.assertIn("r06_tray", registered_run_tasks())
        self.assertIn("r06_tray", registered_assess_tasks())

    def test_dry_run_exits_zero_without_sim(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = r06_tray.main(["--out", tmp, "--all", "--dry-run"])
        self.assertEqual(rc, 0)

    def test_resume_flag_defaults_off(self):
        """``--resume`` 默认关闭，且 ``run_suite`` 接受该开关（断点续跑不改默认行为）。"""
        args = r06_tray.build_parser().parse_args(["--out", "/tmp/r06_test_dry"])
        self.assertFalse(args.resume)
        self.assertIn("resume", inspect.signature(r06_tray.run_suite).parameters)

    def test_active_arm_left_resolution_in_collision(self):
        from wbog.tasks.pnp_lunchbox.collision import _resolve_active_gripper_parts

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "record.json").write_text(json.dumps({"active_arm": "left"}), encoding="utf-8")
            self.assertEqual(_resolve_active_gripper_parts(str(run_dir), None), ("left_gripper",))
            self.assertEqual(_resolve_active_gripper_parts(str(run_dir), "right"), ("right_gripper",))

    def test_collision_load_record_does_not_treat_zero_start_index_as_close_start(self):
        """从第 0 帧重放接近段的 L3 运行不应把 start_index=0 误当 close_start=0 导致 stage1 空窗。"""
        from wbog.tasks.pnp_lunchbox.collision import _load_record

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            track_dir = root / "baseline_wbc"
            track_dir.mkdir()
            (track_dir / "record.json").write_text(
                json.dumps({"wbc": {"start_index": 0, "grasp_step": 323, "release_step": 725}}),
                encoding="utf-8",
            )
            # 无 source_path.npz 时应保持 close_start=None（交由 _phase_indices 按 grasp-10 兜底）
            rec_no_src = _load_record(str(track_dir), None)
            self.assertIsNone(rec_no_src["close_start"])
            # 父目录有 source_path.npz 时自动回退读取真实 close_start=311
            np.savez(root / "source_path.npz", close_start=np.array(311))
            rec_with_src = _load_record(str(track_dir), None)
            self.assertEqual(rec_with_src["close_start"], 311)


class SharedGeometrySinkTest(unittest.TestCase):
    """校验 r06 的薄封装与通用层实现逐值等价（同对象重导出不重复断言）。"""

    def test_tray_footprint_margin_matches_shared_aabb(self):
        lo, hi = [-2.336, 5.792], [-2.029, 6.229]
        self.assertAlmostEqual(
            r06_tray.tray_footprint_margin([-2.15, 6.00], lo, hi),
            aabb_xy_margin([-2.15, 6.00], lo, hi), places=9)

    def test_fit_delta_in_box_matches_shared_fit(self):
        args = ([0.0, 0.50, 0.0], [-2.15, 5.95], [-2.336, 5.792], [-2.029, 6.229])
        applied, scale = r06_tray.fit_delta_in_box(*args)
        shared_applied, shared_scale = fit_delta_in_box_shared(*args)
        self.assertTrue(np.allclose(applied, shared_applied))
        self.assertAlmostEqual(scale, shared_scale, places=9)
class CliArgvBindingTest(unittest.TestCase):
    """``python -m`` 调用时 argparse 必须自己读 ``sys.argv[1:]``，否则参数被静默丢弃。"""

    def test_main_reads_sys_argv_when_argv_is_none(self) -> None:
        stdout = io.StringIO()
        argv = ["r06_tray", "--dry-run", "--mode", "random", "--count", "2", "--seed", "42"]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(stdout):
            code = r06_tray.main()
        self.assertEqual(code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["mode"], "random")
        self.assertEqual(payload["samples"], 2)

    def test_explicit_argv_still_wins_over_sys_argv(self) -> None:
        stdout = io.StringIO()
        argv = ["r06_tray", "--mode", "random", "--count", "9"]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(stdout):
            code = r06_tray.main(["--dry-run", "--mode", "random", "--count", "2"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(stdout.getvalue())["samples"], 2)


if __name__ == "__main__":
    unittest.main()
