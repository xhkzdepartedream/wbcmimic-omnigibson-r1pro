"""R05 洗碗机增广的离线单测：扰动套件、位姿扰动、目标与 CLI 契约。

全部用例只跑纯逻辑，不建仿真、不加载 omnigibson / osqp；涉及增量剖面的分支用零偏移短路。
"""
from __future__ import annotations

import contextlib
import inspect
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from wbog.core.geometry.rigid_transforms import (
    aabb_xy_margin,
    fit_delta_in_box,
    matrix_to_quaternion_wxyz,
    quaternion_wxyz_to_xyzw,
)
from wbog.tasks import r05_dishwasher as r05
from wbog.data.storage.json_files import write_json
from wbog.tasks.task_registry import (
    registered_assess_tasks,
    registered_run_tasks,
    task_assess_entry,
    task_rerender_preparer,
    task_run_entry,
)


class PerturbationSuiteTest(unittest.TestCase):
    """扰动套件的形状、分组与幅值校验。"""

    def test_suite_has_three_groups_of_four(self) -> None:
        suite = r05.build_r05_perturbation_suite(seed=0)
        groups = [item.group for item in suite]
        self.assertEqual(len(suite), 12)
        self.assertEqual(groups.count("place_only"), 4)
        self.assertEqual(groups.count("base_only"), 4)
        self.assertEqual(groups.count("combo"), 4)
        self.assertEqual(len({item.tag for item in suite}), 12)

    def test_suite_is_deterministic_per_seed(self) -> None:
        first = [item.summary() for item in r05.build_r05_perturbation_suite(seed=7)]
        second = [item.summary() for item in r05.build_r05_perturbation_suite(seed=7)]
        self.assertEqual(first, second)

    def test_seed_changes_pairing_order(self) -> None:
        zero = r05.build_r05_perturbation_suite(seed=0)
        other = r05.build_r05_perturbation_suite(seed=3)
        self.assertNotEqual([item.tag for item in zero], [item.tag for item in other])
        self.assertEqual(
            sorted((item.group, item.place_delta_m) for item in zero),
            sorted((item.group, item.place_delta_m) for item in other),
        )

    def test_zero_place_only_keeps_base_untouched(self) -> None:
        for item in r05.build_r05_perturbation_suite(seed=1):
            if item.group == "place_only":
                self.assertEqual(item.base_delta_xy_yaw, (0.0, 0.0, 0.0))
                self.assertGreater(float(np.linalg.norm(item.place_delta_m)), 0.0)

    def test_validate_rejects_wrong_count(self) -> None:
        suite = r05.build_r05_perturbation_suite(seed=0)
        with self.assertRaises(ValueError):
            r05.validate_perturbation_suite(suite[:-1])

    def test_validate_rejects_duplicate_tags(self) -> None:
        suite = list(r05.build_r05_perturbation_suite(seed=0))
        suite[1] = r05.Perturbation(suite[0].tag, suite[1].group,
                                    suite[1].place_delta_m, suite[1].base_delta_xy_yaw)
        with self.assertRaises(ValueError):
            r05.validate_perturbation_suite(suite)

    def test_validate_rejects_oversized_shift(self) -> None:
        suite = list(r05.build_r05_perturbation_suite(seed=0))
        suite[0] = r05.Perturbation(suite[0].tag, "place_only", (0.9, 0.0, 0.0),
                                    (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            r05.validate_perturbation_suite(suite)

    def test_validate_rejects_oversized_yaw(self) -> None:
        suite = list(r05.build_r05_perturbation_suite(seed=0))
        suite[4] = r05.Perturbation(suite[4].tag, "base_only", (0.0, 0.0, 0.0),
                                    (0.0, 0.0, 30.0))
        with self.assertRaises(ValueError):
            r05.validate_perturbation_suite(suite)

    def test_validate_rejects_group_leak(self) -> None:
        suite = list(r05.build_r05_perturbation_suite(seed=0))
        suite[0] = r05.Perturbation(suite[0].tag, "place_only", (0.0, -0.1, 0.0),
                                    (0.02, 0.0, 0.0))
        with self.assertRaises(ValueError):
            r05.validate_perturbation_suite(suite)


class BasePoseTest(unittest.TestCase):
    """底盘初态扰动的刚体数学。"""

    def test_translation_only(self) -> None:
        pose = np.eye(4)
        out = r05.perturbed_base_pose(pose, (0.05, -0.02, 0.0))
        np.testing.assert_allclose(out[:3, 3], [0.05, -0.02, 0.0])
        np.testing.assert_allclose(out[:3, :3], np.eye(3))

    def test_yaw_rotates_heading(self) -> None:
        pose = np.eye(4)
        out = r05.perturbed_base_pose(pose, (0.0, 0.0, 90.0))
        np.testing.assert_allclose(out[:3, :3], r05.rotation_z(90.0), atol=1e-12)
        np.testing.assert_allclose(out[:3, :3] @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0],
                                   atol=1e-12)

    def test_zero_delta_is_identity(self) -> None:
        pose = np.eye(4)
        pose[:3, 3] = [1.0, 2.0, 0.0]
        np.testing.assert_allclose(r05.perturbed_base_pose(pose, (0.0, 0.0, 0.0)), pose)

    def test_rejects_bad_shape(self) -> None:
        with self.assertRaises(ValueError):
            r05.perturbed_base_pose(np.eye(3), (0.0, 0.0, 0.0))


class TargetAndGateTest(unittest.TestCase):
    """目标构造的零偏移短路与门控帧推导。"""

    def _source(self) -> SimpleNamespace:
        targets = np.repeat(np.eye(4)[None, None], 6, axis=0)
        targets = np.repeat(targets, 2, axis=1)
        return SimpleNamespace(
            targets=targets, actions=np.zeros((6, 3)), grasp_step=1, release_step=4,
            close_start=2, object_pose=np.repeat(np.eye(4)[None], 6, axis=0))

    def test_zero_delta_returns_copy(self) -> None:
        source = self._source()
        out = r05.candidate_targets(source, (0.0, 0.0, 0.0))
        np.testing.assert_allclose(out, source.targets)
        self.assertIsNot(out, source.targets)
        out[0, 0, 0, 3] = 99.0
        self.assertNotEqual(float(source.targets[0, 0, 0, 3]), 99.0)

    def test_zero_delta_needs_no_solver_import(self) -> None:
        r05.candidate_targets(self._source(), (0.0, 0.0, 0.0))

    def test_missing_grasp_step_raises(self) -> None:
        source = self._source()
        source.grasp_step = None
        with self.assertRaises(ValueError):
            r05.candidate_targets(source, (0.0, 0.0, 0.0))

    def test_gate_steps_use_stage_boundaries(self) -> None:
        self.assertEqual(r05.gate_steps_for(self._source()), (1, 3))

    def test_gate_steps_skip_missing_stages(self) -> None:
        source = self._source()
        source.close_start = None
        source.release_step = None
        self.assertEqual(r05.gate_steps_for(source), ())


class PlaceDeltaFitTest(unittest.TestCase):
    """落点偏移按台面余量自适应收缩。"""

    def test_no_scaling_when_room_is_ample(self):
        applied, scale = r05.fit_place_delta((0.10, -0.10, 0.0), (6.0, 12.0),
                                             (5.0, 10.0), (7.0, 14.0))
        self.assertAlmostEqual(scale, 1.0)
        np.testing.assert_allclose(applied, [0.10, -0.10, 0.0])

    def test_scales_down_to_keep_margin(self):
        applied, scale = r05.fit_place_delta((0.0, -0.30, 0.0), (6.0, 11.20),
                                             (5.0, 11.00), (7.0, 13.50),
                                             keep_margin_m=0.05)
        self.assertLess(scale, 1.0)
        self.assertAlmostEqual(float(applied[1]), -0.15, places=6)
        self.assertAlmostEqual(float(applied[0]), 0.0)
        # 收缩后必须仍在台面内并留足边距
        self.assertGreaterEqual(11.20 + float(applied[1]), 11.00 + 0.05 - 1e-9)

    def test_zero_delta_keeps_scale_one(self):
        applied, scale = r05.fit_place_delta((0.0, 0.0, 0.0), (6.0, 12.0),
                                             (5.0, 10.0), (7.0, 14.0))
        self.assertEqual(scale, 1.0)
        np.testing.assert_allclose(applied, [0.0, 0.0, 0.0])

    def test_rejects_bad_shape(self):
        with self.assertRaises(ValueError):
            r05.fit_place_delta((0.1, 0.0), (6.0, 12.0), (5.0, 10.0), (7.0, 14.0))


class FitPlaceDeltaTest(unittest.TestCase):
    """确认落点偏移按台面余量收缩，零偏移是合法输入。"""

    def test_zero_delta_is_legal(self) -> None:
        """base_only 组不挪落点，零增量必须原样通过而不是判成无空间。"""
        applied, scale = r05.fit_place_delta((0.0, 0.0, 0.0), (5.2, 10.8), (5.0, 10.6), (5.6, 11.2))
        self.assertEqual(scale, 1.0)
        self.assertAlmostEqual(float(applied[0]), 0.0)
        self.assertAlmostEqual(float(applied[1]), 0.0)

    def test_delta_shrinks_to_room(self) -> None:
        """落点顶到台面边缘时按可用余量等比收缩，且收缩后仍在边距内。"""
        applied, scale = r05.fit_place_delta((0.5, 0.0, 0.0), (5.5, 10.8), (5.0, 10.6), (5.6, 11.2))
        self.assertLess(scale, 1.0)
        self.assertAlmostEqual(float(applied[0]), 0.05, places=6)


class ApplyBasePerturbationTest(unittest.TestCase):
    """校验“实测偏差”是目标与实测之间的夹角，而不是目标姿态相对世界的绝对角。"""

    class _Runtime:
        def __init__(self, pose):
            self._pose = pose
            self.applied = None
            self.robot = self

        def set_base_pose_world(self, pose):
            self.applied = np.asarray(pose, dtype=np.float64)

        def get_position_orientation(self):
            return self._pose

    def _source(self):
        base_pose = np.eye(4)
        base_pose[0, 3], base_pose[1, 3], base_pose[2, 3] = 5.2, -0.9, 0.05
        return SimpleNamespace(base_pose=np.asarray([base_pose]))

    def test_yawed_target_with_matching_measurement_passes(self):
        source = self._source()
        delta = [0.05, -0.04, np.deg2rad(6.0)]
        target = r05.perturbed_base_pose(source.base_pose[0], delta)
        # OmniGibson 的 get_position_orientation 返回 xyzw，假对象必须照同一约定喂回。
        quat = quaternion_wxyz_to_xyzw(matrix_to_quaternion_wxyz(target[:3, :3]))
        runtime = self._Runtime((target[:3, 3].tolist(), quat))
        result = r05.apply_base_perturbation(runtime, source, delta)
        self.assertTrue(result["passed"])
        self.assertLess(result["deviation_deg"], 1e-6)

    def test_zero_delta_skips_setting_pose(self):
        runtime = self._Runtime(([0, 0, 0], [1, 0, 0, 0]))
        result = r05.apply_base_perturbation(runtime, self._source(), [0.0, 0.0, 0.0])
        self.assertFalse(result["applied"])
        self.assertIsNone(runtime.applied)


class CliAndRegistryTest(unittest.TestCase):
    """命令行契约与任务注册。"""

    def test_parser_declares_required_flags(self) -> None:
        parser = r05.build_parser()
        options = {action.dest for action in parser._actions}
        for dest in ("out", "tags", "all", "qp_config", "source_npz", "dry_run",
                     "mode", "count", "seed", "limit"):
            self.assertIn(dest, options)
        limit_action = next(a for a in parser._actions if a.dest == "limit")
        self.assertIsNone(limit_action.default)
        mode_action = next(a for a in parser._actions if a.dest == "mode")
        self.assertEqual(sorted(mode_action.choices), ["random", "suite"])
        self.assertEqual(mode_action.default, "suite")
        # 死参 ``--camera`` 已删除：r05 的录制回放固定零渲染，传 --camera 只会被静默丢弃。
        self.assertNotIn("camera", options)
        # 通用入口透传的共享开关也必须被任务解析器声明，否则会被 argparse 拒绝。
        for dest in ("approach_replay", "safe_stack", "save_all_frames", "base_radius"):
            self.assertIn(dest, options)

    def test_dry_run_returns_zero(self) -> None:
        self.assertEqual(r05.main(["--dry-run", "--all", "--out", "/tmp/r05_test_dry"]), 0)

    def test_resume_flag_defaults_off(self) -> None:
        """``--resume`` 默认关闭，且 ``run_suite`` 接受该开关（断点续跑不改默认行为）。"""
        args = r05.build_parser().parse_args(["--out", "/tmp/r05_test_dry"])
        self.assertFalse(args.resume)
        self.assertIn("resume", inspect.signature(r05.run_suite).parameters)

    def test_tag_filter_selects_subset(self) -> None:
        suite = r05.build_r05_perturbation_suite(seed=0)
        result = r05.run_suite([suite[0]], out_dir="/tmp/r05_test_dry", dry_run=True)
        self.assertTrue(result["dry_run"])
        self.assertEqual(len(result["tracks"]), 1)

    def test_unknown_tag_exits(self) -> None:
        with self.assertRaises(SystemExit):
            r05.main(["--tags", "no_such_tag", "--dry-run", "--out", "/tmp/r05_test_dry"])

    def test_random_mode_dry_run_covers_wide_area(self) -> None:
        """random 模式 dry-run：20 轨起点在洗碗机腔内、落点铺满台面、底盘恒零不随机。"""
        result = r05.run_suite(
            [], out_dir="/tmp/r05_test_dry", dry_run=True,
            mode="random", count=20, seed=42)
        self.assertTrue(result["dry_run"])
        block = result["random"]
        self.assertEqual(block["count"], 20)
        self.assertEqual(block["seed"], 42)
        samples = block["samples"]
        self.assertEqual(len(samples), 20)
        picks = [s["pick_xy"] for s in samples]
        places = [s["metadata"]["place_xy"] for s in samples]
        # 起点确实落在探针实测的洗碗机可用腔体内（不含边距）。
        cx0, cy0 = r05.DISHWASHER_CAVITY_XY[0]
        cx1, cy1 = r05.DISHWASHER_CAVITY_XY[1]
        for x, y in picks:
            self.assertTrue(cx0 <= x <= cx1 and cy0 <= y <= cy1)
        # 落点确实落在探针实测的台面范围内。
        tx0, ty0 = r05.COUNTERTOP_XY[0]
        tx1, ty1 = r05.COUNTERTOP_XY[1]
        for x, y in places:
            self.assertTrue(tx0 <= x <= tx1 and ty0 <= y <= ty1)
        # 大范围而非挤角落：两个方向的跨度都显著大于盘子直径。
        self.assertGreater(max(p[0] for p in picks) - min(p[0] for p in picks), 0.10)
        self.assertGreater(max(p[1] for p in places) - min(p[1] for p in places), 0.30)
        # 底盘三轴恒零。
        for s in samples:
            self.assertEqual(tuple(s["base_delta_xy_yaw"]), (0.0, 0.0, 0.0))
        # 每轨起点支撑面都要求薄搁架。
        for s in samples:
            self.assertIn(r05.RACK_NAME, s["required_supports"])

    def test_random_dry_run_is_seed_deterministic(self) -> None:
        """同一 seed 两次 dry-run 逐位一致，不同 seed 产生不同样本。"""
        a = r05.run_suite([], out_dir="/tmp/r05_test_dry", dry_run=True,
                          mode="random", count=20, seed=7)["random"]["samples"]
        b = r05.run_suite([], out_dir="/tmp/r05_test_dry", dry_run=True,
                          mode="random", count=20, seed=7)["random"]["samples"]
        self.assertEqual(a, b)
        c = r05.run_suite([], out_dir="/tmp/r05_test_dry", dry_run=True,
                          mode="random", count=20, seed=8)["random"]["samples"]
        self.assertNotEqual(a, c)

    def test_random_cli_rejects_nonpositive_count(self) -> None:
        with self.assertRaises(SystemExit):
            r05.main(["--mode", "random", "--count", "0",
                      "--dry-run", "--out", "/tmp/r05_test_dry"])

    def test_prepare_rerender_scene_installs_matching_rack(self) -> None:
        """重渲染钩子按 r05_suite.json 的 rack 几何装同款搁架，registry 与生产对齐。"""
        import numpy as np

        calls: dict[str, Any] = {}

        class _Plate:
            def get_orientation(self):
                return np.array([0.0, 0.0, 0.0, 1.0])

        class _Env:
            pass

        class _Sim:
            def step(self):
                pass

        class _Session:
            env = _Env()
            og = type("OG", (), {"sim": _Sim()})()
            torch = None

        session = _Session()
        rack_info = {
            "scale_m": [0.5, 0.36, 0.01],
            "center_xy": [6.0545, 12.363],
        }
        suite = {"rack": rack_info, "recording": "rec.hdf5"}
        Path("/tmp/r05_test_rerender").mkdir(parents=True, exist_ok=True)
        write_json("/tmp/r05_test_rerender/r05_suite.json", suite)
        seen: dict[str, Any] = {}

        def fake_load(session_arg, recording, index):
            seen["load"] = (recording, index)
            return {"frame": index}

        def fake_install(og, env, plate, *, scale_xy=None, center_xy=None):
            seen["scale_xy"] = tuple(scale_xy)
            seen["center_xy"] = tuple(center_xy)
            return {"name": r05.RACK_NAME}

        def fake_check(og, plate):
            return {"passed": True, "dz_m": 0.0}

        with mock.patch.object(r05, "load_recording_frame", fake_load), \
             mock.patch.object(r05, "install_rack", fake_install), \
             mock.patch.object(r05, "check_rack", fake_check), \
             mock.patch.object(r05, "scene_object_by_name", lambda *a: _Plate()):
            r05.prepare_rerender_scene(session, "/tmp/r05_test_rerender")
        self.assertEqual(seen["scale_xy"], (0.5, 0.36))
        self.assertEqual(seen["center_xy"], (6.0545, 12.363))
        self.assertEqual(seen["load"], ("rec.hdf5", r05.CLEAN_STATE_INDEX))

    def test_prepare_rerender_scene_rejects_missing_rack(self) -> None:
        """汇总缺 rack 几何时钩子抛 ValueError，不静默跳过。"""
        Path("/tmp/r05_test_rerender_bad").mkdir(parents=True, exist_ok=True)
        write_json("/tmp/r05_test_rerender_bad/r05_suite.json", {"tracks": []})
        with self.assertRaises(ValueError):
            r05.prepare_rerender_scene(None, "/tmp/r05_test_rerender_bad")

    def test_limit_recorded_in_summary_and_validated(self) -> None:
        """--limit 在 random 汇总里如实记录，负值被拒绝，默认 None 不限。"""
        r_limited = r05.run_suite(
            [], out_dir="/tmp/r05_test_dry", dry_run=True,
            mode="random", count=20, seed=42, limit=2)
        self.assertEqual(r_limited["random"]["limit"], 2)
        r_default = r05.run_suite(
            [], out_dir="/tmp/r05_test_dry", dry_run=True,
            mode="random", count=20, seed=42)
        self.assertIsNone(r_default["random"]["limit"])
        with self.assertRaises(ValueError):
            r05.run_suite([], out_dir="/tmp/r05_test_dry", dry_run=True,
                          mode="random", limit=0)
        with self.assertRaises(SystemExit):
            r05.main(["--mode", "random", "--limit", "0",
                      "--dry-run", "--out", "/tmp/r05_test_dry"])

    def test_run_suite_accepts_limit_parameter(self) -> None:
        """run_suite 显式接收 limit（分批上限），默认 None 不改旧行为。"""
        params = inspect.signature(r05.run_suite).parameters
        self.assertIn("limit", params)
        self.assertIsNone(params["limit"].default)

    def test_tracks_record_initial_state_legal(self) -> None:
        """每轨 ``record.json`` 都写明初态合法性：正常执行 True，基座不稳 False。

        仿真侧全部替身化：会话由 ``open_l3_task_session`` 的假上下文给出，
        基座扰动按轨返回稳定/不稳两种结论，其余几何与执行辅助一律打桩。
        """
        class _FakeSim:
            def load_state(self, *args, **kwargs) -> None:
                return None

            def dump_state(self, serialized: bool = False) -> dict:
                return {"fake": True}

        fake_session = SimpleNamespace(
            og=SimpleNamespace(sim=_FakeSim()),
            env=object(), runtime=object(), missing_classes={"mmb": "fake"})

        @contextlib.contextmanager
        def fake_session_cm(*args, **kwargs):
            yield fake_session

        suite = [
            r05.Perturbation(tag="ok", group="base_only",
                             place_delta_m=(0.0, 0.0, 0.0), base_delta_xy_yaw=(0.0, 0.0, 0.0)),
            r05.Perturbation(tag="unstable", group="base_only",
                             place_delta_m=(0.0, 0.0, 0.0), base_delta_xy_yaw=(0.0, 0.05, 6.0)),
        ]
        basis = [{"passed": True}, {"passed": False}]
        with tempfile.TemporaryDirectory() as directory:
            recording = Path(directory) / "demo.hdf5"
            source_npz = Path(directory) / "source.npz"
            recording.write_bytes(b"hdf5")
            source_npz.write_bytes(b"npz")
            with mock.patch.object(r05, "open_l3_task_session", fake_session_cm), \
                    mock.patch.object(r05, "load_source_path_npz", lambda path: object()), \
                    mock.patch.object(r05, "load_recording_frame", lambda *a, **k: {}), \
                    mock.patch.object(r05, "scene_object_by_name",
                                      lambda env, name: SimpleNamespace(aabb=None)), \
                    mock.patch.object(r05, "install_rack", lambda *a, **k: {"dz_m": 0.0}), \
                    mock.patch.object(r05, "check_rack",
                                      lambda *a, **k: {"passed": True, "dz_m": 0.0}), \
                    mock.patch.object(r05, "aabb_min_max",
                                      lambda aabb: ((-5.0, -5.0, 0.0), (5.0, 5.0, 0.8))), \
                    mock.patch.object(r05, "SOURCE_LANDING_XY", (0.0, 0.0, 0.0)), \
                    mock.patch.object(r05, "build_execution_config", lambda *a, **k: ({}, {})), \
                    mock.patch.object(r05, "apply_base_perturbation",
                                      lambda *a, **k: basis.pop(0)), \
                    mock.patch.object(r05, "fit_place_delta",
                                      lambda *a, **k: (np.zeros(3), 1.0)), \
                    mock.patch.object(r05, "candidate_targets", lambda *a, **k: {}), \
                    mock.patch.object(r05, "place_target_margin", lambda *a, **k: 0.05), \
                    mock.patch.object(
                        __import__("wbog.runtime.sim.trajectory_stepper",
                                   fromlist=["x"]),
                        "run_controller_trajectory",
                        lambda *a, **k: {"final_object_pos": None}):
                summary = r05.run_suite(
                    suite, out_dir=str(Path(directory) / "out"),
                    recording=str(recording), source_npz=str(source_npz))

            tracks = {item["track"]["tag"]: item for item in summary["tracks"]}
            self.assertEqual(tracks["ok"]["status"], "EXECUTED")
            self.assertIs(tracks["ok"]["initial_state_legal"], True)
            self.assertEqual(tracks["unstable"]["status"], "BASE_INIT_UNSTABLE")
            self.assertIs(tracks["unstable"]["initial_state_legal"], False)
            on_disk = json.loads(
                (Path(directory) / "out" / "unstable" / "record.json").read_text(encoding="utf-8"))
            self.assertIs(on_disk["initial_state_legal"], False)

    def test_resume_backfills_initial_state_legal_for_old_records(self) -> None:
        """续跑时旧 record 缺 ``initial_state_legal``，就地按基座扰动的 ``passed`` 回填。"""
        with tempfile.TemporaryDirectory() as directory:
            track_dir = Path(directory) / "out" / "old"
            track_dir.mkdir(parents=True)
            (track_dir / "record.json").write_text(json.dumps({
                "track": {"tag": "old"}, "base_init": {"passed": False}, "wbc": {},
                "status": "EXECUTED",
            }), encoding="utf-8")
            recording = Path(directory) / "demo.hdf5"
            source_npz = Path(directory) / "source.npz"
            recording.write_bytes(b"hdf5")
            source_npz.write_bytes(b"npz")

            class _FakeSim:
                def load_state(self, *args, **kwargs) -> None:
                    return None

                def dump_state(self, serialized: bool = False) -> dict:
                    return {"fake": True}

            @contextlib.contextmanager
            def fake_session_cm(*args, **kwargs):
                yield SimpleNamespace(og=SimpleNamespace(sim=_FakeSim()), env=object(),
                                      runtime=object(), missing_classes={})

            suite = [r05.Perturbation(tag="old", group="base_only",
                                      place_delta_m=(0.0, 0.0, 0.0),
                                      base_delta_xy_yaw=(0.0, 0.0, 0.0))]
            with mock.patch.object(r05, "open_l3_task_session", fake_session_cm), \
                    mock.patch.object(r05, "load_source_path_npz", lambda path: object()), \
                    mock.patch.object(r05, "load_recording_frame", lambda *a, **k: {}), \
                    mock.patch.object(r05, "scene_object_by_name",
                                      lambda env, name: SimpleNamespace(aabb=None)), \
                    mock.patch.object(r05, "install_rack", lambda *a, **k: {"dz_m": 0.0}), \
                    mock.patch.object(r05, "check_rack",
                                      lambda *a, **k: {"passed": True, "dz_m": 0.0}), \
                    mock.patch.object(r05, "aabb_min_max",
                                      lambda aabb: ((-5.0, -5.0, 0.0), (5.0, 5.0, 0.8))), \
                    mock.patch.object(r05, "SOURCE_LANDING_XY", (0.0, 0.0, 0.0)), \
                    mock.patch.object(r05, "build_execution_config", lambda *a, **k: ({}, {})), \
                    mock.patch.object(r05, "apply_base_perturbation",
                                      lambda *a, **k: {"passed": True}):
                summary = r05.run_suite(
                    suite, out_dir=str(Path(directory) / "out"), resume=True,
                    recording=str(recording), source_npz=str(source_npz))

            record = summary["tracks"][0]
            self.assertTrue(record["resumed"])
            self.assertIs(record["initial_state_legal"], False)

    def test_registered_in_task_registry(self) -> None:
        self.assertIn("r05_dishwasher", registered_run_tasks())
        self.assertTrue(callable(task_run_entry("r05_dishwasher")))

    def test_registered_in_assess_registry(self) -> None:
        self.assertIn("r05_dishwasher", registered_assess_tasks())
        self.assertTrue(callable(task_assess_entry("r05_dishwasher")))

    def test_registered_rerender_preparer(self) -> None:
        self.assertTrue(callable(task_rerender_preparer("r05_dishwasher")))
        self.assertIsNone(task_rerender_preparer("no_such_task"))

    def test_assess_entry_injects_plate_and_counter_roles(self) -> None:
        """R05 assess 入口默认绑定右臂与盘子/台面角色，并据此取几何键名。"""
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            steps = 6
            eef = np.repeat(np.eye(4)[None, None], steps, axis=0).repeat(2, axis=1)
            eef[..., 0, 3] = 10.0  # 夹爪远离物体与盒子：几何回退判无碰撞
            object_pose = np.repeat(np.eye(4)[None], steps, axis=0)
            box_pose = np.repeat(np.eye(4)[None], steps, axis=0)
            box_pose[:, 0, 3] = 0.0
            np.savez(
                run_dir / "trajectory.npz",
                measured_eef=eef,
                object_pose=object_pose,
                box_pose=box_pose,
                source_index=np.arange(steps),
            )
            (run_dir / "record.json").write_text(
                json.dumps({"close_start": 3, "grasp_step": 4, "release_step": 5}),
                encoding="utf-8")
            geom_path = Path(tmp) / "geom.json"
            geom_path.write_text(json.dumps({
                r05.PLATE_NAME: {"aabb_min": [0.0, 0.0, 0.0], "aabb_max": [0.2, 0.2, 0.02]},
                r05.COUNTER_NAME: {"aabb_min": [-0.5, -0.5, -0.05], "aabb_max": [0.5, 0.5, 0.0]},
            }), encoding="utf-8")

            outcome = task_assess_entry("r05_dishwasher")(
                str(run_dir), ["--geom", str(geom_path)])

        self.assertEqual(outcome.payload["mode"], "offline_geometry_fallback")
        self.assertEqual(outcome.payload["body_roles"]["manipulated_body"], r05.PLATE_NAME)
        self.assertEqual(outcome.payload["body_roles"]["support_body"], r05.COUNTER_NAME)
        self.assertTrue(outcome.passed)
        self.assertTrue(str(outcome.out_path).endswith("collision_assessment.json"))


class SharedGeometrySinkTest(unittest.TestCase):
    """校验 r05 的薄封装与通用层实现逐值等价（同对象重导出不重复断言）。"""

    def test_place_target_margin_matches_aabb_helper(self) -> None:
        counter = SimpleNamespace(name="counter", aabb=np.array([0.0, 0.0, 0.0, 2.0, 1.0, 1.0]))
        env = SimpleNamespace(scene=SimpleNamespace(objects=[counter]))
        self.assertAlmostEqual(
            r05.place_target_margin(env, (1.0, 0.5), "counter"),
            aabb_xy_margin((1.0, 0.5), (0.0, 0.0), (2.0, 1.0)), places=9)

    def test_fit_place_delta_matches_shared_fit(self) -> None:
        args = ([0.0, 0.60, 0.0], [0.0, 0.0], [-1.0, -1.0], [1.0, 1.0])
        applied, scale = r05.fit_place_delta(*args)
        shared_applied, shared_scale = fit_delta_in_box(*args)
        self.assertTrue(np.allclose(applied, shared_applied))
        self.assertAlmostEqual(scale, shared_scale, places=9)


class UnknownArgumentWarningTest(unittest.TestCase):
    """未识别参数不再静默丢弃：``warn_unknown_arguments`` 必须打到 stderr。"""

    def test_warns_on_stderr_for_unknown_tokens(self) -> None:
        from wbog.tasks.task_registry import warn_unknown_arguments

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            warn_unknown_arguments(["--camrea", "base"], task_id="r05_dishwasher")
        emitted = stderr.getvalue()
        self.assertIn("[warn] r05_dishwasher", emitted)
        self.assertIn("--camrea", emitted)

    def test_silent_when_every_argument_was_consumed(self) -> None:
        from wbog.tasks.task_registry import warn_unknown_arguments

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            warn_unknown_arguments([], task_id="r06_tray")
        self.assertEqual(stderr.getvalue(), "")
class CliArgvBindingTest(unittest.TestCase):
    """``python -m`` 调用时 argparse 必须自己读 ``sys.argv[1:]``，否则参数被静默丢弃。"""

    def test_main_reads_sys_argv_when_argv_is_none(self) -> None:
        stdout = io.StringIO()
        argv = ["r05_dishwasher", "--dry-run", "--tags", "r05_place_inner_00"]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(stdout):
            code = r05.main()
        self.assertEqual(code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertTrue(payload["dry_run"])
        self.assertEqual(payload["tracks"], 1)

    def test_explicit_argv_still_wins_over_sys_argv(self) -> None:
        stdout = io.StringIO()
        with mock.patch.object(sys, "argv", ["r05_dishwasher", "--tags", "r05_place_inner_00"]), \
                contextlib.redirect_stdout(stdout):
            code = r05.main(["--dry-run"])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(stdout.getvalue())["dry_run"])


class BimanualBaselineAndDoorSummaryTest(unittest.TestCase):
    """原位双臂基线、精准避障豁免与门关节曲线汇总契约。"""

    def test_parser_accepts_both_while_default_stays_right(self) -> None:
        parser = r05.build_parser()
        arm_action = next(a for a in parser._actions if a.dest == "active_arm")
        self.assertEqual(arm_action.default, "right")
        self.assertEqual(sorted(arm_action.choices), ["both", "left", "right"])

    def test_baseline_tag_dry_run_produces_zero_delta_track(self) -> None:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = r05.main(["--dry-run", "--tags", "baseline", "--active-arm", "both"])
        self.assertEqual(code, 0)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["tracks"], 1)
        result = r05.run_suite(
            [r05.Perturbation("baseline", "baseline", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))],
            out_dir="/tmp/r05_test_dry", dry_run=True)
        self.assertEqual(result["tracks"][0]["place_delta_m"], [0.0, 0.0, 0.0])
        self.assertEqual(result["tracks"][0]["base_delta_xy_yaw"], [0.0, 0.0, 0.0])

    def test_summarize_door_joint_curve(self) -> None:
        rad = np.radians([80.0, 45.0, 2.0, 5.0])
        src = [0, 1050, 1350]
        summary = r05.summarize_door_joint_curve(rad, src, grasp_step=1, release_step=3)
        self.assertEqual(summary["samples"], 4)
        self.assertAlmostEqual(summary["start_deg"], 80.0)
        self.assertAlmostEqual(summary["min_deg"], 2.0)
        self.assertEqual(summary["min_step"], 2)
        self.assertAlmostEqual(summary["end_deg"], 5.0)
        self.assertAlmostEqual(summary["at_grasp_step_deg"], 45.0)
        self.assertAlmostEqual(summary["at_release_step_deg"], 5.0)
        self.assertAlmostEqual(summary["source_milestones"]["1350"]["deg"], 2.0)

    def test_build_execution_config_both_exempts_dishwasher_only_for_both_arms(self) -> None:
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class _FakeConfig:
            arm_guard_spheres: tuple[dict[str, str], ...]
            arm_obstacle_exempt: dict[str, tuple[str, ...]] | None
            decouple_idle_arm: bool = False

        fake_spheres = (
            {"name": "left_wrist"}, {"name": "left_elbow"},
            {"name": "right_wrist"}, {"name": "right_elbow"},
        )
        fake_cfg = _FakeConfig(
            arm_guard_spheres=fake_spheres,
            arm_obstacle_exempt={
                r05.DISHWASHER_NAME: ("left_wrist", "left_elbow", "right_wrist", "right_elbow"),
                r05.COUNTER_NAME: ("left_wrist", "left_elbow", "right_wrist", "right_elbow"),
                r05.RACK_NAME: ("left_wrist", "left_elbow", "right_wrist", "right_elbow"),
            },
        )
        fake_summary = {"exempt": {}}
        with mock.patch("wbog.runtime.sim.trajectory_stepper.build_safe_stack_execution_config",
                        return_value=(fake_cfg, fake_summary)), \
                mock.patch("wbog.data.config.qp_config_loader.build_qp_bundle", return_value=object()):
            cfg, summary = r05.build_execution_config(
                None, None, None, active_arm="both")
        self.assertEqual(
            cfg.arm_obstacle_exempt[r05.DISHWASHER_NAME],
            ("left_wrist", "left_elbow", "right_wrist", "right_elbow"))
        self.assertEqual(cfg.arm_obstacle_exempt[r05.COUNTER_NAME], ("right_wrist", "right_elbow"))
        self.assertEqual(cfg.arm_obstacle_exempt[r05.RACK_NAME], ("right_wrist", "right_elbow"))
        self.assertEqual(summary["exempt"][r05.COUNTER_NAME], ["right_wrist", "right_elbow"])


class DoorMaxDegLimitTest(unittest.TestCase):
    """``--door-max-deg`` 可选门上限写入、10 步空推自检与零回归默认行为。"""

    def test_parser_defaults_door_max_deg_to_none(self) -> None:
        parser = r05.build_parser()
        args = parser.parse_args([])
        self.assertIsNone(args.door_max_deg)
        args80 = parser.parse_args(["--door-max-deg", "80.0"])
        self.assertAlmostEqual(args80.door_max_deg, 80.0)

    def test_apply_dishwasher_door_limit_writes_and_passes_self_check(self) -> None:
        class _Joint:
            def __init__(self) -> None:
                self.lower_limit = 0.0
                self.upper_limit = float(np.radians(90.0))

        class _Dishwasher:
            def __init__(self) -> None:
                self.joints = {"j_link_1": _Joint()}
                self.q = np.array([float(np.radians(85.0))])
                self.vel = None

            def get_joint_positions(self):
                return self.q

            def set_joint_positions(self, q) -> None:
                self.q = np.asarray(q, dtype=np.float64)

            def set_joint_velocities(self, v) -> None:
                self.vel = np.asarray(v, dtype=np.float64)

        dw = _Dishwasher()
        og = SimpleNamespace(sim=SimpleNamespace(step=lambda: None))
        res = r05.apply_dishwasher_door_limit(og, dw, max_deg=80.0, check_steps=10)
        self.assertTrue(res["passed"])
        self.assertAlmostEqual(res["readback_upper_deg"], 80.0, places=4)
        self.assertAlmostEqual(res["after_steps_deg"], 80.0, places=4)

    def test_apply_dishwasher_door_limit_raises_when_free_roll_exceeds(self) -> None:
        class _Joint:
            lower_limit = 0.0
            upper_limit = float(np.radians(90.0))

        class _FallingDishwasher:
            def __init__(self) -> None:
                self.joints = {"j_link_1": _Joint()}
                self.q = np.array([float(np.radians(80.0))])

            def get_joint_positions(self):
                return self.q

            def set_joint_positions(self, q) -> None:
                self.q = np.asarray(q, dtype=np.float64)

        dw = _FallingDishwasher()
        def _fall_step() -> None:
            dw.q = np.array([float(np.radians(90.0))])
        og = SimpleNamespace(sim=SimpleNamespace(step=_fall_step))
        with self.assertRaises(RuntimeError):
            r05.apply_dishwasher_door_limit(og, dw, max_deg=80.0, check_steps=10)

    def test_independent_arm_augmentation_keeps_left_arm_fixed(self) -> None:
        """双臂异步模式下盘子起/落点偏移仅改右手，左手保持洗碗机原位逐位不变。"""
        from wbog.runtime.sim.trajectory_source import DecodedSourcePath

        n = 12
        targets = np.repeat(np.eye(4)[None, None], n, axis=0).repeat(2, axis=1)
        targets[:, 0, :3, 3] = np.array([5.63, 11.51, 0.88])
        targets[:, 1, :3, 3] = np.array([6.05, 12.29, 0.61])
        source = DecodedSourcePath(
            actions=np.zeros((n, 23)),
            targets=targets,
            targets_before=targets.copy(),
            targets_after=targets.copy(),
            measured_eef=targets.copy(),
            object_pose=np.repeat(np.eye(4)[None], n, axis=0),
            box_pose=np.repeat(np.eye(4)[None], n, axis=0),
            base_pose=np.repeat(np.eye(4)[None], n, axis=0),
            gripper=np.zeros((n, 2)),
            grasp_step=3,
            release_step=9,
        )
        pick_pose = np.eye(4)
        pick_pose[:3, 3] = np.asarray(r05.SOURCE_START_POS) + np.array([0.08, -0.04, 0.0])
        out = r05._candidate_targets_with_pick(
            source, pick_pose, np.array([0.12, -0.10, 0.0]), plate_arm="right")
        # 左手（0）全程零漂移
        np.testing.assert_allclose(out[:, 0], targets[:, 0], atol=0.0)
        # 右手（1）在抓取段跟新起点、释放段跟新落点
        np.testing.assert_allclose(out[0, 1, :3, 3], targets[0, 1, :3, 3] + np.array([0.08, -0.04, 0.0]))
        np.testing.assert_allclose(out[-1, 1, :3, 3], targets[-1, 1, :3, 3] + np.array([0.12, -0.10, 0.0]))

        # suite 路径的 candidate_targets 同样支持 plate_arm="right"
        out_suite = r05.candidate_targets(source, np.array([0.10, -0.08, 0.0]), plate_arm="right")
        np.testing.assert_allclose(out_suite[:, 0], targets[:, 0], atol=0.0)
        np.testing.assert_allclose(out_suite[-1, 1, :3, 3], targets[-1, 1, :3, 3] + np.array([0.10, -0.08, 0.0]))

    def test_pick_max_y_caps_random_pick_proposals_and_defaults_none(self) -> None:
        """--pick-max-y 在 random dry-run 精确限制腔内盘心 y 上界，默认 None 零回归。"""
        parser = r05.build_parser()
        args = parser.parse_args([])
        self.assertIsNone(args.pick_max_y)
        self.assertFalse(args.rack_pass_robot)
        res = r05.run_suite(
            [], out_dir="/tmp/r05_test_dry", dry_run=True,
            mode="random", count=15, seed=42, pick_max_y=12.30)
        self.assertAlmostEqual(res["random"]["pick_max_y"], 12.30)
        for item in res["samples"]:
            self.assertLessEqual(item["pick_xy"][1], 12.30 + 1e-6)

    def test_filter_rack_robot_collision_registers_bidirectional_pairs(self) -> None:
        """filter_rack_robot_collision 在 editing_usd 内双向写入 FilteredPairsAPI。"""
        import contextlib

        class _Rel:
            def __init__(self) -> None:
                self.targets: list[str] = []

            def AddTarget(self, path: str) -> None:
                self.targets.append(path)

        edits = {"entered": 0, "active": False}

        class _Link:
            def __init__(self, path: str) -> None:
                self.prim_path = path
                self._rel = _Rel()

            @property
            def _collision_filter_api(self):
                if edits["active"]:
                    raise AssertionError("Cannot nest editing_usd() contexts")
                return SimpleNamespace(GetFilteredPairsRel=lambda: self._rel)

        rack_link = _Link("/World/r05_rack_support/base_link")
        r1 = _Link("/World/r1pro/right_gripper_link")
        r2 = _Link("/World/r1pro/right_gripper_finger_link1")
        rack = SimpleNamespace(root_link=rack_link)
        robot = SimpleNamespace(links={"a": r1, "b": r2})

        @contextlib.contextmanager
        def _edit():
            edits["entered"] += 1
            edits["active"] = True
            try:
                yield
            finally:
                edits["active"] = False

        og = SimpleNamespace(sim=SimpleNamespace(editing_usd=_edit))
        info = r05.filter_rack_robot_collision(og, rack, robot)
        self.assertEqual(edits["entered"], 1)
        self.assertEqual(info["filtered_robot_links"], 2)
        self.assertEqual(rack_link._rel.targets, [r1.prim_path, r2.prim_path])
        self.assertEqual(r1._rel.targets, [rack_link.prim_path])
        self.assertEqual(r2._rel.targets, [rack_link.prim_path])


if __name__ == "__main__":
    unittest.main()
