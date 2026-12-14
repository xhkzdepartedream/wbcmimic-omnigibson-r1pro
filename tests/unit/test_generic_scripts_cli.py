"""跨任务通用入口与任务注册表的离线单元测试。

覆盖两个入口的 ``--list-tasks`` / 未知任务退出码 / 通用参数默认值与透传行为、注册表查询，
以及 ``scripts/`` 目录零单任务关键字与注册表不发仿真依赖两条结构纪律。
不启动 OmniGibson，也不真正编码视频。
"""
import argparse
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts.eval import assess_run
from scripts.pipeline import run_task
from wbog.core.control.whole_body_velocity_qp import (
    SolverConfig,
    WholeBodyQpConfig,
    resolve_qp_preset,
)
from wbog.tasks import task_registry
from wbog.data.config.qp_config_loader import build_qp_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK_ID = "pnp_lunchbox"

FORBIDDEN_TOKENS = (
    "sandwich", "board", "box", "drawer", "cabinet_q", "clip", "lunchbox",
    "r05", "r06", "dishwasher", "carry_cup", "carry_tray",
)
"""``scripts/`` 内禁止出现的单任务实体名。"""

FORBIDDEN_OPTIONS = (
    "--hdf5", "--candidates-json", "--tags", "--object", "--counter",
    "--settle-steps", "--wait-steps", "--review-camera-config",
    "--skip-baseline", "--baseline-only",
)
"""``scripts/`` 内禁止出现的单任务专属选项名。"""

ARCHIVE_REFERENCE = "deprecated/legacy_close_drawer_pipeline_20261127"
"""归档目录名自带旧任务实体名，扫描前整体剔除，只保留作为指针的路径。"""


def flag_value(argv, flag):
    """返回参数列表中 ``flag`` 之后紧跟的取值。"""
    return argv[argv.index(flag) + 1]


def assert_poses(position):
    """生成一个平移为 ``position`` 的 4x4 位姿。"""
    pose = np.eye(4)
    pose[:3, 3] = position
    return pose


def write_synthetic_run(run_dir, geometry_path, frames=3):
    """写一个只含几何回退所需数组的合成运行目录。

    几何 JSON 里的盒体 AABB 决定盒子的世界位置（几何回退不用 ``box_pose`` 定位盒子，
    只用它算位移），因此盒子摆在 x≈1.05 m，机械臂与夹爪留在原点，二者不接触。
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    identity = np.tile(np.eye(4), (frames, 1, 1))
    box = np.tile(assert_poses([1.0, 0.0, 0.0]), (frames, 1, 1))
    np.savez(
        run_dir / "trajectory.npz",
        measured_eef=np.stack([identity, identity], axis=1),
        object_pose=identity,
        box_pose=box,
        source_index=np.arange(frames),
    )
    (run_dir / "record.json").write_text(json.dumps({"close_start": 2}), encoding="utf-8")
    geometry_path.write_text(json.dumps({
        "club_sandwich_209": {"aabb_min": [-0.05, -0.05, -0.05],
                              "aabb_max": [0.05, 0.05, 0.05]},
        "packing_box_210": {"aabb_min": [0.95, -0.1, -0.05],
                            "aabb_max": [1.15, 0.1, 0.05]},
    }), encoding="utf-8")


class GenericScriptsCliTests(unittest.TestCase):
    """两个通用入口的分派、默认值与退出码测试。"""

    def test_list_tasks_lists_registered_task(self):
        """两个入口的 ``--list-tasks`` 打出已注册任务并返回 0。
        输入: 无参数依赖。
        输出: 标准输出含已注册任务名，退出码为 0。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        for module in (run_task, assess_run):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = module.main(["--list-tasks"])
            self.assertEqual(code, 0)
            self.assertIn(TASK_ID, buffer.getvalue())

    def test_unknown_task_exits_two(self):
        """未注册任务给出可读错误并以退出码 2 结束。
        输入: ``--task nope``。
        输出: 退出码 2。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(run_task.main(["--task", "nope"]), 2)
            self.assertEqual(
                assess_run.main(["--task", "nope", directory]), 2)

    def test_assess_run_visibility_gate_combines_verdict(self):
        """--visibility 串联纯 CPU 三视角门禁：碰撞与可见性双通过返 0，可见性失败返 1。"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "run"
            geom = root / "geom.json"
            write_synthetic_run(run_dir, geom, frames=3)
            # 合成轨迹添加 base_pose 与 posture.npz，并将物体放在光轴前方 z=-1.5 m
            with np.load(run_dir / "trajectory.npz") as existing:
                payload = {k: existing[k] for k in existing.files}
            payload["base_pose"] = np.repeat(np.eye(4)[None, ...], 3, axis=0)
            payload["object_pose"] = np.repeat(assert_poses([0.0, 0.0, -1.5])[None, ...], 3, axis=0)
            np.savez(run_dir / "trajectory.npz", **payload)
            np.savez(run_dir / "posture.npz", q21=np.zeros((3, 21)))
            provider = lambda bases, q21: {"head": np.repeat(np.eye(4)[None, ...], len(bases), axis=0)}
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_ok = assess_run.main(
                    ["--task", TASK_ID, str(run_dir), "--visibility",
                     "--target-half-extents", "0.05,0.05,0.05",
                     "--", "--geom", str(geom)],
                    pose_provider=provider,
                )
            self.assertEqual(rc_ok, 0)
            parsed = json.loads(buf.getvalue())
            self.assertTrue(parsed["passed"])
            self.assertEqual(parsed["visibility"]["mode"], "center_union_corners")
            self.assertTrue((run_dir / "visibility_assessment.json").is_file())
            # 物体移到镜后 → 可见性失败，联合判定应返回 1
            payload["object_pose"] = np.repeat(assert_poses([0.0, 0.0, 2.0])[None, ...], 3, axis=0)
            np.savez(run_dir / "trajectory.npz", **payload)
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc_fail = assess_run.main(
                    ["--task", TASK_ID, str(run_dir), "--visibility",
                     "--", "--geom", str(geom)],
                    pose_provider=provider,
                )
            self.assertEqual(rc_fail, 1)
            parsed2 = json.loads(buf2.getvalue())
            self.assertFalse(parsed2["passed"])
            self.assertFalse(parsed2["visibility"]["passed"])

    def test_demo_out_binds_only_this_run_and_validates_before_launch(self):
        """同会话出片自动采状态，拒绝不兼容任务、相机和旧目录，不污染下一次调用。"""
        from wbog.runtime.sim.environment import L3_REVIEW

        with tempfile.TemporaryDirectory() as root, patch.object(run_task, "task_run_entry") as get:
            argv = ["--task", "r02_shelf_restock", "--out", root + "/run",
                    "--demo-out", root + "/videos"]
            get.return_value = Mock(return_value=0)
            self.assertEqual(run_task.main(argv), 0)
            self.assertIn("--record-sim-states", get.return_value.call_args.args[0])
            self.assertIsNone(L3_REVIEW.get())
            for bad in (argv + ["--camera", "base"], argv + ["--", "--resume"],
                        ["--task", TASK_ID, *argv[2:]]):
                with self.assertRaises(SystemExit):
                    run_task.main(bad)
            Path(root, "videos").mkdir()
            Path(root, "videos", "old.mp4").touch()
            with self.assertRaises(SystemExit):
                run_task.main(argv)
            get.return_value.assert_called_once()

    def test_run_task_qp_defaults_defer_to_task_layer(self):
        """通用入口的 QP 选项缺省全为 None，任务层用旧 PnP 等价默认值回落。

        输入: 空命令行解析结果。
        输出: 全部 QP 选项为 None；``build_qp_config()`` 除四项历史覆盖
          （cap_base_linear/base_weight/base_weight_cap/manipulability_weight）外与 ``WholeBodyQpConfig()``
          逐字段相等，四项等于旧入口常量。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        args = run_task.build_parser().parse_args([])
        for name in ("qp_preset", "qp_backend", "manipulability_weight", "base_weight_cap",
                     "base_weight", "waist_weight", "cap_base_linear"):
            self.assertIsNone(getattr(args, name), name)
        self.assertEqual(float(args.base_radius), 0.40)
        for name in ("approach_replay", "avoid_base_obstacles", "lock_base",
                     "no_track_left", "no_track_right", "save_all_frames"):
            self.assertFalse(getattr(args, name))
        config = WholeBodyQpConfig()
        legacy = replace(config, cap_base_linear=0.35, base_weight_cap=1000.0,
                         manipulability_weight=1.0)
        self.assertEqual(legacy.y_weight, 0.01)
        self.assertEqual(asdict(build_qp_config()), asdict(legacy))
        self.assertEqual(build_qp_config().solver, SolverConfig())

    def test_qp_preset_is_not_clobbered_by_cli_defaults(self):
        """只传 ``--qp-preset`` 时不带出任何 QP 覆盖项，预设原样到达任务层。

        输入: ``--task <id> --qp-preset pink_t11``。
        输出: argv 含 ``--qp-preset pink_t11``，且不含其它 QP 选项；任务层该预设不被覆盖。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        recorded = {}

        def entry(argv):
            recorded["argv"] = list(argv)
            return 0

        with patch.object(run_task, "task_run_entry", return_value=entry):
            self.assertEqual(run_task.main(["--task", TASK_ID, "--qp-preset", "pink_t11"]), 0)
        argv = recorded["argv"]
        self.assertEqual(flag_value(argv, "--qp-preset"), "pink_t11")
        for option in ("--qp-backend", "--manipulability-weight", "--base-weight-cap",
                       "--base-weight", "--waist-weight", "--cap-base-linear"):
            self.assertNotIn(option, argv)
        config = build_qp_config(qp_preset="pink_t11")
        preset = resolve_qp_preset("pink_t11")
        self.assertEqual(asdict(replace(config, cap_base_linear=preset.cap_base_linear)),
                         asdict(preset))
        self.assertEqual(config.cap_base_linear, 0.35)
        self.assertEqual(build_qp_config(qp_preset="pink_t11", cap_base_linear=0.12).cap_base_linear, 0.12)
        explicit = run_task.build_task_arguments(run_task.build_parser().parse_args(
            ["--qp-preset", "pink_t11", "--base-weight", "0.02"]))
        self.assertEqual(flag_value(explicit, "--base-weight"), "0.02")
        self.assertEqual(flag_value(explicit, "--qp-preset"), "pink_t11")

    def test_run_task_forwards_common_and_extra_arguments(self):
        """通用参数按统一拼写转发，缺省不传项不出现，``--`` 之后原样透传。
        输入: 带 ``--out`` / ``--lock-base`` / 透传参数的命令行。
        输出: 记录到的 argv 顺序与内容符合约定。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        recorded = {}

        def entry(argv):
            recorded["argv"] = list(argv)
            return 0

        with patch.object(run_task, "task_run_entry", return_value=entry):
            code = run_task.main([
                "--task", TASK_ID, "--out", "/tmp/x", "--lock-base",
                "--", "--task-option", "7"])
        self.assertEqual(code, 0)
        argv = recorded["argv"]
        self.assertEqual(argv[:2], ["--out", "/tmp/x"])
        self.assertEqual(float(flag_value(argv, "--base-radius")), 0.40)
        self.assertIn("--lock-base", argv)
        for option in ("--qp-preset", "--qp-backend", "--manipulability-weight",
                       "--base-weight-cap", "--base-weight", "--cap-base-linear",
                       "--waist-weight"):
            self.assertNotIn(option, argv)
        self.assertEqual(argv[-2:], ["--task-option", "7"])

    def test_separator_is_stripped_before_downstream_parsing(self):
        """命令行带 ``--`` 分隔符时，字面 ``--`` 不进入下游 argv，下游能真解析选项。
        输入: 两个入口都按 docstring 示例在 ``--`` 后跟真实选项。
        输出: 转发列表无 ``--``；下游 argparse 把选项解析成属性而非位置参数。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        def downstream(*option_names):
            parser = argparse.ArgumentParser(add_help=False)
            for name in option_names:
                parser.add_argument(name)
            parser.add_argument("run_dir", nargs="?")
            return parser

        run_calls = {}

        def run_entry(argv):
            run_calls["argv"] = list(argv)
            run_calls["parsed"] = downstream(
                "--out", "--qp-backend", "--manipulability-weight",
                "--base-weight-cap", "--base-weight", "--base-radius",
                "--candidates-json").parse_args(argv)
            return 0

        with patch.object(run_task, "task_run_entry", return_value=run_entry):
            code = run_task.main([
                "--task", TASK_ID, "--out", "/tmp/x",
                "--", "--candidates-json", "a.json"])
        self.assertEqual(code, 0)
        self.assertNotIn("--", run_calls["argv"])
        self.assertEqual(run_calls["parsed"].candidates_json, "a.json")
        self.assertIsNone(run_calls["parsed"].qp_backend)
        self.assertIsNone(run_calls["parsed"].run_dir)

        assess_calls = {}

        def assess_entry(run_dir, argv):
            assess_calls["parsed"] = downstream("--geom", "--out").parse_args(argv)
            return task_registry.AssessmentOutcome(
                payload={"passed": True}, out_path=assess_calls["parsed"].out,
                passed=True)

        with patch.object(assess_run, "task_assess_entry", return_value=assess_entry):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = assess_run.main([
                    "--task", TASK_ID, "/tmp/run",
                    "--", "--geom", "g.json", "--out", "/tmp/o.json"])
        self.assertEqual(code, 0)
        self.assertEqual(assess_calls["parsed"].geom, "g.json")
        self.assertEqual(assess_calls["parsed"].out, "/tmp/o.json")
        self.assertIsNone(assess_calls["parsed"].run_dir)

    def test_assess_run_dispatches_on_synthetic_run(self):
        """``assess_run`` 经注册表把合成运行目录交给真实任务评估器并透传 ``--geom``。
        输入: 只含几何回退数组的合成运行目录。
        输出: 退出码 0，落盘 JSON 的 passed 为真。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            geometry = Path(directory) / "geom.json"
            out = Path(directory) / "assess.json"
            write_synthetic_run(run_dir, geometry)
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = assess_run.main([
                    "--task", TASK_ID, str(run_dir),
                    "--", "--geom", str(geometry), "--out", str(out)])
            self.assertEqual(code, 0)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["mode"], "offline_geometry_fallback")
            self.assertIn('"passed": true', buffer.getvalue())

    def test_scripts_directory_has_no_task_specific_names(self):
        """``scripts/`` 内不出现单任务实体名或单任务专属选项。
        输入: 递归读取 ``scripts/**/*.py``。
        输出: 命中列表为空。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        offenders = []
        for path in sorted((PROJECT_ROOT / "scripts").rglob("*.py")):
            text = path.read_text(encoding="utf-8").replace(ARCHIVE_REFERENCE, "")
            for token in FORBIDDEN_TOKENS + FORBIDDEN_OPTIONS:
                if token in text:
                    offenders.append(f"{path.relative_to(PROJECT_ROOT)}: {token}")
        self.assertEqual(offenders, [])


class TaskRegistryCliTests(unittest.TestCase):
    """注册表的登记内容、查询错误与导入副作用测试。"""

    def test_registered_entries(self):
        """执行与评估适配器各登记一个任务，且二者一致。
        输入: 导入后的注册表。
        输出: 两个列表都只含已接入的任务。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        # 执行侧与评估侧都会随新任务扩展（r05_dishwasher、r06_tray 等），故均断言包含而非全等。
        self.assertIn(TASK_ID, task_registry.registered_run_tasks())
        self.assertIn(TASK_ID, task_registry.registered_assess_tasks())
        self.assertIn("r06_tray", task_registry.registered_assess_tasks())
        self.assertTrue(callable(task_registry.task_run_entry(TASK_ID)))
        self.assertTrue(callable(task_registry.task_assess_entry(TASK_ID)))

    def test_unknown_entry_raises(self):
        """查询未登记任务抛 ``UnknownTaskCliError`` 并列出已登记任务。
        输入: 未登记的任务标识。
        输出: 异常消息含已登记任务名。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        for lookup in (task_registry.task_run_entry, task_registry.task_assess_entry):
            with self.assertRaises(task_registry.UnknownTaskCliError) as raised:
                lookup("absent_task")
            self.assertIn(TASK_ID, str(raised.exception))

    def test_registry_import_does_not_load_simulation(self):
        """导入注册表不加载 omnigibson 等仿真依赖。
        输入: 子进程内单独导入注册表。
        输出: 子进程退出码 0。
        失败行为: 子进程非零退出时断言失败并打印其输出。
        """
        code = (
            "import sys; import wbog.tasks.task_registry; "
            "assert 'omnigibson' not in sys.modules, 'omnigibson 随注册表被导入'")
        completed = subprocess.run(
            [sys.executable, "-c", code], cwd=PROJECT_ROOT,
            capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
