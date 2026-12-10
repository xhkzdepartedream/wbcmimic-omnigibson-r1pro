"""批清单解析的单元测试。

覆盖：默认值继承、分组覆盖、重复目录拒绝、未知键拒绝、all 与 tags 互斥、缺失 out 拒绝。
"""
import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from wbog.data.config.batch_manifest import (
    BatchManifestError,
    load_batch_manifest,
    normalize_tags,
)

# run_augmented 是仿真入口：顶层 import omnigibson（并在用到时 import torch）。
# 本机离线环境两者都没有，凡需导入该模块的用例显式跳过，远端全量环境照常执行。
SIM_IMPORTABLE = (
    importlib.util.find_spec("omnigibson") is not None
    and importlib.util.find_spec("torch") is not None
)


def _write(directory: str, payload: dict) -> str:
    """把清单写入临时 JSON 文件并返回路径。"""
    path = Path(directory) / "manifest.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return str(path)


class BatchManifestTests(unittest.TestCase):
    """批清单的纯文件校验测试。"""

    def test_groups_inherit_defaults_and_override(self):
        """分组未声明的键沿用 defaults，声明的键覆盖。

        """
        payload = {
            "defaults": {"qp_config": "configs/control/pink_t11_upright.yaml",
                         "save_all_frames": False, "skip_baseline": True},
            "groups": [
                {"name": "before", "out": "outputs/runs/a"},
                {"name": "after", "out": "outputs/runs/b",
                 "qp_config": "configs/control/pink_t11_capj12.yaml",
                 "save_all_frames": True},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            manifest = load_batch_manifest(_write(directory, payload))
        self.assertEqual([group.name for group in manifest.groups], ["before", "after"])
        first = manifest.resolved(manifest.groups[0])
        second = manifest.resolved(manifest.groups[1])
        self.assertEqual(first["qp_config"], "configs/control/pink_t11_upright.yaml")
        self.assertTrue(first["skip_baseline"])
        self.assertFalse(first["save_all_frames"])
        self.assertEqual(second["qp_config"], "configs/control/pink_t11_capj12.yaml")
        self.assertTrue(second["save_all_frames"])
        self.assertEqual(second["out"], "outputs/runs/b")

    def test_tags_list_becomes_comma_string(self):
        """清单里的 tags 列表转成命令行逗号串，供 --tags 直接使用。

        输入: 含 ``tags`` 列表的清单。
        输出: 断言成立即通过。
        失败行为: 断言不成立时抛 AssertionError。
        """
        payload = {"groups": [{"name": "a", "out": "outputs/runs/a",
                              "tags": ["rand_board_00", "rand_board_01"]}]}
        with tempfile.TemporaryDirectory() as directory:
            manifest = load_batch_manifest(_write(directory, payload))
        self.assertEqual(manifest.resolved(manifest.groups[0])["tags"],
                         "rand_board_00,rand_board_01")

    def test_rejects_duplicate_out(self):
        """两个分组指向同一输出目录时报错。

        """
        payload = {"groups": [{"name": "a", "out": "outputs/runs/x"},
                              {"name": "b", "out": "outputs/runs/x"}]}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(BatchManifestError):
                load_batch_manifest(_write(directory, payload))

    def test_rejects_unknown_key_and_missing_out(self):
        """未知键与缺失 out 都必须被拒绝，避免静默忽略配置。

        """
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(BatchManifestError):
                load_batch_manifest(_write(directory, {
                    "groups": [{"name": "a", "out": "outputs/runs/x", "unknown": 1}]}))
            with self.assertRaises(BatchManifestError):
                load_batch_manifest(_write(directory, {"groups": [{"name": "a"}]}))

    def test_rejects_all_with_tags(self):
        """``all`` 与 ``tags`` 同时出现属于语义冲突。

        """
        payload = {"groups": [{"name": "a", "out": "outputs/runs/x",
                               "all": True, "tags": ["cand_00"]}]}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(BatchManifestError):
                load_batch_manifest(_write(directory, payload))

    def test_arm_controls_typed(self):
        """臂部避障开关与数值键需按类型校验并归一化。

        """
        payload = {"groups": [{"name": "a", "out": "outputs/runs/a",
                               "decouple_idle_arm": True, "avoid_arm_obstacles": True,
                               "lift_clearance_z": 0.9, "gate_wait_steps": 3}]}
        with tempfile.TemporaryDirectory() as directory:
            manifest = load_batch_manifest(_write(directory, payload))
        settings = manifest.resolved(manifest.groups[0])
        self.assertTrue(settings["decouple_idle_arm"])
        self.assertTrue(settings["avoid_arm_obstacles"])
        self.assertAlmostEqual(settings["lift_clearance_z"], 0.9)
        self.assertEqual(settings["gate_wait_steps"], 3)

    def test_arm_controls_reject_bad_types(self):
        """``gate_wait_steps`` 为负或 ``lift_clearance_z`` 非数值时必须报错。

        """
        bad_payloads = [
            {"groups": [{"name": "a", "out": "outputs/runs/a", "gate_wait_steps": -1}]},
            {"groups": [{"name": "a", "out": "outputs/runs/a", "lift_clearance_z": "high"}]},
            {"groups": [{"name": "a", "out": "outputs/runs/a", "decouple_idle_arm": 1}]},
        ]
        for payload in bad_payloads:
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(BatchManifestError):
                    load_batch_manifest(_write(directory, payload))

class SharedExecutionSwitchTest(unittest.TestCase):
    """共享执行开关只有一张表：通用入口、任务 runner 与批清单三处必须对齐。"""

    def _declared_dests(self, path: str) -> set[str]:
        """用 AST 从源码里取出 ``add_argument`` 声明过的 dest / 选项名（不 import 模块）。"""
        import ast
        from pathlib import Path

        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        dests: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "add_argument"):
                continue
            keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg}
            if node.args and isinstance(node.args[0], ast.Constant):
                dests.add(str(node.args[0].value).lstrip("-").replace("-", "_"))
            if "dest" in keywords and isinstance(keywords["dest"], ast.Constant):
                dests.add(str(keywords["dest"].value))
        return dests

    def test_task_runner_registers_shared_table(self):
        """任务 runner 必须整体注册共享表（``task_side=True``），不得再逐项手写一遍。"""
        import ast
        from pathlib import Path

        from wbog.tasks.task_registry import SHARED_EXECUTION_OPTIONS

        source = Path("wbog/tasks/pnp_lunchbox/run_augmented.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        calls = [node for node in ast.walk(tree)
                 if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name)
                 and node.func.id == "add_shared_execution_arguments"]
        self.assertEqual(len(calls), 1, "共享表应当只注册一次")
        task_side = [kw for kw in calls[0].keywords if kw.arg == "task_side"]
        self.assertEqual(len(task_side), 1, "必须显式传 task_side")
        self.assertIs(getattr(task_side[0].value, "value", None), True,
                      "任务 runner 必须取 task_default 一侧的默认值")
        literals = {node.value for node in ast.walk(tree)
                    if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        duplicated = [option.flag for option in SHARED_EXECUTION_OPTIONS
                      if option.flag in literals]
        self.assertEqual(duplicated, [], "共享开关不得在任务 runner 里再手写一份")

    def test_generic_entry_declares_every_shared_switch(self):
        """通用入口也必须声明表里每个开关（由 add_shared_execution_arguments 统一注册）。"""
        from scripts.pipeline import run_task
        from wbog.tasks.task_registry import SHARED_EXECUTION_OPTIONS

        args = run_task.build_parser().parse_args([])
        for option in SHARED_EXECUTION_OPTIONS:
            self.assertTrue(hasattr(args, option.dest), option.dest)

    def test_batch_keys_match_override_keys(self):
        """表的批开关集合必须与 batch_manifest 的执行覆盖键逐项相等（qp_config 非开关）。"""
        from wbog.data.config.batch_manifest import EXECUTION_OVERRIDE_KEYS
        from wbog.tasks.task_registry import BATCH_EXECUTION_KEYS

        self.assertEqual(sorted(BATCH_EXECUTION_KEYS),
                         sorted(k for k in EXECUTION_OVERRIDE_KEYS if k != "qp_config"))

    def test_base_radius_is_always_forwarded(self):
        """``--base-radius`` 有默认几何语义，通用入口必须总是转发它。"""
        from scripts.pipeline import run_task

        argv = run_task.build_task_arguments(run_task.build_parser().parse_args([]))
        self.assertIn("--base-radius", argv)


class ArmGuardKeysTest(unittest.TestCase):
    """手臂避障开关可通过清单分组下发。"""

    def test_radius_scale_float_passes(self):
        import tempfile
        from pathlib import Path
        from wbog.data.config.batch_manifest import load_batch_manifest
        text = (
            "defaults:\n  skip_baseline: true\n"
            "groups:\n  - name: g\n    out: outputs/runs/x\n"
            "    avoid_arm_obstacles: true\n    arm_obstacle_radius_scale: 1.8\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.yaml"
            path.write_text(text, encoding="utf-8")
            manifest = load_batch_manifest(path)
        settings = dict(manifest.resolved(manifest.groups[0]))
        self.assertTrue(settings["avoid_arm_obstacles"])
        self.assertEqual(settings["arm_obstacle_radius_scale"], 1.8)

class ManifestTagListTests(unittest.TestCase):
    """清单里的 ``tags`` 列表必须能真正走到任务侧（D2-A 实测发现的崩点）。"""

    def test_normalize_accepts_list_and_string(self):
        """纯函数：列表折叠成逗号串，字符串直通，None 与空序列返回 None。"""
        self.assertEqual(normalize_tags(["a", "b"]), "a,b")
        self.assertEqual(normalize_tags((" a ", "b")), "a,b")
        self.assertEqual(normalize_tags("a,b"), "a,b")
        self.assertIsNone(normalize_tags(None))
        self.assertIsNone(normalize_tags([]))
        self.assertIsNone(normalize_tags(["  "]))

    def test_group_args_turns_list_into_comma_string(self):
        """真路径：load → resolved → _group_args，得到可直接 split 的字符串 tags。"""
        if not SIM_IMPORTABLE:
            self.skipTest("缺少 omnigibson/torch，run_augmented 不可导入")
        from wbog.tasks.pnp_lunchbox.run_augmented import _group_args

        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = _write(tmp, {
                "groups": [{"name": "g1", "out": "outputs/runs/g1",
                            "candidates_json": "cands.json",
                            "tags": ["rand_rev_00", "rand_rev_01"]}],
            })
            manifest = load_batch_manifest(manifest_path)
            settings = manifest.resolved(manifest.groups[0])
            args = argparse.Namespace(out=None, tags=None, candidates_json=None, all=False)
            effective = _group_args(args, settings)
        self.assertEqual(effective.tags, "rand_rev_00,rand_rev_01")
        self.assertEqual(effective.tags.split(","), ["rand_rev_00", "rand_rev_01"])


@unittest.skipUnless(SIM_IMPORTABLE, "缺少 omnigibson/torch，run_augmented 不可导入")
class SafeStackFlagTest(unittest.TestCase):
    """统一安全栈入口的展开语义。"""

    def _parser_args(self, *argv):
        from wbog.tasks.pnp_lunchbox.run_augmented import _build_parser

        return _build_parser().parse_args(["--out", "/tmp/wb_safe_stack_test", *argv])

    def test_flag_expands_four_switches(self):
        from wbog.tasks.pnp_lunchbox.run_augmented import _apply_safe_stack

        args = self._parser_args("--safe-stack")
        self.assertFalse(args.avoid_base_obstacles)
        _apply_safe_stack(args)
        self.assertTrue(args.avoid_base_obstacles)
        self.assertTrue(args.avoid_arm_obstacles)
        self.assertTrue(args.decouple_idle_arm)
        self.assertEqual(args.gate_wait_steps, 30)

    def test_absent_flag_changes_nothing(self):
        from wbog.tasks.pnp_lunchbox.run_augmented import _apply_safe_stack

        args = self._parser_args()
        _apply_safe_stack(args)
        self.assertFalse(args.avoid_base_obstacles)
        self.assertFalse(args.avoid_arm_obstacles)
        self.assertFalse(args.decouple_idle_arm)
        self.assertEqual(args.gate_wait_steps, 0)

    def test_explicit_gate_budget_is_respected(self):
        from wbog.tasks.pnp_lunchbox.run_augmented import _apply_safe_stack

        args = self._parser_args("--safe-stack", "--gate-wait-steps", "50")
        _apply_safe_stack(args)
        self.assertEqual(args.gate_wait_steps, 50)

    def test_manifest_key_expands_after_group_merge(self):
        import argparse

        from wbog.tasks.pnp_lunchbox.run_augmented import _group_args

        base = argparse.Namespace(
            out=None, candidates_json=None, tags=None, all=False, save_all_frames=False,
            skip_baseline=False, avoid_base_obstacles=False, decouple_idle_arm=False,
            avoid_arm_obstacles=False, lift_clearance_z=None, gate_wait_steps=0,
            arm_obstacle_radius_scale=1.0, qp_config=None, safe_stack=False,
        )
        group = {"out": "/tmp/wb_safe_stack_group", "safe_stack": True}
        effective = _group_args(base, group)
        self.assertTrue(effective.safe_stack)
        self.assertTrue(effective.avoid_base_obstacles)
        self.assertTrue(effective.avoid_arm_obstacles)
        self.assertTrue(effective.decouple_idle_arm)
        self.assertEqual(effective.gate_wait_steps, 30)


class RunAugmentedYamlAndGuardTest(unittest.TestCase):
    """run_augmented 剥离静态三明治默认参数、YAML 优先、replay-from 与缓存必中门禁测试。"""

    def test_no_static_sandwich_defaults_without_yaml(self):
        """不传 --task-config 且不传必填字段时必须 0 秒报错，不再静默回退三明治。"""
        from wbog.tasks.pnp_lunchbox.run_augmented import _resolve_args

        with self.assertRaises(SystemExit) as ctx:
            _resolve_args([])
        msg = str(ctx.exception)
        for field in ("hdf5", "start", "end", "object", "box", "board", "active_arm", "source_mode"):
            self.assertIn(field, msg)

    def test_loads_mobile_pnp_yaml_and_cli_overrides(self):
        """--task-config 加载移动 PnP YAML 全套参数，且显式 CLI 优先级更高。"""
        from wbog.tasks.pnp_lunchbox.run_augmented import _resolve_args

        args = _resolve_args([
            "--task-config", "configs/tasks/mobile_pnp_ep120020.yaml",
            "--camera", "none",
            "--tags", "d2a_00,d2a_12",
        ])
        self.assertEqual(args.start, 400)
        self.assertEqual(args.end, 1190)
        self.assertEqual(args.object, "packing_box_210")
        self.assertEqual(args.box, "packing_box_210")
        self.assertEqual(args.board, "burner_mjvqii_0")
        self.assertEqual(args.active_arm, "left")
        self.assertEqual(args.source_mode, "hdf5_states")
        self.assertTrue(args.safe_stack)
        self.assertTrue(args.approach_replay)
        self.assertTrue(args.skip_baseline)
        self.assertTrue(args.save_all_frames)
        self.assertEqual(args.source_cache_dir, "outputs/source_cache_c3")
        self.assertEqual(args.camera, "none")
        self.assertEqual(args.review_camera_config, "configs/tasks/mobile_pnp_ep120020.yaml")

    def test_loads_static_sandwich_yaml(self):
        """静态三明治改由 configs/tasks/pnp_lunchbox_v1.yaml 显式加载。"""
        from wbog.tasks.pnp_lunchbox.run_augmented import _resolve_args

        args = _resolve_args(["--task-config", "configs/tasks/pnp_lunchbox_v1.yaml"])
        self.assertEqual(args.start, 1191)
        self.assertEqual(args.end, 1843)
        self.assertEqual(args.object, "club_sandwich_209")
        self.assertEqual(args.board, "chopping_board_211")
        self.assertEqual(args.active_arm, "right")
        self.assertEqual(args.source_mode, "replay")

    def test_replay_from_inherits_run_config_and_allows_override(self):
        """--replay-from 继承原 run_summary.json 的 run_config，只覆写 --camera/--tags。"""
        from wbog.tasks.pnp_lunchbox.run_augmented import _resolve_args

        with tempfile.TemporaryDirectory() as tmp:
            summary_path = Path(tmp) / "run_summary.json"
            summary_path.write_text(json.dumps({
                "run_config": {
                    "task_config": "configs/tasks/mobile_pnp_ep120020.yaml",
                    "hdf5": "/tmp/fake.hdf5",
                    "start": 400,
                    "end": 1190,
                    "object": "packing_box_210",
                    "box": "packing_box_210",
                    "board": "burner_mjvqii_0",
                    "active_arm": "left",
                    "source_mode": "hdf5_states",
                    "camera": "none",
                }
            }), encoding="utf-8")
            args = _resolve_args([
                "--replay-from", tmp,
                "--camera", "world",
                "--tags", "d2a_00",
            ])
        self.assertEqual(args.hdf5, "/tmp/fake.hdf5")
        self.assertEqual(args.start, 400)
        self.assertEqual(args.camera, "world")
        self.assertEqual(args.tags, "d2a_00")

    def test_load_candidates_rejects_missing_tags_without_all(self):
        """未传 --all 且未传 --tags 时不再隐式回退 cand_00,cand_04。"""
        from wbog.tasks.pnp_lunchbox.run_augmented import _load_candidates

        with tempfile.TemporaryDirectory() as tmp:
            cand_path = Path(tmp) / "cands.json"
            cand_path.write_text(json.dumps({
                "proposals": [{"tag": "cand_00", "proposal_xy": [0.0, 0.0]}]
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                _load_candidates(str(cand_path), None, False)

    def test_require_cache_hit_fails_fast_with_diff_before_sim(self):
        """--require-cache-hit 未命中时在启动仿真前以退出码 2 报错并打印参数差异。"""
        import io
        from contextlib import redirect_stderr
        from wbog.data.storage.prefix_cache import write_meta
        from wbog.tasks.pnp_lunchbox.run_augmented import _cache_digest, _verify_required_cache_hit

        with tempfile.TemporaryDirectory() as tmp:
            fake_hdf5 = Path(tmp) / "ep.hdf5"
            fake_hdf5.write_bytes(b"dummy")
            cache_root = Path(tmp) / "cache"
            write_meta(cache_root, "0" * 64, {
                "hdf5": str(fake_hdf5.resolve()),
                "start": 400, "end": 1190,
                "active_arm": "left",
                "object": "packing_box_210", "box": "packing_box_210",
                "source_mode": "hdf5_states",
            })
            bad_args = argparse.Namespace(
                require_cache_hit=True,
                source_cache_dir=str(cache_root),
                hdf5=str(fake_hdf5),
                start=0, end=791,
                active_arm="left",
                object="packing_box_210", box="packing_box_210",
                source_mode="hdf5_states",
            )
            digest = _cache_digest(bad_args)
            buf = io.StringIO()
            with redirect_stderr(buf):
                with self.assertRaises(SystemExit) as ctx:
                    _verify_required_cache_hit(bad_args, digest)
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("start: req=0 vs cached=400", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
