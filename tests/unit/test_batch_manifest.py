"""批清单解析的单元测试。

覆盖：默认值继承、分组覆盖、重复目录拒绝、未知键拒绝、all 与 tags 互斥、缺失 out 拒绝。
"""
import json
import tempfile
import unittest
from pathlib import Path

from wbog.data.config.batch_manifest import BatchManifestError, load_batch_manifest


def _write(directory: str, payload: dict) -> str:
    """把清单写入临时 JSON 文件并返回路径。"""
    path = Path(directory) / "manifest.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return str(path)


class BatchManifestTests(unittest.TestCase):
    """批清单的纯文件校验测试。"""

    def test_groups_inherit_defaults_and_override(self):
        """分组未声明的键沿用 defaults，声明的键覆盖。

        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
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

        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        payload = {"groups": [{"name": "a", "out": "outputs/runs/x"},
                              {"name": "b", "out": "outputs/runs/x"}]}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(BatchManifestError):
                load_batch_manifest(_write(directory, payload))

    def test_rejects_unknown_key_and_missing_out(self):
        """未知键与缺失 out 都必须被拒绝，避免静默忽略配置。

        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(BatchManifestError):
                load_batch_manifest(_write(directory, {
                    "groups": [{"name": "a", "out": "outputs/runs/x", "unknown": 1}]}))
            with self.assertRaises(BatchManifestError):
                load_batch_manifest(_write(directory, {"groups": [{"name": "a"}]}))

    def test_rejects_all_with_tags(self):
        """``all`` 与 ``tags`` 同时出现属于语义冲突。

        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        payload = {"groups": [{"name": "a", "out": "outputs/runs/x",
                               "all": True, "tags": ["cand_00"]}]}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(BatchManifestError):
                load_batch_manifest(_write(directory, payload))

    def test_arm_controls_typed(self):
        """臂部避障开关与数值键需按类型校验并归一化。

        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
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

        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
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

    def test_task_runner_declares_every_shared_switch(self):
        """任务 runner 必须声明表里每个开关，否则通用入口的转发会落空。"""
        from wbog.tasks.task_registry import SHARED_EXECUTION_OPTIONS

        declared = self._declared_dests("wbog/tasks/pnp_lunchbox/run_augmented.py")
        missing = [o.flag for o in SHARED_EXECUTION_OPTIONS
                   if o.flag.lstrip("-").replace("-", "_") not in declared]
        self.assertEqual(missing, [])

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


if __name__ == "__main__":
    unittest.main()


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

    def test_task_runner_declares_every_shared_switch(self):
        """任务 runner 必须声明表里每个开关，否则通用入口的转发会落空。"""
        from wbog.tasks.task_registry import SHARED_EXECUTION_OPTIONS

        declared = self._declared_dests("wbog/tasks/pnp_lunchbox/run_augmented.py")
        missing = [o.flag for o in SHARED_EXECUTION_OPTIONS
                   if o.flag.lstrip("-").replace("-", "_") not in declared]
        self.assertEqual(missing, [])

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


if __name__ == "__main__":
    unittest.main()
