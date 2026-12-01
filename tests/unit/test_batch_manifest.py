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


if __name__ == "__main__":
    unittest.main()
