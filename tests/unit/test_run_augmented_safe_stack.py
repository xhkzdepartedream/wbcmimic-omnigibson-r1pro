"""验证统一安全栈入口把四个既有开关一次性展开。

测试主题:
  · ``--safe-stack`` 是否同时打开底盘避障、3D 臂部气囊、闲置臂底盘系收姿与门控 30 步。
  · 批清单里的 ``safe_stack`` 键是否在分组解析后同样展开（而不是只认命令行）。

失败行为: 任一断言不成立时抛 AssertionError。
"""

import unittest


class SafeStackFlagTest(unittest.TestCase):
    """统一安全栈入口的展开语义。"""

    def _parser_args(self, *argv):
        from wbog.tasks.pnp_lunchbox.execution.run_augmented import _build_parser

        return _build_parser().parse_args(["--out", "/tmp/wb_safe_stack_test", *argv])

    def test_flag_expands_four_switches(self):
        from wbog.tasks.pnp_lunchbox.execution.run_augmented import _apply_safe_stack

        args = self._parser_args("--safe-stack")
        self.assertFalse(args.avoid_base_obstacles)
        _apply_safe_stack(args)
        self.assertTrue(args.avoid_base_obstacles)
        self.assertTrue(args.avoid_arm_obstacles)
        self.assertTrue(args.decouple_idle_arm)
        self.assertEqual(args.gate_wait_steps, 30)

    def test_absent_flag_changes_nothing(self):
        from wbog.tasks.pnp_lunchbox.execution.run_augmented import _apply_safe_stack

        args = self._parser_args()
        _apply_safe_stack(args)
        self.assertFalse(args.avoid_base_obstacles)
        self.assertFalse(args.avoid_arm_obstacles)
        self.assertFalse(args.decouple_idle_arm)
        self.assertEqual(args.gate_wait_steps, 0)

    def test_explicit_gate_budget_is_respected(self):
        from wbog.tasks.pnp_lunchbox.execution.run_augmented import _apply_safe_stack

        args = self._parser_args("--safe-stack", "--gate-wait-steps", "50")
        _apply_safe_stack(args)
        self.assertEqual(args.gate_wait_steps, 50)

    def test_manifest_key_expands_after_group_merge(self):
        import argparse

        from wbog.tasks.pnp_lunchbox.execution.run_augmented import _group_args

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


if __name__ == "__main__":
    unittest.main()
