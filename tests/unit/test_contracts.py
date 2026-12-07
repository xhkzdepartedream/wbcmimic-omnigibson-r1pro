"""接口契约测试：验证被生产代码使用的类型、失败语义与依赖方向。

只依赖 ``wbog.core.contracts``，不加载 OmniGibson、torch 或任何任务实现。检查的是接口层约束：
冻结类型的值语义、缺字段时的异常类型，以及契约包有没有反向依赖上层。
"""
import ast
import pathlib
import unittest

import numpy as np

from wbog.core.contracts import trajectory_records as tr


def contract_sources():
    """列出契约包下所有源文件的路径，供 AST 门禁复用。

    输出: 返回按名字排序的 ``pathlib.Path`` 列表；目录不存在时返回空列表。
    """
    package = pathlib.Path(tr.__file__).resolve().parent
    return sorted(package.glob("*.py"))


class ContractTypeTest(unittest.TestCase):
    """验证冻结类型的值语义与默认值。"""

    def test_robot_state_carries_distinct_array_fields(self):
        """机器人状态保留底盘位姿与 18 维受控关节，不合并成一个向量。"""
        state = tr.RobotState(
            base_pose_world=np.eye(4),
            controlled_joint_positions=np.zeros(18),
            all_joint_positions=np.zeros(27),
            eef_poses_world=np.stack([np.eye(4), np.eye(4)]),
            eef_poses_relative=np.stack([np.eye(4), np.eye(4)]),
        )
        self.assertEqual(state.controlled_joint_positions.shape, (18,))
        self.assertEqual(state.eef_poses_world.shape, (2, 4, 4))
        self.assertEqual(tr.END_EFFECTOR_ORDER, ("left", "right"))

    def test_array_field_spec_declares_length_basis(self):
        """字段规格必须声明长度归属，且取值来自 ``LENGTH_BASES``。"""
        spec = tr.ArrayFieldSpec(
            name="base", dtype="float64", shape_tail=(4, 4),
            length_basis="state", run_kinds=("generation", "replay"),
        )
        self.assertIn(spec.length_basis, tr.LENGTH_BASES)
        self.assertTrue(set(spec.run_kinds) <= set(tr.RUN_KINDS))


class TrajectoryArraysTest(unittest.TestCase):
    """验证只读数组容器的取值与失败语义。"""

    def test_lookup_failures_and_listing(self):
        """缺字段抛格式错误而非返回 None；字段名按字母序；存在性检查不抛异常。"""
        arrays = tr.TrajectoryArrays(arrays={"b": np.zeros(1), "a": np.zeros(2)})
        with self.assertRaises(tr.TrajectoryFormatError):
            arrays["missing"]
        self.assertEqual(arrays.files(), ("a", "b"))
        self.assertIn("a", arrays)
        self.assertNotIn("z", arrays)


class ErrorSemanticsTest(unittest.TestCase):
    """验证错误类型的继承关系，保证调用方能按类别捕获。"""

    def test_error_types_are_catchable_by_category(self):
        """格式不符属取值错误，调用方不会把它当成程序错误。"""
        cases = ((tr.TrajectoryFormatError, ValueError),)
        for error, base in cases:
            with self.subTest(error=error.__name__):
                self.assertTrue(issubclass(error, base))


class DependencyDirectionTest(unittest.TestCase):
    """验证契约包不反向依赖仿真、任务或命令行。"""

    FORBIDDEN_ROOTS = (
        "omnigibson",
        "torch",
        "osqp",
        "argparse",
        "wbog.runtime.sim",
        "wbog.tasks",
        "wbog.flows",
        "wbog.data.config",
    )

    def test_no_forbidden_imports(self):
        """契约包不得导入仿真器、任务实现、配置加载器或 argparse。"""
        violations = []
        for path in contract_sources():
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    names = [node.module or ""]
                for name in names:
                    if any(name == root or name.startswith(root + ".") for root in self.FORBIDDEN_ROOTS):
                        violations.append((path.name, name))
        self.assertEqual(violations, [])


class SignatureTypingTest(unittest.TestCase):
    """验证契约包内每个函数都标注了参数与返回类型。"""

    def test_all_parameters_and_returns_are_annotated(self):
        """除 self/cls 外每个参数都要有注解，每个函数都要有返回注解。"""
        missing = []
        for path in contract_sources():
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for arg in node.args.args + node.args.kwonlyargs:
                    if arg.arg not in ("self", "cls") and arg.annotation is None:
                        missing.append((path.name, node.name, arg.arg, "param"))
                if node.returns is None:
                    missing.append((path.name, node.name, None, "return"))
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
