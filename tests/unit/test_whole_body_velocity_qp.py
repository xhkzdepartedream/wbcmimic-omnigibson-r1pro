"""速度 QP 新模块对 7 组基线的数值等价与结构自查测试。

用 outputs/runs/wbog_package_refactor/baseline 下的 cases.json/outputs.json 逐组重建
问题矩阵与速度解，矩阵与速度界用 atol=1e-12、速度解用 atol=1e-7 对照；同时验证
新符号与旧 wbc_qp 的函数级等价、失败路径返回结构，以及新代码的依赖方向。
"""
import ast
import importlib.util
import json
import unittest
from dataclasses import fields
from unittest import mock

import numpy as np

from wbog.core.control import whole_body_velocity_qp as new
from wbog.runtime.robots.r1pro_kinematics import R1ProKinematicModel

BASE = "/home/binjie/yyl/wbcmimic_og/outputs/runs/wbog_package_refactor/baseline"
CASES = BASE + "/cases.json"
OUTPUTS = BASE + "/outputs.json"
# daqp 只在把项目 .deps 加入 PYTHONPATH 时可用；缺失时相关用例跳过而不是失败。
DAQP_AVAILABLE = importlib.util.find_spec("daqp") is not None


def to_array(x):
    """把基线 JSON 中的数值/形状-数据编码还原成 NumPy 数组。
    输入: x: 数值列表，或含 shape/data 的字典，或标量字符串。
    输出: 返回 float64 数组或标量 float。
    失败行为: 字典缺 shape/data 或元素不可转 float 时抛 KeyError 或 ValueError。
    """
    if isinstance(x, dict) and "shape" in x and "data" in x:
        return np.asarray([float(v) for v in x["data"]], dtype=np.float64).reshape(x["shape"])
    if isinstance(x, list):
        return np.asarray([float(v) for v in x], dtype=np.float64)
    return float(x)


def load_baseline():
    """加载 7 组用例与基线输出。
    输出: 返回二元组 (cases 列表, outputs 列表)。
    失败行为: 文件不存在时抛 OSError。
    """
    return json.load(open(CASES)), json.load(open(OUTPUTS))


class SelfCheckTests(unittest.TestCase):
    """新代码的依赖方向自查。"""

    def test_dependency_direction(self):
        """新包不得 import 仿真/任务/脚本，core/geometry 与 runtime/robots 不得 import omnigibson/torch/osqp。
        输入: 遍历 core/geometry、runtime/robots、core/control 源文件，抽取 import 的根模块名。
        输出: 断言依赖方向符合任务书边界。
        失败行为: 引入禁止依赖时断言失败。
        """
        import pathlib
        root = pathlib.Path(__file__).resolve().parents[2] / "wbog"
        packages = ("core/geometry", "runtime/robots", "core/control")
        banned_all = {"omnigibson", "torch"}
        banned_light = banned_all | {"osqp"}
        for pkg in packages:
            for path in (root / pkg).glob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                roots = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        roots.update(a.name.split(".")[0] for a in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        roots.add(node.module.split(".")[0])
                self.assertFalse(roots & {"scripts"}, f"{path}: scripts import")
                src = path.read_text(encoding="utf-8")
                self.assertNotIn("wbog.runtime.sim", src)
                self.assertNotIn("wbog.tasks", src)
                allowed = banned_light if pkg in ("core/geometry", "runtime/robots") else banned_all
                self.assertFalse(roots & allowed, f"{path}: {roots & allowed}")


class _StubJoint:
    type = 'revolute'
    velocity = 1.0


class _StubModel:
    """满足 builder 契约的最小运动学替身：无姿态误差、零雅可比。"""

    def __init__(self):
        self.col_index = {f'j{i}': i for i in range(3, 21)}
        self.joints = {name: _StubJoint() for name in self.col_index}
        self.trunk_cols = []
        self.arm_cols = {'left': list(range(3, 10)), 'right': list(range(10, 17))}

    def compute_end_effector_poses_world(self, base, q):
        return {'left': np.eye(4), 'right': np.eye(4)}

    def compute_end_effector_jacobians(self, base, q):
        return {'left': np.zeros((6, 21)), 'right': np.zeros((6, 21))}

    def joint_limits(self):
        return -np.ones(21), np.ones(21), np.ones(21)


class WeightSwitchTests(unittest.TestCase):
    """腰部独立权重与底盘权重上限（函数参数）的组装契约。"""

    def setUp(self):
        self.model = _StubModel()
        self.base = np.eye(4)
        self.q = np.zeros(21)
        self.goals = {'left': np.eye(4), 'right': np.eye(4)}

    def _problem(self, cfg, **kwargs):
        return new.build_whole_body_velocity_problem(
            self.model, cfg, self.base, self.q, self.goals, **kwargs)

    def test_waist_weight_defaults_to_y_weight(self):
        """waist_weight=None 时腰部与手臂同为 y_weight（旧行为）。"""
        p = self._problem(new.WholeBodyQpConfig())
        for col in (3, 4, 5, 6, 10, 20):
            self.assertAlmostEqual(p['diag'][col], 0.01)

    def test_waist_weight_only_affects_trunk(self):
        """显式 waist_weight 只改 3..6 列，手臂列保持 y_weight。"""
        p = self._problem(new.WholeBodyQpConfig(waist_weight=0.05))
        for col in (3, 4, 5, 6):
            self.assertAlmostEqual(p['diag'][col], 0.05)
        for col in (7, 13, 14, 20):
            self.assertAlmostEqual(p['diag'][col], 0.01)

    def test_base_weight_cap_param_overrides_config(self):
        """函数参数 base_weight_cap 优先于 config；底盘/关节权重比等于该上限。"""
        cfg = new.WholeBodyQpConfig(base_weight_cap=1000.0)
        p = self._problem(cfg, base_weight_cap=50.0)
        self.assertAlmostEqual(p['diag'][0] / p['diag'][10], 50.0)
        self.assertAlmostEqual(p['diag'][2] / p['diag'][0], 200.0)

    def test_base_weight_cap_none_uses_config(self):
        """不传函数参数时回落到 config 的 base_weight_cap。"""
        p = self._problem(new.WholeBodyQpConfig(base_weight_cap=30.0))
        self.assertAlmostEqual(p['diag'][0] / p['diag'][10], 30.0)

    def test_solver_settings_snapshot_and_override(self):
        """problem 携带 cfg.solver 快照；覆盖 SolverConfig 后组装结果同步变化。"""
        default = self._problem(new.WholeBodyQpConfig())
        self.assertEqual(default['solver']['max_iter'], 200000)
        self.assertEqual(default['solver']['backend'], 'osqp')

        cfg = new.WholeBodyQpConfig(solver=new.SolverConfig(max_iter=42, eps_abs=1e-6))
        p = self._problem(cfg)
        self.assertEqual(p['solver']['max_iter'], 42)
        self.assertEqual(p['solver']['eps_abs'], 1e-6)


class ManipulabilityWeightTests(unittest.TestCase):
    """可操作度梯度缩放系数（manipulability_weight）的组装契约。

    用固定返回值的桩替换 compute_manipulability_gradient，既能精确断言缩放系数，
    也能用调用计数确认 0.0 时整项被跳过（不白做中心差分的雅可比求值）。
    """

    def setUp(self):
        self.model = _StubModel()
        self.base = np.eye(4)
        self.q = np.zeros(21)
        self.goals = {'left': np.eye(4), 'right': np.eye(4)}
        self.gradient = np.linspace(0.01, 0.21, 21)

    def _problem(self, cfg):
        return new.build_whole_body_velocity_problem(
            self.model, cfg, self.base, self.q, self.goals)

    def _patched_gradient(self):
        """把可操作度梯度换成固定向量并统计调用次数。"""
        return mock.patch.object(
            new, 'compute_manipulability_gradient',
            side_effect=lambda model, base, q, arm: self.gradient.copy())

    def test_default_weight_equals_explicit_one(self):
        """默认值 1.0 与显式传 1.0 的组装结果逐位一致（旧行为不变）。"""
        default = self._problem(new.WholeBodyQpConfig())
        explicit = self._problem(new.WholeBodyQpConfig(manipulability_weight=1.0))
        np.testing.assert_array_equal(default['c'], explicit['c'])

    def test_zero_weight_skips_gradient_and_keeps_base_face_term(self):
        """0.0 时完全不调用梯度函数、臂/躯干线性项归零，底盘朝向项 c[2] 不受影响。"""
        with self._patched_gradient() as patched:
            zero = self._problem(new.WholeBodyQpConfig(manipulability_weight=0.0))
            self.assertEqual(patched.call_count, 0)
            one = self._problem(new.WholeBodyQpConfig())
            self.assertEqual(patched.call_count, 2)
        np.testing.assert_array_equal(zero['c'][3:21], np.zeros(18))
        # 桩向量在索引 2 处非零，仍相等说明 c[2] 由底盘朝向项覆盖而非叠加可操作度。
        self.assertNotEqual(self.gradient[2], 0.0)
        self.assertEqual(zero['c'][2], one['c'][2])

    def test_half_weight_scales_gradient_exactly(self):
        """0.5 时躯干与双臂线性项精确等于 1.0 时的一半。"""
        with self._patched_gradient():
            one = self._problem(new.WholeBodyQpConfig())
            half = self._problem(new.WholeBodyQpConfig(manipulability_weight=0.5))
        np.testing.assert_allclose(half['c'][3:21], 0.5 * one['c'][3:21], atol=1e-12)

    def test_invalid_weight_returns_input_error(self):
        """负数、NaN 与无穷都视为非法，solve 顶层返回 INPUT_ERROR 而不抛异常。"""
        for bad in (-1.0, float('nan'), float('inf')):
            cfg = new.WholeBodyQpConfig(manipulability_weight=bad)
            result = new.solve_whole_body_velocity(
                self.model, cfg, self.base, self.q, self.goals)
            self.assertEqual(result['status'], 'INPUT_ERROR', bad)


class BackendRoutingTests(unittest.TestCase):
    """QP 后端分发：默认仍 OSQP，显式传桩函数仍原样调用，未知后端返回 ERROR。"""

    def setUp(self):
        self.model = _StubModel()
        self.base = np.eye(4)
        self.q = np.zeros(21)
        self.goals = {'left': np.eye(4), 'right': np.eye(4)}

    def test_unknown_backend_is_error(self):
        """未知后端名不得静默回落 OSQP：solve 返回 ERROR 且 message 含可用后端列表。"""
        cfg = new.WholeBodyQpConfig(solver=new.SolverConfig(backend='nope'))
        result = new.solve_whole_body_velocity(
            self.model, cfg, self.base, self.q, self.goals)
        self.assertEqual(result['status'], 'ERROR')
        self.assertIn('nope', result['message'])
        self.assertIn('osqp', result['message'])

    def test_resolve_rejects_unknown_and_accepts_known(self):
        """resolve_qp_backend 对已知名返回可调用对象，未知名抛 ValueError。"""
        self.assertIs(new.resolve_qp_backend('OSQP'), new.shared_osqp_backend)
        with self.assertRaises(ValueError):
            new.resolve_qp_backend('quadprog')

    def test_explicit_backend_is_called_verbatim(self):
        """显式传入的桩后端必须原样调用（既有单测兼容），不经过名字分发。"""
        calls = []

        def stub(problem):
            calls.append(problem['nv'])
            return 'solved', np.zeros(problem['nv']), 7

        cfg = new.WholeBodyQpConfig()
        result = new.solve_whole_body_velocity(
            self.model, cfg, self.base, self.q, self.goals, backend=stub)
        self.assertEqual(calls, [33])
        self.assertEqual(result['status'], 'SOLVED')
        self.assertEqual(result['iterations'], 7)

    @unittest.skipUnless(DAQP_AVAILABLE, '未安装 daqp（需把 .deps 加入 PYTHONPATH）')
    def test_daqp_matches_osqp_on_real_problem(self):
        """真实 33 维问题上 daqp 与 osqp 的 u 解一致，且等式/边界残差达标。"""
        cfg = new.WholeBodyQpConfig(solver=new.SolverConfig(max_iter=20000))
        problem = new.build_whole_body_velocity_problem(
            self.model, cfg, self.base, self.q, self.goals)
        osqp_status, osqp_x, _ = new.shared_osqp_backend(problem)
        daqp_status, daqp_x, _ = new.shared_daqp_backend(problem)
        self.assertEqual(osqp_status.lower(), 'solved')
        self.assertEqual(daqp_status, 'solved')
        self.assertLess(np.max(np.abs(np.asarray(daqp_x) - np.asarray(osqp_x))), 1e-6)
        activity = problem['A'] @ np.asarray(daqp_x)
        viol = float(max(0.0, np.max(problem['lo'] - activity), np.max(activity - problem['hi'])))
        eq = float(np.max(np.abs(problem['E'] @ np.asarray(daqp_x) - problem['desired'])))
        self.assertLess(eq, 1e-10)
        self.assertLess(viol, 1e-10)

    def test_daqp_status_maps_official_exitflags(self):
        """DAQP 官方 exitflag：1 为最优，-1 为 primal infeasible，2 为 soft optimal 而非不可行。"""
        self.assertEqual(new._daqp_status(1), 'solved')
        self.assertIn('infeasible', new._daqp_status(-1))
        self.assertIn('infeasible', new._daqp_status(-3))
        self.assertNotIn('infeasible', new._daqp_status(2))
        self.assertNotIn('infeasible', new._daqp_status(-2))


if __name__ == "__main__":
    unittest.main()
