"""速度 QP 模块的权重开关、后端路由与依赖方向自查测试。

覆盖以步为单位的权重开关（腰/基座权重、操纵度权重、半权重线性缩放）、求解后端路由与失败返回结构、
以及 `core/geometry` / `runtime/robots` / `core/control` 三个子包的依赖方向约束。
对照旧 `outputs/runs/wbog_package_refactor/baseline` 数值的等价用例已不再随仓库分发，
该基线目录仅在服务器上存在，因此本文件不再引用它。
"""
import ast
import importlib.util
import unittest
from dataclasses import asdict, replace
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

from wbog.core.control import whole_body_velocity_qp as new
from wbog.runtime.robots.r1pro_kinematics import R1ProKinematicModel

# daqp 只在把项目 .deps 加入 PYTHONPATH 时可用；缺失时相关用例跳过而不是失败。
DAQP_AVAILABLE = importlib.util.find_spec("daqp") is not None
# osqp 由 wbog.core.control.qp_backends 延迟导入；离线本机可能没装，缺包时相关用例跳过而不是失败。
OSQP_AVAILABLE = importlib.util.find_spec("osqp") is not None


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


class _PrismaticStubJoint:
    type = 'prismatic'
    velocity = 1.0


class _StubModel:
    """满足 builder 契约的最小运动学替身：无姿态误差、零雅可比。"""

    def __init__(self):
        self.col_index = {f'j{i}': i for i in range(3, 21)}
        self.joints = {name: _StubJoint() for name in self.col_index}
        self.trunk_cols = [3, 4, 5, 6]
        self.arm_cols = {'left': list(range(7, 14)), 'right': list(range(14, 21))}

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


def translation_pose(x, y, z):
    """构造只有平移分量的 4x4 位姿，供末端误差用例使用。"""
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


class _RichStubModel(_StubModel):
    """带非零末端位姿误差、可调限位与可指定列序的组装测试替身。"""

    def __init__(self, joint_names=None):
        """可选 joint_names 用于打乱 col_index 的插入顺序，列号仍按 3..20 分配。"""
        super().__init__()
        if joint_names is not None:
            self.col_index = {name: col for col, name in zip(range(3, 21), joint_names)}
            self.joints = {name: _StubJoint() for name in self.col_index}

    def compute_end_effector_poses_world(self, base, q):
        """左右手各有非零平移，使 et 落在近/远增益阈值之外且 k 不被上限截断。"""
        return {'left': translation_pose(0.20, -0.10, 0.05),
                'right': translation_pose(-0.15, 0.05, 0.10)}

    def compute_end_effector_jacobians(self, base, q):
        """两手雅可比取不同数值，便于发现行/列错位。"""
        return {'left': np.linspace(0.01, 1.26, 126).reshape(6, 21),
                'right': np.linspace(-0.5, 0.5, 126).reshape(6, 21)}

    def joint_limits(self):
        """把列 7 的下限与列 9 的上限收紧到阻尼区间内，其余保持 ±1。"""
        qmin, qmax, speed = -np.ones(21), np.ones(21), np.ones(21)
        qmin[7], qmax[9] = -0.05, 0.80
        return qmin, qmax, speed


class GroupedConfigTests(unittest.TestCase):
    """分组配置视图与预设工厂的无损互转契约。"""

    def test_groups_roundtrip_and_presets(self):
        """分组往返逐字段相等、预设语义正确、非法分层权重被拒绝。

        输入: 一个把各组取值都调离默认的配置（含分层权重、越限恢复与姿态成本）。
        输出: asdict 往返完全一致（33 字段），solver 为副本；legacy 等于默认、daqp 为活动集后端、
          pink_t11 启用四项策略。
        失败行为: 任一字段丢失或静默取舍、非法权重被接受时断言失败。
        """
        cfg = new.WholeBodyQpConfig(
            waist_weight=0.05, base_weight_cap=100.0, gain_split_et=0.2, pi=0.8, ps=0.02,
            track_right=False, lock_base=True, max_solver_calls=3, cap_joint_prismatic=0.04,
            base_xy_weight=0.02, trunk_yaw_weight=0.03, arm_proximal_weight=0.06,
            arm_wrist_weight=0.001, limit_recovery='inward', elbow_min_bend_rad=0.1,
            chest_pitch_min_rad=-0.05, chest_pitch_max_rad=0.35, chest_pitch_gain=0.4,
            trunk_posture_cost=0.004, arm_posture_cost=0.002, posture_gain=0.4,
            solver=new.SolverConfig(backend='daqp', max_iter=1000))
        self.assertEqual(len(asdict(cfg)), 36)
        tracking, weights, safety, posture, solver = cfg.to_groups()
        self.assertEqual(weights.base_xy_weight, 0.02)
        self.assertEqual(weights.base_yaw_multiplier, cfg.yaw_extra_weight)
        self.assertEqual(weights.trunk_yaw_weight, 0.03)
        self.assertEqual(weights.arm_wrist_weight, 0.001)
        self.assertEqual(tracking.gain_switch_error_m, cfg.gain_split_et)
        self.assertEqual(safety.limit_damper_influence_rad, cfg.pi)
        self.assertEqual((safety.limit_recovery, safety.elbow_min_bend_rad), ('inward', 0.1))
        self.assertEqual((posture.trunk_posture_cost, posture.posture_gain), (0.004, 0.4))
        restored = new.WholeBodyQpConfig.from_groups(
            tracking=tracking, weights=weights, safety=safety, posture=posture, solver=solver)
        self.assertEqual(asdict(restored), asdict(cfg))
        self.assertIsNot(restored.solver, cfg.solver)
        self.assertEqual(asdict(new.WholeBodyQpConfig.wbcmimic_legacy()),
                         asdict(new.WholeBodyQpConfig()))
        daqp = new.WholeBodyQpConfig.wbcmimic_daqp()
        self.assertEqual(daqp.solver.backend, 'daqp')
        self.assertEqual(daqp.manipulability_weight, 0.0)
        self.assertEqual(daqp.base_weight_cap, 1000.0)
        self.assertEqual(
            new.WholeBodyQpConfig.wbcmimic_daqp(base_weight_cap=50.0).base_weight_cap, 50.0)
        pink = new.resolve_qp_preset('Pink-T11')
        self.assertEqual(pink.solver.backend, 'daqp')
        self.assertEqual((pink.limit_recovery, pink.elbow_min_bend_rad), ('inward', 0.10))
        self.assertEqual((pink.arm_proximal_weight, pink.arm_wrist_weight), (0.08, 0.002))
        self.assertEqual((pink.trunk_posture_cost, pink.arm_posture_cost), (0.003, 0.001))
        self.assertEqual(asdict(new.resolve_qp_preset('legacy')), asdict(new.WholeBodyQpConfig()))
        with self.assertRaises(ValueError):
            new.resolve_qp_preset('not_a_preset')
        with self.assertRaises(ValueError):
            new.WholeBodyQpConfig.from_groups(weights=replace(weights, arm_wrist_weight=0.0))


class RefactoredAssemblyTests(unittest.TestCase):
    """拆分后的组装函数与独立参考公式的位级等价，以及速度上限的列序鲁棒性。"""

    def setUp(self):
        self.model = _RichStubModel()
        self.base = np.eye(4)
        self.q = np.zeros(21)
        self.goals = {'left': np.eye(4), 'right': np.eye(4)}
        self.gradient = {'left': np.linspace(0.01, 0.21, 21),
                         'right': np.linspace(-0.21, -0.01, 21)}

    def _patched_gradient(self):
        """把可操作度梯度换成按手区分的固定向量，使线性项可独立手算。"""
        return mock.patch.object(
            new, 'compute_manipulability_gradient',
            side_effect=lambda model, base, q, arm: self.gradient[arm].copy())

    def test_refactored_problem_matches_reference_formula(self):
        """综合用例（非零误差、近限位、冻结、腰部权重、底盘上限、附加不等式）逐元素符合公式。

        过程: 用与实现无关的参考式重算 diag/c/E/desired/A/lo/hi，并以 1e-12 容差比较。
        输出: 七个矩阵/向量全部相等，附加不等式行数计入统计。
        失败行为: 任一条目偏差超过 1e-12 时断言失败。
        """
        cfg = new.WholeBodyQpConfig(waist_weight=0.05, base_weight_cap=100.0,
                                    manipulability_weight=0.5)
        extra = (np.array([[0.0, 1.0] + [0.0] * 19, [1.0] + [0.0] * 20]),
                 np.array([-0.10, -1e9]), np.array([0.10, 1e9]))
        with self._patched_gradient() as patched:
            problem = new.build_whole_body_velocity_problem(
                self.model, cfg, self.base, self.q, self.goals, frozen=(3,),
                extra_inequalities=extra)
        self.assertEqual(patched.call_count, 2)
        nv = 33
        poses = self.model.compute_end_effector_poses_world(self.base, self.q)
        jac = self.model.compute_end_effector_jacobians(self.base, self.q)
        arms = ['left', 'right']
        et = np.mean([np.abs(np.linalg.solve(poses[a], self.goals[a])[:3, 3]).sum()
                      for a in arms])
        self.assertEqual(problem['et'], et)
        k = min(max(et, 1e-3) ** -4, cfg.slack_weight_cap)
        self.assertEqual(problem['k'], k)
        gain = cfg.gain_near if et < cfg.gain_split_et else cfg.gain_far
        self.assertEqual(problem['gain'], gain)
        diag = np.r_[np.full(21, 0.01), np.full(nv - 21, k)]
        diag[3:7] = 0.05
        diag[:3] *= min(k, 100.0)
        diag[2] *= 200.0
        c = np.zeros(nv)
        for arm in arms:
            c[:21] -= 0.5 * self.gradient[arm]
        c[2] = -cfg.base_face_gain * np.mean(
            [np.arctan2(*np.linalg.solve(self.base, poses[a])[:2, 3][::-1]) for a in arms])
        E = np.zeros((nv - 21, nv))
        desired = []
        for i, arm in enumerate(arms):
            E[6 * i:6 * i + 6, :21] = jac[arm]
            E[6 * i:6 * i + 6, 21 + 6 * i:21 + 6 * i + 6] = np.eye(6)
            rel = np.linalg.solve(poses[arm], self.goals[arm])
            v = gain * np.r_[rel[:3, 3], Rotation.from_matrix(rel[:3, :3]).as_euler('xyz')]
            v[3:] *= cfg.angular_scale
            desired.extend(v)
        desired = np.asarray(desired)
        qmin, qmax, _ = self.model.joint_limits()
        caps = np.r_[0.10, 0.10, 0.20, np.full(18, min(0.30, 1.0))]
        vlo = np.maximum(-caps, (qmin - self.q) / cfg.dt)
        vhi = np.minimum(caps, (qmax - self.q) / cfg.dt)
        rows = [E, np.eye(nv)]
        lows = [desired, np.r_[vlo, np.full(nv - 21, -cfg.slack_bound)]]
        highs = [desired, np.r_[vhi, np.full(nv - 21, cfg.slack_bound)]]
        for j in range(3, 21):
            for direction, distance in ((-1.0, self.q[j] - qmin[j]), (1.0, qmax[j] - self.q[j])):
                if distance <= cfg.pi:
                    row = np.zeros((1, nv))
                    row[0, j] = direction
                    rows.append(row)
                    lows.append(np.array([-np.inf]))
                    highs.append(np.array([(distance - cfg.ps) / (cfg.pi - cfg.ps)]))
        rows.append(np.eye(nv)[[3]])
        lows.append(np.zeros(1))
        highs.append(np.zeros(1))
        padded = np.zeros((2, nv))
        padded[:, :21] = extra[0]
        rows.append(padded)
        lows.append(extra[1])
        highs.append(extra[2])
        np.testing.assert_allclose(problem['diag'], diag, atol=1e-12)
        np.testing.assert_allclose(problem['c'], c, atol=1e-12)
        np.testing.assert_allclose(problem['E'], E, atol=1e-12)
        np.testing.assert_allclose(problem['desired'], desired, atol=1e-12)
        np.testing.assert_allclose(problem['A'], np.vstack(rows), atol=1e-12)
        np.testing.assert_allclose(problem['lo'], np.concatenate(lows), atol=1e-12)
        np.testing.assert_allclose(problem['hi'], np.concatenate(highs), atol=1e-12)
        np.testing.assert_allclose(problem['velocity_lo'], vlo, atol=1e-12)
        np.testing.assert_allclose(problem['velocity_hi'], vhi, atol=1e-12)
        np.testing.assert_allclose(problem['cap'], caps, atol=1e-12)
        self.assertEqual(problem['frozen'], [3])
        self.assertEqual(problem['extra_inequality_rows'], 2)

    def test_velocity_caps_independent_of_col_index_dict_order(self):
        """col_index 的字典插入顺序被打乱时，速度上限仍按列号 3..20 对齐。

        过程: 用同一组列名以逆序插入构造替身，比较 cap 向量；再把列 5 换成移动关节。
        输出: 两份 cap 完全相同且关节上限取 min(cap_joint_*, URDF velocity)。
        失败行为: 依赖字典顺序或列错位时断言失败。
        """
        names = [f'j{i}' for i in range(3, 21)]
        ordered = new.build_whole_body_velocity_problem(
            _RichStubModel(names), new.WholeBodyQpConfig(), self.base, self.q, self.goals)
        shuffled = new.build_whole_body_velocity_problem(
            _RichStubModel(list(reversed(names))), new.WholeBodyQpConfig(),
            self.base, self.q, self.goals)
        np.testing.assert_array_equal(ordered['cap'], shuffled['cap'])
        expected = np.array([0.10, 0.10, 0.20] + [0.30] * 18)
        np.testing.assert_array_equal(shuffled['cap'], expected)
        model = _RichStubModel(names)
        model.joints['j5'] = _PrismaticStubJoint()
        mixed = new.build_whole_body_velocity_problem(
            model, new.WholeBodyQpConfig(), self.base, self.q, self.goals)
        self.assertEqual(mixed['cap'][3 + 2], 0.05)
        self.assertEqual(mixed['cap'][3 + 1], 0.30)


class _StepTwoStubModel:
    """Step 2 策略测试替身：真实关节命名、躯干四轴与双臂各七轴。"""

    TRUNK = ['trunk_yaw_joint', 'trunk_pitch_joint', 'trunk_roll_joint', 'trunk_height_joint']
    ARMS = {
        'left': ['left_arm_joint1', 'left_arm_joint2', 'left_arm_joint3', 'left_arm_joint4',
                 'left_arm_joint5', 'left_arm_joint6', 'left_arm_joint7'],
        'right': ['right_arm_joint1', 'right_arm_joint2', 'right_arm_joint3', 'right_arm_joint4',
                  'right_arm_joint5', 'right_arm_joint6', 'right_arm_joint7'],
    }

    def __init__(self, qmin=None, qmax=None):
        """qmin/qmax 可覆盖单个列的位置限位，用于构造越限与肘部用例。"""
        names = [f'j{col}' for col in range(3, 21)]
        names[0:4] = self.TRUNK
        names[4:11] = self.ARMS['left']
        names[11:18] = self.ARMS['right']
        self.col_index = {name: col for col, name in zip(range(3, 21), names)}
        self.joints = {name: _StubJoint() for name in self.col_index}
        self.trunk_cols = [3, 4, 5, 6]
        self.arm_cols = {'left': list(range(7, 14)), 'right': list(range(14, 21))}
        self.qmin = -np.ones(21) if qmin is None else np.asarray(qmin, dtype=float)
        self.qmax = np.ones(21) if qmax is None else np.asarray(qmax, dtype=float)

    def compute_end_effector_poses_world(self, base, q):
        """双手各有非零平移，使 et 落在增益远段且 k 不被上限截断。"""
        return {'left': translation_pose(0.20, -0.10, 0.05),
                'right': translation_pose(-0.15, 0.05, 0.10)}

    def compute_end_effector_jacobians(self, base, q):
        """两手雅可比取不同数值，便于发现行/列错位。"""
        return {'left': np.linspace(0.01, 1.26, 126).reshape(6, 21),
                'right': np.linspace(-0.5, 0.5, 126).reshape(6, 21)}

    def joint_limits(self):
        return self.qmin, self.qmax, np.ones(21)


class PinkT11StrategyTests(unittest.TestCase):
    """从 Pink T11 吸收的四项策略：分层阻尼、越限回拉、肘部余量、姿态回归。"""

    def setUp(self):
        self.model = _StepTwoStubModel()
        self.base = np.eye(4)
        self.q = np.zeros(21)
        self.goals = {'left': np.eye(4), 'right': np.eye(4)}

    def _problem(self, cfg, model=None, **kwargs):
        """用给定配置组装问题；可换模型与额外关键字参数。"""
        return new.build_whole_body_velocity_problem(
            model or self.model, cfg, self.base, self.q, self.goals, **kwargs)

    def test_layered_weights_are_written_into_diagonal(self):
        """分层权重逐列写入对角，默认配置与第一代公式逐位一致。

        过程: 同时给出底盘/躯干/偏航/大臂/手腕权重与显式 base_weight_cap，按列段手算期望值。
        输出: diag 前 21 列与手算一致；默认配置等于“全 y_weight + 底盘乘子”的旧公式。
        失败行为: 任一层级错位或被静默忽略时断言失败。
        """
        cfg = new.WholeBodyQpConfig(
            base_xy_weight=0.02, waist_weight=0.10, trunk_yaw_weight=0.015,
            arm_proximal_weight=0.08, arm_wrist_weight=0.002, base_weight_cap=40.0)
        problem = self._problem(cfg)
        k = problem['k']
        expected = np.r_[np.full(21, 0.01), np.full(12, k)]
        expected[:3] = 0.02
        expected[3:7] = 0.10
        expected[6] = 0.015
        expected[7:11] = 0.08
        expected[11:14] = 0.002
        expected[14:18] = 0.08
        expected[18:21] = 0.002
        expected[:3] *= min(k, 40.0)
        expected[2] *= cfg.yaw_extra_weight
        np.testing.assert_allclose(problem['diag'], expected, atol=1e-15)
        legacy = self._problem(new.WholeBodyQpConfig())
        k_legacy = legacy['k']
        baseline = np.r_[np.full(21, 0.01), np.full(12, k_legacy)]
        baseline[:3] *= min(k_legacy, 1000.0)
        baseline[2] *= 200.0
        np.testing.assert_array_equal(legacy['diag'], baseline)

    @unittest.skipUnless(OSQP_AVAILABLE, '未安装 osqp（本机离线环境缺求解器）')
    def test_inward_recovery_keeps_violated_limit_feasible(self):
        """越限后 inward 把该侧速度边界压到 0，阻尼行上界非负，u=0 恒可行。

        过程: 构造 q[10]=0 而位置下限 qmin[10]=0.10 的越限状态，分别用 strict 与 inward 组装并求解。
        输出: strict 在该轴上给出 vlo>vhi 的不可行区间；inward 把越界那一侧（下限）速度边界压到 0，
          保留未被越过的上限，且全部阻尼行上界 ≥0，OSQP 求得 SOLVED 且 u[10] ≥ 0（只允许朝内恢复）。
        失败行为: 任一断言失败即说明回拉策略未生效或引入了负上界。
        """
        qmin = -np.ones(21)
        qmin[10] = 0.10
        model = _StepTwoStubModel(qmin=qmin)
        strict = self._problem(new.WholeBodyQpConfig(), model=model)
        self.assertGreater(strict['velocity_lo'][10], strict['velocity_hi'][10])
        inward_cfg = new.WholeBodyQpConfig(limit_recovery='inward')
        problem = self._problem(inward_cfg, model=model)
        self.assertEqual(float(problem['velocity_lo'][10]), 0.0)
        self.assertEqual(float(problem['velocity_hi'][10]), 0.3)
        damper = np.isneginf(problem['lo'])
        self.assertTrue(damper.any())
        self.assertTrue(np.all(problem['hi'][damper] >= 0.0))
        solved = new.solve_velocity_qp(problem, inward_cfg, backend=new.shared_osqp_backend)
        self.assertEqual(solved['status'], 'SOLVED')
        self.assertGreaterEqual(float(solved['u'][10]), 0.0)
        with self.assertRaises(ValueError):
            self._problem(new.WholeBodyQpConfig(limit_recovery='bounce'))

    @unittest.skipUnless(OSQP_AVAILABLE, '未安装 osqp（本机离线环境缺求解器）')
    def test_elbow_min_bend_prevents_extension(self):
        """肘部余量把该轴上限收窄到 -elbow_min_bend_rad，并以 -cap 兜底保持可行。

        过程: 初始构型 q=0（手臂伸直），elbow_min_bend_rad=0.10，分别关闭/开启该机制组装并求解。
        输出: 关闭时该轴上限为 +cap；开启时上限为 -cap、仍可求解且 u 取最大弯曲速度。
        失败行为: 上限未收窄或求解不可行时断言失败。
        """
        col = self.model.col_index['left_arm_joint4']
        free = self._problem(new.WholeBodyQpConfig())
        self.assertAlmostEqual(float(free['velocity_hi'][col]), 0.30)
        cfg = new.WholeBodyQpConfig(elbow_min_bend_rad=0.10)
        problem = self._problem(cfg)
        self.assertAlmostEqual(float(problem['velocity_hi'][col]), -0.30)
        solved = new.solve_velocity_qp(problem, cfg, backend=new.shared_osqp_backend)
        self.assertEqual(solved['status'], 'SOLVED')
        self.assertAlmostEqual(float(solved['u'][col]), -0.30, places=6)

    def test_posture_reference_adds_soft_regression_only_when_enabled(self):
        """姿态参考只在成本非零时生效，且只作用于躯干与双臂列。

        过程: 参考构型全取 0.2，分别用成本全 0 与 0.004/0.002 两种配置组装。
        输出: 成本全 0 时与传 None 逐位相同；开启后 diag 加上对应成本、c 减去 w*v_post，底盘三列不变。
        失败行为: 增量位置或符号错误时断言失败。
        """
        reference = np.full(21, 0.2)
        base_cfg = new.WholeBodyQpConfig()
        plain = self._problem(base_cfg)
        zero_cost = self._problem(base_cfg, posture_reference=reference)
        np.testing.assert_array_equal(zero_cost['diag'], plain['diag'])
        np.testing.assert_array_equal(zero_cost['c'], plain['c'])
        cfg = new.WholeBodyQpConfig(trunk_posture_cost=0.004, arm_posture_cost=0.002,
                                    posture_gain=0.4)
        posed = self._problem(cfg, posture_reference=reference)
        target = (cfg.posture_gain / cfg.dt) * 0.2
        delta_diag = posed['diag'][:21] - plain['diag'][:21]
        delta_c = posed['c'][:21] - plain['c'][:21]
        self.assertTrue(np.allclose(delta_diag[3:7], 0.004))
        self.assertTrue(np.allclose(delta_diag[7:21], 0.002))
        self.assertTrue(np.allclose(delta_diag[:3], 0.0))
        self.assertTrue(np.allclose(delta_c[3:7], -0.004 * target))
        self.assertTrue(np.allclose(delta_c[7:21], -0.002 * target))
        self.assertTrue(np.allclose(delta_c[:3], 0.0))
        with self.assertRaises(ValueError):
            self._problem(cfg, posture_reference=np.zeros(20))

    @unittest.skipUnless(OSQP_AVAILABLE, '未安装 osqp（本机离线环境缺求解器）')
    def test_chest_pitch_bounds_enforce_inward_safe_linear_row(self):
        """胸俯仰角约束仅在显式配置时追加 1 行线性不等式，并在 inward 模式下保持 u=0 恒可行。

        过程: 分别验证默认关闭（不加行）、正常区间、已越界后仰（q 对应 -0.4 rad）与非法配置。
        输出: 正常区间给出双边速度界；越界后仰时 inward 下界钳为 0、禁止继续后仰且 u=0 可行；min>max 抛 ValueError。
        失败行为: 行数、符号或可行性不符时断言失败。
        """
        plain = self._problem(new.WholeBodyQpConfig())
        cfg = new.WholeBodyQpConfig(
            limit_recovery='inward',
            chest_pitch_min_rad=-0.035,
            chest_pitch_max_rad=0.35,
            chest_pitch_gain=0.5,
        )
        # 正常微前倾 pitch = 0.45 - 0.40 - (-0.08) = +0.13 rad（同构型对照不带胸俯仰角约束行数）
        q_ok = np.zeros(21)
        q_ok[3:6] = [0.45, -0.40, -0.08]
        plain_ok = new.build_whole_body_velocity_problem(
            self.model, new.WholeBodyQpConfig(), self.base, q_ok, self.goals)
        p_ok = new.build_whole_body_velocity_problem(self.model, cfg, self.base, q_ok, self.goals)
        self.assertEqual(p_ok['A'].shape[0], plain_ok['A'].shape[0] + 1)
        np.testing.assert_allclose(p_ok['A'][-1, 3:7], [1.0, 1.0, -1.0, 0.0])
        self.assertLess(float(p_ok['lo'][-1]), 0.0)
        self.assertGreater(float(p_ok['hi'][-1]), 0.0)

        # 已严重后仰 pitch = 0.1 - 0.3 - 0.2 = -0.4 rad (< -0.035)：inward 下界钳至 0.0，禁继续后仰
        q_back = np.zeros(21)
        q_back[3:6] = [0.1, -0.3, 0.2]
        p_back = new.build_whole_body_velocity_problem(self.model, cfg, self.base, q_back, self.goals)
        self.assertEqual(float(p_back['lo'][-1]), 0.0)
        self.assertGreater(float(p_back['hi'][-1]), 0.0)
        solved = new.solve_velocity_qp(p_back, cfg, backend=new.shared_osqp_backend)
        self.assertEqual(solved['status'], 'SOLVED')
        self.assertGreaterEqual(float(solved['u'][3] + solved['u'][4] - solved['u'][5]), -1e-6)

        with self.assertRaises(ValueError):
            self._problem(new.WholeBodyQpConfig(chest_pitch_min_rad=0.4, chest_pitch_max_rad=0.1))
        with self.assertRaises(ValueError):
            self._problem(new.WholeBodyQpConfig(chest_pitch_gain=0.0))


if __name__ == "__main__":
    unittest.main()
