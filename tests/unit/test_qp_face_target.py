"""底盘世界系朝向点（base_face_target_world）的离线单测。

覆盖默认 ``None`` 与旧逻辑逐位一致、指向方向与 yaw 代价符号、底盘位姿变换与平移不变性、
双手共享同一朝向误差、problem 回填与非法输入的四条路径。全部用例只依赖 NumPy 替身模型。
"""
from __future__ import annotations

import unittest

import numpy as np

try:
    from wbog.core.control import whole_body_velocity_qp as qp
except ModuleNotFoundError as exc:  # 组装层经 qp_backends 依赖求解器 osqp
    if exc.name != "osqp":
        raise
    qp = None

#: osqp 缺失时本文件只做导入保护，用例标记为跳过（远端 .deps 环境可全量跑）。
OSQP_AVAILABLE = qp is not None


class _StubJoint:
    type = "revolute"
    velocity = 1.0


class _StubModel:
    """满足 builder 契约的最小替身：末端位姿固定为单位矩阵、零雅可比。"""

    def __init__(self):
        self.col_index = {f"j{i}": i for i in range(3, 21)}
        self.joints = {name: _StubJoint() for name in self.col_index}
        self.trunk_cols = [3, 4, 5, 6]
        self.arm_cols = {"left": list(range(7, 14)), "right": list(range(14, 21))}

    def compute_end_effector_poses_world(self, base, q):
        return {"left": np.eye(4), "right": np.eye(4)}

    def compute_end_effector_jacobians(self, base, q):
        return {"left": np.zeros((6, 21)), "right": np.zeros((6, 21))}

    def joint_limits(self):
        return -np.ones(21), np.ones(21), np.ones(21)


def _yaw_base(angle_rad: float, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    """绕 z 轴旋转 ``angle_rad`` 并平移的底盘位姿。"""
    cos, sin = np.cos(angle_rad), np.sin(angle_rad)
    base = np.eye(4)
    base[:3, :3] = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    base[:3, 3] = np.asarray(translation, dtype=np.float64)
    return base


@unittest.skipUnless(OSQP_AVAILABLE, "缺少 osqp，无法导入速度 QP 组装层")
class FaceTargetCostTests(unittest.TestCase):
    """朝向点如何进入线性代价的 yaw 行。"""

    def setUp(self):
        self.model = _StubModel()
        self.cfg = qp.WholeBodyQpConfig()
        self.q = np.zeros(21)
        self.goals = {"right": np.eye(4)}

    def _problem(self, base, **kwargs):
        return qp.build_whole_body_velocity_problem(
            self.model, self.cfg, base, self.q, self.goals, **kwargs)

    def test_default_none_matches_legacy_bitwise(self):
        """不传朝向点与显式传 None 的代价、权重完全一致，且 problem 回填 None。"""
        implicit = self._problem(np.eye(4))
        explicit = self._problem(np.eye(4), base_face_target_world=None)
        np.testing.assert_array_equal(implicit["c"], explicit["c"])
        np.testing.assert_array_equal(implicit["diag"], explicit["diag"])
        np.testing.assert_array_equal(implicit["desired"], explicit["desired"])
        self.assertIsNone(implicit["face_target_world"])
        self.assertEqual(implicit["c"][2], 0.0)  # 旧逻辑下末端在原点，atan2(0,0)=0

    def test_target_ahead_gives_negative_yaw_cost(self):
        """目标在底盘正前方（+y）时 bearing=+90°，yaw 代价 = -base_face_gain * bearing。"""
        problem = self._problem(np.eye(4), base_face_target_world=[0.0, 2.0, 0.0])
        self.assertAlmostEqual(problem["c"][2], -self.cfg.base_face_gain * np.pi / 2, places=9)
        self.assertEqual(problem["face_target_world"], [0.0, 2.0, 0.0])

    def test_target_behind_flips_sign(self):
        """目标在正后方（-y）时 bearing 反号，yaw 代价随之反号。"""
        front = self._problem(np.eye(4), base_face_target_world=[0.0, 2.0, 0.0])
        back = self._problem(np.eye(4), base_face_target_world=[0.0, -2.0, 0.0])
        self.assertAlmostEqual(back["c"][2], -front["c"][2], places=9)

    def test_bearing_is_measured_in_base_frame(self):
        """底盘已转 +90° 时，世界系 +y 的目标落在底盘正前方，bearing 归零。"""
        base = _yaw_base(np.pi / 2)
        problem = self._problem(base, base_face_target_world=[0.0, 3.0, 0.0])
        self.assertAlmostEqual(problem["c"][2], 0.0, places=9)

    def test_translation_invariance(self):
        """只平移底盘不改变指向，代价与原点情形一致。"""
        near = self._problem(np.eye(4), base_face_target_world=[0.0, 2.0, 0.0])
        far = self._problem(_yaw_base(0.0, (5.0, 5.0, 0.0)),
                            base_face_target_world=[5.0, 7.0, 0.0])
        self.assertAlmostEqual(near["c"][2], far["c"][2], places=9)

    def test_two_hands_share_same_bearing(self):
        """双手同时跟踪时两处误差同源，均值等于单手 bearing。"""
        single = self._problem(np.eye(4), base_face_target_world=[0.0, 2.0, 0.0])
        both = qp.build_whole_body_velocity_problem(
            self.model, self.cfg, np.eye(4), self.q,
            {"left": np.eye(4), "right": np.eye(4)},
            base_face_target_world=[0.0, 2.0, 0.0])
        self.assertAlmostEqual(both["c"][2], single["c"][2], places=9)

    def test_only_yaw_row_changes(self):
        """给定朝向点只改 yaw 行，其余线性代价、权重与期望速度逐位不变。"""
        legacy = self._problem(np.eye(4))
        aimed = self._problem(np.eye(4), base_face_target_world=[1.0, 1.0, 0.0])
        np.testing.assert_array_equal(np.delete(legacy["c"], 2), np.delete(aimed["c"], 2))
        np.testing.assert_array_equal(legacy["diag"], aimed["diag"])
        np.testing.assert_array_equal(legacy["desired"], aimed["desired"])

    def test_two_dimensional_target_is_padded(self):
        """二维朝向点补 z=0，等价于显式三维输入。"""
        flat = self._problem(np.eye(4), base_face_target_world=[1.0, 0.0])
        full = self._problem(np.eye(4), base_face_target_world=[1.0, 0.0, 0.0])
        self.assertEqual(flat["face_target_world"], [1.0, 0.0, 0.0])
        self.assertAlmostEqual(flat["c"][2], full["c"][2], places=12)


@unittest.skipUnless(OSQP_AVAILABLE, "缺少 osqp，无法导入速度 QP 组装层")
class FaceTargetValidationTests(unittest.TestCase):
    """非法朝向点的失败路径。"""

    def setUp(self):
        self.model = _StubModel()
        self.cfg = qp.WholeBodyQpConfig()
        self.goals = {"right": np.eye(4)}

    def test_wrong_length_rejected(self):
        """长度不是 2/3 的朝向点直接报错，避免静默退化。"""
        with self.assertRaises(ValueError):
            qp.build_whole_body_velocity_problem(
                self.model, self.cfg, np.eye(4), np.zeros(21), self.goals,
                base_face_target_world=[1.0, 2.0, 3.0, 4.0])

    def test_non_finite_rejected(self):
        """含 NaN 的朝向点直接报错。"""
        with self.assertRaises(ValueError):
            qp._normalize_face_target([0.0, np.nan, 0.0])

    def test_solver_entry_returns_input_error(self):
        """顶层求解入口把非法朝向点折成 INPUT_ERROR，不向上抛异常。"""
        result = qp.solve_whole_body_velocity(
            self.model, self.cfg, np.eye(4), np.zeros(21), self.goals,
            base_face_target_world=[0.0])
        self.assertEqual(result["status"], "INPUT_ERROR")
        self.assertIsNone(result["u"])
        self.assertEqual(result["solver_calls"], 0)


if __name__ == "__main__":
    unittest.main()
