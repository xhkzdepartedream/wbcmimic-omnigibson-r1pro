"""动作映射纯函数对旧 OfficialSim.action 公式的等价测试。

用 YAML 官方动作契约（23 维、6 组 action_idx、底盘 ±0.75/±1 输出限位与 ±1 输入限位）
复现旧 action 的映射公式，逐元素比较新纯映射函数，验证 23 维布局、底盘缩放、
q+u*dt 关节积分、idle 覆盖与夹爪写入。不创建仿真环境。
"""
import unittest

import numpy as np

from wbog.robots.r1pro_action_mapping import map_body_velocity_to_environment_action


def make_contract():
    """构造与官方 r1pro.yaml 一致的 23 维动作契约。
    输入:
      · 无外部输入。
    输出:
      · 返回 dict，含 base/trunk/arm_left/arm_right/gripper_left/gripper_right 的 action_idx 与底盘输入输出限位。
    失败行为:
      · 本函数不抛异常。
    """
    return {
        "action_idx": {
            "base": np.array([0, 1, 2]),
            "trunk": np.array([3, 4, 5, 6]),
            "arm_left": np.array([7, 8, 9, 10, 11, 12, 13]),
            "arm_right": np.array([14, 15, 16, 17, 18, 19, 20]),
            "gripper_left": np.array([21]),
            "gripper_right": np.array([22]),
        },
        "base_command_output_limits": (np.array([-.75, -.75, -1.]), np.array([.75, .75, 1.])),
        "base_command_input_limits": (np.array([-1., -1., -1.]), np.array([1., 1., 1.])),
    }


def old_action(state_q18, u, dt, contract, grippers=None, idle=None):
    """按旧 OfficialSim.action 逐字复现动作映射，作为对照真值。
    输入:
      · state_q18: 18 维受控关节位置；u: 21 维速度；dt: 控制周期；contract: make_contract 的契约。
      · grippers: 可选夹爪指令；idle: 可选 idle 手臂覆盖。
    输出:
      · 返回 23 维动作数组。
    失败行为:
      · 输入形状不符时按 NumPy 广播规则抛异常。
    """
    u = np.asarray(u, dtype=float)
    a = np.zeros(23)
    idx = contract["action_idx"]
    low, high = contract["base_command_output_limits"]
    il, ih = contract["base_command_input_limits"]
    a[idx["base"]] = il + (u[:3] - low) * (ih - il) / (high - low)
    target = state_q18 + u[3:] * dt
    a[idx["trunk"]] = target[:4]
    a[idx["arm_left"]] = target[4:11]
    a[idx["arm_right"]] = target[11:18]
    if idle:
        for arm, values in idle.items():
            a[idx["arm_" + arm]] = values
    for arm in ("left", "right"):
        a[idx["gripper_" + arm]] = (grippers or {}).get(arm, 1.)
    return a


class ActionMappingTests(unittest.TestCase):
    """新映射函数逐元素对照旧公式。"""

    def setUp(self):
        """准备确定性状态、速度与契约。
        输入:
          · 无外部输入。
        输出:
          · 设置 self 上的 state_q18/u/dt/contract。
        失败行为:
          · 本方法不抛异常。
        """
        rng = np.random.default_rng(7)
        self.state_q18 = rng.normal(size=18)
        self.u = np.r_[rng.uniform(-.75, .75, 2), rng.uniform(-1., 1., 1), rng.normal(size=18)]
        self.u = np.clip(self.u, [-.75, -.75, -1.] + [-3.] * 18, [.75, .75, 1.] + [3.] * 18)
        self.dt = 1 / 30
        self.contract = make_contract()

    def test_mapping_matches_old_formula(self):
        """21 维速度到 23 维动作逐元素一致。
        输入:
          · 无外部输入，使用 setUp 的确定性输入。
        输出:
          · 断言新映射与旧公式差为 0（atol=1e-12），且形状为 (23,)。
        失败行为:
          · 底盘缩放或关节积分改变时断言失败。
        """
        expected = old_action(self.state_q18, self.u, self.dt, self.contract)
        actual = map_body_velocity_to_environment_action(
            self.state_q18, self.u, self.contract, self.dt, {})
        self.assertEqual(actual.shape, (23,))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    def test_state_object_and_21dim_fallback(self):
        """RobotState 风格对象与 21 维数组兜底产生相同动作。
        输入:
          · 构造带 controlled_joint_positions 属性的简单对象，以及前 3 维非零的 21 维数组。
        输出:
          · 断言两种 state 输入的映射结果与显式 18 维一致。
        失败行为:
          · 21 维兜底误取前三维时断言失败。
        """
        class FakeState:
            """仅提供受控关节位置的假状态对象。"""
            def __init__(self, q):
                """保存受控关节位置。
                输入:
                  · q: 18 维受控关节位置。
                输出:
                  · 无返回值。
                失败行为:
                  · 本方法不抛异常。
                """
                self.controlled_joint_positions = q

        q21 = np.r_[np.array([9., 9., 9.]), self.state_q18]
        a_obj = map_body_velocity_to_environment_action(
            FakeState(self.state_q18), self.u, self.contract, self.dt, {})
        a_21 = map_body_velocity_to_environment_action(
            q21, self.u, self.contract, self.dt, {})
        a_18 = map_body_velocity_to_environment_action(
            self.state_q18, self.u, self.contract, self.dt, {})
        np.testing.assert_allclose(a_obj, a_18, rtol=0, atol=1e-12)
        np.testing.assert_allclose(a_21, a_18, rtol=0, atol=1e-12)

    def test_idle_and_grippers(self):
        """idle 手臂覆盖与夹爪单独写入与旧公式一致。
        输入:
          · 无外部输入，构造 idle 与夹爪指令。
        输出:
          · 断言新映射与旧公式逐元素一致，且夹爪通道写入指令值。
        失败行为:
          · idle 覆盖手臂或夹爪缺省值改变时断言失败。
        """
        idle = {"right": np.arange(7, dtype=float) * .1}
        grips = {"left": 0., "right": 1.}
        expected = old_action(self.state_q18, self.u, self.dt, self.contract, grips, idle)
        actual = map_body_velocity_to_environment_action(
            self.state_q18, self.u, self.contract, self.dt, grips, idle)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual[[21, 22]], [0., 1.], rtol=0, atol=1e-12)

    def test_base_scaling_and_invalid_inputs(self):
        """底盘 ±0.75/±1 缩放正确；非法速度与超范围底盘指令被拒绝。
        输入:
          · 构造满速底盘速度与形状错误的输入。
        输出:
          · 断言满速底盘动作饱和到输入限位；非法输入抛 ValueError。
        失败行为:
          · 缩放分母或限位校验改变时断言失败。
        """
        u = np.zeros(21)
        u[:3] = [.75, -.75, 1.]
        a = map_body_velocity_to_environment_action(
            self.state_q18, u, self.contract, self.dt, {})
        np.testing.assert_allclose(a[:3], [1., -1., 1.], rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            map_body_velocity_to_environment_action(
                self.state_q18, np.zeros(20), self.contract, self.dt, {})


if __name__ == "__main__":
    unittest.main()
