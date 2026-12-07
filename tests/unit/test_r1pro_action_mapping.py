"""动作映射纯函数与 QP 状态解码的等价测试。

用 YAML 官方动作契约（23 维、6 组 action_idx、底盘 ±0.75/±1 输出限位与 ±1 输入限位）
复现旧 action 的映射公式，逐元素比较新纯映射函数，验证 23 维布局、底盘缩放、
q+u*dt 关节积分、idle 覆盖与夹爪写入；并用 PnP 实际 23 维布局验证
``q21_from_action`` / ``command_eef_targets`` 的索引读取、底盘置零与透传。
不创建仿真环境。
"""
import unittest

import numpy as np

from wbog.runtime.robots.r1pro_action_mapping import map_body_velocity_to_environment_action
from wbog.runtime.robots.r1pro_state import command_eef_targets, q21_from_action


def make_contract():
    """构造与官方 r1pro.yaml 一致的 23 维动作契约。
    输出: 返回 dict，含 base/trunk/arm_left/arm_right/gripper_left/gripper_right 的 action_idx 与底盘输入输出限位。
    失败行为: 本函数不抛异常。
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
    输出: 返回 23 维动作数组。
    失败行为: 输入形状不符时按 NumPy 广播规则抛异常。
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
        输出: 设置 self 上的 state_q18/u/dt/contract。
        失败行为: 本方法不抛异常。
        """
        rng = np.random.default_rng(7)
        self.state_q18 = rng.normal(size=18)
        self.u = np.r_[rng.uniform(-.75, .75, 2), rng.uniform(-1., 1., 1), rng.normal(size=18)]
        self.u = np.clip(self.u, [-.75, -.75, -1.] + [-3.] * 18, [.75, .75, 1.] + [3.] * 18)
        self.dt = 1 / 30
        self.contract = make_contract()

    def test_mapping_matches_old_formula(self):
        """21 维速度到 23 维动作逐元素一致。
        输出: 断言新映射与旧公式差为 0（atol=1e-12），且形状为 (23,)。
        失败行为: 底盘缩放或关节积分改变时断言失败。
        """
        expected = old_action(self.state_q18, self.u, self.dt, self.contract)
        actual = map_body_velocity_to_environment_action(
            self.state_q18, self.u, self.contract, self.dt, {})
        self.assertEqual(actual.shape, (23,))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    def test_state_object_and_21dim_fallback(self):
        """RobotState 风格对象与 21 维数组兜底产生相同动作。
        输入: 构造带 controlled_joint_positions 属性的简单对象，以及前 3 维非零的 21 维数组。
        输出: 断言两种 state 输入的映射结果与显式 18 维一致。
        失败行为: 21 维兜底误取前三维时断言失败。
        """
        class FakeState:
            """仅提供受控关节位置的假状态对象。"""
            def __init__(self, q):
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
        输出: 断言新映射与旧公式逐元素一致，且夹爪通道写入指令值。
        失败行为: idle 覆盖手臂或夹爪缺省值改变时断言失败。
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
        输入: 构造满速底盘速度与形状错误的输入。
        输出: 断言满速底盘动作饱和到输入限位；非法输入抛 ValueError。
        失败行为: 缩放分母或限位校验改变时断言失败。
        """
        u = np.zeros(21)
        u[:3] = [.75, -.75, 1.]
        a = map_body_velocity_to_environment_action(
            self.state_q18, u, self.contract, self.dt, {})
        np.testing.assert_allclose(a[:3], [1., -1., 1.], rtol=0, atol=1e-12)
        with self.assertRaises(ValueError):
            map_body_velocity_to_environment_action(
                self.state_q18, np.zeros(20), self.contract, self.dt, {})


class NoneLimitPassThroughTests(unittest.TestCase):
    """底盘 command_input/output_limits=None（OmniGibson 不裁剪语义）的直传与显式拒绝。"""

    def setUp(self):
        """准备一个有 None 底盘限位的契约与 21 维速度。
        输出: 设置 self.state_q18/u/dt/contract。
        失败行为: 本方法不抛异常。
        """
        rng = np.random.default_rng(19)
        self.state_q18 = rng.normal(size=18)
        self.u = np.r_[rng.uniform(-2., 2., 3), rng.normal(size=18)]
        self.dt = 1 / 30
        self.contract = make_contract()
        self.contract["base_command_input_limits"] = None
        self.contract["base_command_output_limits"] = None

    def test_none_limits_pass_through_physical_speed(self):
        """None 限位时底盘三轴直传物理速度（可超 ±1），无 NaN、不套归一化检查。
        输出: 断言 action[0:3] == u[:3] 且全数组有限。
        失败行为: 直传被归一化或 NaN 污染时断言失败。
        """
        actual = map_body_velocity_to_environment_action(
            self.state_q18, self.u, self.contract, self.dt, {})
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(actual[:3], self.u[:3], rtol=0, atol=1e-12)
        # 速度含 |u|>1，若仍走旧 >1 归一化范围检查会被拒；此处应放行。
        self.assertGreater(np.abs(self.u[:3]).max(), 1.0)

    def test_non_finite_limits_rejected_explicitly(self):
        """限位数组含 NaN 时显式抛 ValueError，杜绝静默变 nan 后放行。
        输出: 断言抛 ValueError。
        失败行为: 非有限限位未校验、导致 NaN 动作时断言失败。
        """
        contract = make_contract()
        contract["base_command_input_limits"] = (
            np.array([np.nan, -1., -1.]), np.array([1., 1., 1.]))
        with self.assertRaises(ValueError) as ctx:
            map_body_velocity_to_environment_action(
                self.state_q18, self.u, contract, self.dt, {})
        self.assertIn("non-finite", str(ctx.exception))

    def test_controller_contract_keeps_none_and_limits_for_raises(self):
        """假 runtime 的 base.in_limits=None 时契约保留 None 且 limits_for 显式抛错。
        输出: 断言契约两限位均为 None、limits_for('base') 抛 NotImplementedError。
        失败行为: None 被转成 nan 数组或 limits_for 静默返回时断言失败。
        """
        from wbog.runtime.sim.r1pro_robot_runtime import R1ProRobotRuntime

        runtime = R1ProRobotRuntime.__new__(R1ProRobotRuntime)
        runtime.robot_spec = None

        class FakeRobot:
            """提供 controller_action_idx 的假机器人。"""
            controller_action_idx = {
                "base": [0, 1, 2],
                "gripper_left": [14], "gripper_right": [22],
            }

        runtime.robot = FakeRobot()
        runtime.ctrl = {
            "base": {"in_limits": None, "out_limits": (None, None),
                      "dof_idx": [0, 1, 2]},
        }
        contract = runtime.controller_contract
        self.assertIsNone(contract["base_command_input_limits"])
        self.assertIsNone(contract["base_command_output_limits"])
        with self.assertRaises(NotImplementedError):
            runtime.limits_for("base")

    def test_missing_controller_action_idx_raises_instead_of_dof_fallback(self):
        """机器人未声明 controller_action_idx 时不再拿 dof_idx 冒充动作下标。
        输出: 断言抛 RuntimeError，且错误信息点名 dof_idx 是关节位置下标。
        失败行为: 静默回退到 dof_idx 时断言失败。
        """
        from wbog.runtime.sim.r1pro_robot_runtime import R1ProRobotRuntime

        runtime = R1ProRobotRuntime.__new__(R1ProRobotRuntime)
        runtime.robot_spec = None

        class FakeRobotWithoutIndex:
            """只提供 ctrl 表、不声明动作下标的假机器人。"""

        runtime.robot = FakeRobotWithoutIndex()
        runtime.ctrl = {
            "base": {"in_limits": None, "out_limits": (None, None), "dof_idx": [0, 1, 2]},
            "gripper_right": {"dof_idx": [24]},
        }
        with self.assertRaises(RuntimeError) as ctx:
            _ = runtime.controller_contract
        self.assertIn("controller_action_idx", str(ctx.exception))
        self.assertIn("dof_idx", str(ctx.exception))


def pnp_contract():
    """返回 PnP 实际 23 维动作布局的控制器契约。"""
    return {
        "action_idx": {
            "base": np.array([0, 1, 2]),
            "trunk": np.array([3, 4, 5, 6]),
            "arm_left": np.array([7, 8, 9, 10, 11, 12, 13]),
            "gripper_left": np.array([14]),
            "arm_right": np.array([15, 16, 17, 18, 19, 20, 21]),
            "gripper_right": np.array([22]),
        },
        "base_command_output_limits": (np.array([-1.5, -1.5, -3.14]),
                                       np.array([1.5, 1.5, 3.14])),
        "base_command_input_limits": (np.array([-1., -1., -1.]), np.array([1., 1., 1.])),
    }


class FakeRuntime:
    """只暴露 q21 与末端解码需要的契约和运动学模型。"""

    def __init__(self):
        self.controller_contract = pnp_contract()
        self.kinematic_model = self

    def compute_end_effector_poses_world(self, base, q21):
        """返回收到的根位姿与 q21，供测试断言透传。"""
        return {"base": np.asarray(base), "q21": np.asarray(q21)}


class R1ProStateTests(unittest.TestCase):
    """动作解码的布局与输入校验。"""

    def test_q21_reads_trunk_and_both_arms(self):
        """躯干/左臂/右臂必须按契约索引进入 3:7/7:14/14:21，夹爪与底盘不得混入。"""
        action = np.arange(23, dtype=float)
        q21 = q21_from_action(action, FakeRuntime())
        np.testing.assert_array_equal(q21[:3], 0.)
        np.testing.assert_array_equal(q21[3:7], action[3:7])
        np.testing.assert_array_equal(q21[7:14], action[7:14])
        np.testing.assert_array_equal(q21[14:21], action[15:22])

    def test_q21_rejects_wrong_group_size(self):
        """控制器组长度不是 4/7/7 时必须报错，不能静默越界或广播。"""
        runtime = FakeRuntime()
        runtime.controller_contract["action_idx"]["trunk"] = np.array([3, 4, 5])
        with self.assertRaises(ValueError):
            q21_from_action(np.zeros(23), runtime)

    def test_command_eef_targets_passes_base_and_q21(self):
        """末端解码必须使用调用方给出的根位姿与同一动作的关节命令。"""
        action = np.arange(23, dtype=float)
        base = np.eye(4)
        out = command_eef_targets(action, FakeRuntime(), base)
        np.testing.assert_array_equal(out["base"], base)
        np.testing.assert_array_equal(out["q21"][3:7], action[3:7])


if __name__ == "__main__":
    unittest.main()
