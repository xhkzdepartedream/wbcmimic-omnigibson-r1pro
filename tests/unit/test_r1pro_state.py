"""动作到 QP 状态/末端目标的纯函数测试。

用与 PnP 实际控制器契约一致的 23 维布局，验证动作组索引读取、底盘置零与
世界末端解码的透传；不创建仿真环境。
"""
import unittest

import numpy as np

from wbog.runtime.robots.r1pro_state import command_eef_targets, q21_from_action


def contract():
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
        self.controller_contract = contract()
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
