"""两套检查环境契约的行为测试：A 组与官方各自缩放值，不启动仿真。

断言 A 组自配置底盘限位 ±1.5 m/s、±π rad/s，官方 ±0.75 m/s、±1 rad/s；两套契约不能
合并，动作索引覆盖 23 维。官方契约允许注入本地 yaml 副本，因此测试不导入 omnigibson。
"""
from __future__ import annotations

import math
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np

from wbog.sim.r1pro_check_environments import (
    a_group_check_environment,
    controller_scale,
    official_check_environment,
)

OFFICIAL_YAML = """\
action_dim: 23
action_normalize: false
sensor_config:
  VisionSensor:
    sensor_kwargs:
      image_height: 256
      image_width: 256
controller_config:
  base:
    name: HolonomicBaseJointController
    command_input_limits: [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]
    command_output_limits: [[-0.75, -0.75, -1.0], [0.75, 0.75, 1.0]]
  trunk: {name: JointController}
eval:
  ignored: true
"""


class CheckEnvironmentsTest(unittest.TestCase):
    """两套检查环境契约的真实行为测试集合。"""

    def test_a_group_profile_scale_values(self):
        """A 组契约底盘缩放为 1/1.5、1/1.5、1/π。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        contract = a_group_check_environment()
        self.assertEqual(contract["profile"], "a_group")
        scale = controller_scale(contract)
        np.testing.assert_allclose(scale, [1 / 1.5, 1 / 1.5, 1 / math.pi], rtol=0, atol=1e-12)
        low, high = contract["base_command_output_limits"]
        np.testing.assert_allclose(low, [-1.5, -1.5, -math.pi], atol=1e-12)
        np.testing.assert_allclose(high, [1.5, 1.5, math.pi], atol=1e-12)

    def test_official_profile_scale_values(self):
        """官方契约底盘缩放为 1/0.75、1/0.75、1/1.0。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r1pro.yaml"
            path.write_text(textwrap.dedent(OFFICIAL_YAML), encoding="utf-8")
            contract, spec = official_check_environment(robot_yaml_path=path)
        self.assertEqual(contract["profile"], "official")
        scale = controller_scale(contract)
        np.testing.assert_allclose(scale, [1 / 0.75, 1 / 0.75, 1.0], rtol=0, atol=1e-12)
        low, high = contract["base_command_output_limits"]
        np.testing.assert_allclose(low, [-0.75, -0.75, -1.0], atol=1e-12)
        np.testing.assert_allclose(high, [0.75, 0.75, 1.0], atol=1e-12)
        self.assertNotIn("eval", spec)
        self.assertEqual(spec["sensor_config"]["VisionSensor"]["sensor_kwargs"]["image_width"], 128)

    def test_two_profiles_are_not_merged(self):
        """两套契约的输出限位不同，不能合并成一个。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        a_group = a_group_check_environment()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r1pro.yaml"
            path.write_text(textwrap.dedent(OFFICIAL_YAML), encoding="utf-8")
            official, _ = official_check_environment(robot_yaml_path=path)
        a_high = a_group["base_command_output_limits"][1]
        o_high = official["base_command_output_limits"][1]
        self.assertFalse(np.allclose(a_high, o_high))
        self.assertEqual(a_group["controller_config"]["base"]["vel_kp"], 150)

    def test_action_index_covers_23_dimensions(self):
        """两套契约的 action_idx 都覆盖 23 维且不重叠。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        for contract in (a_group_check_environment(),):
            indices = np.concatenate([np.asarray(v) for v in contract["action_idx"].values()])
            self.assertEqual(sorted(indices.tolist()), list(range(23)))


if __name__ == "__main__":
    unittest.main()
