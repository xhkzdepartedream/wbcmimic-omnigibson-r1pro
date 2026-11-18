"""OmniGibson 会话契约的离线测试：导入不加载仿真、句柄容器与参数校验。

本测试不创建 OmniGibson 环境，也不启动 Isaac Sim；验证 ``wbog.sim.*`` 导入不触发
omnigibson/torch 加载，并覆盖会话生命周期函数在纯 Python 假对象下的参数行为。
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest


class OmniGibsonSessionContractTest(unittest.TestCase):
    """会话生命周期与轻量导入的契约测试集合。"""

    def test_import_does_not_load_omnigibson_or_torch(self):
        """导入 wbog.sim.* 后 sys.modules 里不应出现 omnigibson 与 torch。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        code = textwrap.dedent("""
            import sys
            import wbog.sim
            import wbog.sim.omnigibson_session
            import wbog.sim.r1pro_robot_runtime
            import wbog.sim.omnigibson_scene_access
            import wbog.sim.behavior_scene_restore
            import wbog.sim.r1pro_check_environments
            import wbog.sim.initial_state_updates
            bad = [name for name in sys.modules if name == 'omnigibson' or name.startswith('omnigibson.')
                   or name == 'torch' or name.startswith('torch.')]
            assert not bad, bad
            print('IMPORT_OK')
        """)
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("IMPORT_OK", result.stdout)

    def test_step_environment_action_rejects_nonpositive_steps(self):
        """非正的步数应被拒绝，不进入环境.step。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        from wbog.sim.omnigibson_session import step_environment_action

        class Session:
            torch = None

        with self.assertRaises(ValueError):
            step_environment_action(Session(), [0.0], 0)

    def test_session_handle_container(self):
        """SimulationSession 只是句柄容器，构造不创建资源。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        from wbog.sim.omnigibson_session import SimulationSession

        session = SimulationSession(og="og", env="env", robot="robot", torch="torch", config={})
        self.assertEqual(session.robot, "robot")
        self.assertEqual(session.config, {})


if __name__ == "__main__":
    unittest.main()
