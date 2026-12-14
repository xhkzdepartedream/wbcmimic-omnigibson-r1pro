"""OmniGibson 会话契约的离线测试：导入不加载仿真、句柄容器与参数校验。

本测试不创建 OmniGibson 环境，也不启动 Isaac Sim；验证 ``wbog.runtime.sim.*`` 导入不触发
omnigibson/torch 加载，并覆盖会话生命周期函数在纯 Python 假对象下的参数行为。
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock


class OmniGibsonSessionContractTest(unittest.TestCase):
    """会话生命周期与轻量导入的契约测试集合。"""

    def test_import_does_not_load_omnigibson_or_torch(self):
        """导入 wbog.runtime.sim.* 后 sys.modules 里不应出现 omnigibson 与 torch。

        失败行为: 断言不成立时抛 AssertionError。
        """
        code = textwrap.dedent("""
            import sys
            import wbog.runtime.sim
            import wbog.runtime.sim.environment
            import wbog.runtime.sim.r1pro_robot_runtime
            import wbog.runtime.sim.scene_probe
            import wbog.runtime.sim.scene_probe
            import wbog.runtime.sim.trajectory_source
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

        失败行为: 断言不成立时抛 AssertionError。
        """
        from wbog.runtime.sim.environment import step_environment_action

        class Session:
            torch = None

        with self.assertRaises(ValueError):
            step_environment_action(Session(), [0.0], 0)

    def test_session_handle_container(self):
        """SimulationSession 只是句柄容器，构造不创建资源。

        失败行为: 断言不成立时抛 AssertionError。
        """
        from wbog.runtime.sim.environment import SimulationSession

        session = SimulationSession(og="og", env="env", robot="robot", torch="torch", config={})
        self.assertEqual(session.robot, "robot")
        self.assertEqual(session.config, {})

    def test_safe_shutdown_preserves_traceback_with_os_exit_zero(self):
        """shutdown 走 os._exit(0) 时仍须打印 traceback 并非零退出。

        失败行为: 断言不成立时抛 AssertionError。
        """
        code = textwrap.dedent("""
            import os
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path.cwd()))
            from wbog.runtime.sim.environment import safe_simulation_shutdown
            class Og:
                def shutdown(self):
                    os._exit(0)
            with safe_simulation_shutdown(Og()):
                raise RuntimeError('body_failure_marker')
        """)
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
            cwd=Path(__file__).resolve().parents[2],
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("body_failure_marker", result.stderr)
        self.assertIn("Traceback", result.stderr)

    def test_safe_shutdown_preserves_system_exit_zero(self):
        """SystemExit(0) 也算异常退出，不能被 shutdown 吞成成功。

        失败行为: 断言不成立时抛 AssertionError。
        """
        code = textwrap.dedent("""
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path.cwd()))
            from wbog.runtime.sim.environment import safe_simulation_shutdown
            class Og:
                def shutdown(self):
                    return None
            with safe_simulation_shutdown(Og()):
                sys.exit(0)
        """)
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
            cwd=Path(__file__).resolve().parents[2],
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SystemExit", result.stderr)

    def test_safe_shutdown_not_hijacked_by_c_exit_zero(self):
        """即使 shutdown 内部直接调 C 层 _exit(0)（复现 Isaac Sim Kit），异常路径仍必须非零退出。

        失败行为: 断言不成立时抛 AssertionError。
        """
        code = textwrap.dedent("""
            import ctypes
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path.cwd()))
            from wbog.runtime.sim.environment import safe_simulation_shutdown
            class Og:
                def shutdown(self):
                    ctypes.CDLL(None)._exit(0)
            with safe_simulation_shutdown(Og()):
                raise ValueError('body_value_marker')
        """)
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
            cwd=Path(__file__).resolve().parents[2],
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("body_value_marker", result.stderr)
        self.assertIn("Traceback", result.stderr)

    def test_close_simulation_session_preserves_shutdown_exit(self):
        """close_simulation_session 直接透传 shutdown 的退出语义。

        失败行为: 断言不成立时抛 AssertionError。
        """
        from wbog.runtime.sim.environment import (
            SimulationSession,
            close_simulation_session,
        )

        class Og:
            def shutdown(self):
                raise SystemExit(0)

        session = SimulationSession(Og(), None, None, None, {})
        with self.assertRaises(SystemExit) as raised:
            close_simulation_session(session)
        self.assertEqual(raised.exception.code, 0)

    def test_safe_shutdown_keeps_normal_zero_exit(self):
        """正常退出时 shutdown 的零退出不得被改写成失败。

        失败行为: 断言不成立时抛 AssertionError。
        """
        code = textwrap.dedent("""
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path.cwd()))
            from wbog.runtime.sim.environment import safe_simulation_shutdown
            class Og:
                def shutdown(self):
                    sys.exit(0)
            with safe_simulation_shutdown(Og()):
                pass
        """)
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
            cwd=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")

    def test_close_simulation_session_keeps_normal_zero_exit(self):
        """close_simulation_session 正常关闭时不得误杀后端零退出。

        失败行为: 断言不成立时抛 AssertionError。
        """
        code = textwrap.dedent("""
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path.cwd()))
            from wbog.runtime.sim.environment import (
                SimulationSession, close_simulation_session,
            )
            class Og:
                def shutdown(self):
                    sys.exit(0)
            close_simulation_session(SimulationSession(Og(), None, None, None, {}))
        """)
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
            cwd=Path(__file__).resolve().parents[2],
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")


class RenderFlushTest(unittest.TestCase):
    def test_flush_calls_render_passes_times(self):
        """默认冲两次渲染；计数可调且返回实际次数。"""
        from wbog.runtime.sim.environment import flush_render_pipeline

        calls: list[int] = []

        class _Sim:
            def render(self):
                calls.append(1)

        class _Og:
            sim = _Sim()

        self.assertEqual(flush_render_pipeline(_Og()), 2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(flush_render_pipeline(_Og(), passes=1), 1)
        self.assertEqual(len(calls), 3)

    def test_flush_noop_without_render(self):
        """后端没有 render 接口时不做任何事，也不报错（纯物理路径）。"""
        from wbog.runtime.sim.environment import flush_render_pipeline

        class _Og:
            sim = object()

        self.assertEqual(flush_render_pipeline(_Og()), 0)
        self.assertEqual(flush_render_pipeline(_Og(), passes=0), 0)
        self.assertEqual(flush_render_pipeline(object()), 0)

    def test_flush_propagates_render_failure(self):
        """render 自身报错时原样抛出，不静默跳过。"""
        from wbog.runtime.sim.environment import flush_render_pipeline

        class _Sim:
            def render(self):
                raise RuntimeError("render_failure_marker")

        class _Og:
            sim = _Sim()

        with self.assertRaises(RuntimeError):
            flush_render_pipeline(_Og())


if __name__ == "__main__":
    unittest.main()


class L3TaskSessionAssemblyTest(unittest.TestCase):
    """``open_l3_task_session`` 的离线装配契约：录制→配置→会话→运行时，异常也走安全关停。"""

    @staticmethod
    def _recording_scene():
        """构造一份最小可用的录制场景快照（不读 HDF5）。"""
        from wbog.runtime.sim.environment import L3RecordingScene

        return L3RecordingScene(
            recording_path="rec.h5", demo="demo_0", frames=3, action_dim=21, state_dim=100,
            state_size_values=(100,), scene_model="house", legacy_scene_file=None,
            robot_models=("r1pro",), scene_object_names=(), config_objects=(),
            scene={"objects": []}, config={"robots": []})

    def _dispatch(self, body, events):
        """装好假录制/假会话/假关停，只执行 ``body(events)`` 里的一段任务层代码。"""
        from wbog.runtime.sim import environment as envmod

        fake_og = types.SimpleNamespace(sim=mock.MagicMock())
        fake_env = object()
        fake_robot = types.SimpleNamespace(sensors=events.get("sensors", {}))
        fake_torch = object()
        events.update(fake_og=fake_og, fake_env=fake_env, runtimes=[])

        @contextmanager
        def fake_shutdown(og):
            events["shutdown_og"] = og
            try:
                yield
            finally:
                events["shutdown"] = True

        class FakeRuntime:
            def __init__(self, og, env, robot, torch) -> None:
                events["runtimes"].append(self)
                events["runtime_args"] = (og, env, robot, torch)

        def fake_read(path, demo="demo_0"):
            events["read"] = (path, demo)
            return self._recording_scene()

        def fake_config(scene, **kwargs):
            events["config_scene"] = scene
            events["config_kwargs"] = kwargs
            return {"robots": [{"type": "R1Pro"}]}

        def fake_create(config):
            events["session_config"] = config
            return envmod.SimulationSession(fake_og, fake_env, fake_robot, fake_torch, config)

        from wbog.runtime.sim import r1pro_robot_runtime as runtime_module

        with mock.patch.dict(sys.modules, {"omnigibson": fake_og}):
            with mock.patch.multiple(
                envmod,
                read_l3_recording_scene=mock.Mock(side_effect=fake_read),
                missing_object_classes=mock.Mock(
                    return_value={"mmb_sim.Dishwasher": "DatasetObject"}),
                build_l3_environment_config=mock.Mock(side_effect=fake_config),
                create_omnigibson_session=mock.Mock(side_effect=fake_create),
                safe_simulation_shutdown=mock.Mock(side_effect=fake_shutdown),
            ):
                with mock.patch.object(runtime_module, "R1ProRobotRuntime", FakeRuntime):
                    body(events)
        return events

    def test_assembles_session_and_shuts_down_on_exit(self):
        """正常退出：配置带相机列表、缺类换替身、运行时收到会话句柄，退出时才关停。"""
        from wbog.runtime.sim.environment import open_l3_task_session

        def body(events):
            with open_l3_task_session(
                "rec.h5", camera_specs=[{"name": "cam"}], demo="demo_1"
            ) as session:
                events["session"] = session
                events["shutdown_inside"] = events.get("shutdown", False)
            events["shutdown_after"] = events.get("shutdown", False)

        events = self._dispatch(body, {})
        session = events["session"]
        self.assertEqual(events["read"], ("rec.h5", "demo_1"))
        self.assertEqual(events["config_kwargs"]["camera_specs"], [{"name": "cam"}])
        self.assertTrue(events["config_kwargs"]["keep_scene_robots"])
        self.assertTrue(events["config_kwargs"]["substitute_missing_classes"])
        self.assertEqual(events["session_config"], {"robots": [{"type": "R1Pro"}]})
        self.assertEqual(session.missing_classes, {"mmb_sim.Dishwasher": "DatasetObject"})
        self.assertIs(session.og, events["fake_og"])
        self.assertIs(session.env, events["fake_env"])
        self.assertIs(session.runtime, events["runtimes"][0])
        self.assertEqual(events["runtime_args"][0], events["fake_og"])
        self.assertFalse(events["shutdown_inside"])
        self.assertTrue(events["shutdown_after"])
        self.assertIs(events["shutdown_og"], events["fake_og"])

    def test_fast_physics_skips_only_camera_free_steps(self):
        """无相机才停逐步渲染；机载和外置视角均保留刷新。"""
        from contextlib import ExitStack
        from wbog.runtime.sim.environment import open_l3_task_session

        macros = types.SimpleNamespace(gm=types.SimpleNamespace(RENDER_VIEWER_CAMERA=True))
        with mock.patch.dict(os.environ, {"WBOG_FAST_L3": "1"}), mock.patch.dict(
                sys.modules, {"omnigibson.macros": macros}):
            for sensors, specs in (({}, []), ({"head": object()}, []), ({}, [{"name": "cam"}])):
                with self.subTest(sensors=sensors, specs=specs), ExitStack() as stack:
                    events = self._dispatch(
                        lambda _: stack.enter_context(open_l3_task_session("rec.h5", camera_specs=specs)),
                        {"sensors": sensors})
                    render = events["fake_og"].sim.render_on_step
                    if sensors or specs:
                        render.assert_not_called()
                    else:
                        render.assert_called_once_with(False)
                        self.assertFalse(macros.gm.RENDER_VIEWER_CAMERA)

    def test_review_runs_between_physics_and_shutdown(self):
        """任务成功才调用出片，关停只由原会话负责，出片失败传回调用方。"""
        from wbog.runtime.sim.environment import L3_REVIEW, open_l3_task_session

        macros = types.SimpleNamespace(gm=types.SimpleNamespace(RENDER_VIEWER_CAMERA=True))
        events = {}
        finish = mock.Mock(side_effect=lambda simulation: int(events.get("shutdown", False)))
        token = L3_REVIEW.set(({"name": "base"}, finish))
        self.addCleanup(L3_REVIEW.reset, token)

        def body(events):
            with open_l3_task_session("rec.h5") as session:
                self.assertFalse(events["config_kwargs"]["camera_specs"][0]["include_in_obs"])
                finish.assert_not_called()
            finish.assert_called_once_with(session.simulation)
            self.assertTrue(events["shutdown"])
            finish.reset_mock()
            with self.assertRaisesRegex(ValueError, "physics"):
                with open_l3_task_session("rec.h5"):
                    raise ValueError("physics")
            finish.assert_not_called()
            finish.side_effect = None
            finish.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "export_manifest"):
                with open_l3_task_session("rec.h5"):
                    pass

        with mock.patch.dict(os.environ, {}), mock.patch.dict(
                sys.modules, {"omnigibson.macros": macros}):
            self._dispatch(body, events)

    def test_shuts_down_and_propagates_when_body_raises(self):
        """块内抛异常：异常原样上抛，同时仍经过安全关停。"""
        from wbog.runtime.sim.environment import open_l3_task_session

        def body(events):
            with open_l3_task_session("rec.h5"):
                events["entered"] = True
                raise RuntimeError("boom")

        events = {}
        with self.assertRaises(RuntimeError):
            self._dispatch(body, events)
        self.assertTrue(events["entered"])
        self.assertTrue(events["shutdown"])

    def test_rejects_unknown_camera_selection(self):
        """未知机位名由相机层拒绝，不会带着错误机位建会话。"""
        from wbog.runtime.sim.camera_specs import default_follow_camera_spec

        with self.assertRaises(ValueError):
            default_follow_camera_spec("world")
        base = default_follow_camera_spec("base")
        self.assertEqual(base["relative_prim_path"], "/base_link/r1pro_base_follow")
        self.assertEqual(base["sensor_kwargs"], {"image_width": 540, "image_height": 540})
        self.assertEqual(len(base["orientation"]), 4)
