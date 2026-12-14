"""``render_demo_videos`` 极简视频入口、共享重渲染引擎与管道 MP4 出口的离线单测。

覆盖：``+`` 并排视角语法解析、``WxH`` 解析、运行目录元信息自动发现与任务反推、
``--episodes`` 点名与缺失报错、已有非空 MP4 自动跳过、耗时预估、抽检拼图生成、
无头环境变量零仿真导入与 ffmpeg 管道命令。全程离线，不启动仿真或 ffmpeg。
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch, Mock
from pathlib import Path

import numpy as np

from scripts.tools import render_demo_videos as demo
from scripts.tools import rerender_export_dataset as rerender
from wbog.data.media.rgb_video_export import build_pipe_video_command, hstack_rgb_frames

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _write_sim_states(run_dir: Path, *, frames: int = 9) -> None:
    """写一份最小合法的 ``sim_states.npz``，供离线规划单测消费。"""
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        run_dir / "sim_states.npz",
        state=np.ones((frames, 6), dtype=np.float32),
        state_size=np.full(frames, 6, dtype=np.int64),
        action=np.zeros((frames, 23), dtype=np.float32),
        q21=np.zeros((frames, 21), dtype=np.float64),
    )


class DemoViewsAndSizeTest(unittest.TestCase):
    """视角流解析（含 + 并排）与 WxH 分辨率校验。"""

    def test_parse_single_and_hstack_streams(self) -> None:
        """``base,head+right_wrist`` 解析为两条输出流与三个唯一基础视角。"""
        streams = demo.parse_video_streams("base,head+right_wrist")
        self.assertEqual(streams, (("base", ("base",)), ("head_right_wrist", ("head", "right_wrist"))))
        self.assertEqual(demo.unique_views_from_streams(streams), ("base", "head", "right_wrist"))

    def test_rejects_duplicate_or_unknown_or_double_follow_views(self) -> None:
        """流内重复、未知视角、同时请求 base 与 center 均在离线阶段直接报错。"""
        for bad in ("", "base,", "head+head", "head+bogus", "base,center", "head+"):
            with self.assertRaises(ValueError, msg=bad):
                demo.parse_video_streams(bad) if bad != "base," else demo.parse_video_streams(" , ")

    def test_parse_size_valid_and_invalid(self) -> None:
        """``640x480`` 正常解析；缺 x 或非正整数直接报错。"""
        self.assertEqual(demo.parse_size("640x480"), (640, 480))
        self.assertEqual(demo.parse_size(" 640X360 "), (640, 360))
        for bad in ("640", "0x480", "-10x20", "abcx480"):
            with self.assertRaises(ValueError, msg=bad):
                demo.parse_size(bad)


class DemoDryRunAndAutoDiscoveryTest(unittest.TestCase):
    """极简 2 参干跑：自动发现 recording/task、已有 MP4 自动跳过与耗时预估。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.run_root = self.root / "runs"
        self.out_dir = self.root / "mp4"
        for tag, passed in (("rand_00", True), ("rand_01", False), ("rand_02", True)):
            sub = self.run_root / tag
            _write_sim_states(sub, frames=30)
            (sub / "record.json").write_text(json.dumps({
                "passed": passed, "wbc": {"grasp_triggered": passed},
            }), encoding="utf-8")
        (self.run_root / "r05_suite.json").write_text(json.dumps({
            "recording": "data/behavior/l3_recordings/r05-dishwasher_000002/recording.hdf5",
        }), encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_two_arg_dry_run_auto_discovers_and_uses_clear_defaults(self) -> None:
        """只传 ``run_root --out --dry-run`` 即可自动推导录制/任务，默认 640x480 stride=3 base。"""
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = demo.main([str(self.run_root), "--out", str(self.out_dir), "--dry-run"])
        self.assertEqual(code, 0)
        plan = json.loads(buf.getvalue())
        self.assertEqual(plan["task"], "r05_dishwasher")
        self.assertIn("r05-dishwasher", plan["recording"])
        self.assertEqual((plan["width"], plan["height"], plan["stride"], plan["fps"]), (640, 480, 3, 10.0))
        self.assertEqual(plan["views"], ["base"])
        self.assertEqual([item["tag"] for item in plan["selected"]], ["rand_00", "rand_01", "rand_02"])
        self.assertGreater(plan["estimate"]["estimated_seconds"], 35)

    def test_episodes_filter_and_existing_mp4_auto_skip(self) -> None:
        """``--episodes`` 精确点名，且默认跳过已存在的非空 MP4，``--overwrite`` 可强制重渲。"""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "rand_00_base.mp4").write_bytes(b"mp4data")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = demo.main([
                str(self.run_root), "--out", str(self.out_dir),
                "--episodes", "rand_00,rand_02", "--dry-run",
            ])
        self.assertEqual(code, 0)
        plan = json.loads(buf.getvalue())
        self.assertEqual([item["tag"] for item in plan["selected"]], ["rand_02"])
        skipped = {item["tag"]: item["reason"] for item in plan["skipped"]}
        self.assertEqual(skipped["rand_00"], "already_exported")
        self.assertEqual(skipped["rand_01"], "not_in_episodes")

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            demo.main([
                str(self.run_root), "--out", str(self.out_dir),
                "--episodes", "rand_00,rand_02", "--overwrite", "--dry-run",
            ])
        plan2 = json.loads(buf2.getvalue())
        self.assertEqual([item["tag"] for item in plan2["selected"]], ["rand_00", "rand_02"])

    def test_demo_camera_defaults_and_legacy_override(self):
        """两参数出片自动省掉额外机载相机；显式关闭或要求机载画面仍创建 RGB。"""
        from wbog.runtime.sim import environment

        argv = [str(self.run_root), "--out", str(self.out_dir)]
        with patch.object(environment, "read_l3_recording_scene"), \
                patch.object(environment, "missing_object_classes", return_value={}), \
                patch.object(environment, "missing_scene_class", return_value=None), \
                patch.object(environment, "needs_flat_ground_plane", return_value=False), \
                patch.object(environment, "build_l3_environment_config") as build, \
                patch.object(rerender, "enable_offline_render_defaults", return_value={}), \
                patch.object(environment, "create_omnigibson_session", side_effect=StopIteration):
            for flag, extra, rgb in ((None, [], False), ("0", [], True), ("1", [], False),
                                     (None, ["--views", "base,head+right_wrist"], True)):
                with self.subTest(flag=flag, views=extra), patch.dict(os.environ):
                    os.environ.pop("WBOG_FAST_L3", None)
                    if flag is not None:
                        os.environ["WBOG_FAST_L3"] = flag
                    with self.assertRaises(StopIteration):
                        demo.main(argv + extra)
                    self.assertEqual(build.call_args.kwargs["robot_obs_modalities"],
                                     ["rgb"] if rgb else None)
                    self.assertEqual(os.environ.get("WBOG_FAST_L3"), flag)

    def test_live_review_uses_existing_scene_without_rebuilding_or_shutting_down(self):
        """交接现存场景时不重复建环境、装搁架或关机，编码错误须令任务失败。"""
        from wbog.runtime.sim import environment

        cam = Mock()
        stale = np.full((480, 640, 3), 64, np.uint8)
        current = np.full_like(stale, 128)
        cam.get_obs.side_effect = [({"rgb": stale}, {})] + [({"rgb": current}, {})] * 21
        cam.get_position_orientation.return_value = (np.array([0., 0., 2.]), None)
        robot = SimpleNamespace(sensors={}, get_position_orientation=lambda: (np.zeros(3), None))
        env = SimpleNamespace(scene=SimpleNamespace(objects=[]),
                              _external_sensors=[{"r1pro_base_follow": cam}])
        session = SimpleNamespace(env=env, robot=robot, og=Mock(), torch=Mock())
        argv = [str(self.run_root), "--out", str(self.out_dir), "--episodes", "rand_00"]
        with patch.object(environment, "create_omnigibson_session") as create, \
                patch.object(environment, "safe_simulation_shutdown") as shutdown, \
                patch.object(environment, "FlatStateFastInjector") as inject, \
                patch("wbog.tasks.task_registry.task_rerender_preparer") as prepare, \
                patch("wbog.data.media.rgb_video_export.PipeVideoWriter") as writer:
            inject.return_value.stats.return_value = {}
            writer.return_value.output = "movie.mp4"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(demo.main(argv, session), 0)
                self.assertEqual(writer.return_value.write.call_count, 10)
                self.assertEqual(cam.get_obs.call_count, 11)
                np.testing.assert_array_equal(writer.return_value.write.call_args_list[0].args[0], current)
                self.assertEqual(session.og.sim.load_state.call_count, 1)
                calls = [call[0] for call in session.og.sim.method_calls]
                start = calls.index("load_state")
                self.assertEqual(calls[start:start + 5], [
                    "load_state", "sync_physx_to_fabric", "render", "render", "render"])
                writer.return_value.close.side_effect = RuntimeError("encoder")
                self.assertEqual(demo.main(argv, session), 1)
            create.assert_not_called()
            prepare.assert_not_called()
            shutdown.assert_not_called()

    def test_missing_recording_or_unknown_episode_fails_fast(self) -> None:
        """缺摘要且未传 ``--recording``，或点名不存在轨迹，均在离线阶段以退出码 2 拒绝。"""
        with self.assertRaises(SystemExit):
            demo.main([str(self.run_root), "--out", str(self.out_dir),
                       "--episodes", "does_not_exist", "--dry-run"])
        (self.run_root / "r05_suite.json").unlink()
        with self.assertRaises(SystemExit):
            demo.main([str(self.run_root), "--out", str(self.out_dir), "--dry-run"])

    def test_save_preview_grid_writes_png(self) -> None:
        """首/中/尾抽样拼图离线落盘为正确尺寸的 PNG。"""
        frame = np.full((16, 24, 3), 120, dtype=np.uint8)
        out_png = self.out_dir / "preview_grid.png"
        info = demo.save_preview_grid([("rand_00", [frame, frame, frame]),
                                       ("rand_02", [frame, frame, frame])], out_png)
        self.assertTrue(out_png.is_file())
        self.assertEqual(info["size"], [72, 32])
        self.assertEqual(info["episodes"], ["rand_00", "rand_02"])

    def test_dry_run_in_subprocess_never_imports_omnigibson(self) -> None:
        """子进程跑干跑绝不触发 ``omnigibson`` 导入。"""
        argv = [str(self.run_root), "--out", str(self.out_dir), "--dry-run"]
        code = (
            "import sys\n"
            "from scripts.tools import render_demo_videos as demo\n"
            f"assert demo.main({argv!r}) == 0\n"
            "assert 'omnigibson' not in sys.modules\n"
        )
        completed = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT,
                                   capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)


class OfflineRenderDefaultsAndPipeTest(unittest.TestCase):
    """无头默认开关、耗时预估与 ffmpeg 管道命令契约。"""

    def test_headless_env_is_set_without_importing_simulation(self) -> None:
        import os

        os.environ.pop("OMNIGIBSON_HEADLESS", None)
        before = "omnigibson" in sys.modules
        applied = rerender.ensure_headless_env()
        self.assertEqual(os.environ.get("OMNIGIBSON_HEADLESS"), "1")
        self.assertEqual(applied["headless_env"], "1")
        if not before:
            self.assertNotIn("omnigibson", sys.modules)

    def test_estimate_flags_allow_long_for_large_batch(self) -> None:
        """大批量帧数自动标出 ``needs_allow_long=True`` 与推荐超时。"""
        est = rerender.estimate_render_seconds(30_000, n_views=2, width=640, height=480)
        self.assertTrue(est["needs_allow_long"])
        self.assertGreater(est["recommended_timeout_s"], 600)

    def test_command_reads_rawvideo_from_stdin(self) -> None:
        command = build_pipe_video_command("demo.mp4", 640, 480, 10.0)
        self.assertEqual(command[0], "ffmpeg")
        self.assertEqual(command[command.index("-pix_fmt") + 1], "rgb24")
        self.assertEqual(command[command.index("-s") + 1], "640x480")
        self.assertEqual(command[command.index("-r") + 1], "10.0")
        self.assertEqual(command[-1], "demo.mp4")

    def test_hstack_concatenates_and_rejects_empty(self) -> None:
        left = np.zeros((4, 6, 3), dtype=np.uint8)
        right = np.full((4, 6, 3), 255, dtype=np.uint8)
        joined = hstack_rgb_frames([left, right])
        self.assertEqual(joined.shape, (4, 12, 3))
        with self.assertRaises(ValueError):
            hstack_rgb_frames([])


if __name__ == "__main__":
    unittest.main()
