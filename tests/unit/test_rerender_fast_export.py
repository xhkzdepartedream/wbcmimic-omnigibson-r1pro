"""``scripts/tools/rerender_export_dataset`` 与管道 MP4 出口的离线单测（不需要仿真器）。

把「视角集合解析、MP4 帧率推算、参数互斥校验、ffmpeg 管道命令与并排拼帧」
钉在纯逻辑层；不导入 omnigibson、不启动 ffmpeg、不写任何生产目录。
失败行为以断言体现，参数组合非法时入口必须以 ``SystemExit`` 拒绝。
"""
from __future__ import annotations

import argparse
import unittest

import numpy as np

from scripts.tools import rerender_export_dataset as rerender
from wbog.data.media.rgb_video_export import build_pipe_video_command, hstack_rgb_frames


def _args(**overrides) -> argparse.Namespace:
    """构造只含本组测试关心的字段的命名空间。"""
    base = {"views": "", "external_camera": "", "mp4_fps": 0.0}
    base.update(overrides)
    return argparse.Namespace(**base)


class ResolveViewsTest(unittest.TestCase):
    """视角集合解析：外置相机与机载视角可以同时出齐。"""

    def test_default_views_when_nothing_given(self) -> None:
        """两者都缺省时回落到三视角默认口径。"""
        self.assertEqual(rerender.resolve_views(_args()), ("head", "left_wrist", "right_wrist"))

    def test_external_camera_alone_keeps_old_behaviour(self) -> None:
        """只给外置相机时仍然只渲染它一路，保持旧命令行语义。"""
        args = _args(external_camera="base")
        self.assertEqual(rerender.resolve_views(args), ("base",))

    def test_external_camera_is_prepended_to_explicit_views(self) -> None:
        """显式视角与外置相机同用时两路都渲，外置排在最前。"""
        args = _args(external_camera="base", views="head,right_wrist")
        self.assertEqual(rerender.resolve_views(args), ("base", "head", "right_wrist"))

    def test_external_camera_already_listed_is_not_duplicated(self) -> None:
        """命令行已列出同名视角时不重复绑定。"""
        args = _args(external_camera="head", views="head,right_wrist")
        self.assertEqual(rerender.resolve_views(args), ("head", "right_wrist"))


class ResolveMp4FpsTest(unittest.TestCase):
    """MP4 帧率：显式值优先，否则按 30/stride 推算。"""

    def test_explicit_fps_wins(self) -> None:
        """给了 ``--mp4-fps`` 就直接用。"""
        self.assertEqual(rerender.resolve_mp4_fps(_args(mp4_fps=12.5), 10), 12.5)

    def test_default_scales_with_stride(self) -> None:
        """缺省时 stride=10 → 3 fps，stride=1 → 30 fps。"""
        self.assertEqual(rerender.resolve_mp4_fps(_args(), 10), 3.0)
        self.assertEqual(rerender.resolve_mp4_fps(_args(), 1), 30.0)

    def test_zero_stride_is_clamped(self) -> None:
        """stride 非法为 0 时不得除零，按 1 处理。"""
        self.assertEqual(rerender.resolve_mp4_fps(_args(), 0), 30.0)


class MainArgumentGuardTest(unittest.TestCase):
    """入口参数互斥校验：非法组合在导入仿真前就被拒绝。"""

    def test_skip_hdf5_requires_mp4_dir(self) -> None:
        """``--skip-hdf5`` 没有任何出口时必须报错。"""
        with self.assertRaises(SystemExit):
            rerender.main(["--run-root", "runs", "--recording", "rec.json", "--skip-hdf5"])

    def test_hdf5_export_requires_out_path(self) -> None:
        """不 skip 时必须给 ``--out-hdf5``。"""
        with self.assertRaises(SystemExit):
            rerender.main(["--run-root", "runs", "--recording", "rec.json",
                           "--mp4-out-dir", "clips"])

    def test_hstack_requires_mp4_dir(self) -> None:
        """``--hstack-views`` 只在 MP4 出口下有意义。"""
        with self.assertRaises(SystemExit):
            rerender.main(["--run-root", "runs", "--recording", "rec.json",
                           "--out-hdf5", "out.h5", "--hstack-views", "head,right_wrist"])


class OfflineRenderDefaultsTest(unittest.TestCase):
    """离线重渲染默认：无头环境变量与 viewer 相机开关都要落下。"""

    def test_headless_env_is_set_without_importing_simulation(self) -> None:
        """``ensure_headless_env`` 只碰环境变量，干跑契约要求它不导入 ``omnigibson``。"""
        import os
        import sys

        os.environ.pop("OMNIGIBSON_HEADLESS", None)
        before = "omnigibson" in sys.modules
        applied = rerender.ensure_headless_env()

        self.assertEqual(os.environ.get("OMNIGIBSON_HEADLESS"), "1")
        self.assertEqual(applied["headless_env"], "1")
        if not before:
            self.assertNotIn("omnigibson", sys.modules)

    def test_viewer_camera_is_switched_off_before_rendering(self) -> None:
        """渲染前调用会把 ``gm.RENDER_VIEWER_CAMERA`` 关掉（仿真依赖不可用时留痕跳过）。"""
        applied = rerender.enable_offline_render_defaults()
        self.assertEqual(applied["headless_env"], "1")
        if "error" in applied:
            self.skipTest(f"仿真依赖不可用：{applied['error']}")
        from omnigibson.macros import gm

        self.assertFalse(gm.RENDER_VIEWER_CAMERA)
        self.assertFalse(applied["render_viewer_camera"])


class PipeVideoCommandTest(unittest.TestCase):
    """ffmpeg 管道命令与并排拼帧的形状契约。"""

    def test_command_reads_rawvideo_from_stdin(self) -> None:
        """命令必须从 stdin 读 rgb24 原始帧，并落 yuv420p 的 H.264。"""
        command = build_pipe_video_command("clip.mp4", 640, 480, 10.0)
        self.assertEqual(command[0], "ffmpeg")
        self.assertIn("-f", command)
        self.assertEqual(command[command.index("-f") + 1], "rawvideo")
        self.assertEqual(command[command.index("-pix_fmt") + 1], "rgb24")
        self.assertEqual(command[command.index("-s") + 1], "640x480")
        self.assertEqual(command[command.index("-r") + 1], "10.0")
        self.assertEqual(command[command.index("-i") + 1], "pipe:0")
        self.assertEqual(command[command.index("-c:v") + 1], "libx264")
        self.assertEqual(command[-1], "clip.mp4")

    def test_hstack_concatenates_frames_horizontally(self) -> None:
        """并排拼帧按给定顺序横向拼接，输出宽度为单帧宽度的整数倍。"""
        left = np.zeros((4, 6, 3), dtype=np.uint8)
        right = np.full((4, 6, 3), 255, dtype=np.uint8)
        joined = hstack_rgb_frames([left, right])

        self.assertEqual(joined.shape, (4, 12, 3))
        self.assertEqual(int(joined[:, :6].max()), 0)
        self.assertEqual(int(joined[:, 6:].min()), 255)

    def test_hstack_rejects_empty_input(self) -> None:
        """没有帧可拼时直接报错，不产出空视频。"""
        with self.assertRaises(ValueError):
            hstack_rgb_frames([])


if __name__ == "__main__":
    unittest.main()
