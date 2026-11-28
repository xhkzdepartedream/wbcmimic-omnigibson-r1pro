"""任务无关视频导出入口的离线单元测试。

覆盖相机自动发现、多相机选择、补零位数识别、帧率来源优先级、覆盖保护与摘要字段；
ffmpeg 用注入的 runner 替身代替，不真正编码视频（真实编码在远端端到端验证里跑）。
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.tools.export_video import (
    ExportVideoError,
    discover_cameras,
    export_video,
    file_md5,
    numbered_frames,
    resolve_frame_source,
    resolve_fps,
)

FRAME_BYTES = b"stand-in-for-mp4-bytes"


def fake_runner(command, capture_output=True, text=True):
    """模拟 ffmpeg：把输出文件写成定长字节，返回成功退出码。"""
    Path(command[-1]).write_bytes(FRAME_BYTES)
    return SimpleNamespace(returncode=0, stdout="", stderr="")


def failing_runner(command, capture_output=True, text=True):
    """模拟 ffmpeg 非零退出。"""
    return SimpleNamespace(returncode=1, stdout="", stderr="boom")


def write_frames(directory: Path, count: int, start: int = 0) -> Path:
    """在目录内写 ``count`` 张 8x6 的 PNG 帧，返回目录。"""
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    for step in range(start, start + count):
        Image.new("RGB", (8, 6), (step % 256, 0, 0)).save(directory / f"{step:05d}.png")
    return directory


class ExportVideoCliTests(unittest.TestCase):
    """导出入口的路径解析、帧率与摘要测试。"""

    def test_single_camera_auto_discovery(self):
        """单相机运行目录自动识别，摘要含 md5、帧数与 camera.json 帧率。
        输入: 临时运行目录内 3 帧与 camera.json。
        输出: 摘要字段与真实文件字节一致。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            write_frames(run_dir / "frames" / "base", 3)
            (run_dir / "camera.json").write_text(
                json.dumps({"encode_fps": 15.0}), encoding="utf-8")
            summary = export_video(run_dir, runner=fake_runner)
            output = Path(summary["path"])
            self.assertEqual(summary["camera"], "base")
            self.assertEqual(summary["frame_count"], 3)
            self.assertEqual(summary["fps"], 15.0)
            self.assertEqual(output, run_dir / "rollout.mp4")
            self.assertEqual(summary["md5"], hashlib.md5(FRAME_BYTES).hexdigest())
            self.assertEqual(summary["bytes"], len(FRAME_BYTES))

    def test_multi_camera_requires_selection(self):
        """多相机目录必须先指定 --camera，指定后可选到目标相机。
        输入: 临时运行目录内两个相机。
        输出: 未指定时抛错，指定后摘要 camera 与命令输入模式正确。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            write_frames(run_dir / "frames" / "base", 2)
            write_frames(run_dir / "frames" / "world", 2)
            self.assertEqual(sorted(discover_cameras(run_dir)), ["base", "world"])
            with self.assertRaises(ExportVideoError):
                export_video(run_dir, runner=fake_runner)
            summary = export_video(run_dir, camera="world", runner=fake_runner)
            self.assertEqual(summary["camera"], "world")
            self.assertTrue(summary["frames_dir"].endswith("frames/world"))
            self.assertTrue(
                summary["command"][summary["command"].index("-i") + 1].endswith("%05d.png"))

    def test_fps_sources_and_overwrite_guard(self):
        """帧率按显式参数 > video_capture.json > 30.0 取值，已有输出默认拒绝覆盖。
        输入: 仅有 video_capture.json 的运行目录。
        输出: 15.0（control_dt=1/30、stride=2）；显式 10.0 覆盖；重复导出报错直到 --overwrite。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            write_frames(run_dir / "frames" / "cam", 2)
            (run_dir / "video_capture.json").write_text(
                json.dumps({"control_dt": 1 / 30, "frame_stride": 2}), encoding="utf-8")
            self.assertAlmostEqual(
                resolve_fps(run_dir / "frames" / "cam", None), 15.0)
            summary = export_video(run_dir, runner=fake_runner)
            self.assertAlmostEqual(summary["fps"], 15.0)
            self.assertAlmostEqual(
                export_video(run_dir, fps=10.0, overwrite=True, runner=fake_runner)["fps"],
                10.0)
            with self.assertRaises(ExportVideoError):
                export_video(run_dir, runner=fake_runner)

    def test_plain_frames_dir_and_failure_paths(self):
        """直接传帧目录时相机为 None，落在父目录；序号断档与 ffmpeg 失败均报错。
        输入: 临时帧目录（含一处序号断档）与失败 runner。
        输出: 正常路径摘要正确，异常路径抛 ExportVideoError。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as directory:
            frames_dir = write_frames(Path(directory) / "myframes", 2)
            summary = export_video(frames_dir, runner=fake_runner)
            self.assertIsNone(summary["camera"])
            self.assertEqual(Path(summary["path"]), Path(directory) / "rollout.mp4")
            self.assertEqual(len(numbered_frames(frames_dir)), 2)
            (frames_dir / "00009.png").write_bytes(
                (frames_dir / "00000.png").read_bytes())
            with self.assertRaises(ExportVideoError):
                export_video(frames_dir, overwrite=True, runner=fake_runner)
            clean = write_frames(Path(directory) / "clean", 1)
            with self.assertRaises(ExportVideoError):
                export_video(clean, runner=failing_runner)
            self.assertEqual(file_md5(Path(summary["path"])),
                             hashlib.md5(FRAME_BYTES).hexdigest())

    def test_resolve_frame_source_rejects_missing_and_unknown_camera(self):
        """不存在的路径与不存在的相机名都给出明确错误。
        输入: 临时运行目录与两个非法取值。
        输出: 两者都抛 ExportVideoError。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            write_frames(run_dir / "frames" / "base", 1)
            with self.assertRaises(ExportVideoError):
                resolve_frame_source(Path(directory) / "absent", None)
            with self.assertRaises(ExportVideoError):
                resolve_frame_source(run_dir, "top")


if __name__ == "__main__":
    unittest.main()
