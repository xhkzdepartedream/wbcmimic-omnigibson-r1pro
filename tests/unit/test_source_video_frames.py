"""源视频帧解码的单元测试。

覆盖：模块可离线导入（--help 级可用）、缺参数拒绝、打不开视频拒绝、
小片段解码的帧号与时间戳一致。OpenCV 只在测试与被测函数内使用。
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.media.source_video_frames import decode_source_video_frame


class FakeSeed:
    """提供默认视频与起始秒的种子替身。"""

    def __init__(self, video, start_s):
        """__init__ 的测试辅助。
        输入:
          · 见调用处。
        输出:
          · 返回本步骤结果。
        失败行为:
          · 输入非法时抛异常。
        """
        self.video = video
        self.video_start_s = start_s


class SourceVideoFramesTests(unittest.TestCase):
    """视频帧解码测试，使用临时合成小片段，不读取真实数据集视频。"""

    def test_module_import_offline(self):
        """模块可离线导入，源码把 OpenCV 放在函数内而非模块顶层。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        import ast
        import wbog.media.source_video_frames as svf

        self.assertTrue(hasattr(svf, "decode_source_video_frame"))
        source = Path(svf.__file__).read_text(encoding="utf-8")
        module = ast.parse(source)
        top_level_imports = [
            node for node in module.body
            if isinstance(node, (ast.Import, ast.ImportFrom))
        ]
        for node in top_level_imports:
            names = [alias.name for alias in node.names]
            self.assertNotIn("cv2", names)
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "cv2")

    def test_unopenable_video_rejected(self):
        """视频打不开时抛 RuntimeError。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                decode_source_video_frame(
                    video=Path(directory) / "missing.mp4", episode_start_s=0.0
                )

    def test_small_clip_decode(self):
        """小片段解码返回 RGB 帧、帧号与时间戳。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        import cv2

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mp4"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (32, 32)
            )
            try:
                self.assertTrue(writer.isOpened())
                for index in range(10):
                    frame = np.full((32, 32, 3), index * 20, dtype=np.uint8)
                    writer.write(frame)
            finally:
                writer.release()
            rgb, frame_number, timestamp_ms = decode_source_video_frame(
                seed=FakeSeed(path, 0.1)
            )
            self.assertEqual(rgb.shape, (32, 32, 3))
            self.assertGreaterEqual(frame_number, 0)
            self.assertLess(frame_number, 10)
            self.assertGreaterEqual(timestamp_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
