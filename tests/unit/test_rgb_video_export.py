"""RGB 单帧保存与视频导出命令构造的单元测试。

覆盖：save_rgb_frame 的 uint8/浮点语义、build_rgb_video_export_command 的参数、
fps 与 capture 元数据一致性、非法输入拒绝、帧 glob 模式。
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.data.media.rgb_video_export import (
    build_rgb_video_export_command,
    describe_frame_pattern,
    encode_fps_from_capture,
    save_rgb_frame,
)


def flag_value(command: list[str], flag: str) -> str:
    """返回命令行中 ``flag`` 后紧跟的取值。

    输入: command: 参数列表；flag: 要查找的选项。
    失败行为: flag 不在列表内或位于末位时抛 ValueError。
    """
    index = command.index(flag) + 1
    if index >= len(command):
        raise ValueError(f"{flag} 缺少取值")
    return command[index]


class RgbVideoExportTests(unittest.TestCase):
    """RGB 帧保存与命令构造测试，不执行 ffmpeg。"""

    def test_save_rgb_uint8_and_float(self):
        """uint8 原样保存，浮点按 0-1 缩放到 0-255。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            path_u8 = Path(directory) / "u8.png"
            save_rgb_frame(path_u8, np.full((4, 5, 3), 7, dtype=np.uint8))
            with Image.open(path_u8) as image:
                self.assertEqual(image.size, (5, 4))
                self.assertEqual(np.asarray(image)[0, 0].tolist(), [7, 7, 7])
            path_f = Path(directory) / "f.png"
            save_rgb_frame(path_f, np.ones((4, 5, 3), dtype=float))
            with Image.open(path_f) as image:
                self.assertEqual(np.asarray(image)[0, 0].tolist(), [255, 255, 255])

    def test_build_command(self):
        """命令含 ffmpeg、帧率、按序号拼接的输入模式与输出路径。

        失败行为: 断言不成立或输入非法时抛异常。
        """
        command = build_rgb_video_export_command(
            ["00000001.png", "00000002.png"], "/tmp/out.mp4", fps=30.0
        )
        self.assertEqual(command[0], "ffmpeg")
        self.assertEqual(float(flag_value(command, "-framerate")), 30.0)
        self.assertTrue(flag_value(command, "-i").endswith("%08d.png"))
        self.assertEqual(command[-1], "/tmp/out.mp4")

    def test_capture_consistency(self):
        """fps 与 capture 元数据一致时通过，不一致/非法时抛 ValueError。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        capture = {"control_dt": 1 / 30, "frame_stride": 2}
        self.assertAlmostEqual(encode_fps_from_capture(capture), 15.0)
        command = build_rgb_video_export_command(
            ["a.png"], "/tmp/out.mp4", fps=15.0, capture=capture
        )
        self.assertEqual(float(flag_value(command, "-framerate")), 15.0)
        with self.assertRaises(ValueError):
            build_rgb_video_export_command(
                ["a.png"], "/tmp/out.mp4", fps=30.0, capture=capture
            )
        with self.assertRaises(ValueError):
            encode_fps_from_capture({"control_dt": 0.0, "frame_stride": 1})

    def test_invalid_inputs(self):
        """空帧列表与非正 fps 抛 ValueError。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        with self.assertRaises(ValueError):
            build_rgb_video_export_command([], "/tmp/out.mp4", fps=30.0)
        with self.assertRaises(ValueError):
            build_rgb_video_export_command(["a.png"], "/tmp/out.mp4", fps=0.0)

    def test_frame_pattern(self):
        """帧 glob 模式按目录拼接。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        self.assertEqual(describe_frame_pattern("/tmp/frames"), "/tmp/frames/*.png")


if __name__ == "__main__":
    unittest.main()
