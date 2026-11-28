"""请求对象字段精简回归测试。

覆盖：三条流程的请求类不再暴露全仓零读取的 ``video_config`` 字段；
``frame_stride`` 与 ``video_width`` / ``video_height`` 作为仍在使用的字段保留。
"""
import unittest
from dataclasses import fields

from wbog.flows.pipelines.requests import (
    ActionReplayRequest,
    GenerationRequest,
    SourceReplayRequest,
)


class RequestFieldsTest(unittest.TestCase):
    """请求数据类字段的消费方可见契约。"""

    def test_video_config_removed_from_all_requests(self):
        """video_config 全仓零读取，三个请求类都不应再声明它。
        输入: 三个请求数据类。
        输出: 字段名集合都不含 ``video_config``。
        失败行为: 任一请求仍声明该字段时断言失败。
        """
        for request in (SourceReplayRequest, GenerationRequest, ActionReplayRequest):
            with self.subTest(request=request.__name__):
                self.assertNotIn("video_config", {f.name for f in fields(request)})

    def test_live_video_fields_retained_in_action_replay(self):
        """动作回放仍按 frame_stride 与宽高保存真实图像，这些字段必须保留。
        输入: ActionReplayRequest 的字段名集合。
        输出: 含 frame_stride / video_width / video_height。
        失败行为: 任一在用字段被误删时断言失败。
        """
        names = {f.name for f in fields(ActionReplayRequest)}
        self.assertTrue({"frame_stride", "video_width", "video_height"} <= names)


if __name__ == "__main__":
    unittest.main()
