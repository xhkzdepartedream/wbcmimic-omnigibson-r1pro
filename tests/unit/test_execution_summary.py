"""执行摘要接口的定向测试：任务编码、通用字段保护与非抽屉任务行为。

用合成的 ``TaskSample`` 与真实 ``CloseDrawerArtifactLayout``，不启动仿真。覆盖 ``Open``
真假到 ``closed_predicate`` 的换算、缺谓词时的显式失败、合并时拒绝覆盖通用字段，以及
没有抽屉字段的假任务不产生 ``cabinet`` 类字段。
"""
from __future__ import annotations

import unittest

from wbog.contracts.task_hooks import TaskSample
from wbog.contracts.trajectory_records import (
    COMMON_EXECUTION_FIELDS,
    TrajectoryFormatError,
    merge_execution_summary,
)
from wbog.tasks.close_drawer.scene_binding import CloseDrawerArtifactLayout


def sample_with(**predicates) -> TaskSample:
    """构造只带谓词的合成任务样本。

    输入:
      · predicates: 谓词名到布尔值。
    输出:
      · 返回 ``TaskSample``，数组为空映射。
    失败行为:
      · 本函数不做 I/O。
    """
    return TaskSample(arrays={}, predicates=dict(predicates), contact_events=())


class ExecutionSummaryTests(unittest.TestCase):
    """``encode_execution_summary`` 与合并保护。"""

    def test_open_true_means_not_closed(self):
        """抽屉仍开着时摘要字段为 false。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        fields = CloseDrawerArtifactLayout().encode_execution_summary(sample_with(Open=True))
        self.assertEqual(fields, {"closed_predicate": False})

    def test_open_false_means_closed(self):
        """抽屉已关时摘要字段为 true。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        fields = CloseDrawerArtifactLayout().encode_execution_summary(sample_with(Open=False))
        self.assertEqual(fields, {"closed_predicate": True})

    def test_missing_predicate_raises(self):
        """没有 Open 读数时必须报错，不能默认成未闭合。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        with self.assertRaises(TrajectoryFormatError):
            CloseDrawerArtifactLayout().encode_execution_summary(sample_with())

    def test_merge_refuses_common_fields(self):
        """任务字段命中通用保留名时拒绝合并。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        summary: dict[str, object] = {"status": "COMPLETED", "executed_actions": 3}
        with self.assertRaises(ValueError):
            merge_execution_summary(summary, {"executed_actions": 0})
        self.assertEqual(summary["executed_actions"], 3)

    def test_merge_writes_task_fields(self):
        """普通任务字段被写入摘要。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        summary: dict[str, object] = {"status": "COMPLETED"}
        merge_execution_summary(summary, {"closed_predicate": True})
        self.assertIs(summary["closed_predicate"], True)

    def test_common_fields_cover_execution_identity(self):
        """保留名至少覆盖执行状态、动作数与输入身份。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        for name in ("status", "executed_actions", "source", "source_episode", "segment"):
            self.assertIn(name, COMMON_EXECUTION_FIELDS)

    def test_non_drawer_task_writes_no_cabinet_fields(self):
        """没有抽屉语义的布局不产生 closed_predicate。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """

        class PlainLayout:
            """只声明空任务摘要的假布局。"""

            def encode_execution_summary(self, task_sample):
                """返回空映射。

                输入:
                  · task_sample: 忽略。
                输出:
                  · 返回空字典。
                失败行为:
                  · 本方法不抛异常。
                """
                return {}

        summary: dict[str, object] = {"status": "COMPLETED"}
        merge_execution_summary(summary, PlainLayout().encode_execution_summary(sample_with()))
        self.assertNotIn("closed_predicate", summary)
        self.assertFalse(any(name.startswith("cabinet") for name in summary))


if __name__ == "__main__":
    unittest.main()
