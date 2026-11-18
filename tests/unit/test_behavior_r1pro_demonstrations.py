"""BEHAVIOR R1Pro 示范 parquet 读取的单元测试。

覆盖：过滤/排序/23-61 维形状与旧实现逐元素一致、缺 episode/非连续帧/坏数据拒绝。
pandas.read_parquet 全程 mock，不读取真实 parquet、不启动仿真。
"""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from wbog.storage import behavior_r1pro_demonstrations as bd
from wbog.config.seed_manifest import SeedManifest


def source_rows(episode):
    """造 3 帧（0/1/2，30 fps）源行表，覆盖过滤与连续性检查。
    输入:
    · 见测试上下文中的输入。
    输出:
    · 断言成立即通过或有返回值。
    失败行为:
    · 断言不成立或输入非法时抛异常。
    """
    return pd.DataFrame({
        "episode_index": [episode] * 3,
        "frame_index": [0, 1, 2],
        "timestamp": [0.0, 1 / 30, 2 / 30],
        "action": [np.arange(23, dtype=float) for _ in range(3)],
        "observation.state": [np.arange(61, dtype=float) for _ in range(3)],
    })


def fake_seed(episode=577):
    """构造最小 SeedManifest，避免依赖真实 yaml。
    输入:
    · 见测试上下文中的输入。
    输出:
    · 断言成立即通过或有返回值。
    失败行为:
    · 断言不成立或输入非法时抛异常。
    """
    return SeedManifest(
        episode=episode, instance_id=241, data=pd.io.common.StringIO,
        video=pd.io.common.StringIO, video_start_s=1495.0333333333333,
        milestone_frames=(6690, 6930, 7130, 7197),
        default_start_frame=6900, default_end_frame=7111,
    )


class DemonstrationTests(unittest.TestCase):
    """示范数组读取与校验测试，全部走 mock parquet。"""

    def test_filters_sorts_and_decodes_23_61(self):
        """过滤目标 episode、按帧排序，动作/状态为 (3,23)/(3,61) 且与旧实现逐元素一致。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        rows = pd.concat([source_rows(543), source_rows(577).iloc[::-1]], ignore_index=True)
        with patch("pandas.read_parquet", return_value=rows) as reader:
            actions, states = bd.load_behavior_demonstration_arrays(fake_seed(577))
        self.assertEqual(reader.call_args.args[0], str(fake_seed(577).data))
        self.assertEqual(actions.shape, (3, 23))
        self.assertEqual(states.shape, (3, 61))
        expected = np.arange(23, dtype=float)
        for row in actions:
            np.testing.assert_allclose(row, expected, atol=1e-12)
        for row in states:
            np.testing.assert_allclose(row, np.arange(61, dtype=float), atol=1e-12)

    def test_episode543_compat_entrypoint(self):
        """ep543 兼容入口读取 ep543 数据。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        rows = source_rows(543)
        seed = fake_seed(543)
        with patch("pandas.read_parquet", return_value=rows) as reader:
            bd.load_episode543_demonstration()
        self.assertIn("ep543", str(reader.call_args.args[0]))

    def test_missing_or_noncontiguous_rejected(self):
        """目标 episode 缺失或帧号跳号抛 ValueError。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        for rows in [source_rows(543), source_rows(577).iloc[[0, 2]]]:
            with self.subTest(frames=rows.frame_index.tolist()):
                with patch("pandas.read_parquet", return_value=rows):
                    with self.assertRaises(ValueError):
                        bd.load_behavior_demonstration_arrays(fake_seed(577))

    def test_bad_dimensions_finite_and_interval_rejected(self):
        """动作维度、NaN 状态、错误时间间隔都拒绝。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        for field, bad in [("action", np.zeros(22)),
                           ("observation.state", np.full(61, np.nan)),
                           ("timestamp", 0.2)]:
            rows = source_rows(577)
            rows.at[1, field] = bad
            with self.subTest(field=field), patch("pandas.read_parquet", return_value=rows):
                with self.assertRaises(ValueError):
                    bd.load_behavior_demonstration_arrays(fake_seed(577))


if __name__ == "__main__":
    unittest.main()
