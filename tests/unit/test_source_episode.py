"""源数据选择与数据契约测试：episode/实例/视频映射，以及 parquet 加载的过滤、排序与校验。

``pandas.read_parquet`` 全程被 mock，因此不导入 OmniGibson、不跑仿真、也不派生子进程；
夹具只有 ``source_rows()`` 生成的 3 帧源行表。
"""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from wbog.seed_scene import configuration, episode543, load_episode, source_episode
from wbog.project_paths import EP543_DATA, EP577_DATA


def source_rows(episode):
    """造 3 帧（0/1/2，30 fps）的源 parquet 行表，用于覆盖过滤、排序与连续性检查。"""
    return pd.DataFrame({
        'episode_index': [episode] * 3, 'frame_index': [0, 1, 2],
        'timestamp': [0., 1/30, 2/30],
        'action': [np.zeros(23) for _ in range(3)],
        'observation.state': [np.zeros(61) for _ in range(3)],
    })


class SourceEpisodeTests(unittest.TestCase):
    """源 episode 映射与加载契约的测试，全部走 mock parquet，不需要仿真。"""

    def test_episode_instance_and_video_mapping(self):
        """543/577 的实例号、数据目录、视频文件与视频起始秒数必须保持固定，防止常量漂移让回放读错视频。"""
        a, b = source_episode(), source_episode(577)
        self.assertEqual((a.episode, a.instance_id, a.data), (543, 188, EP543_DATA))
        self.assertEqual((b.episode, b.instance_id, b.data), (577, 241, EP577_DATA))
        self.assertEqual(a.video.name, 'file-026.mp4')
        self.assertEqual(b.video.name, 'file-032.mp4')
        self.assertAlmostEqual(a.video_start_s, 1909.5)
        self.assertAlmostEqual(b.video_start_s, 1495.0333333333333)
        with self.assertRaises(ValueError):
            source_episode(1)

    def test_configuration_keeps_old_default_and_selects_new_instance(self):
        """默认配置仍指向 188 实例、显式传入才切到 241，防止改默认值打断历史任务的复现。"""
        self.assertEqual(configuration()['task']['activity_instance_id'], 188)
        self.assertEqual(configuration(instance_id=241)['task']['activity_instance_id'], 241)

    def test_load_filters_and_sorts_selected_episode(self):
        """混装两个 episode 且帧号倒序时只能取目标 episode 并按帧排序，且确实读对应 parquet，防止串数据或乱序。"""
        rows = pd.concat([source_rows(543), source_rows(577).iloc[::-1]], ignore_index=True)
        with patch('pandas.read_parquet', return_value=rows) as reader:
            actions, states = load_episode(577)
        self.assertEqual(reader.call_args.args[0], EP577_DATA)
        self.assertEqual(actions.shape, (3, 23))
        self.assertEqual(states.shape, (3, 61))
        with patch('pandas.read_parquet', return_value=rows) as reader:
            episode543()
        self.assertEqual(reader.call_args.args[0], EP543_DATA)

    def test_missing_or_noncontiguous_episode_is_rejected(self):
        """目标 episode 缺失或帧号跳号必须抛 ValueError，防止用不完整的源数据进入生成链路。"""
        for rows in [source_rows(543), source_rows(577).iloc[[0, 2]]]:
            with self.subTest(frames=rows.frame_index.tolist()):
                with patch('pandas.read_parquet', return_value=rows):
                    with self.assertRaises(ValueError):
                        load_episode(577)

    def test_invalid_action_state_or_control_interval_is_rejected(self):
        """动作维度不对、状态含 NaN、时间戳间隔偏离 1/30 s 都必须拒绝，防止坏源数据被静默接受。"""
        for field, bad in [('action', np.zeros(22)),
                           ('observation.state', np.full(61, np.nan)),
                           ('timestamp', .2)]:
            rows = source_rows(577)
            rows.at[1, field] = bad
            with self.subTest(field=field):
                with patch('pandas.read_parquet', return_value=rows):
                    with self.assertRaises(ValueError):
                        load_episode(577)


if __name__ == '__main__':
    unittest.main()
