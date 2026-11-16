"""状态归档格式与回放前置校验的单元测试。

覆盖两条契约：不等长状态用偏移表 + 拼接体存储且读取时 ``allow_pickle=False``，等长状态
保持旧的双维布局；回放前置检查能数出两种布局的帧数，并拒绝场景状态或机器人状态缺失的归档。
测试只写临时 ``.npz`` 文件，不派生子进程，不需要仿真，也没有额外夹具。
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from wbog.state_archive import save_states, state_at, state_count
from scripts.pipeline.replay_trajectory import validate_replay_input


class StateArchiveTests(unittest.TestCase):
    """状态归档读写与回放前置校验的纯文件测试，不启动仿真。"""

    def test_variable_lengths_roundtrip_without_pickle(self):
        """不等长状态必须靠偏移表无 pickle 地还原，防止格式退回 pickle 或偏移算错读到错位的帧。"""
        values = [np.arange(n, dtype=float) for n in (5, 9, 5, 12)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'states.npz'
            save_states(path, values, frame=np.arange(10, 14))
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive['state_offsets'], [0, 5, 14, 19, 31])
                np.testing.assert_array_equal(archive['frame'], np.arange(10, 14))
                for i, value in enumerate(values):
                    np.testing.assert_array_equal(state_at(archive, i), value)
                with self.assertRaises(IndexError):
                    state_at(archive, 4)

    def test_equal_lengths_keep_legacy_layout(self):
        """等长状态仍写成 (2, 5) 矩阵且不出现 ``state_offsets``，防止新格式让已产出的归档无法回放。"""
        values = [np.arange(5, dtype=float), np.ones(5)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'states.npz'
            save_states(path, values)
            with np.load(path, allow_pickle=False) as archive:
                self.assertNotIn('state_offsets', archive)
                self.assertEqual(archive['states'].shape, (2, 5))
                np.testing.assert_array_equal(state_at(archive, 0), values[0])


    def test_replay_preflight_counts_frames_in_both_archive_formats(self):
        """两种布局都要数出 4 帧并放行，防止前置检查只认等长布局而把不等长归档误判为空。"""
        original = {'actions': np.zeros((3, 23)), 'q': np.zeros((4, 18))}
        for lengths in ((5, 5, 5, 5), (5, 9, 5, 12)):
            with self.subTest(lengths=lengths), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'states.npz'
                save_states(path, [np.arange(n) for n in lengths])
                with np.load(path, allow_pickle=False) as archive:
                    self.assertEqual(state_count(archive), 4)
                    self.assertIs(validate_replay_input(original, archive), original['actions'])

    def test_replay_preflight_rejects_missing_scene_or_robot_state(self):
        """帧数不足 N+1 或缺少机器人状态时必须抛 ValueError，并保持错误信息可诊断，防止丢帧归档被静默回放。"""
        original = {'actions': np.zeros((3, 23)), 'q': np.zeros((4, 18))}
        with self.assertRaisesRegex(ValueError, r'N\+1'):
            validate_replay_input(original, {'states': np.zeros((3, 5))})
        with self.assertRaisesRegex(ValueError, r'N\+1'):
            validate_replay_input({**original, 'q': np.zeros((3, 18))},
                                  {'states': np.zeros((4, 5))})


if __name__ == '__main__':
    unittest.main()
