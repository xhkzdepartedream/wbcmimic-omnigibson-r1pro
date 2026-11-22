"""场景快照存取的单元测试。

覆盖：等长布局、变长布局、旧 NPZ 直接读取、索引计数一致、frame 长度不符拒绝。
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.flows.pipelines.action_replay import validate_replay_input
from wbog.data.storage.scene_snapshots import (
    count_scene_snapshots,
    read_scene_snapshot,
    read_snapshot_at,
    save_scene_snapshots,
)


class SceneSnapshotsTests(unittest.TestCase):
    """场景快照 NPZ 读写的纯文件测试。"""

    def test_variable_lengths_roundtrip_without_pickle(self):
        """变长布局靠偏移表无 pickle 还原，偏移与旧实现一致。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        values = [np.arange(n, dtype=float) for n in (5, 9, 5, 12)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "states.npz"
            save_scene_snapshots(path, values, frame=np.arange(10, 14))
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["state_offsets"], [0, 5, 14, 19, 31])
                np.testing.assert_array_equal(archive["frame"], np.arange(10, 14))
                self.assertEqual(count_scene_snapshots(archive), 4)
                for index, value in enumerate(values):
                    np.testing.assert_array_equal(read_scene_snapshot(archive, index), value)
                with self.assertRaises(IndexError):
                    read_scene_snapshot(archive, 4)

    def test_equal_lengths_keep_legacy_layout(self):
        """等长布局写成 (2,5) 且无 state_offsets，兼容旧 NPZ。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        values = [np.arange(5, dtype=float), np.ones(5)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "states.npz"
            save_scene_snapshots(path, values)
            with np.load(path, allow_pickle=False) as archive:
                self.assertNotIn("state_offsets", archive)
                self.assertEqual(archive["states"].shape, (2, 5))
                self.assertEqual(count_scene_snapshots(archive), 2)
                np.testing.assert_array_equal(read_scene_snapshot(archive, 0), values[0])
                np.testing.assert_array_equal(read_scene_snapshot(archive, 1), values[1])

    def test_legacy_npz_readable(self):
        """旧格式 NPZ 可直接被读取函数消费。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.npz"
            np.savez_compressed(path, states=np.arange(15).reshape(3, 5))
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(count_scene_snapshots(archive), 3)
                np.testing.assert_array_equal(read_scene_snapshot(archive, 2), np.arange(10, 15))

    def test_invalid_inputs_rejected(self):
        """空状态列表、非一维状态、frame 数不符抛 ValueError。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.npz"
            with self.assertRaises(ValueError):
                save_scene_snapshots(path, [])
            with self.assertRaises(ValueError):
                save_scene_snapshots(path, [np.ones((2, 2))])
            with self.assertRaises(ValueError):
                save_scene_snapshots(path, [np.ones(3)] * 2, frame=np.arange(3))



class ReadSnapshotAtTests(unittest.TestCase):
    """按帧号从运行目录读快照的统一入口测试。"""

    def test_reads_by_frame_from_either_archive_name(self):
        """scene_states.npz 与 sim_states.npz 都能按 frame 字段取到对应快照。
        输入: 临时目录，分别写入两种文件名的 3 帧等长归档，frame 为 100/200/300。
        输出: read_snapshot_at 按帧号返回对应的一维状态。
        失败行为: 取错帧或找不到文件时断言失败。
        """
        values = [np.arange(5) + i * 10 for i in range(3)]
        for name in ("scene_states.npz", "sim_states.npz"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                save_scene_snapshots(
                    str(Path(directory) / name), values, frame=[100, 200, 300]
                )
                np.testing.assert_array_equal(read_snapshot_at(directory, 200), values[1])
                np.testing.assert_array_equal(read_snapshot_at(directory, 300), values[2])

    def test_variable_length_layout_and_implicit_frame_index(self):
        """变长布局按偏移表还原；无 frame 字段时按 0 起索引当帧号。
        输入: 变长归档（长度 2/4/3），不写 frame 字段。
        输出: read_snapshot_at(directory, 1) 返回第二段变长状态。
        失败行为: 变长切片错位或索引解释错误时断言失败。
        """
        values = [np.arange(n) + i * 100 for i, n in enumerate((2, 4, 3))]
        with tempfile.TemporaryDirectory() as directory:
            save_scene_snapshots(str(Path(directory) / "sim_states.npz"), values)
            np.testing.assert_array_equal(read_snapshot_at(directory, 1), values[1])
            np.testing.assert_array_equal(read_snapshot_at(directory, 2), values[2])

    def test_missing_ambiguous_and_no_archive_rejected(self):
        """帧号缺失、重复或目录无归档时抛 ValueError，不静默回退。
        输入: 含 frame=[0,0,1] 的归档；以及空目录。
        输出: 前者的 frame=2 与 frame=0、后者的任意帧均抛 ValueError。
        失败行为: 未抛异常或返回错误状态时断言失败。
        """
        with tempfile.TemporaryDirectory() as directory:
            save_scene_snapshots(
                str(Path(directory) / "sim_states.npz"),
                [np.ones(2), np.ones(2) * 2, np.ones(2) * 3],
                frame=[0, 0, 1],
            )
            with self.assertRaises(ValueError):
                read_snapshot_at(directory, 0)  # 重复帧
            with self.assertRaises(ValueError):
                read_snapshot_at(directory, 2)  # 缺失帧
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                read_snapshot_at(directory, 0)  # 无归档


class ReplayPreflightTests(unittest.TestCase):
    """回放前置检查：帧数计数与缺失归档拒绝。"""

    def test_replay_preflight_counts_frames_in_both_archive_formats(self):
        """两种布局都要数出 4 帧并放行。

        失败行为: 断言不成立时抛 AssertionError。
        """
        original = {"actions": np.zeros((3, 23)), "q": np.zeros((4, 18))}
        for lengths in ((5, 5, 5, 5), (5, 9, 5, 12)):
            with self.subTest(lengths=lengths), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "states.npz"
                save_scene_snapshots(path, [np.arange(n) for n in lengths])
                with np.load(path, allow_pickle=False) as archive:
                    self.assertEqual(count_scene_snapshots(archive), 4)
                    self.assertIs(validate_replay_input(original, archive), original["actions"])

    def test_replay_preflight_rejects_missing_scene_or_robot_state(self):
        """帧数不足 N+1 或缺少机器人状态时必须抛 ValueError。

        失败行为: 断言不成立时抛 AssertionError。
        """
        original = {"actions": np.zeros((3, 23)), "q": np.zeros((4, 18))}
        with self.assertRaisesRegex(ValueError, r"N\+1"):
            validate_replay_input(original, {"states": np.zeros((3, 5))})
        with self.assertRaisesRegex(ValueError, r"N\+1"):
            validate_replay_input(
                {**original, "q": np.zeros((3, 18))}, {"states": np.zeros((4, 5))}
            )


if __name__ == "__main__":
    unittest.main()
