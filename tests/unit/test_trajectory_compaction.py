"""通用源轨迹紧凑化的离线单测。

覆盖逐帧变化量（含位姿块纯旋转）、夹爪事件窗口、保护帧、静止段裁剪、步骤重映射与压缩统计，
并用真实 L3 录制的核心运动段验证「压缩比 < 1 且事件零丢失」。真实录制用例在文件缺失时跳过。
"""
from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np

from wbog.data.processing.trajectory_compaction import (
    DEFAULT_GRIPPER_TOL,
    TrajectoryCompaction,
    compact_trajectory,
    frame_deltas,
    frame_magnitudes,
    gripper_changes,
    gripper_state_changes,
    gripper_states,
    remap_step,
)

#: 真实 L3 录制路径：可用环境变量覆盖，缺失时相关用例跳过。
REAL_RECORDING = Path(os.environ.get(
    "WBOG_L3_RECORDING",
    "/home/xhkz/下载/behavior-recordings/r05-dishwasher/r05-dishwasher_000002/recording.hdf5",
))


class FrameDeltaTests(unittest.TestCase):
    """逐帧变化量的判定口径。"""

    def test_flat_signal_deltas(self):
        """一维信号的变化量 = 相邻帧绝对差，首帧为 0。"""
        deltas = frame_deltas([0.0, 1.0, 1.0, 3.0])
        np.testing.assert_allclose(deltas, [0.0, 1.0, 0.0, 2.0])

    def test_pose_signal_detects_pure_rotation(self):
        """4x4 位姿块即使零平移，纯旋转也必须被判为运动。"""
        poses = np.tile(np.eye(4), (4, 1, 1))
        angle = 0.05
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                             [np.sin(angle), np.cos(angle), 0.0],
                             [0.0, 0.0, 1.0]])
        poses[2, :3, :3] = rotation
        deltas = frame_deltas(poses)
        self.assertGreater(deltas[2], 1e-3)
        self.assertEqual(deltas[0], 0.0)

    def test_invalid_signal_rejected(self):
        """空数组或含 NaN 的信号直接报错。"""
        with self.assertRaises(ValueError):
            frame_deltas([])
        with self.assertRaises(ValueError):
            frame_deltas([0.0, np.nan])


class FrameMagnitudeTests(unittest.TestCase):
    """逐帧绝对幅值判定口径。"""

    def test_frame_magnitudes_flattens_channels(self):
        series = np.array([[0.0, -0.35], [0.18, 0.0], [0.0, 0.0]])
        np.testing.assert_allclose(frame_magnitudes(series), [0.35, 0.18, 0.0])

    def test_invalid_magnitude_signal_rejected(self):
        with self.assertRaises(ValueError):
            frame_magnitudes([])
        with self.assertRaises(ValueError):
            frame_magnitudes(np.array(1.0))
        with self.assertRaises(ValueError):
            frame_magnitudes([0.0, np.nan])
        with self.assertRaises(ValueError):
            frame_magnitudes([0.0, np.inf])


class GripperChangeTests(unittest.TestCase):
    """夹爪状态变化帧的判定。"""

    def test_change_frames(self):
        """任一通道相邻帧差超过容差即视为状态变化，返回新状态首帧。"""
        series = np.array([[1.0, 1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])
        np.testing.assert_array_equal(gripper_changes(series), [2])

    def test_no_change(self):
        """全程恒定命令没有任何变化帧。"""
        self.assertEqual(gripper_changes(np.zeros((5, 2))).size, 0)

    def test_invalid_tolerance(self):
        """非正容差直接报错。"""
        with self.assertRaises(ValueError):
            gripper_changes(np.zeros((3, 2)), tolerance=0.0)


class GripperStateTests(unittest.TestCase):
    """电平翻转判定（适配平滑模拟量命令）。"""

    def test_slow_ramp_yields_two_flip_frames(self):
        """从闭合缓慢张开时单帧变化量极小，但电平翻转仍被准确捕获。"""
        ramp = np.linspace(-1.5, 0.9, 100)[:, None]
        states = gripper_states(ramp)
        self.assertEqual(states[0, 0], -1)
        self.assertEqual(states[-1, 0], 1)
        flips = gripper_state_changes(ramp)
        self.assertEqual(flips.size, 2)  # 闭→中间、中间→开
        self.assertTrue(np.all(np.diff(flips) > 0))
        self.assertTrue(np.any(np.abs(ramp[flips[:, None], 0]) <= DEFAULT_GRIPPER_TOL))

    def test_steady_command_has_no_flips(self):
        """恒定闭合命令没有电平翻转。"""
        self.assertEqual(gripper_state_changes(np.full((10, 2), -1.5)).size, 0)

    def test_dead_band_rejects_non_positive(self):
        """非正中间带直接报错。"""
        with self.assertRaises(ValueError):
            gripper_state_changes(np.zeros((4, 1)), dead_band=0.0)


class RemapStepTests(unittest.TestCase):
    """原帧号到压缩帧号的映射。"""

    def test_remap_hits_and_gaps(self):
        """命中保留帧取自身位置，未保留帧落到其前方最近的保留帧。"""
        keep = np.array([0, 5, 9])
        self.assertEqual([remap_step(keep, step) for step in (0, 1, 5, 6, 9, 99)], [0, 0, 1, 1, 2, 2])

    def test_empty_keep_rejected(self):
        """空保留集无定义，直接报错。"""
        with self.assertRaises(ValueError):
            remap_step([], 0)


class CompactTrajectoryTests(unittest.TestCase):
    """静止段裁剪与事件保护的整体行为。"""

    def setUp(self):
        self.frames = 200
        motion = np.zeros((self.frames, 2))
        motion[100:121] = np.arange(21)[:, None]  # 唯一一段活跃运动
        self.motion = {"brake": motion}
        gripper = np.ones(self.frames)
        gripper[50:] = -1.0
        gripper[150:] = 1.0
        self.gripper = gripper

    def test_boundaries_and_events_kept(self):
        """首末帧、全部夹爪变化窗口与保护帧必须保留。"""
        result = compact_trajectory(self.frames, motion=self.motion, gripper=self.gripper,
                                    pin_indices=[10])
        keep = set(int(index) for index in result.keep_indices)
        self.assertIn(0, keep)
        self.assertIn(self.frames - 1, keep)
        for center in (10, 50, 150):
            for offset in range(-2, 3):
                self.assertIn(center + offset, keep)
        for index in range(99, 122):  # 活跃运动段两侧各留一帧（99..121）
            self.assertIn(index, keep)

    def test_static_middle_is_trimmed(self):
        """长静止段中段被裁掉，压缩比小于 1。"""
        result = compact_trajectory(self.frames, motion=self.motion, gripper=self.gripper)
        self.assertLess(result.stats["ratio"], 0.3)
        self.assertGreater(result.stats["trimmed_static_runs"], 0)
        self.assertNotIn(90, set(int(index) for index in result.keep_indices))

    def test_reasons_and_apply(self):
        """保留原因与切片结果一一对应，长度与原帧数不符时报错。"""
        result = compact_trajectory(self.frames, motion=self.motion, gripper=self.gripper)
        self.assertEqual(len(result.reasons), result.keep_indices.size)
        sliced = result.apply(actions=np.repeat(np.arange(self.frames)[:, None], 2, axis=1))
        self.assertEqual(sliced["actions"].shape[0], result.keep_indices.size)
        np.testing.assert_array_equal(sliced["actions"][:, 0], result.keep_indices)
        with self.assertRaises(ValueError):
            result.apply(actions=np.zeros((3, 2)))

    def test_remap_monotonic(self):
        """步骤重映射在整段上单调不减且压缩帧号落在合法范围。"""
        result = compact_trajectory(self.frames, motion=self.motion, gripper=self.gripper)
        mapped = [result.remap_step(step) for step in range(self.frames)]
        self.assertTrue(all(b >= a for a, b in zip(mapped, mapped[1:])))
        self.assertEqual(mapped[0], 0)
        self.assertEqual(mapped[-1], result.keep_indices.size - 1)

    def test_pin_out_of_range_rejected(self):
        """越界保护帧直接报错，避免静默丢事件。"""
        with self.assertRaises(ValueError):
            compact_trajectory(self.frames, motion=self.motion, pin_indices=[self.frames])

    def test_signal_length_mismatch_rejected(self):
        """信号帧数与原帧数不符时报错。"""
        with self.assertRaises(ValueError):
            compact_trajectory(self.frames, motion={"short": np.zeros((3, 2))})
        with self.assertRaises(ValueError):
            compact_trajectory(self.frames, velocity={"short": np.zeros((3, 2))})

    def test_constant_nonzero_velocity_preserved_while_zero_static_trimmed(self):
        """恒速非零速度段（含末步落地帧 t+1）100% 保留，零速静止段正常裁剪。"""
        frames = 120
        actions = np.zeros((frames, 5))
        actions[30:70, 2] = 0.35  # 连续 40 帧恒定角速度，相邻帧差为 0
        result = compact_trajectory(
            frames,
            motion={"action": actions},
            velocity={"base": actions[:, :3]},
            motion_tol=0.002,
            velocity_tol=0.002,
        )
        keep = set(int(i) for i in result.keep_indices)
        # 29 (起动前帧) 到 70 (第 69 步推动的落地帧) 必须全部保留
        for idx in range(29, 71):
            self.assertIn(idx, keep)
        self.assertEqual(result.stats["velocity_signals"], ["base"])
        # 前后零速静止段仍被正常裁剪
        self.assertGreater(result.stats["trimmed_static_runs"], 0)
        self.assertNotIn(15, keep)
        self.assertNotIn(95, keep)

    def test_velocity_combined_with_motion_signals(self):
        """速度与位置信号同时参与保活时取并集。"""
        frames = 80
        pos = np.zeros((frames, 2))
        pos[10:20, 0] = np.linspace(0.0, 1.0, 10)
        vel = np.zeros((frames, 3))
        vel[45:60, 2] = -0.35
        result = compact_trajectory(frames, motion={"pos": pos}, velocity={"base": vel})
        keep = set(int(i) for i in result.keep_indices)
        for idx in range(9, 20):
            self.assertIn(idx, keep)
        for idx in range(45, 61):
            self.assertIn(idx, keep)
        self.assertNotIn(32, keep)


@unittest.skipUnless(REAL_RECORDING.is_file(), f"缺少真实 L3 录制：{REAL_RECORDING}")
class RealL3WindowTests(unittest.TestCase):
    """真实 L3 录制核心运动段的压缩比与事件零丢失校验。"""

    WINDOW = (3800, 7700)
    GRIPPER_COLUMNS = (20, 21)

    @classmethod
    def setUpClass(cls):
        import h5py

        with h5py.File(REAL_RECORDING, "r") as handle:
            group = handle["data"]["demo_0"]
            start, end = cls.WINDOW
            cls.actions = np.asarray(group["action"][start:end + 1], dtype=np.float64)

    def test_real_window_compresses_without_losing_events(self):
        """压缩后帧数显著下降，且夹爪变化窗口与运动帧全部保留。"""
        gripper = self.actions[:, list(self.GRIPPER_COLUMNS)]
        deltas = frame_deltas(self.actions)
        changes = gripper_state_changes(gripper, dead_band=DEFAULT_GRIPPER_TOL)
        pins = [int(index) for index in changes]
        result: TrajectoryCompaction = compact_trajectory(
            self.actions.shape[0], motion={"action": self.actions}, gripper=gripper,
            pin_indices=pins)
        keep = set(int(index) for index in result.keep_indices)
        self.assertEqual(keep & {0, self.actions.shape[0] - 1}, {0, self.actions.shape[0] - 1})
        self.assertLess(result.stats["ratio"], 0.9)
        for index in changes:
            for offset in range(-2, 3):
                target = int(index) + offset
                if 0 <= target < self.actions.shape[0]:
                    self.assertIn(target, keep)
        for index in np.flatnonzero(deltas > 1e-3):
            self.assertIn(int(index), keep)
        dropped = [index for index in range(self.actions.shape[0]) if index not in keep]
        self.assertTrue(dropped, "真实窗口应至少裁掉一帧静止帧")
        for index in dropped:
            self.assertLessEqual(deltas[index], 1e-3)


if __name__ == "__main__":
    unittest.main()
