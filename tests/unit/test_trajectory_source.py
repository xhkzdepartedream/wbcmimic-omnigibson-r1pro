"""通用源轨迹解码层单测：抓取边沿跟踪、npz 往返与阶段检测转发。"""

from __future__ import annotations

import json
import os
import sys
from unittest import mock
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.runtime.sim import trajectory_source
from wbog.runtime.sim.trajectory_source import (
    DecodedSourcePath,
    GraspEdgeTracker,
    load_source_path_npz,
    save_source_path_npz,
)
from wbog.data.storage import prefix_cache
from wbog.data.storage.prefix_cache import (
    SOURCE_NPZ_NAME,
    load_source_entry,
    source_fingerprint,
    store_source_entry,
)


class GraspEdgeTrackerTests(unittest.TestCase):
    """抓取边沿跟踪：首次挂上记抓取，之后首次脱手记释放，抖动不覆写。"""

    def test_single_grasp_then_release(self):
        """一次完整的抓-放只记一条边沿。"""
        tracker = GraspEdgeTracker()
        events = [tracker.update(held, step, step + 100) for step, held in
                  enumerate([False, True, True, False, False])]
        self.assertEqual([e for e in events],
                         [(False, False), (True, False), (False, False), (False, True), (False, False)])
        self.assertEqual((tracker.grasp_step, tracker.release_step), (1, 3))
        self.assertEqual((tracker.grasp_source, tracker.release_source), (101, 103))
        self.assertFalse(tracker.held_before)

    def test_release_without_grasp_is_ignored(self):
        """从未抓到就脱手（held 恒 False）不产生任何边沿。"""
        tracker = GraspEdgeTracker()
        for step in range(4):
            self.assertEqual(tracker.update(False, step), (False, False))
        self.assertIsNone(tracker.grasp_step)
        self.assertIsNone(tracker.release_step)

    def test_second_closure_does_not_overwrite_edges(self):
        """二次闭合/二次张开都不覆写首次记录的抓取与释放步。"""
        tracker = GraspEdgeTracker()
        for step, held in enumerate([False, True, False, True, False]):
            tracker.update(held, step)
        self.assertEqual((tracker.grasp_step, tracker.release_step), (1, 2))

    def test_source_index_optional(self):
        """不给源帧号时 ``*_source`` 保持 None 而不是猜一个值。"""
        tracker = GraspEdgeTracker()
        tracker.update(True, 5)
        tracker.update(False, 9)
        self.assertEqual((tracker.grasp_step, tracker.release_step), (5, 9))
        self.assertIsNone(tracker.grasp_source)
        self.assertIsNone(tracker.release_source)


class SourcePathRoundTripTests(unittest.TestCase):
    """``DecodedSourcePath`` 落盘与还原必须逐字段一致。"""

    def _path(self) -> DecodedSourcePath:
        """构造一份字段齐全的小路径（2 帧）。"""
        return DecodedSourcePath(
            actions=np.arange(6, dtype=np.float64).reshape(2, 3),
            targets=np.tile(np.eye(4), (2, 2, 1, 1)),
            targets_before=np.tile(np.eye(4), (2, 2, 1, 1)),
            targets_after=np.tile(np.eye(4), (2, 2, 1, 1)),
            measured_eef=np.tile(np.eye(4), (2, 2, 1, 1)),
            object_pose=np.tile(np.eye(4), (2, 1, 1)),
            box_pose=np.tile(np.eye(4), (2, 1, 1)),
            base_pose=np.tile(np.eye(4), (2, 1, 1)),
            gripper=np.array([[1.0, 1.0], [-1.0, 1.0]]),
            grasp_step=1,
            release_step=None,
            decode_errors={"chosen": "before"},
            close_start=1,
            release_start=None,
        )

    def test_npz_round_trip_preserves_arrays_and_steps(self):
        """落盘再读回：数组逐位一致，``None`` 与整型边界正确还原。"""
        path = self._path()
        with tempfile.TemporaryDirectory() as tmp:
            target = save_source_path_npz(tmp, path)
            self.assertEqual(target, str(Path(tmp) / "source_path.npz"))
            restored = load_source_path_npz(target)

        for name in ("actions", "targets", "targets_before", "targets_after",
                     "measured_eef", "object_pose", "box_pose", "base_pose", "gripper"):
            np.testing.assert_array_equal(getattr(restored, name), getattr(path, name))
        self.assertEqual((restored.grasp_step, restored.release_step), (1, None))
        self.assertEqual((restored.close_start, restored.release_start), (1, None))
        self.assertEqual(restored.decode_errors, {})


class PhaseStepForwardingTests(unittest.TestCase):
    """阶段检测下沉后仍能通过任务层导出名工作。"""

    def test_detects_close_latch_and_release(self):
        """闭爪 → 挂上 → 开爪 三边界按首帧给出。"""
        gripper = np.array([[1.0, 1.0], [1.0, -1.0], [1.0, -1.0], [1.0, 1.0]])
        held = np.array([False, False, True, True])
        self.assertEqual(trajectory_source.detect_phase_steps(gripper, held, active_arm="right"),
                         (1, 2, 3))

    def test_rejects_unknown_arm(self):
        """未知手臂名直接报错，不静默选默认臂。"""
        gripper = np.array([[1.0, 1.0], [-1.0, 1.0]])
        held = np.array([False, True])
        with self.assertRaises(ValueError):
            trajectory_source.detect_phase_steps(gripper, held, active_arm="middle")

    def test_default_arm_detects_close_latch_release(self):
        """不传 active_arm 时按默认臂给出三边界。"""
        gripper = np.array([
            [1., 1.], [1., 1.], [1., -1.], [1., -1.], [1., 1.],
        ])
        held = np.array([False, False, False, True, True])
        self.assertEqual(trajectory_source.detect_phase_steps(gripper, held), (2, 3, 4))

    def test_missing_boundaries_raise(self):
        """缺少闭爪或挂上边沿时 fail-closed 报错。"""
        gripper = np.ones((4, 2))
        held = np.array([False, False, True, True])
        with self.assertRaises(ValueError):
            trajectory_source.detect_phase_steps(gripper, held)
        gripper = np.tile([1., -1.], (3, 1))
        with self.assertRaises(ValueError):
            trajectory_source.detect_phase_steps(gripper, np.array([False, False, True]))


def _fake_hdf5(directory: str, name: str = "ep.hdf5", payload: bytes = b"episode") -> str:
    """写一个占位 HDF5 文件并返回路径。"""
    path = Path(directory) / name
    path.write_bytes(payload)
    return str(path)


def _source_path(frames: int = 4) -> DecodedSourcePath:
    """构造一份字段齐全的小 ``DecodedSourcePath``。"""
    steps = frames
    return DecodedSourcePath(
        actions=np.arange(steps * 23, dtype=np.float32).reshape(steps, 23),
        targets=np.arange(steps * 2 * 4 * 4, dtype=np.float32).reshape(steps, 2, 4, 4),
        targets_before=np.zeros((steps, 2, 4, 4), dtype=np.float32),
        targets_after=np.ones((steps, 2, 4, 4), dtype=np.float32),
        measured_eef=np.zeros((steps, 2, 4, 4), dtype=np.float32),
        object_pose=np.zeros((steps, 4, 4), dtype=np.float64),
        box_pose=np.zeros((steps, 4, 4), dtype=np.float64),
        base_pose=np.zeros((steps, 4, 4), dtype=np.float64),
        gripper=np.zeros((steps, 2), dtype=np.float32),
        grasp_step=None,
        release_step=3,
        decode_errors={"eef": 0.5},
        close_start=None,
        release_start=2,
    )


class PhysicalSourceTests(unittest.TestCase):
    """显式物理双臂解码的首尾、异常回落与吸附抓取隔离。"""

    def test_fast_source_preserves_full_boundary_and_fallback(self):
        """四帧内仅第二帧成功直写；模拟第三帧注入失败必须全量恢复。"""
        from wbog.runtime.sim.environment import L3_REVIEW

        robot = mock.Mock(grasping_mode="physical", _ag_obj_in_hand={})
        obj = mock.Mock()
        obj.name = "payload"
        obj.get_position.return_value = np.zeros(3)
        obj.get_orientation.return_value = np.array([0., 0., 0., 1.])
        env = mock.Mock()
        env.scene.objects, env.scene.robots = [obj], [robot]
        runtime, og = mock.Mock(), mock.Mock()
        eef = {arm: np.eye(4) for arm in trajectory_source.ARMS}
        runtime.read.return_value = {"eef": eef}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(
                os.environ, {"WBOG_FAST_L3": "1"}), mock.patch.dict(
                sys.modules, {"omnigibson": og, "torch": mock.Mock()}), mock.patch(
                "wbog.runtime.sim.environment.FlatStateFastInjector") as factory, mock.patch.multiple(
                trajectory_source,
                capture_robot_state=mock.Mock(return_value=mock.Mock(base_pose_world=np.eye(4))),
                command_eef_targets=mock.Mock(return_value=eef),
                finger_command_from_action=mock.Mock(return_value=0.0)):
            for flag, review, mode, fast in (
                (None, False, "physical", False), ("1", False, "physical", True),
                (None, True, "physical", True), (None, True, "assisted", False),
                ("1", False, "assisted", False),
            ):
                with self.subTest(flag=flag, review=review, mode=mode):
                    if flag is None:
                        os.environ.pop("WBOG_FAST_L3", None)
                    else:
                        os.environ["WBOG_FAST_L3"] = flag
                    token = L3_REVIEW.set(({}, mock.Mock()) if review else None)
                    robot.grasping_mode = mode
                    og.sim.load_state.reset_mock()
                    factory.reset_mock()
                    factory.return_value.inject.side_effect = [True, False]
                    try:
                        trajectory_source.record_source_path_from_hdf5_states(
                            env, runtime, _source_path().actions, range(4), obj.name, None, d,
                            active_arm="both", phase_override=(1, 3))
                    finally:
                        L3_REVIEW.reset(token)
                    self.assertEqual(og.sim.load_state.call_count, 3 if fast else 4)
                    self.assertEqual(factory.return_value.inject.call_args_list, [
                        mock.call(1, previous=None), mock.call(2, previous=1)] if fast else [])


class PrefixCacheTests(unittest.TestCase):
    """缓存的纯文件测试，不建仿真。"""

    def test_fingerprint_tracks_inputs(self):
        """指纹随帧区间、手臂与 HDF5 文件内容变化。

        """
        with tempfile.TemporaryDirectory() as directory:
            hdf5 = _fake_hdf5(directory)
            base = dict(hdf5_path=hdf5, start=400, end=1190, active_arm="left",
                        object_name="packing_box_210", box_name="packing_box_210",
                        source_mode="hdf5_states")
            digest = source_fingerprint(**base)
            self.assertEqual(digest, source_fingerprint(**base))
            self.assertNotEqual(digest, source_fingerprint(**{**base, "start": 401}))
            self.assertNotEqual(digest, source_fingerprint(**{**base, "active_arm": "right"}))
            Path(hdf5).write_bytes(b"episode-2")
            os.utime(hdf5, (1_700_000_000, 1_700_000_000))
            self.assertNotEqual(digest, source_fingerprint(**base))

    def test_source_entry_roundtrip_keeps_none_sentinels(self):
        """源路径往返后数组一致，``None`` 哨兵不被写成 0。

        """
        with tempfile.TemporaryDirectory() as directory:
            digest = "a" * 64
            source = _source_path()
            store_source_entry(directory, digest, source=source,
                               saver=lambda target: save_source_path_npz(target, source))
            meta, loaded = load_source_entry(directory, digest, load_source_path_npz)
            self.assertIsNotNone(meta)
            self.assertIsNotNone(loaded)
            self.assertIsNone(loaded.grasp_step)
            self.assertEqual(loaded.release_step, 3)
            self.assertEqual(loaded.close_start, None)
            self.assertEqual(loaded.release_start, 2)
            self.assertEqual(loaded.decode_errors, {"eef": 0.5})
            np.testing.assert_array_equal(loaded.actions, source.actions)
            np.testing.assert_array_equal(loaded.targets, source.targets)
            self.assertTrue((Path(directory) / digest[:16] / SOURCE_NPZ_NAME).is_file())

    def test_decode_errors_survive_string_values(self):
        """`source_path.json` 含 `mode`/`grasp_source` 这类字符串时仍须原样往返。

        失败行为: 断言不成立时抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as directory:
            source = _source_path()
            source.decode_errors = {
                "mode": "hdf5_states",
                "grasp_source": "object_motion_fallback",
                "position_mean_m": 0.0031,
            }
            digest = prefix_cache.fingerprint({"probe": "decode_errors"})
            store_source_entry(
                directory, digest, source=source,
                saver=lambda target: save_source_path_npz(target, source))
            _, loaded = load_source_entry(directory, digest, load_source_path_npz)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.decode_errors, source.decode_errors)


    def test_missing_or_corrupt_meta_returns_miss(self):
        """元信息缺失或损坏时一律回退为未命中，不抛异常。

        """
        with tempfile.TemporaryDirectory() as directory:
            digest = "c" * 64
            meta, loaded = load_source_entry(directory, digest, load_source_path_npz)
            self.assertIsNone(meta)
            self.assertIsNone(loaded)
            entry = prefix_cache.entry_dir(directory, digest)
            entry.mkdir(parents=True)
            (entry / prefix_cache.META_NAME).write_text("{not json", encoding="utf-8")
            self.assertIsNone(prefix_cache.read_meta(directory, digest))
            (entry / prefix_cache.META_NAME).write_text(
                json.dumps({"format": 999, "digest": digest}), encoding="utf-8")
            self.assertIsNone(prefix_cache.read_meta(directory, digest))


if __name__ == "__main__":
    unittest.main()
