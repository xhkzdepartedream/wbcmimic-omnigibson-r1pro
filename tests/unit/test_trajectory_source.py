"""通用源轨迹解码层单测：抓取边沿跟踪、npz 往返与阶段检测转发。"""

from __future__ import annotations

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
from wbog.tasks.pnp_lunchbox.setup import phases as pnp_phases
from wbog.tasks.pnp_lunchbox.setup import source_path as pnp_source_path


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

    def test_task_module_aliases_are_same_objects(self):
        """任务层保留的公开名必须指向通用层同一实现，不能各留一份。"""
        self.assertIs(pnp_source_path.PnpSourcePath, DecodedSourcePath)
        self.assertIs(pnp_source_path.save_source_path_npz, save_source_path_npz)
        self.assertIs(pnp_source_path.load_source_path_npz, load_source_path_npz)
        self.assertIs(pnp_phases.detect_phase_steps, trajectory_source.detect_phase_steps)


class PhaseStepForwardingTests(unittest.TestCase):
    """阶段检测下沉后仍能通过任务层导出名工作。"""

    def test_detects_close_latch_and_release(self):
        """闭爪 → 挂上 → 开爪 三边界按首帧给出。"""
        gripper = np.array([[1.0, 1.0], [1.0, -1.0], [1.0, -1.0], [1.0, 1.0]])
        held = np.array([False, False, True, True])
        self.assertEqual(pnp_phases.detect_phase_steps(gripper, held, active_arm="right"),
                         (1, 2, 3))

    def test_rejects_unknown_arm(self):
        """未知手臂名直接报错，不静默选默认臂。"""
        gripper = np.array([[1.0, 1.0], [-1.0, 1.0]])
        held = np.array([False, True])
        with self.assertRaises(ValueError):
            pnp_phases.detect_phase_steps(gripper, held, active_arm="middle")


if __name__ == "__main__":
    unittest.main()
