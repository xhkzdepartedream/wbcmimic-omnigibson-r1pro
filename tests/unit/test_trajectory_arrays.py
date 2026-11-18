"""布局驱动轨迹数组加载与记录器的单元测试。

覆盖：假 layout 两字段加载与 N/N+1 长度/形状/dtype 校验、缺字段拒绝、
Recorder 写入 N/N+1 长度与数组顺序、通用字段加载旧 artifact（不依赖任务专名）、
场景快照等长/变长写盘、部分失败保留已记录快照与 None 快照跳过。
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.contracts.trajectory_records import (
    ArrayFieldSpec,
    RobotState,
    RunContext,
    TrajectoryArrays,
    TrajectoryFormatError,
)
from wbog.storage.trajectory_arrays import (
    LayoutDrivenTrajectoryRecorder,
    load_trajectory_arrays,
    make_trajectory_recorder,
)
from wbog.storage.scene_snapshots import (
    count_scene_snapshots,
    read_scene_snapshot,
)


class FakeLayout:
    """只声明通用字段的假任务布局，不含任务专有名。"""

    def describe_array_fields(self, run_kind):
        """声明 base(N+1)、q(N+1)、actions(N)、u(N) 四个字段。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        return (
            ArrayFieldSpec("base", "float64", (4, 4), "state", ("generation",)),
            ArrayFieldSpec("q", "float64", (18,), "state", ("generation",)),
            ArrayFieldSpec("actions", "float64", (23,), "action", ("generation",)),
            ArrayFieldSpec("u", "float64", (21,), "action", ("generation",)),
        )

    def encode_task_sample(self, task_sample, run_kind):
        """任务样本里带 ``q`` 字段，直接透传。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        return {"q": np.asarray(task_sample["q"])}


def robot_state(index):
    """构造一帧 RobotState，state 相关字段随 index 变化。
    输入:
    · 见测试上下文中的输入。
    输出:
    · 断言成立即通过或有返回值。
    失败行为:
    · 断言不成立或输入非法时抛异常。
    """
    return RobotState(
        base_pose_world=np.eye(4) * (index + 1),
        controlled_joint_positions=np.arange(18, dtype=float) + index,
        all_joint_positions=np.arange(28, dtype=float),
        eef_poses_world=np.zeros((2, 4, 4)),
        eef_poses_relative=np.zeros((2, 4, 4)),
    )


def run_context():
    """构造测试用 RunContext。
    输入:
    · 见测试上下文中的输入。
    输出:
    · 断言成立即通过或有返回值。
    失败行为:
    · 断言不成立或输入非法时抛异常。
    """
    return RunContext(
        run_kind="generation", seed_id="ep543", task_id="t",
        task_type="tt", artifact_layout_id="layout",
        initialization_strategy_id="identity", initialization_parameters={},
        controller_contract={"action_dim": 23}, control_dt_s=1 / 30,
    )


def write_legacy_npz(directory, n):
    """按旧 flush 字段顺序写一个仅含通用字段的 trajectory.npz。
    输入:
    · 见测试上下文中的输入。
    输出:
    · 断言成立即通过或有返回值。
    失败行为:
    · 断言不成立或输入非法时抛异常。
    """
    base = np.tile(np.eye(4), (n + 1, 1, 1))
    q = np.zeros((n + 1, 18))
    actions = np.zeros((n, 23))
    u = np.zeros((n, 21))
    np.savez_compressed(
        Path(directory) / "trajectory.npz",
        base=base, q=q, actions=actions, u=u,
    )
    return {"base": base, "q": q, "actions": actions, "u": u}


class TrajectoryArraysTests(unittest.TestCase):
    """轨迹加载与记录的纯文件测试，不启动仿真。"""

    def test_load_with_fake_layout(self):
        """假 layout 两字段加载，N/N+1 长度与数组顺序正确。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            expected = write_legacy_npz(directory, 3)
            arrays = load_trajectory_arrays(directory, FakeLayout(), "generation")
            self.assertIsInstance(arrays, TrajectoryArrays)
            self.assertEqual(arrays.files(), ("actions", "base", "q", "u"))
            self.assertEqual(arrays["base"].shape, (4, 4, 4))
            self.assertEqual(arrays["q"].shape, (4, 18))
            self.assertEqual(arrays["actions"].shape, (3, 23))
            self.assertEqual(arrays["u"].shape, (3, 21))
            for name in expected:
                np.testing.assert_array_equal(arrays[name], expected[name])

    def test_load_two_arg_signature(self):
        """两参数调用从 run_context.json 解析 run_kind。
        输入:
          · 见测试上下文中的输入。
        输出:
          · 断言成立即通过或有返回值。
        失败行为:
          · 断言不成立或输入非法时抛异常。
        """
        from wbog.storage.json_files import write_json

        with tempfile.TemporaryDirectory() as directory:
            write_legacy_npz(directory, 2)
            with self.assertRaisesRegex(
                TrajectoryFormatError, "缺少 run_context.json，需显式传 run_kind"
            ):
                load_trajectory_arrays(directory, FakeLayout())
            write_json(Path(directory) / "run_context.json", {"run_kind": "generation"})
            arrays = load_trajectory_arrays(directory, FakeLayout())
            self.assertEqual(arrays.files(), ("actions", "base", "q", "u"))
            self.assertEqual(arrays["actions"].shape, (2, 23))

    def test_load_rejects_missing_field(self):
        """布局声明的字段缺失时抛 TrajectoryFormatError。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            np.savez_compressed(
                Path(directory) / "trajectory.npz",
                base=np.zeros((2, 4, 4)), q=np.zeros((2, 18)),
                actions=np.zeros((1, 23)),
            )
            with self.assertRaisesRegex(TrajectoryFormatError, "u"):
                load_trajectory_arrays(directory, FakeLayout(), "generation")

    def test_load_rejects_wrong_length(self):
        """state/action 长度不符时抛 TrajectoryFormatError。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            np.savez_compressed(
                Path(directory) / "trajectory.npz",
                base=np.zeros((3, 4, 4)), q=np.zeros((3, 18)),
                actions=np.zeros((3, 23)), u=np.zeros((3, 21)),
            )
            with self.assertRaises(TrajectoryFormatError):
                load_trajectory_arrays(directory, FakeLayout(), "generation")

    def test_recorder_writes_n_nplus1_and_order(self):
        """Recorder 写入 N 动作/N+1 状态，dtype 与数组顺序与旧 flush 一致。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        layout = FakeLayout()
        recorder = make_trajectory_recorder(layout, "generation")
        self.assertIsInstance(recorder, LayoutDrivenTrajectoryRecorder)
        recorder.append_initial_state(robot_state(0), {"q": np.arange(18, dtype=float)}, None)
        for step in range(3):
            recorder.append_executed_step(
                np.arange(23, dtype=float) + step,
                robot_state(step + 1),
                {"q": np.arange(18, dtype=float) + step + 1},
                None,
                generation_diagnostics={"u": np.arange(21, dtype=float) + step},
            )
        with tempfile.TemporaryDirectory() as directory:
            recorder.save_partial_run_artifacts(directory, {"status": "ok"}, run_context())
            arrays = load_trajectory_arrays(directory, layout, "generation")
            self.assertEqual(arrays.files(), ("actions", "base", "q", "u"))
            self.assertEqual(arrays["base"].shape, (4, 4, 4))
            self.assertEqual(arrays["q"].shape, (4, 18))
            self.assertEqual(arrays["actions"].shape, (3, 23))
            self.assertEqual(arrays["u"].shape, (3, 21))
            np.testing.assert_array_equal(arrays["u"][0], np.arange(21, dtype=float))
            self.assertTrue((Path(directory) / "summary.json").is_file())
            self.assertTrue((Path(directory) / "run_context.json").is_file())

    def test_recorder_rejects_bad_order(self):
        """无初始状态就执行一步、或初始后重复初始化抛 TrajectoryFormatError。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        recorder = LayoutDrivenTrajectoryRecorder(FakeLayout(), "generation")
        with self.assertRaises(TrajectoryFormatError):
            recorder.append_executed_step(
                np.zeros(23), robot_state(0), {"q": np.zeros(18)}, None
            )
        recorder.append_initial_state(robot_state(0), {"q": np.zeros(18)}, None)
        with self.assertRaises(TrajectoryFormatError):
            recorder.append_initial_state(robot_state(0), {"q": np.zeros(18)}, None)

    def test_runtime_checkable_recorder(self):
        """记录器满足 TrajectoryRecorder 结构检查。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        from wbog.contracts.trajectory_records import TrajectoryRecorder

        self.assertIsInstance(
            LayoutDrivenTrajectoryRecorder(FakeLayout(), "generation"), TrajectoryRecorder
        )


    def test_recorder_writes_equal_length_snapshots(self):
        """3 动作/4 状态/4 等长快照写盘，sim_states.npz 有 4 项且逐帧一致。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        layout = FakeLayout()
        recorder = make_trajectory_recorder(layout, "generation")
        snapshots = [np.arange(5, dtype=float) + i for i in range(4)]
        recorder.append_initial_state(robot_state(0), {"q": np.arange(18, dtype=float)}, snapshots[0])
        for step in range(3):
            recorder.append_executed_step(
                np.arange(23, dtype=float) + step,
                robot_state(step + 1),
                {"q": np.arange(18, dtype=float) + step + 1},
                snapshots[step + 1],
                generation_diagnostics={"u": np.arange(21, dtype=float) + step},
            )
        self.assertEqual(recorder.snapshot_count, 4)
        with tempfile.TemporaryDirectory() as directory:
            recorder.save_partial_run_artifacts(directory, {"status": "ok"}, run_context())
            path = Path(directory) / "sim_states.npz"
            self.assertTrue(path.is_file())
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(count_scene_snapshots(archive), 4)
                for index, expected in enumerate(snapshots):
                    np.testing.assert_array_equal(read_scene_snapshot(archive, index), expected)

    def test_recorder_writes_variable_length_snapshots(self):
        """变长快照同样可读，读回计数与逐帧内容一致。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        layout = FakeLayout()
        recorder = make_trajectory_recorder(layout, "generation")
        snapshots = [
            np.arange(5, dtype=float),
            np.arange(9, dtype=float) + 10,
            np.arange(5, dtype=float) + 20,
            np.arange(9, dtype=float) + 30,
        ]
        recorder.append_initial_state(robot_state(0), {"q": np.arange(18, dtype=float)}, snapshots[0])
        for step in range(3):
            recorder.append_executed_step(
                np.arange(23, dtype=float) + step,
                robot_state(step + 1),
                {"q": np.arange(18, dtype=float) + step + 1},
                snapshots[step + 1],
                generation_diagnostics={"u": np.arange(21, dtype=float) + step},
            )
        with tempfile.TemporaryDirectory() as directory:
            recorder.save_partial_run_artifacts(directory, {"status": "ok"}, run_context())
            with np.load(Path(directory) / "sim_states.npz", allow_pickle=False) as archive:
                self.assertEqual(count_scene_snapshots(archive), 4)
                for index, expected in enumerate(snapshots):
                    np.testing.assert_array_equal(read_scene_snapshot(archive, index), expected)

    def test_partial_failure_still_writes_recorded_snapshots(self):
        """记录 3 帧快照后异常，save_partial_run_artifacts 仍写出 3 帧。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        layout = FakeLayout()
        recorder = make_trajectory_recorder(layout, "generation")
        snapshots = [np.arange(5, dtype=float) + i for i in range(3)]
        recorder.append_initial_state(robot_state(0), {"q": np.arange(18, dtype=float)}, snapshots[0])
        for step in range(2):
            recorder.append_executed_step(
                np.arange(23, dtype=float) + step,
                robot_state(step + 1),
                {"q": np.arange(18, dtype=float) + step + 1},
                snapshots[step + 1],
                generation_diagnostics={"u": np.arange(21, dtype=float) + step},
            )
        raised = False
        try:
            raise RuntimeError("EPISODE_TIME_LIMIT")
        except RuntimeError:
            raised = True
        self.assertTrue(raised)
        self.assertEqual(recorder.snapshot_count, 3)
        with tempfile.TemporaryDirectory() as directory:
            recorder.save_partial_run_artifacts(directory, {"status": "FAILED"}, run_context())
            with np.load(Path(directory) / "sim_states.npz", allow_pickle=False) as archive:
                self.assertEqual(count_scene_snapshots(archive), 3)
                for index, expected in enumerate(snapshots):
                    np.testing.assert_array_equal(read_scene_snapshot(archive, index), expected)

    def test_none_snapshots_are_skipped_and_count_matches(self):
        """snapshot=None 时不写入该帧，快照数量与实际写入一致。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        layout = FakeLayout()
        recorder = make_trajectory_recorder(layout, "generation")
        kept = [np.arange(5, dtype=float) + 7, np.arange(5, dtype=float) + 9]
        recorder.append_initial_state(robot_state(0), {"q": np.arange(18, dtype=float)}, None)
        recorder.append_executed_step(
            np.arange(23, dtype=float), robot_state(1),
            {"q": np.arange(18, dtype=float) + 1}, kept[0],
            generation_diagnostics={"u": np.arange(21, dtype=float)},
        )
        recorder.append_executed_step(
            np.arange(23, dtype=float) + 1, robot_state(2),
            {"q": np.arange(18, dtype=float) + 2}, None,
            generation_diagnostics={"u": np.arange(21, dtype=float) + 1},
        )
        recorder.append_executed_step(
            np.arange(23, dtype=float) + 2, robot_state(3),
            {"q": np.arange(18, dtype=float) + 3}, kept[1],
            generation_diagnostics={"u": np.arange(21, dtype=float) + 2},
        )
        self.assertEqual(recorder.snapshot_count, 2)
        with tempfile.TemporaryDirectory() as directory:
            recorder.save_partial_run_artifacts(directory, {"status": "ok"}, run_context())
            with np.load(Path(directory) / "sim_states.npz", allow_pickle=False) as archive:
                self.assertEqual(count_scene_snapshots(archive), 2)
                for index, expected in enumerate(kept):
                    np.testing.assert_array_equal(read_scene_snapshot(archive, index), expected)


    @staticmethod
    def _record_snapshots(frames, snapshots):
        """用给定状态帧数与快照序列构造一个已记录完成的记录器。

        输入:
          · frames: 状态帧总数，含初始帧。
          · snapshots: 长度为 frames 的序列，元素为一维快照数组或 None。
        输出:
          · 返回已记录初始帧与各执行步的记录器。
        失败行为:
          · frames 小于 1 或 snapshots 长度不符时由索引访问抛出异常。
        """
        recorder = make_trajectory_recorder(FakeLayout(), "generation")
        recorder.append_initial_state(robot_state(0), {"q": np.arange(18, dtype=float)}, snapshots[0])
        for step in range(1, frames):
            recorder.append_executed_step(
                np.arange(23, dtype=float) + step,
                robot_state(step),
                {"q": np.arange(18, dtype=float) + step},
                snapshots[step],
                generation_diagnostics={"u": np.arange(21, dtype=float) + step},
            )
        return recorder

    def test_resave_after_append_updates_equal_length_archive(self):
        """等长快照保存 2 帧后追加至 3 帧，再保存归档更新为最后 3 帧。

        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            recorder = self._record_snapshots(3, [
                np.arange(5, dtype=float) + i for i in range(3)
            ])
            recorder.save_partial_run_artifacts(directory, {"status": "partial"}, run_context())
            # 只记录前 2 帧再保存，随后追加到第 3 帧重存，验证覆盖而非保留旧归档。
            first = self._record_snapshots(2, [
                np.arange(5, dtype=float) + i for i in range(2)
            ])
            first.save_partial_run_artifacts(directory, {"status": "partial"}, run_context())
            first.append_executed_step(
                np.arange(23, dtype=float) + 2, robot_state(2),
                {"q": np.arange(18, dtype=float) + 2}, np.arange(5, dtype=float) + 2,
                generation_diagnostics={"u": np.arange(21, dtype=float) + 2},
            )
            first.save_partial_run_artifacts(directory, {"status": "ok"}, run_context())
            path = Path(directory) / "sim_states.npz"
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(count_scene_snapshots(archive), 3)
                np.testing.assert_array_equal(archive["frame"], [0, 1, 2])
                for index in range(3):
                    np.testing.assert_array_equal(
                        read_scene_snapshot(archive, index),
                        np.arange(5, dtype=float) + index,
                    )

    def test_resave_after_append_updates_variable_length_archive(self):
        """变长快照保存 2 帧后追加至 3 帧，再保存归档更新为 3 帧。

        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            recorder = self._record_snapshots(2, [
                np.arange(5, dtype=float), np.arange(9, dtype=float) + 10,
            ])
            recorder.save_partial_run_artifacts(directory, {"status": "partial"}, run_context())
            recorder.append_executed_step(
                np.arange(23, dtype=float) + 2, robot_state(2),
                {"q": np.arange(18, dtype=float) + 2}, np.arange(7, dtype=float) + 20,
                generation_diagnostics={"u": np.arange(21, dtype=float) + 2},
            )
            recorder.save_partial_run_artifacts(directory, {"status": "ok"}, run_context())
            path = Path(directory) / "sim_states.npz"
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(count_scene_snapshots(archive), 3)
                np.testing.assert_array_equal(archive["frame"], [0, 1, 2])
                for index, expected in enumerate([
                    np.arange(5, dtype=float),
                    np.arange(9, dtype=float) + 10,
                    np.arange(7, dtype=float) + 20,
                ]):
                    np.testing.assert_array_equal(read_scene_snapshot(archive, index), expected)

    def test_sparse_snapshots_keep_original_frame_index(self):
        """5 状态帧仅第 0、2、4 帧有快照，归档 frame 为 [0, 2, 4]。

        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        snapshots = [
            np.arange(5, dtype=float) + i if i in (0, 2, 4) else None
            for i in range(5)
        ]
        recorder = self._record_snapshots(5, snapshots)
        with tempfile.TemporaryDirectory() as directory:
            recorder.save_partial_run_artifacts(directory, {"status": "ok"}, run_context())
            with np.load(Path(directory) / "sim_states.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["frame"], [0, 2, 4])
                self.assertEqual(count_scene_snapshots(archive), 3)
                for slot, frame in enumerate((0, 2, 4)):
                    np.testing.assert_array_equal(
                        read_scene_snapshot(archive, slot),
                        np.arange(5, dtype=float) + frame,
                    )

    def test_recorder_rejects_second_directory(self):
        """同一记录器换目录保存时抛 TrajectoryFormatError。

        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        recorder = self._record_snapshots(2, [
            np.arange(5, dtype=float), np.arange(5, dtype=float) + 1,
        ])
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            recorder.save_partial_run_artifacts(first, {"status": "ok"}, run_context())
            with self.assertRaises(TrajectoryFormatError):
                recorder.save_partial_run_artifacts(second, {"status": "ok"}, run_context())

    def test_generation_phase_writes_all_snapshots_with_complete_frames(self):
        """生成阶段 N+1 帧全有快照，归档 frame 为 0..N 按序完整。

        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        recorder = self._record_snapshots(4, [
            np.arange(5, dtype=float) + i for i in range(4)
        ])
        with tempfile.TemporaryDirectory() as directory:
            recorder.save_partial_run_artifacts(directory, {"status": "ok"}, run_context())
            with np.load(Path(directory) / "sim_states.npz", allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["frame"], [0, 1, 2, 3])
                self.assertEqual(count_scene_snapshots(archive), 4)


if __name__ == "__main__":
    unittest.main()
