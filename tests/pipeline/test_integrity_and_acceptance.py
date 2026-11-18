"""通用完整性与组合验收的测试：六类结构失败与结论篡改保护。

全部用合成数组，不读真实运行、不启动仿真。夹具 ``make_trace`` 造一段最小但自洽的
生成轨迹，各测试只破坏其中一处再断言失败原因。
"""
import unittest

import numpy as np

from wbog.contracts.task_hooks import TaskAssessment
from wbog.contracts.trajectory_records import (
    ArrayFieldSpec,
    IntegrityReport,
    TrajectoryArrays,
)
from wbog.evaluation.run_acceptance import combine_run_acceptance, initialization_changes_world_pose
from wbog.evaluation.trajectory_integrity import check_trajectory_integrity

N = 5


class FakeLayout:
    """只声明完整性检查需要的字段。"""

    def describe_array_fields(self, run_kind):
        """返回固定字段集合。

        输入:
          · run_kind: 被忽略的运行种类。
        输出:
          · 三个状态字段与四个动作字段的规格元组。
        失败行为:
          · 本替身不抛异常。
        """
        return (
            ArrayFieldSpec("base", "float64", (4, 4), "state", ("generation",)),
            ArrayFieldSpec("q", "float64", (18,), "state", ("generation",)),
            ArrayFieldSpec("time", "float64", (), "state", ("generation",)),
            ArrayFieldSpec("eef", "float64", (2, 4, 4), "state", ("generation",)),
            ArrayFieldSpec("actions", "float64", (23,), "action", ("generation",)),
            ArrayFieldSpec("u", "float64", (21,), "action", ("generation",)),
            ArrayFieldSpec("targets", "float64", (2, 4, 4), "action", ("generation",)),
            ArrayFieldSpec("source_frame", "int64", (), "action", ("generation",)),
        )


def make_trace():
    """造一段自洽的生成轨迹与种子目标。

    输入:
      · 无外部输入。
    输出:
      · 返回 (TrajectoryArrays, seed_targets 字典, run_summary 字典)。
    失败行为:
      · 构造失败时抛 NumPy 错误。
    """
    n = N
    frames = np.arange(10, 10 + n, dtype=np.int64)
    base = np.tile(np.eye(4), (n + 1, 1, 1))
    q = np.zeros((n + 1, 18))
    actions = np.zeros((n, 23))
    u = np.zeros((n, 21))
    u[:, 3:] = 0.3
    actions[:, 3:7] = q[:-1, 0:4] + u[:, 3:7] / 30.0
    actions[:, 7:14] = q[:-1, 4:11] + u[:, 7:14] / 30.0
    actions[:, 15:22] = q[:-1, 11:18] + u[:, 14:21] / 30.0
    actions[:, :3] = 0.15
    u[:, :3] = 0.15 * np.array([0.75, 0.75, 1.0])

    anchor = np.eye(4)
    targets = np.tile(np.eye(4), (n, 2, 1, 1))
    targets[:, 0, 0, 3] = np.linspace(0.1, 0.2, n)
    targets[:, 1, 0, 3] = np.linspace(0.1, 0.2, n)

    eef = np.tile(np.eye(4), (n + 1, 2, 1, 1))
    eef[1:, :, 0, 3] = targets[:, :, 0, 3]
    trace = TrajectoryArrays(arrays={
        "base": base,
        "eef": eef,
        "q": q,
        "time": np.arange(n + 1) / 30.0,
        "actions": actions,
        "u": u,
        "targets": targets,
        "source_frame": frames,
    })
    seed = {
        "source_object_world": anchor,
        "target_object_world": anchor,
        "source_targets": targets,
        "transformed_targets": targets,
    }
    summary = {"source_start_frame": int(frames[0]), "source_end_frame": int(frames[-1]) + 1}
    return trace, seed, summary


class IntegrityTest(unittest.TestCase):
    """六类结构失败各有一条用例。"""

    def check(self, trace, seed, summary):
        """跑一次完整性检查。

        输入:
          · trace / seed / summary: 被检查的输入。
        输出:
          · 返回 ``IntegrityReport``。
        失败行为:
          · 输入形状非法时抛异常。
        """
        return check_trajectory_integrity(
            trace, seed, {"control_dt_s": 1.0 / 30.0}, FakeLayout(),
            run_summary=summary, run_kind="generation",
        )

    def test_clean_trace_passes(self):
        """自洽轨迹应通过全部通用检查。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        trace, seed, summary = make_trace()
        self.assertTrue(self.check(trace, seed, summary).passed)

    def test_state_length_mismatch_fails(self):
        """状态侧少一帧时判定失败。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        trace, seed, summary = make_trace()
        arrays = dict(trace.arrays)
        arrays["q"] = arrays["q"][:-1]
        report = self.check(TrajectoryArrays(arrays=arrays), seed, summary)
        self.assertFalse(report.passed)
        self.assertFalse(report.checks["complete_state_lengths"])

    def test_non_finite_value_fails(self):
        """出现 NaN 时判定失败。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        trace, seed, summary = make_trace()
        arrays = dict(trace.arrays)
        arrays["base"] = arrays["base"].copy()
        arrays["base"][0, 0, 3] = np.nan
        report = self.check(TrajectoryArrays(arrays=arrays), seed, summary)
        self.assertFalse(report.passed)
        self.assertFalse(report.checks["all_numeric_finite"])

    def test_source_frame_jump_fails(self):
        """源帧跳号时顺序检查失败。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        trace, seed, summary = make_trace()
        arrays = dict(trace.arrays)
        frames = arrays["source_frame"].copy()
        frames[2] += 3
        arrays["source_frame"] = frames
        report = self.check(TrajectoryArrays(arrays=arrays), seed, summary)
        self.assertFalse(report.passed)
        self.assertFalse(report.checks["source_frames_in_order"])

    def test_target_sequence_mismatch_fails(self):
        """保存目标与种子文件不一致时判定失败。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        trace, seed, summary = make_trace()
        arrays = dict(trace.arrays)
        targets = arrays["targets"].copy()
        targets[0, 0, 0, 3] += 0.01
        arrays["targets"] = targets
        report = self.check(TrajectoryArrays(arrays=arrays), seed, summary)
        self.assertFalse(report.passed)
        self.assertGreater(report.checks["saved_target_sequence_error"], 1e-3)

    def test_relative_pose_drift_fails(self):
        """物体相对位姿在增广前后漂移时判定失败。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        trace, seed, summary = make_trace()
        drifted = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in seed.items()}
        drifted["target_object_world"] = np.eye(4)
        drifted["target_object_world"][0, 3] = 0.05
        report = self.check(trace, drifted, summary)
        self.assertFalse(report.passed)
        self.assertGreater(report.checks["object_relative_position_error_m"], 1e-3)

    def test_action_mapping_error_fails(self):
        """动作与「实际位置 + 速度×周期」不符时判定失败。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        trace, seed, summary = make_trace()
        arrays = dict(trace.arrays)
        actions = arrays["actions"].copy()
        actions[0, 3] += 0.01
        arrays["actions"] = actions
        report = self.check(TrajectoryArrays(arrays=arrays), seed, summary)
        self.assertFalse(report.passed)
        self.assertGreater(report.checks["joint_action_mapping_error_rad"], 1e-6)


class CombineAcceptanceTest(unittest.TestCase):
    """组合验收不吃任务层的篡改。"""

    def base_inputs(self):
        """构造一份全部通过的证据。

        输入:
          · 无外部输入。
        输出:
          · 返回可选参数元组，可直接喂给 ``combine_run_acceptance``。
        失败行为:
          · 构造失败时抛异常。
        """
        execution = {
            "stage": "WBC_AUGMENTATION",
            "translation": [0.0, -0.02, 0.0],
            "completed_waypoints": 5,
            "source_waypoints": 5,
            "status": "COMPLETED",
            "error": None,
            "executed_actions": 10,
        }
        integrity = IntegrityReport(checks={}, passed=True)
        task = TaskAssessment(
            criterion_id="fake", passed=True, subtask_success=True,
            checks={}, thresholds={}, metrics={},
        )
        replay = {
            "input_matches_generation": True,
            "status": "COMPLETED",
            "exit_code": 0,
            "executed_actions": 10,
            "samples": [{
                "base_position_error_m": 0.0,
                "base_orientation_error_rad": 0.0,
                "progress_joint_max_error": 0.0,
            }],
        }
        return execution, integrity, task, replay, task, {"valid": True}

    def test_all_checks_pass_yields_pass(self):
        """全部证据通过时总体为 PASS。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        merged = combine_run_acceptance(*self.base_inputs())
        self.assertEqual(merged["overall"], "PASS")
        self.assertTrue(all(merged["checks"].values()))

    def test_initialized_pose_change_with_zero_legacy_translation_passes(self):
        """位姿初始化的非零变换能够通过综合验收。

        输入:
          · 固定实体的平移计划、实体的原地旋转计划以及机器人独立换位计划。
        输出:
          · 三种计划分别在旧平移字段为零时通过验收。
        失败行为:
          · 位姿变化漏判时抛 AssertionError。
        """
        origin = np.eye(4)
        shifted = origin.copy()
        shifted[0, 3] = 1.8
        turned = origin.copy()
        turned[:2, :2] = [[0, -1], [1, 0]]
        for initial in (
            {"baseline_root_poses_world": {"entity": origin}, "planned_root_poses_world": {"entity": shifted}},
            {"baseline_root_poses_world": {"entity": origin}, "planned_root_poses_world": {"entity": turned}},
            {"baseline_robot_root_pose_world": origin, "planned_robot_root_pose_world": shifted},
        ):
            args = self.base_inputs()
            args[0].update(translation=[0.0, 0.0, 0.0], planned_pose_changed=initialization_changes_world_pose(initial))
            self.assertEqual(combine_run_acceptance(*args)["overall"], "PASS")

    def test_zero_plan_does_not_count_as_augmentation(self):
        """未改动的初态保持恒等对照身份。

        输入:
          · 源位姿与计划位姿相同，旧平移字段为零。
        输出:
          · 综合验收中的非恒等检查为 False。
        失败行为:
          · 恒等计划被当作增广时抛 AssertionError。
        """
        origin = np.eye(4)
        initial = {"baseline_root_poses_world": {"entity": origin}, "planned_root_poses_world": {"entity": origin}}
        args = self.base_inputs()
        args[0].update(translation=[0.0, 0.0, 0.0], planned_pose_changed=initialization_changes_world_pose(initial))
        self.assertFalse(combine_run_acceptance(*args)["checks"]["nonidentity_generation"])

    def test_failed_integrity_blocks_pass(self):
        """结构不合格时总体不能 PASS。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        args = list(self.base_inputs())
        args[1] = IntegrityReport(checks={}, passed=False)
        merged = combine_run_acceptance(*args)
        self.assertEqual(merged["overall"], "FAIL")
        self.assertFalse(merged["checks"]["structure_and_action_mapping"])

    def test_replay_from_other_generation_blocks_pass(self):
        """回放不是本次生成产出的，独立回放检查必须为假。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        args = list(self.base_inputs())
        replay = dict(args[3])
        replay["input_matches_generation"] = False
        args[3] = replay
        merged = combine_run_acceptance(*args)
        self.assertFalse(merged["checks"]["independent_action_replay"])
        self.assertEqual(merged["overall"], "FAIL")

    def test_task_cannot_rewrite_common_conclusion(self):
        """任务层声称通过也无法把通用失败改成 PASS。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        args = list(self.base_inputs())
        args[1] = IntegrityReport(checks={}, passed=False)
        args[2] = TaskAssessment(
            criterion_id="fake", passed=True, subtask_success=True,
            checks={}, thresholds={}, metrics={},
        )
        merged = combine_run_acceptance(*args)
        self.assertEqual(merged["overall"], "FAIL")


if __name__ == "__main__":
    unittest.main()
