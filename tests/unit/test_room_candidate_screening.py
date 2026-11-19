"""房间级候选单会话批筛的离线生命周期测试。

用注入假运行时验证：一次创建与一次完整恢复、逐候选回载同一快照、拒绝后继续、
异常后停止并保留已完成报告、最后关闭会话；同时核对请求装配与生成入口共用的
初态报告口径。不启动 OG、不占用 GPU。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from wbog.contracts.task_hooks import InitializationRequest
from wbog.pipelines.room_candidate_screening import (
    RoomScreeningRequest,
    ScreeningCandidate,
    screen_room_candidates,
)


def _state(base_xyz=(1.0, 2.0, 0.0), joint_bias=0.0):
    """构造假机器人状态。

    输入:
      · base_xyz: 底盘平移。
      · joint_bias: 关节位置偏移。
    输出:
      · 带底盘位姿与 18 维关节位置的假状态。
    失败行为:
      · 无。
    """
    pose = np.eye(4)
    pose[:3, 3] = base_xyz
    return SimpleNamespace(
        base_pose_world=pose,
        controlled_joint_positions=np.full(18, joint_bias, dtype=np.float64),
    )


class _FakeSession:
    """假会话：记录关闭次数。"""

    def __init__(self):
        """初始化假会话。"""
        self.close_count = 0

    def close(self):
        """记录一次关闭。"""
        self.close_count += 1


class _FakeTaskRuntime:
    """假任务运行时：返回固定锚点并记录绑定。"""

    def __init__(self):
        """初始化假任务运行时。"""
        self.bind_calls = 0
        self.anchor_calls = 0

    def bind_task_entities(self, scene, task):
        """记录一次实体绑定。"""
        self.bind_calls += 1
        return ("cabinet", "robot")

    def read_augmentation_anchor_world(self, scene, bindings):
        """返回固定锚点世界位姿。"""
        self.anchor_calls += 1
        pose = np.eye(4)
        pose[:3, 3] = [3.0, 4.0, 0.0]
        return pose


class _FakeInitializer:
    """假初始化器：返回空基线、按种子生成计划。"""

    def __init__(self):
        """初始化假初始化器。"""
        self.baseline_calls = 0
        self.plan_calls = []

    def capture_initialization_baseline(self, scene, bindings):
        """返回假基线并记录次数。"""
        self.baseline_calls += 1
        return SimpleNamespace(seed_value=0)

    def plan_initial_state_updates(self, baseline, request, generator):
        """记录计划调用与生成器的种子。"""
        self.plan_calls.append(int(generator.integers(0, 2**31 - 1, endpoint=False)))
        return SimpleNamespace(sampled_offsets={"seed": request.random_seed})


class _FakeComponents:
    """假任务组件：提供任务运行时与初始化器工厂。"""

    def __init__(self):
        """初始化假组件。"""
        self.task_runtime = _FakeTaskRuntime()
        self.initializer = _FakeInitializer()

    def runtime_factory(self, task):
        """返回假任务运行时。"""
        return self.task_runtime

    def initializer_factory(self, task):
        """返回假初始化器。"""
        return self.initializer


class _Harness:
    """收集所有注入步骤的调用记录，供各用例断言顺序与次数。"""

    def __init__(self, tmpdir, seeds, execute=None, source_state=None):
        """准备假源、假运行时与注入函数。

        输入:
          · tmpdir: 临时输出根目录。
          · seeds: 候选种子序列。
          · execute: 可选初态执行函数。
          · source_state: 可选的刷新后机器人状态。
        输出:
          · 无。
        失败行为:
          · 无。
        """
        self.events = []
        self.session = _FakeSession()
        self.components = _FakeComponents()
        self.snapshot = object()
        self.actions = np.zeros((10, 7), dtype=np.float64)
        self.states = np.zeros((10, 61), dtype=np.float64)
        source_pose = np.eye(4)
        source_pose[:3, 3] = [1.0, 2.0, 0.0]
        self.base = np.repeat(source_pose[None, :, :], 10, axis=0)
        self.state = source_state or _state()
        self.execute = execute or (lambda request: SimpleNamespace(valid=False, reason="NEW_EXTERNAL_OVERLAP"))
        self.output = Path(tmpdir) / "screen"
        self.request = RoomScreeningRequest(
            seed=SimpleNamespace(episode=543, instance_id=188),
            task=SimpleNamespace(roles={}),
            source_run_directory="source_dir",
            segment=(2, 6),
            candidates=tuple(
                ScreeningCandidate(
                    candidate_id=str(seed),
                    request=InitializationRequest(
                        strategy_id="random_task_poses",
                        parameters={}, random_seed=seed,
                    ),
                )
                for seed in seeds
            ),
            output_directory=str(self.output),
            environment_config={"resolution": 128},
            components=self.components,
        )

    def dependencies(self):
        """返回全部注入函数。

        输出:
          · 依赖字典。
        """
        harness = self

        def runtime_factory(**kwargs):
            harness.events.append("create")
            return SimpleNamespace(scene="scene", robot="robot", session=harness.session)

        def source_restorer(runtime, seed, source_state):
            harness.events.append("restore_source")
            return runtime

        def source_reader(directory):
            harness.events.append("source_reader")
            return harness.actions, np.zeros((10, 2)), harness.states, harness.base

        def snapshot_reader(directory, frame):
            harness.events.append("snapshot_reader")
            return harness.snapshot

        def restore_snapshot(session, state, serialized=True):
            harness.events.append("restore_snapshot")
            harness.received_snapshot = state
            harness.serialized = serialized

        def step_action(session, action, n_steps=1):
            harness.events.append("step_action")
            harness.received_action = np.asarray(action).copy()

        def state_reader(robot):
            harness.events.append("state_reader")
            return harness.state

        def gripper_reader(actions, start_frame, robot, arms):
            harness.events.append("gripper_reader")
            return {0: np.zeros(2), 1: np.zeros(2)}

        def execute_plan(scene, robot, request, plan, initializer, bindings, baseline, grippers):
            harness.events.append("execute_plan")
            return harness.execute(request)

        def archive_builder(report, plan, baseline, request, robot_baseline_pose=None):
            harness.events.append("archive_builder")
            return {
                "valid": report.valid,
                "reason": report.reason,
                "random_seed": request.random_seed,
                "planned_root_poses_world": {},
            }

        def close_runtime(runtime):
            harness.events.append("close")
            runtime.session.close()

        return dict(
            runtime_factory=runtime_factory,
            source_restorer=source_restorer,
            source_reader=source_reader,
            snapshot_reader=snapshot_reader,
            restore_snapshot=restore_snapshot,
            step_action=step_action,
            state_reader=state_reader,
            gripper_reader=gripper_reader,
            execute_plan=execute_plan,
            archive_builder=archive_builder,
            close_runtime=close_runtime,
        )


class TestScreeningLifecycle(unittest.TestCase):
    """单会话批筛生命周期与证据落盘。"""

    def test_single_session_three_candidates(self):
        """拒绝、通过、拒绝都完成判定，会话只创建一次。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            def execute(request):
                valid = request.random_seed == 61027
                return SimpleNamespace(
                    valid=valid, reason=None if valid else "NEW_EXTERNAL_OVERLAP"
                )

            harness = _Harness(tmpdir, [61000, 61027, 61000], execute)
            summary = screen_room_candidates(harness.request, **harness.dependencies())
            self.assertEqual(summary["status"], "COMPLETED")
            self.assertEqual(summary["session_create_count"], 1)
            self.assertEqual(summary["source_restore_count"], 1)
            self.assertEqual(summary["adjudicated"], 3)
            self.assertEqual(summary["passed"], 1)
            self.assertEqual(summary["rejected"], 2)
            self.assertTrue(summary["closed"])
            self.assertEqual(harness.session.close_count, 1)
            self.assertEqual(harness.events.count("create"), 1)
            self.assertEqual(harness.events.count("restore_source"), 1)
            self.assertEqual(harness.events.count("restore_snapshot"), 3)
            self.assertEqual(harness.events.count("step_action"), 3)
            self.assertIs(harness.received_snapshot, harness.snapshot)
            self.assertTrue(harness.serialized)
            self.assertEqual(harness.components.task_runtime.bind_calls, 1)
            self.assertEqual(harness.components.initializer.baseline_calls, 3)
            names = [entry["candidate_id"] for entry in summary["results"]]
            self.assertEqual(names, ["61000", "61027", "61000"])
            dirs = [entry["directory"] for entry in summary["results"]]
            self.assertEqual(dirs, ["candidates/61000", "candidates/61027", "candidates/61000__2"])
            for directory in dirs:
                folder = harness.output / directory
                self.assertTrue((folder / "request.json").is_file())
                self.assertTrue((folder / "initialization.json").is_file())
            self.assertEqual(
                [entry["valid"] for entry in summary["results"]], [False, True, False]
            )

    def test_error_stops_batch_and_keeps_done_reports(self):
        """候选执行异常后停止，后续标未运行，已完成报告保留。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            def execute(request):
                if request.random_seed == 61027:
                    raise RuntimeError("backend failed")
                return SimpleNamespace(valid=False, reason="NEW_EXTERNAL_OVERLAP")

            harness = _Harness(tmpdir, [61000, 61027, 61000], execute)
            summary = screen_room_candidates(harness.request, **harness.dependencies())
            self.assertEqual(summary["status"], "FAILED")
            self.assertEqual(summary["adjudicated"], 1)
            self.assertEqual(summary["errored"], 1)
            self.assertEqual(summary["not_run"], 1)
            self.assertEqual(summary["results"][1]["stage"], "initialization")
            self.assertEqual(summary["results"][2]["status"], "not_run")
            self.assertTrue((harness.output / "candidates/61000/initialization.json").is_file())
            self.assertTrue((harness.output / "candidates/61027/error.json").is_file())
            self.assertFalse((harness.output / "candidates/61000__2").exists())
            self.assertTrue(summary["closed"])
            self.assertEqual(harness.session.close_count, 1)

    def test_restoration_check_failure_stops_before_initialization(self):
        """源刷新超差时在写候选位姿前停止。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            drifted = _state(base_xyz=(9.0, 9.0, 0.0))
            harness = _Harness(tmpdir, [61000, 61027], source_state=drifted)
            summary = screen_room_candidates(harness.request, **harness.dependencies())
            self.assertEqual(summary["results"][0]["stage"], "restoration_check")
            self.assertGreater(summary["results"][0]["restoration_check"]["base_error_m"], 0.02)
            self.assertEqual(summary["adjudicated"], 0)
            self.assertEqual(summary["errored"], 1)
            self.assertEqual(summary["not_run"], 1)
            self.assertEqual(harness.events.count("execute_plan"), 0)

    def test_final_status_saved_before_session_close(self):
        """会话关闭前摘要已是最终状态，Shutdown 终止进程也不会留下 RUNNING。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            harness = _Harness(tmpdir, [61000])
            deps = harness.dependencies()
            original_close = deps["close_runtime"]

            def close_and_record(runtime):
                """关闭前读取当前摘要。"""
                harness.summary_at_close = json.loads(
                    (harness.output / "summary.json").read_text(encoding="utf-8")
                )
                original_close(runtime)

            deps["close_runtime"] = close_and_record
            summary = screen_room_candidates(harness.request, **deps)
            self.assertEqual(harness.summary_at_close["status"], "COMPLETED")
            self.assertTrue(harness.summary_at_close["close_started"])
            self.assertFalse(harness.summary_at_close["closed"])
            self.assertTrue(summary["closed"])

    def test_request_json_modes(self):
        """种子模式与请求目录模式装配出相同的候选顺序与种子。"""
        from scripts.pipeline.screen_room_candidates import (
            _candidates_from_directory,
            _candidates_from_seeds,
        )

        seeded = _candidates_from_seeds([61000, 61027], "random_task_poses")
        self.assertEqual([item.candidate_id for item in seeded], ["61000", "61027"])
        self.assertEqual([item.request.random_seed for item in seeded], [61000, 61027])
        with tempfile.TemporaryDirectory() as tmpdir:
            for seed in (61000, 61027):
                Path(tmpdir, f"{seed}.json").write_text(json.dumps({
                    "strategy_id": "explicit_task_poses",
                    "parameters": {
                        "object_translation_world_m": [0.0, 0.0, 0.0],
                        "object_yaw_offset_rad": 0.0,
                        "robot_translation_world_m": [0.0, 0.0, 0.0],
                        "robot_yaw_offset_rad": 0.0,
                    },
                    "random_seed": seed,
                }))
            loaded = _candidates_from_directory(Path(tmpdir), None)
            self.assertEqual([item.candidate_id for item in loaded], ["61000", "61027"])
            self.assertEqual([item.request.random_seed for item in loaded], [61000, 61027])
            overridden = _candidates_from_directory(Path(tmpdir), "explicit_task_poses")
            self.assertTrue(all(
                item.request.strategy_id == "explicit_task_poses" for item in overridden
            ))

    def test_generation_archive_contract_unchanged(self):
        """共用初态报告仍从生成入口导出，字段口径未被批筛改写。"""
        from wbog.pipelines.trajectory_generation import _initialization_archive

        report = SimpleNamespace(
            valid=False, reason="NEW_EXTERNAL_OVERLAP", failure_stage=None,
            settle_steps_executed=0, before_settling=None, after_settling=None,
            requested_root_poses_world={}, applied_root_poses_world={},
            requested_robot_root_pose_world=None, applied_robot_root_pose_world=None,
        )
        plan = SimpleNamespace(
            sampled_offsets={}, entity_pose_updates=(), required_relations=(),
            zero_velocity_entities=(), robot_root_pose_world=None,
        )
        baseline = SimpleNamespace(entity_baselines={})
        request = InitializationRequest("random_task_poses", {}, 61000)
        artifact = _initialization_archive(report, plan, baseline, request)
        self.assertEqual(artifact["reason"], "NEW_EXTERNAL_OVERLAP")
        self.assertEqual(artifact["random_seed"], 61000)
        self.assertIn("before_settling", artifact)
        self.assertIn("planned_root_poses_world", artifact)


if __name__ == "__main__":
    unittest.main()
