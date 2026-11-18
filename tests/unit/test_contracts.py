"""接口契约测试：验证类型可装配、失败语义明确、依赖方向正确。

这些测试只依赖 ``wbog.contracts``，不加载 OmniGibson、torch 或任何任务实现。它们检查的是
接口层面的约束：假实现能否满足 Protocol、冻结类型是否可哈希、缺字段时的异常类型是否为
调用方可捕获的那一类、接触与重叠是否保留刚体路径对，以及契约包有没有反向依赖上层。
"""
import ast
import pathlib
import unittest

import numpy as np

from wbog.contracts import scene_entities as se
from wbog.contracts import task_configuration as tc
from wbog.contracts import task_hooks as th
from wbog.contracts import trajectory_records as tr


class FakeScene:
    """满足 ``SceneAccess`` 的最小假实现，方法体全部返回占位值。

    只用于结构性检查；不做任何场景查询，也不代表真实场景语义。
    """

    def resolve_scene_entity(self, description):
        """返回固定实体，忽略描述内容。

        输入:
          · description: 被忽略的资产描述。
        输出:
          · 固定 ``EntityRef``。
        失败行为:
          · 本替身不抛异常。
        """
        return se.EntityRef("fake_object")

    def validate_frame_reference(self, frame):
        """不做校验，直接返回。

        输入:
          · frame: 被忽略的坐标系。
        输出:
          · None。
        失败行为:
          · 本替身不抛异常。
        """
        return None

    def read_frame_pose_world(self, frame):
        """返回单位变换作为占位位姿。

        输入:
          · frame: 被忽略的坐标系。
        输出:
          · 形状 (4, 4) 的单位矩阵。
        失败行为:
          · 本替身不抛异常。
        """
        return np.eye(4)

    def read_articulated_joint_positions(self, entity):
        """返回零向量作为占位关节位置。

        输入:
          · entity: 被忽略的实体。
        输出:
          · 两元素零向量。
        失败行为:
          · 本替身不抛异常。
        """
        return np.zeros(2)

    def query_hand_contact_pairs(self, end_effector, frame, current_only=True):
        """返回空接触路径对。

        输入:
          · end_effector: 被忽略的手标识。
          · frame: 被忽略的查询目标。
          · current_only: 被忽略的相位开关。
        输出:
          · 空元组。
        失败行为:
          · 本替身不抛异常。
        """
        return ()

    def query_external_overlaps(self, entity):
        """返回空重叠路径对集合。

        输入:
          · entity: 被忽略的实体。
        输出:
          · 空集合。
        失败行为:
          · 本替身不抛异常。
        """
        return set()

    def list_contained_entities(self, entity, candidate_entities):
        """返回空内部成员元组。

        输入:
          · entity: 被忽略的容器实体。
          · candidate_entities: 被忽略的候选集合。
        输出:
          · 空元组。
        失败行为:
          · 本替身不抛异常。
        """
        return ()

    def read_task_predicate(self, predicate_spec, bindings):
        """固定返回 False。

        输入:
          · predicate_spec: 被忽略的谓词描述。
          · bindings: 被忽略的绑定结果。
        输出:
          · False。
        失败行为:
          · 本替身不抛异常。
        """
        return False

    def read_floor_placement_candidates(self, room_instance, clearance_m):
        """返回一个空候选域。

        输入:
          · room_instance: 房间名，被本替身原样记录。
          · clearance_m: 收缩半径。
        输出:
          · 返回 ``FloorPlacementCandidates``，候选点为空。
        失败行为:
          · 本替身不抛异常。
        """
        return se.FloorPlacementCandidates(
            room_instance=str(room_instance),
            xy_world_m=np.zeros((0, 2)),
            grid_resolution_m=0.1,
            clearance_m=float(clearance_m),
            source_description={"fake": True},
        )

    def list_entity_rigid_body_paths(self, entity):
        """返回实体的单条刚体路径。

        输入:
          · entity: 被查询实体。
        输出:
          · 返回含一条路径的元组。
        失败行为:
          · 本替身不抛异常。
        """
        return (f"/World/{entity.object_name}/root",)

    def clear_entity_velocities(self, entity):
        """记录被清零速度的实体。

        输入:
          · entity: 被清零实体。
        输出:
          · None。
        失败行为:
          · 本替身不抛异常。
        """
        self.velocity_clears = getattr(self, "velocity_clears", []) + [entity.object_name]

    def set_entity_pose_world(self, update):
        """忽略写入请求。

        输入:
          · update: 被忽略的位姿更新。
        输出:
          · None。
        失败行为:
          · 本替身不抛异常。
        """
        return None

    def apply_stopped_physics_teleport(self, updates, robot_root_pose_world=None,
                                       robot_joint_positions=None):
        """忽略停播重播写入请求。

        输入:
          · updates: 被忽略的位姿更新序列。
          · robot_root_pose_world: 被忽略的机器人根位姿。
          · robot_joint_positions: 被忽略的机器人关节位置。
        输出:
          · None。
        失败行为:
          · 本替身不抛异常。
        """
        return None

    def list_scene_entities(self, scope):
        """返回空实体元组。

        输入:
          · scope: 被忽略的枚举范围。
        输出:
          · 空元组。
        失败行为:
          · 本替身不抛异常。
        """
        return ()


class FakeRuntime:
    """满足 ``TaskRuntime`` 的最小假实现，只返回占位样本。"""

    def bind_task_entities(self, scene, task_manifest):
        """返回空绑定。

        输入:
          · scene: 被忽略的场景访问实现。
          · task_manifest: 被忽略的任务配置视图。
        输出:
          · 空 ``TaskBindings``。
        失败行为:
          · 本替身不抛异常。
        """
        return se.TaskBindings(entities={}, frames={})

    def capture_task_sample(self, scene, robot_state, bindings):
        """返回空任务样本。

        输入:
          · scene: 被忽略的场景访问实现。
          · robot_state: 被忽略的机器人状态。
          · bindings: 被忽略的绑定结果。
        输出:
          · 空 ``TaskSample``。
        失败行为:
          · 本替身不抛异常。
        """
        return th.TaskSample(arrays={})

    def read_augmentation_anchor_world(self, scene, bindings):
        """返回单位变换占位锚点。

        输入:
          · scene: 被忽略的场景访问实现。
          · bindings: 被忽略的绑定结果。
        输出:
          · 形状 (4, 4) 的单位矩阵。
        失败行为:
          · 本替身不抛异常。
        """
        return np.eye(4)

    def read_review_focus_points_world(self, scene, robot_state, bindings):
        """返回单个占位观察点。

        输入:
          · scene: 被忽略的场景访问实现。
          · robot_state: 被忽略的机器人状态。
          · bindings: 被忽略的绑定结果。
        输出:
          · 单元素元组，元素为零向量。
        失败行为:
          · 本替身不抛异常。
        """
        return (np.zeros(3),)


class FakeInitializer:
    """满足 ``TaskInitializer`` 的最小假实现，计划为空。"""

    def capture_initialization_baseline(self, scene, bindings):
        """返回空基线。

        输入:
          · scene: 被忽略的场景访问实现。
          · bindings: 被忽略的绑定结果。
        输出:
          · 四个映射均为空的 ``InitializationBaseline``。
        失败行为:
          · 本替身不抛异常。
        """
        return th.InitializationBaseline(
            root_poses_world={},
            joint_positions={},
            contained_entities={},
            external_overlaps={},
        )

    def plan_initial_state_updates(self, baseline, request, rng):
        """返回空计划。

        输入:
          · baseline: 被忽略的基线。
          · request: 被忽略的初始化请求。
          · rng: 被忽略的随机数生成器。
        输出:
          · 默认 ``InitializationPlan``。
        失败行为:
          · 本替身不抛异常。
        """
        return th.InitializationPlan()

    def check_initial_state_before_settling(self, scene, bindings, baseline, plan):
        """固定判为合法。

        输入:
          · scene: 被忽略的场景访问实现。
          · bindings: 被忽略的绑定结果。
          · baseline: 被忽略的基线。
          · plan: 被忽略的计划。
        输出:
          · ``valid=True`` 的检查结果。
        失败行为:
          · 本替身不抛异常。
        """
        return th.InitializationCheck(valid=True, reason="ok")

    def check_initial_state_after_settling(self, scene, bindings, baseline, plan):
        """固定判为合法。

        输入:
          · scene: 被忽略的场景访问实现。
          · bindings: 被忽略的绑定结果。
          · baseline: 被忽略的基线。
          · plan: 被忽略的计划。
        输出:
          · ``valid=True`` 的检查结果。
        失败行为:
          · 本替身不抛异常。
        """
        return th.InitializationCheck(valid=True, reason="ok")


class FakeEvaluator:
    """满足 ``TaskEvaluator`` 的最小假实现，判据全部通过。"""

    def assess_task_trajectory(self, trace, acceptance_config):
        """返回一个通过的空判定。

        输入:
          · trace: 被忽略的任务视图。
          · acceptance_config: 被忽略的判据参数。
        输出:
          · ``passed`` 与 ``subtask_success`` 均为真的判定。
        失败行为:
          · 本替身不抛异常。
        """
        return th.TaskAssessment(
            criterion_id="fake",
            passed=True,
            subtask_success=True,
            checks={},
            thresholds={},
            metrics={},
        )

    def compare_replay_task_state(self, reference, replay, replay_config):
        """返回空比较结果。

        输入:
          · reference: 被忽略的生成侧视图。
          · replay: 被忽略的回放侧视图。
          · replay_config: 被忽略的比较参数。
        输出:
          · 空字典。
        失败行为:
          · 本替身不抛异常。
        """
        return {}

    def describe_report_metrics(self):
        """返回空指标列。

        输入:
          · 无外部输入。
        输出:
          · 空元组。
        失败行为:
          · 本替身不抛异常。
        """
        return ()


class FakeLayout:
    """满足 ``TaskArtifactLayout`` 的最小假实现，字段集合为空。"""

    def describe_array_fields(self, run_kind):
        """返回空字段元组。

        输入:
          · run_kind: 被忽略的运行种类。
        输出:
          · 空元组。
        失败行为:
          · 本替身不抛异常。
        """
        return ()

    def encode_task_sample(self, task_sample, run_kind):
        """返回空数组映射。

        输入:
          · task_sample: 被忽略的任务样本。
          · run_kind: 被忽略的运行种类。
        输出:
          · 空字典。
        失败行为:
          · 本替身不抛异常。
        """
        return {}

    def normalize_replay_samples(self, samples):
        """原样返回回放摘要样本。

        输入:
          · samples: 摘要样本列表或 None。
        输出:
          · 返回列表；None 时返回空列表。
        失败行为:
          · 本替身不抛异常。
        """
        return list(samples or [])

    def compare_task_progress(self, reference, replay):
        """返回零推进误差。

        输入:
          · reference / replay: 被忽略的两侧视图。
        输出:
          · 返回 ``{"progress_joint_max_error": 0.0}``。
        失败行为:
          · 本替身不抛异常。
        """
        return {"progress_joint_max_error": 0.0}

    def encode_execution_summary(self, task_sample):
        """返回空任务摘要。

        输入:
          · task_sample: 被忽略的任务样本。
        输出:
          · 空字典。
        失败行为:
          · 本替身不抛异常。
        """
        return {}

    def encode_task_contact_events(self, task_sample, run_kind):
        """返回空列表作为事件集合。

        输入:
          · task_sample: 被忽略的任务样本。
          · run_kind: 被忽略的运行种类。
        输出:
          · 空列表。
        失败行为:
          · 本替身不抛异常。
        """
        return []

    def decode_task_trace(self, trajectory_arrays, run_kind):
        """返回原数组对象作为视图。

        输入:
          · trajectory_arrays: 被忽略的轨迹数组。
          · run_kind: 被忽略的运行种类。
        输出:
          · 传入的数组对象。
        失败行为:
          · 本替身不抛异常。
        """
        return trajectory_arrays

    def encode_task_assessment(self, task_assessment):
        """返回空字典。

        输入:
          · task_assessment: 被忽略的判定结果。
        输出:
          · 空字典。
        失败行为:
          · 本替身不抛异常。
        """
        return {}

    def encode_task_replay_comparison(self, comparison):
        """返回原比较结果。

        输入:
          · comparison: 被忽略的比较结果。
        输出:
          · 传入的比较结果。
        失败行为:
          · 本替身不抛异常。
        """
        return comparison

    def encode_run_acceptance(self, common_report, task_report):
        """返回空字典。

        输入:
          · common_report: 被忽略的通用结论。
          · task_report: 被忽略的任务结论。
        输出:
          · 空字典。
        失败行为:
          · 本替身不抛异常。
        """
        return {}


class FakeRecorder:
    """满足 ``TrajectoryRecorder`` 的最小假实现，不落盘。"""

    def append_initial_state(self, robot_state, task_sample, snapshot):
        """忽略首帧记录。

        输入:
          · robot_state: 被忽略的机器人状态。
          · task_sample: 被忽略的任务样本。
          · snapshot: 被忽略的场景快照。
        输出:
          · None。
        失败行为:
          · 本替身不抛异常。
        """
        return None

    def append_executed_step(
        self,
        action,
        next_robot_state,
        next_task_sample,
        snapshot,
        generation_diagnostics=None,
    ):
        """忽略单步记录。

        输入:
          · action: 被忽略的动作。
          · next_robot_state: 被忽略的机器人状态。
          · next_task_sample: 被忽略的任务样本。
          · snapshot: 被忽略的场景快照。
          · generation_diagnostics: 被忽略的生成诊断。
        输出:
          · None。
        失败行为:
          · 本替身不抛异常。
        """
        return None

    def save_partial_run_artifacts(self, run_directory, summary, context):
        """忽略落盘。

        输入:
          · run_directory: 被忽略的输出目录。
          · summary: 被忽略的摘要。
          · context: 被忽略的运行上下文。
        输出:
          · None。
        失败行为:
          · 本替身不抛异常。
        """
        return None


class FakeManifest:
    """满足 ``TaskManifestView`` 的最小假实现，全部字段为空。"""

    task_id = "fake_task"
    task_type = "fake_task_type"
    artifact_layout_id = "fake_layout_v1"
    roles = {}
    frames = {}
    initialization = th.InitializationStrategySpec(strategy_id="identity")
    task_parameters = {}
    acceptance_config = {}
    replay_config = {}


class ProtocolConformanceTest(unittest.TestCase):
    """验证假实现能满足各 Protocol 的方法集合。"""

    def test_fake_scene_satisfies_scene_access(self):
        """假场景应通过 ``SceneAccess`` 的结构检查。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        self.assertIsInstance(FakeScene(), se.SceneAccess)

    def test_fake_runtime_satisfies_task_runtime(self):
        """假运行时应通过 ``TaskRuntime`` 的结构检查。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        self.assertIsInstance(FakeRuntime(), th.TaskRuntime)

    def test_fake_initializer_satisfies_task_initializer(self):
        """假初始化器应通过 ``TaskInitializer`` 的结构检查。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        self.assertIsInstance(FakeInitializer(), th.TaskInitializer)

    def test_fake_evaluator_satisfies_task_evaluator(self):
        """假判定器应通过 ``TaskEvaluator`` 的结构检查。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        self.assertIsInstance(FakeEvaluator(), th.TaskEvaluator)

    def test_fake_layout_satisfies_task_artifact_layout(self):
        """假布局应通过 ``TaskArtifactLayout`` 的结构检查。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        self.assertIsInstance(FakeLayout(), tr.TaskArtifactLayout)

    def test_fake_recorder_satisfies_trajectory_recorder(self):
        """假记录器应通过 ``TrajectoryRecorder`` 的结构检查。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        self.assertIsInstance(FakeRecorder(), tr.TrajectoryRecorder)

    def test_missing_method_is_rejected(self):
        """少实现一个方法的对象必须被结构性检查拒绝。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """

        class Partial:
            """只实现 ``SceneAccess`` 的一个方法。"""

            def resolve_scene_entity(self, description):
                """返回固定实体。

                输入:
                  · description: 被忽略的资产描述。
                输出:
                  · 固定实体。
                失败行为:
                  · 本替身不抛异常。
                """
                return se.EntityRef("x")

        self.assertNotIsInstance(Partial(), se.SceneAccess)


class RigidBodyPathPairTest(unittest.TestCase):
    """验证接触与重叠保留刚体路径对，不压缩成对象集合。"""

    def test_new_link_on_same_wall_is_detected(self):
        """同一面墙上新增另一 link 的碰撞必须被识别为新增重叠。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        wall = "/World/house/wall_0"
        before = {("/World/cabinet/link_a", wall)}
        after = {("/World/cabinet/link_a", wall), ("/World/cabinet/link_b", wall)}
        self.assertEqual(len(after - before), 1)
        collapsed_before = {pair[1] for pair in before}
        collapsed_after = {pair[1] for pair in after}
        self.assertEqual(len(collapsed_after - collapsed_before), 0)

    def test_unbound_external_body_can_be_recorded(self):
        """未注册成任务角色的刚体仍可作为路径对保存。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        pair = ("/World/robot/left_gripper", "/World/house/floor")
        self.assertEqual(len(pair), 2)
        self.assertIsInstance(pair, tuple)

    def test_pair_is_ordered(self):
        """路径对有序，调换两侧视为不同记录。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        a = ("/World/x", "/World/y")
        b = ("/World/y", "/World/x")
        self.assertNotEqual(a, b)


class InitializationReportTest(unittest.TestCase):
    """验证报告能表达稳定前拒绝，不伪造后置检查。"""

    def make_pre_settling_rejection(self):
        """构造一个稳定前拒绝的报告。

        输入:
          · 无外部输入。
        输出:
          · ``InitializationReport``，后置检查与关节字段为 None。
        失败行为:
          · 构造参数错误时抛 TypeError。
        """
        return th.InitializationReport(
            valid=False,
            reason="new_external_overlap",
            request=th.InitializationRequest(strategy_id="explicit_object_translation"),
            requested_root_poses_world={"operated_object": np.eye(4)},
            applied_root_poses_world={},
            relation_checks={},
            failure_stage="before_settling",
            before_settling=th.InitializationCheck(valid=False, reason="new_external_overlap"),
        )

    def test_pre_settling_rejection_leaves_later_fields_none(self):
        """稳定前拒绝时后置检查与稳定后关节为 None，稳定步数为 0。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        report = self.make_pre_settling_rejection()
        self.assertEqual(report.settle_steps_executed, 0)
        self.assertIsNone(report.after_settling)
        self.assertIsNone(report.joint_positions_after_settling)
        self.assertIn(report.failure_stage, th.FAILURE_STAGES)

    def test_applied_poses_can_be_empty_on_rejection(self):
        """被拒绝时允许没有实际读回位姿，不填请求值。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        report = self.make_pre_settling_rejection()
        self.assertEqual(report.applied_root_poses_world, {})
        self.assertEqual(list(report.requested_root_poses_world), ["operated_object"])

    def test_request_and_applied_poses_are_separate_fields(self):
        """请求位姿与实际读回位姿是两个字段，允许不同。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        requested = np.eye(4)
        requested[0, 3] = -0.05
        applied = np.eye(4)
        applied[0, 3] = -0.0499
        report = th.InitializationReport(
            valid=True,
            reason="ok",
            request=th.InitializationRequest(strategy_id="explicit_object_translation"),
            requested_root_poses_world={"operated_object": requested},
            applied_root_poses_world={"operated_object": applied},
            relation_checks={"contained_preserved": True},
            settle_steps_executed=6,
            joint_positions_after_settling={"operated_object": np.zeros(2)},
            before_settling=th.InitializationCheck(valid=True, reason="ok"),
            after_settling=th.InitializationCheck(valid=True, reason="ok"),
        )
        self.assertFalse(
            np.allclose(
                report.requested_root_poses_world["operated_object"],
                report.applied_root_poses_world["operated_object"],
            )
        )


class ContractTypeTest(unittest.TestCase):
    """验证冻结类型的值语义与默认值。"""

    def test_entity_ref_hashable_and_value_equal(self):
        """同名 ``EntityRef`` 应相等且可放进集合去重。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        a = se.EntityRef("cabinet")
        b = se.EntityRef("cabinet")
        self.assertEqual(a, b)
        self.assertEqual(len({a, b}), 1)

    def test_frame_ref_root_and_link_differ(self):
        """根帧与同名 link 帧不能相等。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        entity = se.EntityRef("cabinet")
        self.assertNotEqual(se.FrameRef(entity), se.FrameRef(entity, "left_drawer"))

    def test_asset_description_requires_source_and_selector(self):
        """资产描述必须给出来源与选择子，原生配置可缺省。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        description = se.AssetDescription(source="scene_object", selector="box")
        self.assertEqual(description.source, "scene_object")
        self.assertIsNone(description.native_object_config)
        self.assertIn(description.source, se.ASSET_SOURCES)

    def test_task_bindings_keep_roles_separate_from_frames(self):
        """角色映射与帧映射分别保存，不互相推断。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        entity = se.EntityRef("cabinet")
        bindings = se.TaskBindings(
            entities={"operated_object": entity},
            frames={"contact_target": se.FrameRef(entity, "left_drawer")},
        )
        self.assertEqual(bindings.entities["operated_object"], entity)
        self.assertEqual(bindings.frames["contact_target"].link_name, "left_drawer")

    def test_frame_binding_spec_is_unbound_choice(self):
        """帧绑定描述只含角色与 link 选择，不含实体。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        spec = tc.FrameBindingSpec(role="operated_object", link_name="left_drawer")
        self.assertEqual(spec.role, "operated_object")
        self.assertEqual(spec.link_name, "left_drawer")
        self.assertIsNone(tc.FrameBindingSpec(role="operated_object").link_name)

    def test_fake_manifest_matches_public_view(self):
        """任务配置视图的九个字段都可在实现上读到。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        manifest = FakeManifest()
        for field_name in (
            "task_id",
            "task_type",
            "artifact_layout_id",
            "roles",
            "frames",
            "initialization",
            "task_parameters",
            "acceptance_config",
            "replay_config",
        ):
            self.assertTrue(hasattr(manifest, field_name), field_name)
        self.assertIsInstance(manifest.initialization, tc.InitializationStrategySpec)

    def test_task_sample_defaults_are_empty(self):
        """任务样本的谓词与接触事件默认为空，不要求调用方补。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        sample = th.TaskSample(arrays={"a": np.zeros(2)})
        self.assertEqual(sample.predicates, {})
        self.assertEqual(sample.contact_events, ())

    def test_initialization_plan_defaults_do_not_move_anything(self):
        """空计划的默认值表示不移动、不推进。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        plan = th.InitializationPlan()
        self.assertEqual(plan.entity_pose_updates, ())
        self.assertIsNone(plan.robot_root_pose_world)
        self.assertEqual(plan.settle_steps, 0)

    def test_plan_updates_element_type_is_entity_pose_update(self):
        """计划的更新元素是 ``EntityPoseUpdate``，不是裸元组。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        update = se.EntityPoseUpdate(
            entity=se.EntityRef("cabinet"), target_pose_world=np.eye(4)
        )
        plan = th.InitializationPlan(entity_pose_updates=(update,))
        self.assertIsInstance(plan.entity_pose_updates[0], se.EntityPoseUpdate)

    def test_initialization_request_seed_is_optional(self):
        """非随机策略可以不提供随机种子。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        request = th.InitializationRequest(strategy_id="identity")
        self.assertIsNone(request.random_seed)
        self.assertIn(request.strategy_id, th.INITIALIZATION_STRATEGIES)

    def test_task_assessment_keeps_passed_and_subtask_separate(self):
        """协同判据通过不代表子任务完成，两者分别保存。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        assessment = th.TaskAssessment(
            criterion_id="r05_contact_following_v1",
            passed=True,
            subtask_success=False,
            checks={"base_drawer_overlap": True},
            thresholds={},
            metrics={},
        )
        self.assertTrue(assessment.passed)
        self.assertFalse(assessment.subtask_success)

    def test_robot_state_carries_distinct_array_fields(self):
        """机器人状态保留底盘位姿与 18 维受控关节，不合并成一个向量。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        state = tr.RobotState(
            base_pose_world=np.eye(4),
            controlled_joint_positions=np.zeros(18),
            all_joint_positions=np.zeros(27),
            eef_poses_world=np.stack([np.eye(4), np.eye(4)]),
            eef_poses_relative=np.stack([np.eye(4), np.eye(4)]),
        )
        self.assertEqual(state.controlled_joint_positions.shape, (18,))
        self.assertEqual(state.eef_poses_world.shape, (2, 4, 4))
        self.assertEqual(tr.END_EFFECTOR_ORDER, ("left", "right"))

    def test_run_context_preserves_layout_and_strategy(self):
        """运行上下文保留布局与初始化策略标识，供离线重检。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        context = tr.RunContext(
            run_kind="generation",
            seed_id="ep543",
            task_id="close_drawer_r05",
            task_type="close_drawer_contact_following",
            artifact_layout_id="close_drawer_legacy_v1",
            initialization_strategy_id="explicit_object_translation",
            initialization_parameters={"translation_world_m": [-0.05, 0.0, 0.0]},
            controller_contract={"action_dim": 23},
            control_dt_s=1 / 30,
        )
        self.assertEqual(context.artifact_layout_id, "close_drawer_legacy_v1")
        self.assertEqual(context.control_dt_s, 1 / 30)


class TrajectoryArraysTest(unittest.TestCase):
    """验证只读数组容器的取值与失败语义。"""

    def test_missing_array_raises_trajectory_format_error(self):
        """缺字段必须抛格式错误，而不是返回 None 或零数组。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        arrays = tr.TrajectoryArrays(arrays={"base": np.eye(4)})
        with self.assertRaises(tr.TrajectoryFormatError):
            arrays["missing"]

    def test_files_are_sorted_and_complete(self):
        """字段名列表按字母序返回全部键。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        arrays = tr.TrajectoryArrays(arrays={"b": np.zeros(1), "a": np.zeros(2)})
        self.assertEqual(arrays.files(), ("a", "b"))

    def test_contains_reports_presence_without_raising(self):
        """存在性检查对缺失键返回 False，不抛异常。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        arrays = tr.TrajectoryArrays(arrays={"a": np.zeros(1)})
        self.assertIn("a", arrays)
        self.assertNotIn("z", arrays)


class ErrorSemanticsTest(unittest.TestCase):
    """验证错误类型的继承关系，保证调用方能按类别捕获。"""

    def test_scene_binding_error_is_runtime_error(self):
        """绑定失败属于运行期错误。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        self.assertTrue(issubclass(se.SceneBindingError, RuntimeError))

    def test_trajectory_format_error_is_value_error(self):
        """格式不符属于取值错误。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        self.assertTrue(issubclass(tr.TrajectoryFormatError, ValueError))

    def test_unsupported_strategy_is_runtime_error(self):
        """未实现的初始化策略属于运行期错误。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        self.assertTrue(issubclass(th.UnsupportedInitializationStrategy, RuntimeError))


class DependencyDirectionTest(unittest.TestCase):
    """验证契约包不反向依赖仿真、任务或命令行。"""

    FORBIDDEN_ROOTS = (
        "omnigibson",
        "torch",
        "osqp",
        "argparse",
        "wbog.sim",
        "wbog.tasks",
        "wbog.pipelines",
        "wbog.batch",
        "wbog.config",
    )

    def contract_sources(self):
        """列出契约包下所有源文件的路径。

        输入:
          · 无外部输入。
        输出:
          · 返回 ``pathlib.Path`` 列表。
        失败行为:
          · 目录不存在时返回空列表。
        """
        package = pathlib.Path(tr.__file__).resolve().parent
        return sorted(package.glob("*.py"))

    def test_no_forbidden_imports(self):
        """契约包不得导入仿真器、任务实现、配置加载器或 argparse。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        violations = []
        for path in self.contract_sources():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    names = [node.module or ""]
                for name in names:
                    if any(
                        name == root or name.startswith(root + ".")
                        for root in self.FORBIDDEN_ROOTS
                    ):
                        violations.append((path.name, name))
        self.assertEqual(violations, [])

    def test_every_function_and_class_has_docstring(self):
        """契约包内所有函数与类都必须有文档字符串。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        missing = []
        for path in self.contract_sources():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if ast.get_docstring(node) is None:
                        missing.append(
                            (path.name, getattr(node, "name", "?"), node.lineno)
                        )
        self.assertEqual(missing, [])


class SignatureTypingTest(unittest.TestCase):
    """验证契约包内每个函数都标注了参数与返回类型。"""

    def contract_sources(self):
        """列出契约包下所有源文件的路径。

        输入:
          · 无外部输入。
        输出:
          · 返回 ``pathlib.Path`` 列表。
        失败行为:
          · 目录不存在时返回空列表。
        """
        package = pathlib.Path(tr.__file__).resolve().parent
        return sorted(package.glob("*.py"))

    def test_all_parameters_and_returns_are_annotated(self):
        """除 self/cls 外每个参数都要有注解，每个函数都要有返回注解。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        missing = []
        for path in self.contract_sources():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for arg in node.args.args + node.args.kwonlyargs:
                    if arg.arg in ("self", "cls"):
                        continue
                    if arg.annotation is None:
                        missing.append((path.name, node.name, arg.arg, "param"))
                if node.returns is None:
                    missing.append((path.name, node.name, None, "return"))
        self.assertEqual(missing, [])


class DocstringContentTest(unittest.TestCase):
    """验证函数文档字符串含输入、输出、失败行为三节。"""

    REQUIRED_SECTIONS = ("输入:", "输出:", "失败行为:")

    def test_all_defs_have_required_sections(self):
        """契约包与契约测试里每个显式 def 的文档字符串都要有三节。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        sources = sorted(pathlib.Path(tr.__file__).resolve().parent.glob("*.py"))
        sources.append(pathlib.Path(__file__).resolve())
        missing = []
        for path in sources:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                doc = ast.get_docstring(node) or ""
                lacking = [s for s in self.REQUIRED_SECTIONS if s not in doc]
                if lacking:
                    missing.append((path.name, node.name, lacking))
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
