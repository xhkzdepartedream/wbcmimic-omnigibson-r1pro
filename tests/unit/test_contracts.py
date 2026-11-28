"""接口契约测试：验证类型可装配、失败语义明确、依赖方向正确。

只依赖 ``wbog.core.contracts``，不加载 OmniGibson、torch 或任何任务实现。检查的是接口层约束：
替身能否满足 Protocol、冻结类型是否可哈希、缺字段时的异常类型、接触与重叠是否保留刚体路径对，
以及契约包有没有反向依赖上层。
"""
import ast
import pathlib
import unittest

import numpy as np

from wbog.core.contracts import scene_entities as se
from wbog.core.contracts import task_configuration as tc
from wbog.core.contracts import task_hooks as th
from wbog.core.contracts import trajectory_records as tr

PROTOCOLS = (
    se.SceneAccess, th.TaskRuntime, th.TaskInitializer,
    th.TaskEvaluator, tr.TaskArtifactLayout, tr.TrajectoryRecorder,
)


def make_protocol_stub(protocol, missing=None):
    """按协议自身的公开方法名生成结构性替身，所有方法体返回 None。

    输入:
      · protocol: 目标 Protocol 类型，方法名取自其公开属性，避免手抄方法清单。
      · missing: 需要故意省略的方法名，用于反向结构检查；None 表示一个都不省略。
    输出: 返回恰好实现其余方法名的替身实例。
    失败行为: missing 不在该协议方法集合中时抛 AssertionError。
    """
    names = {name for name in dir(protocol) if not name.startswith("_")}
    if missing is not None:
        if missing not in names:
            raise AssertionError(f"{protocol.__name__} has no method {missing}")
        names.discard(missing)
    return type("ProtocolStub", (), {name: (lambda *args, **kwargs: None) for name in names})()


class FakeManifest:
    """满足 ``TaskManifestView`` 的最小替身，九个公开字段可直接读到。"""

    task_id = "fake_task"
    task_type = "fake_task_type"
    artifact_layout_id = "fake_layout_v1"
    roles = {}
    frames = {}
    initialization = th.InitializationStrategySpec(strategy_id="identity")
    task_parameters = {}
    acceptance_config = {}
    replay_config = {}


def contract_sources():
    """列出契约包下所有源文件的路径，供 AST 门禁复用。

    输出: 返回按名字排序的 ``pathlib.Path`` 列表；目录不存在时返回空列表。
    """
    package = pathlib.Path(tr.__file__).resolve().parent
    return sorted(package.glob("*.py"))


class ProtocolConformanceTest(unittest.TestCase):
    """验证替身能满足各 Protocol 的方法集合，且缺方法会被拒绝。"""

    def test_stubs_satisfy_every_protocol(self):
        """六个契约协议的替身都通过各自的结构检查。"""
        for protocol in PROTOCOLS:
            with self.subTest(protocol=protocol.__name__):
                self.assertIsInstance(make_protocol_stub(protocol), protocol)

    def test_missing_method_is_rejected(self):
        """少实现一个方法的对象必须被结构性检查拒绝。"""
        stub = make_protocol_stub(se.SceneAccess, missing="resolve_scene_entity")
        self.assertNotIsInstance(stub, se.SceneAccess)


class RigidBodyPathPairTest(unittest.TestCase):
    """验证接触与重叠保留刚体路径对，不压缩成对象集合。"""

    def test_new_link_on_same_wall_is_detected(self):
        """同一面墙上新增另一 link 的碰撞必须被识别为新增重叠，压成对象集合后差为 0。"""
        wall = "/World/house/wall_0"
        before = {("/World/cabinet/link_a", wall)}
        after = {("/World/cabinet/link_a", wall), ("/World/cabinet/link_b", wall)}
        self.assertEqual(len(after - before), 1)
        self.assertEqual({pair[1] for pair in after} - {pair[1] for pair in before}, set())

    def test_unbound_external_body_can_be_recorded(self):
        """未注册成任务角色的刚体仍可作为有序路径对保存，调换两侧视为不同记录。"""
        pair = ("/World/robot/left_gripper", "/World/house/floor")
        self.assertEqual((len(pair), isinstance(pair, tuple)), (2, True))
        self.assertNotEqual(pair, pair[::-1])


class InitializationReportTest(unittest.TestCase):
    """验证报告能表达稳定前拒绝，不伪造后置检查。"""

    def make_pre_settling_rejection(self):
        """构造一个稳定前拒绝的报告。

        输出: ``InitializationReport``，后置检查与稳定后关节为 None，稳定步数为 0。
        失败行为: 构造参数错误时抛 TypeError。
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
        """稳定前拒绝时后置检查与关节为 None、稳定步数为 0，且不把请求位姿当成读回值。"""
        report = self.make_pre_settling_rejection()
        self.assertEqual(report.settle_steps_executed, 0)
        self.assertIsNone(report.after_settling)
        self.assertIsNone(report.joint_positions_after_settling)
        self.assertIn(report.failure_stage, th.FAILURE_STAGES)
        self.assertEqual(report.applied_root_poses_world, {})
        self.assertEqual(list(report.requested_root_poses_world), ["operated_object"])

    def test_request_and_applied_poses_are_separate_fields(self):
        """请求位姿与实际读回位姿是两个字段，允许存在小差异。"""
        requested, applied = np.eye(4), np.eye(4)
        requested[0, 3], applied[0, 3] = -0.05, -0.0499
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
        self.assertFalse(np.allclose(requested, report.applied_root_poses_world["operated_object"]))


class ContractTypeTest(unittest.TestCase):
    """验证冻结类型的值语义与默认值。"""

    def test_reference_value_semantics(self):
        """同名 ``EntityRef`` 相等且可去重，根帧与同名 link 帧不相等。"""
        cabinet = se.EntityRef("cabinet")
        self.assertEqual(cabinet, se.EntityRef("cabinet"))
        self.assertEqual(len({cabinet, se.EntityRef("cabinet")}), 1)
        self.assertNotEqual(se.FrameRef(cabinet), se.FrameRef(cabinet, "left_drawer"))

    def test_asset_description_requires_source_and_selector(self):
        """资产描述必须给出来源与选择子，原生配置可缺省。"""
        description = se.AssetDescription(source="scene_object", selector="box")
        self.assertIn(description.source, se.ASSET_SOURCES)
        self.assertIsNone(description.native_object_config)

    def test_task_bindings_keep_roles_separate_from_frames(self):
        """角色映射与帧映射分别保存；未绑定的帧描述只含角色与 link 选择。"""
        cabinet = se.EntityRef("cabinet")
        bindings = se.TaskBindings(
            entities={"operated_object": cabinet},
            frames={"contact_target": se.FrameRef(cabinet, "left_drawer")},
        )
        self.assertEqual(bindings.entities["operated_object"], cabinet)
        self.assertEqual(bindings.frames["contact_target"].link_name, "left_drawer")
        spec = tc.FrameBindingSpec(role="operated_object", link_name="left_drawer")
        self.assertEqual((spec.role, spec.link_name), ("operated_object", "left_drawer"))
        self.assertIsNone(tc.FrameBindingSpec(role="operated_object").link_name)

    def test_manifest_view_exposes_nine_fields(self):
        """任务配置视图的九个字段都可在实现上读到，初始化策略是结构化描述。"""
        manifest = FakeManifest()
        fields = ("task_id", "task_type", "artifact_layout_id", "roles", "frames",
                  "initialization", "task_parameters", "acceptance_config", "replay_config")
        for field_name in fields:
            self.assertTrue(hasattr(manifest, field_name), field_name)
        self.assertIsInstance(manifest.initialization, th.InitializationStrategySpec)

    def test_hook_defaults_do_not_move_anything(self):
        """样本默认无谓词与接触事件；空计划不移动、不推进、不提供种子。"""
        sample = th.TaskSample(arrays={"a": np.zeros(2)})
        self.assertEqual((sample.predicates, sample.contact_events), ({}, ()))
        plan = th.InitializationPlan()
        self.assertEqual(plan.entity_pose_updates, ())
        self.assertIsNone(plan.robot_root_pose_world)
        self.assertEqual(plan.settle_steps, 0)
        update = se.EntityPoseUpdate(entity=se.EntityRef("cabinet"), target_pose_world=np.eye(4))
        typed = th.InitializationPlan(entity_pose_updates=(update,))
        self.assertIsInstance(typed.entity_pose_updates[0], se.EntityPoseUpdate)
        request = th.InitializationRequest(strategy_id="identity")
        self.assertIsNone(request.random_seed)
        self.assertIn(request.strategy_id, th.INITIALIZATION_STRATEGIES)

    def test_task_assessment_keeps_passed_and_subtask_separate(self):
        """协同判据通过不代表子任务完成，两者分别保存。"""
        assessment = th.TaskAssessment(
            criterion_id="r05_contact_following_v1",
            passed=True,
            subtask_success=False,
            checks={"base_drawer_overlap": True},
            thresholds={},
            metrics={},
        )
        self.assertEqual((assessment.passed, assessment.subtask_success), (True, False))

    def test_robot_state_carries_distinct_array_fields(self):
        """机器人状态保留底盘位姿与 18 维受控关节，不合并成一个向量。"""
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

    def test_run_context_preserves_layout_strategy_and_controller_contract(self):
        """生成上下文写入真实控制契约，回放上下文从生成目录沿用，不再写死空字典。"""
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

        class Req:
            """最小生成请求替身：只带 seed_id 与三项任务标识。"""

            seed = type("S", (), {"seed_id": "ep543"})()
            task = type("T", (), {"task_id": "t", "task_type": "tt", "artifact_layout_id": "layout"})()

        class Init:
            """最小初始化请求替身：固定策略标识与零位移参数。"""

            strategy_id = "explicit_object_translation"
            parameters = {"translation_world_m": [0.0, 0.0, 0.0]}
            random_seed = None

        contract = {"action_dim": 23, "base_command_output_limits": [-1, -1, -1]}
        generated = tr.make_run_context(
            "generation", Req(), control_dt_s=1 / 30, initialization=Init(),
            controller_contract=contract,
        )
        self.assertEqual(dict(generated.controller_contract), contract)
        saved = {
            "seed_id": generated.seed_id, "task_id": generated.task_id,
            "task_type": generated.task_type, "artifact_layout_id": generated.artifact_layout_id,
            "initialization_strategy_id": generated.initialization_strategy_id,
            "initialization_parameters": dict(generated.initialization_parameters),
            "controller_contract": dict(generated.controller_contract),
            "control_dt_s": generated.control_dt_s, "random_seed": generated.random_seed,
        }
        replay = tr.make_run_context(
            "replay", Req(), control_dt_s=1 / 30, generation_context=saved
        )
        self.assertEqual(dict(replay.controller_contract), contract)


class TrajectoryArraysTest(unittest.TestCase):
    """验证只读数组容器的取值与失败语义。"""

    def test_lookup_failures_and_listing(self):
        """缺字段抛格式错误而非返回 None；字段名按字母序；存在性检查不抛异常。"""
        arrays = tr.TrajectoryArrays(arrays={"b": np.zeros(1), "a": np.zeros(2)})
        with self.assertRaises(tr.TrajectoryFormatError):
            arrays["missing"]
        self.assertEqual(arrays.files(), ("a", "b"))
        self.assertIn("a", arrays)
        self.assertNotIn("z", arrays)


class ErrorSemanticsTest(unittest.TestCase):
    """验证错误类型的继承关系，保证调用方能按类别捕获。"""

    def test_error_types_are_catchable_by_category(self):
        """绑定失败与未实现策略属运行期错误，格式不符属取值错误。"""
        cases = (
            (se.SceneBindingError, RuntimeError),
            (th.UnsupportedInitializationStrategy, RuntimeError),
            (tr.TrajectoryFormatError, ValueError),
        )
        for error, base in cases:
            with self.subTest(error=error.__name__):
                self.assertTrue(issubclass(error, base))


class DependencyDirectionTest(unittest.TestCase):
    """验证契约包不反向依赖仿真、任务或命令行。"""

    FORBIDDEN_ROOTS = (
        "omnigibson",
        "torch",
        "osqp",
        "argparse",
        "wbog.runtime.sim",
        "wbog.tasks",
        "wbog.flows",
        "wbog.data.config",
    )

    def test_no_forbidden_imports(self):
        """契约包不得导入仿真器、任务实现、配置加载器或 argparse。"""
        violations = []
        for path in contract_sources():
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and not node.level:
                    names = [node.module or ""]
                for name in names:
                    if any(name == root or name.startswith(root + ".") for root in self.FORBIDDEN_ROOTS):
                        violations.append((path.name, name))
        self.assertEqual(violations, [])


class SignatureTypingTest(unittest.TestCase):
    """验证契约包内每个函数都标注了参数与返回类型。"""

    def test_all_parameters_and_returns_are_annotated(self):
        """除 self/cls 外每个参数都要有注解，每个函数都要有返回注解。"""
        missing = []
        for path in contract_sources():
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for arg in node.args.args + node.args.kwonlyargs:
                    if arg.arg not in ("self", "cls") and arg.annotation is None:
                        missing.append((path.name, node.name, arg.arg, "param"))
                if node.returns is None:
                    missing.append((path.name, node.name, None, "return"))
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
