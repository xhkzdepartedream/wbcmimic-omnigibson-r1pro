"""关抽屉任务初始化的离线测试：四类拒绝与未实现策略。

测试全部使用内存假场景，不创建 OmniGibson 环境、不导入 torch，也不启动仿真。
假场景完整实现 ``SceneAccess`` 协议所需的方法，让真实的 ``CloseDrawerInitializer``
在纯离线条件下执行完整的取基线→计划→稳定前检查→稳定后检查链路。
"""
from __future__ import annotations

import unittest

import numpy as np

from wbog.contracts.scene_entities import (
    AssetDescription,
    EntityRef,
    FrameRef,
    SceneAccess,
    TaskBindings,
)
from wbog.contracts.task_hooks import (
    InitializationRequest,
    UnsupportedInitializationStrategy,
)
from wbog.config.task_manifest import TaskManifest
from wbog.tasks.close_drawer.initialization import CloseDrawerInitializer
from wbog.tasks.close_drawer import build_close_drawer_components


class FakeScene:
    """内存假场景：支持位姿、关节、Inside、外部重叠与谓词查询。"""

    def __init__(self):
        """初始化假场景的默认实体与空接触集合。

        输入:
          · 无外部输入。
        输出:
          · 返回带一个柜体实体与默认根位姿的假场景。
        失败行为:
          · 无显式失败行为。
        """
        self.name = "cabinet_actual_007"
        self.root = np.eye(4)
        self.joints = np.array([0.3, 0.0])
        self.inside = (EntityRef(object_name="cup"),)
        self.external = {(f"/World/wall/lower", f"/World/other/{i}") for i in range(2)}
        self.pose_reads = 0

    def resolve_scene_entity(self, description):
        """按资产描述返回唯一的柜体引用。

        输入:
          · description: 资产描述，被本假场景忽略。
        输出:
          · 返回柜体 ``EntityRef``。
        失败行为:
          · 本假场景不抛异常。
        """
        return EntityRef(object_name=self.name)

    def validate_frame_reference(self, frame):
        """确认坐标系可读。

        输入:
          · frame: 待校验坐标系，被本假场景忽略。
        输出:
          · 无返回值；静默通过。
        失败行为:
          · 本假场景不抛异常。
        """
        return None

    def read_frame_pose_world(self, frame):
        """返回柜体根位姿副本并计数。

        输入:
          · frame: 目标坐标系，被本假场景忽略。
        输出:
          · 返回 (4, 4) 位姿副本。
        失败行为:
          · 本假场景不抛异常。
        """
        self.pose_reads += 1
        return self.root.copy()

    def read_articulated_joint_positions(self, entity):
        """返回柜体关节位置副本。

        输入:
          · entity: 被查询实体，被本假场景忽略。
        输出:
          · 返回关节位置数组副本。
        失败行为:
          · 本假场景不抛异常。
        """
        return self.joints.copy()

    def query_hand_contact_pairs(self, end_effector, frame, current_only=True):
        """返回空接触对元组。

        输入:
          · end_effector: 手标识。
          · frame: 查询坐标系。
          · current_only: 是否只看当前步。
        输出:
          · 返回空元组。
        失败行为:
          · 本假场景不抛异常。
        """
        return ()

    def query_external_overlaps(self, entity):
        """返回当前外部重叠路径对集合的副本。

        输入:
          · entity: 被查询实体，被本假场景忽略。
        输出:
          · 返回外部重叠集合副本。
        失败行为:
          · 本假场景不抛异常。
        """
        return set(self.external)

    def list_contained_entities(self, entity, candidate_entities):
        """返回当前位于柜体内部的候选实体。

        输入:
          · entity: 容器实体。
          · candidate_entities: 候选实体序列。
        输出:
          · 返回仍在内部的实体元组。
        失败行为:
          · 本假场景不抛异常。
        """
        inside_set = set(self.inside)
        return tuple(c for c in candidate_entities if c in inside_set)

    def read_task_predicate(self, predicate_spec, bindings):
        """返回抽屉打开谓词的固定取值。

        输入:
          · predicate_spec: 谓词请求。
          · bindings: 绑定结果。
        输出:
          · 返回 True。
        失败行为:
          · 本假场景不抛异常。
        """
        return True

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
        """把柜体根位姿写到目标值。

        输入:
          · update: 位姿更新请求。
        输出:
          · 无返回值；写入内部根位姿。
        失败行为:
          · 本假场景不抛异常。
        """
        self.root = np.array(update.target_pose_world, dtype=float).copy()

    def list_scene_entities(self, scope):
        """返回行为作用域内的候选实体。

        输入:
          · scope: 枚举范围。
        输出:
          · 返回含一个内部物体的实体元组。
        失败行为:
          · 本假场景不抛异常。
        """
        return (EntityRef(object_name="cup"),)


def make_manifest(strategy="explicit_object_translation", **overrides):
    """构造一个满足契约的任务清单。

    输入:
      · strategy: 初始化策略标识。
      · overrides: 覆盖 initialization.parameters 的键值。
    输出:
      · 返回 ``TaskManifest`` 实例。
    失败行为:
      · 无显式失败行为。
    """
    from wbog.contracts.scene_entities import AssetDescription as AD
    from wbog.contracts.task_configuration import (
        FrameBindingSpec,
        InitializationStrategySpec,
    )
    params = {
        "translation_world_m": [0.0, 0.0, 0.0],
        "settle_steps": 6,
        "max_root_settle_error_m": 0.002,
        "max_articulated_joint_change": 0.002,
        "contained_object_policy": "preserve_current_membership",
        "contained_object_candidates": "behavior_task_scope",
    }
    params.update(overrides)
    return TaskManifest(
        task_id="close_drawer_r05",
        task_type="close_drawer_contact_following",
        artifact_layout_id="close_drawer_legacy_v1",
        roles={"operated_object": AD(source="behavior_scope", selector="cabinet.n.01_1")},
        frames={
            "augmentation_anchor": FrameBindingSpec(role="operated_object"),
            "contact_target": FrameBindingSpec(role="operated_object", link_name="left_drawer"),
            "source_contact_target": FrameBindingSpec(role="operated_object"),
        },
        initialization=InitializationStrategySpec(strategy_id=strategy, parameters=params),
        task_parameters={"active_end_effector": "left"},
        acceptance_config={},
        replay_config={},
    )


def make_bindings():
    """构造指向假场景柜体的任务绑定。

    输入:
      · 无外部输入。
    输出:
      · 返回 ``TaskBindings`` 实例。
    失败行为:
      · 无显式失败行为。
    """
    entity = EntityRef(object_name="cabinet_actual_007")
    return TaskBindings(
        entities={"operated_object": entity},
        frames={
            "augmentation_anchor": FrameRef(entity=entity),
            "contact_target": FrameRef(entity=entity, link_name="left_drawer"),
            "source_contact_target": FrameRef(entity=entity),
        },
    )


class InitializationTest(unittest.TestCase):
    """初态计划的策略语义与四类拒绝行为测试。"""

    def test_identity_returns_empty_plan(self):
        """identity 策略返回空计划，不移动实体。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言计划不含任何位姿更新。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        initializer = CloseDrawerInitializer(make_manifest(strategy="identity"))
        scene, bindings = FakeScene(), make_bindings()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        plan = initializer.plan_initial_state_updates(
            baseline, InitializationRequest(strategy_id="identity"), np.random.default_rng(0)
        )
        self.assertEqual(plan.entity_pose_updates, ())
        self.assertEqual(plan.settle_steps, 6)
        self.assertIsNone(plan.robot_root_pose_world)

    def test_translation_uses_yaml_parameters(self):
        """显式平移使用清单参数并设 settle_steps=6。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言计划的目标位姿与清单平移一致。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        initializer = CloseDrawerInitializer(
            make_manifest(translation_world_m=[-0.05, 0.02, 0.0])
        )
        scene, bindings = FakeScene(), make_bindings()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        plan = initializer.plan_initial_state_updates(
            baseline,
            InitializationRequest(strategy_id="explicit_object_translation"),
            np.random.default_rng(0),
        )
        self.assertEqual(len(plan.entity_pose_updates), 1)
        target = plan.entity_pose_updates[0].target_pose_world
        np.testing.assert_allclose(target[:3, 3], [-0.05, 0.02, 0.0])
        self.assertEqual(plan.settle_steps, 6)

    def test_unsupported_strategy_raises_before_scene_change(self):
        """未实现策略在任何场景修改前抛错。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛出 ``UnsupportedInitializationStrategy``。
        失败行为:
          · 未抛异常或异常类型不符时断言失败。
        """
        initializer = CloseDrawerInitializer(make_manifest())
        scene, bindings = FakeScene(), make_bindings()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        before_pose = scene.root.copy()
        with self.assertRaises(UnsupportedInitializationStrategy):
            initializer.plan_initial_state_updates(
                baseline, InitializationRequest(strategy_id="random_translation"),
                np.random.default_rng(0),
            )
        np.testing.assert_array_equal(scene.root, before_pose)

    def test_new_external_overlap_rejected_before_settling(self):
        """新增外部重叠在稳定前拒绝。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言检查不合法且原因为新增重叠。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        initializer = CloseDrawerInitializer(make_manifest())
        scene, bindings = FakeScene(), make_bindings()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        scene.external.add(("/World/wall/lower", "/World/new/link"))
        check = initializer.check_initial_state_before_settling(
            scene, bindings, baseline, None
        )
        self.assertFalse(check.valid)
        self.assertEqual(check.reason, "NEW_EXTERNAL_OVERLAP")
        self.assertIn("new_external_overlaps", check.details)

    def test_lost_inside_rejected_after_settling(self):
        """Inside 关系丢失在稳定后拒绝。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言检查不合法。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        initializer = CloseDrawerInitializer(make_manifest())
        scene, bindings = FakeScene(), make_bindings()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        scene.inside = ()
        check = initializer.check_initial_state_after_settling(
            scene, bindings, baseline, None
        )
        self.assertFalse(check.valid)
        self.assertIn("cup", check.details["lost_inside"])

    def test_root_drift_rejected_after_settling(self):
        """根位姿漂移超过 0.002 m 在稳定后拒绝。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言检查不合法且误差超过容差。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        initializer = CloseDrawerInitializer(make_manifest())
        scene, bindings = FakeScene(), make_bindings()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        scene.root[0, 3] = 0.01
        check = initializer.check_initial_state_after_settling(
            scene, bindings, baseline, None
        )
        self.assertFalse(check.valid)
        self.assertGreater(check.details["settled_root_error_m"], 0.002)

    def test_joint_change_rejected_after_settling(self):
        """机构关节变化超过 0.002 在稳定后拒绝。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言检查不合法且变化超过容差。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        initializer = CloseDrawerInitializer(make_manifest())
        scene, bindings = FakeScene(), make_bindings()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        scene.joints[0] += 0.01
        check = initializer.check_initial_state_after_settling(
            scene, bindings, baseline, None
        )
        self.assertFalse(check.valid)
        self.assertGreater(check.details["settled_joint_change"], 0.002)

    def test_valid_state_passes_both_checks(self):
        """未改动的状态通过稳定前后检查。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言两项检查都合法。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        initializer = CloseDrawerInitializer(make_manifest())
        scene, bindings = FakeScene(), make_bindings()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        self.assertTrue(
            initializer.check_initial_state_before_settling(scene, bindings, baseline, None).valid
        )
        self.assertTrue(
            initializer.check_initial_state_after_settling(scene, bindings, baseline, None).valid
        )

    def test_factory_defers_instance_creation(self):
        """组件工厂延迟创建 runtime 与 initializer。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言工厂返回可调用对象与离线判定器。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        manifest = make_manifest()
        components = build_close_drawer_components(manifest)
        self.assertTrue(callable(components.runtime_factory))
        self.assertTrue(callable(components.initializer_factory))
        self.assertIsInstance(components.initializer_factory(manifest), CloseDrawerInitializer)
        self.assertIsInstance(components.runtime_factory(manifest), object)


if __name__ == "__main__":
    unittest.main()
