"""场景访问行为测试：用假场景覆盖重叠粒度、资产绑定、作用域解析与错误路径。

不创建 OmniGibson 环境也不导入 omnigibson，全部通过 ``OmniGibsonSceneAccess`` 的依赖注入口
喂入假注册表与探针，验证真实解析逻辑。
"""

from __future__ import annotations

import unittest

import numpy as np

from wbog.core.contracts.scene_entities import (
    ASSET_SOURCES,
    AssetDescription,
    EntityPoseUpdate,
    EntityRef,
    FrameRef,
    PredicateSpec,
    SceneAccess,
    SceneBindingError,
    SceneEnumerationScope,
)
from wbog.runtime.sim.omnigibson_scene_access import OmniGibsonSceneAccess

WALL_LINKS = ("/World/wall/lower_wall_link", "/World/wall/upper_wall_link")


class FakeNode:
    """假场景节点：prim_path、碰撞几何标记与可读写位姿。"""

    def __init__(self, prim_path="", with_geometry=True):
        self.prim_path = prim_path
        self.collision_meshes = {"mesh": object()} if with_geometry else {}
        self.pose = (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))

    def get_position_orientation(self):
        """返回内部位置与四元数副本，不做物理计算。"""
        return self.pose[0].copy(), self.pose[1].copy()

    def set_position_orientation(self, position, orientation):
        """把位置与四元数转成 float 数组拷贝后保存，不刷新几何。"""
        self.pose = (np.asarray(position, float).copy(), np.asarray(orientation, float).copy())


class FakeObject(FakeNode):
    """假刚体对象：在节点之上持有多条 link 与关节位置。"""

    def __init__(self, name, link_paths=(), with_geometry=True):
        super().__init__("", with_geometry)
        self.name = name
        self.links = {p.rsplit("/", 1)[-1]: FakeNode(p, with_geometry) for p in link_paths}
        self.joints = np.zeros(4)

    def get_joint_positions(self):
        """返回内部关节位置数组的副本。"""
        return self.joints.copy()


def semantic_key_access():
    """构造语义键绑定场景：键 cabinet.n.01_1 指向实际名 cabinet_actual_007 的对象。"""
    obj = FakeObject("cabinet_actual_007", ("/World/cab/left_drawer",))
    return OmniGibsonSceneAccess(
        scene_objects={"cabinet_actual_007": obj},
        behavior_scopes={"cabinet.n.01_1": {"cabinet.n.01_1": obj}},
    )


def fake_env(scene_objects=(), object_scopes=()):
    """构造只含 scene.objects 与 task.object_scopes 的假环境，供注册表形态测试。"""
    env = type("Env", (), {})()
    env.scene = type("Scene", (), {"objects": list(scene_objects)})()
    env.task = type("Task", (), {"object_scopes": list(object_scopes)})()
    return env


class SceneAccessBehaviorTest(unittest.TestCase):
    """场景访问的真实行为测试集合。"""

    def test_protocol_enumeration_and_pose_roundtrip(self):
        """空构造即满足 SceneAccess 协议；枚举范围与位姿读写用假对象保持一致行为。"""
        wall = FakeObject("wall", ("/World/wall/lower_wall_link",))
        access = OmniGibsonSceneAccess(
            scene_objects={"wall": wall, "other": FakeObject("other", ())},
            behavior_scopes={"scope_a": {"wall": wall}},
        )
        self.assertIsInstance(access, SceneAccess)
        scoped = access.list_scene_entities(SceneEnumerationScope("behavior_task_scope", "scope_a"))
        self.assertEqual(scoped, (EntityRef("wall"),))
        whole = access.list_scene_entities(SceneEnumerationScope("whole_scene"))
        self.assertEqual(set(whole), {EntityRef("wall"), EntityRef("other")})
        target = np.eye(4)
        target[:3, 3] = 1.0, 2.0, 3.0
        access.set_entity_pose_world(EntityPoseUpdate(EntityRef("wall"), target))
        np.testing.assert_allclose(access.read_frame_pose_world(FrameRef(EntityRef("wall"))), target, 1e-6)

    def test_same_wall_two_links_yields_one_new_path_pair(self):
        """同一面墙两个 link 的重叠产生 1 条新路径对，压成对象集合后差为 0。"""
        subject = FakeObject("subject", ("/World/subject/link_a",))
        lower = ("/World/subject/link_a", "/World/wall/lower_wall_link")
        upper = ("/World/subject/link_a", "/World/wall/upper_wall_link")
        access = OmniGibsonSceneAccess(
            scene_objects={"subject": subject, "wall": FakeObject("wall", WALL_LINKS)},
            overlap_probe=lambda obj: {lower, upper} if obj is subject else set(),
        )
        after = access.query_external_overlaps(EntityRef("subject"))
        self.assertNotIn(("/World/subject/link_a", "/World/subject/link_a"), after)
        self.assertEqual(after, {lower, upper})
        self.assertEqual({body for _, body in after} - set(WALL_LINKS), set())

    def test_three_asset_sources_and_native_config_passthrough(self):
        """三种资产来源都能绑定，外部对象描述完整进入原生构建器。"""
        built = {}

        def builder(name, config):
            """记录名称与原生配置引用并返回假对象，供断言检查未拷贝。"""
            built.update(name=name, config=config)
            return FakeObject(name, ("/World/external/link",))

        access = OmniGibsonSceneAccess(
            scene_objects={"scene_item": FakeObject("scene_item", ("/World/scene/link",))},
            behavior_scopes={"scope_a": {"scope_item": FakeObject("scope_item", ("/World/scope/link",))}},
            external_asset_builder=builder,
        )
        resolve = access.resolve_scene_entity
        self.assertEqual(ASSET_SOURCES, ("behavior_scope", "scene_object", "external_asset"))
        self.assertEqual(resolve(AssetDescription("behavior_scope", "scope_item")), EntityRef("scope_item"))
        self.assertEqual(resolve(AssetDescription("scene_object", "scene_item")), EntityRef("scene_item"))
        native = {"type": "DatasetObject", "name": "external_item", "scale": [1.0, 1.0, 1.0]}
        ref = resolve(AssetDescription("external_asset", "external_item", native_object_config=native))
        self.assertEqual((ref, built["name"]), (EntityRef("external_item"), "external_item"))
        self.assertIs(built["config"], native)

    def test_six_error_paths_are_raisable(self):
        """对象不存在、link 缺失、来源不支持、重名、无碰撞几何、谓词不支持各报一次。"""
        duplicate = FakeObject("dup", ("/World/dup/link",))
        access = OmniGibsonSceneAccess(
            scene_objects={"wall": FakeObject("wall", WALL_LINKS), "dup": duplicate},
            behavior_scopes={"scope_a": {"dup": duplicate}},
            external_asset_builder=lambda name, config: FakeObject(name, ("/World/n/link",)),
        )
        flat = OmniGibsonSceneAccess(
            scene_objects={"flat": FakeObject("flat", ("/World/flat/link",), False)},
            overlap_probe=lambda obj: set(),
        )
        wall_ref = FrameRef(EntityRef("wall"))
        failing = {
            "missing_object": lambda: access.resolve_scene_entity(AssetDescription("scene_object", "x")),
            "missing_link": lambda: access.validate_frame_reference(FrameRef(EntityRef("wall"), "no_link")),
            "unknown_source": lambda: access.resolve_scene_entity(AssetDescription("nope", "wall")),
            "duplicate_name": lambda: access.resolve_scene_entity(
                AssetDescription("external_asset", "dup", native_object_config={"type": "X"})
            ),
            "no_collision_geometry": lambda: flat.query_external_overlaps(EntityRef("flat")),
            "unsupported_predicate": lambda: access.read_task_predicate(
                PredicateSpec("UnsupportedPredicate", wall_ref), None
            ),
        }
        for label, call in failing.items():
            with self.subTest(case=label), self.assertRaises(SceneBindingError):
                call()

    def test_scene_object_registry_forms(self):
        """对象注册表在映射、序列与 env 三种来源下都能解析，无 name 的对象直接报错。"""
        obj_a = FakeObject("a", ("/World/a/link",))
        obj_b = FakeObject("b", ("/World/b/link",))
        forms = {"mapping": {"a": obj_a, "b": obj_b}, "sequence": (obj_a, obj_b)}
        for label, source in forms.items():
            with self.subTest(form=label):
                access = OmniGibsonSceneAccess(scene_objects=source)
                self.assertEqual(access.resolve_scene_entity(AssetDescription("scene_object", "a")), EntityRef("a"))

        nameless_object = type("Nameless", (), {})()  # 无 name 属性，校验归一化不做 str 兜底
        nameless = OmniGibsonSceneAccess(fake_env(scene_objects=(FakeObject("ok", ()), nameless_object)))
        with self.assertRaises(SceneBindingError):
            nameless.resolve_scene_entity(AssetDescription("scene_object", "ok"))

    def test_behavior_scope_registry_forms(self):
        """作用域以列表或 .objects 属性给出时唯一命中，歧义、零命中、坏值与语义键重名都报错。"""
        cabinet = FakeObject("cabinet", ("/World/cab/link",))
        other = FakeObject("other", ("/World/other/link",))
        access = OmniGibsonSceneAccess(env=fake_env(object_scopes=({"cabinet": cabinet}, {"other": other})))
        by_name = access.resolve_scene_entity(AssetDescription("behavior_scope", "cabinet"))
        self.assertEqual(by_name, EntityRef("cabinet"))
        by_key = access.list_scene_entities(SceneEnumerationScope("behavior_task_scope", "scope_0"))
        self.assertEqual(by_key, (EntityRef("cabinet"),))
        inner_scope = type("Scope", (), {"objects": {"inner": FakeObject("inner", ())}})()
        attributed = OmniGibsonSceneAccess(env=fake_env(object_scopes=(inner_scope,)))
        resolved_inner = attributed.resolve_scene_entity(AssetDescription("behavior_scope", "inner"))
        self.assertEqual(resolved_inner, EntityRef("inner"))
        ambiguous = OmniGibsonSceneAccess(env=fake_env(object_scopes=(
            {"dup": FakeObject("dup", ("/World/one/link",))},
            {"dup": FakeObject("dup", ("/World/two/link",))})))
        with self.assertRaises(SceneBindingError) as ctx:
            ambiguous.resolve_scene_entity(AssetDescription("behavior_scope", "dup"))
        self.assertIn("ambiguous", str(ctx.exception))
        with self.assertRaises(SceneBindingError):
            ambiguous.list_scene_entities(SceneEnumerationScope("behavior_task_scope"))
        missing = OmniGibsonSceneAccess(env=fake_env(object_scopes=({"a": FakeObject("a", ())},)))
        with self.assertRaises(SceneBindingError) as ctx:
            missing.resolve_scene_entity(AssetDescription("behavior_scope", "not_there"))
        self.assertIn("not found", str(ctx.exception))
        for bad_scopes in ({"s": {"key": None}}, {"s": {"key": FakeObject("", ())}}):
            with self.subTest(scopes=bad_scopes), self.assertRaises(SceneBindingError):
                OmniGibsonSceneAccess(behavior_scopes=bad_scopes).resolve_scene_entity(
                    AssetDescription("behavior_scope", "key"))

        bound = semantic_key_access()
        ref = bound.resolve_scene_entity(AssetDescription("behavior_scope", "cabinet.n.01_1"))
        self.assertEqual(ref, EntityRef("cabinet_actual_007"))
        link_pose = bound.read_frame_pose_world(FrameRef(entity=ref, link_name="left_drawer"))
        self.assertEqual(link_pose.shape, (4, 4))
        bound_names = bound.list_scene_entities(SceneEnumerationScope("behavior_task_scope"))
        self.assertEqual(set(bound_names), {EntityRef("cabinet_actual_007")})
        self.assertNotIn(EntityRef("cabinet.n.01_1"), bound_names)


if __name__ == "__main__":
    unittest.main()
