"""场景访问的行为测试：用假场景覆盖重叠粒度、资产绑定与错误路径。

本测试不创建 OmniGibson 环境，也不导入 omnigibson；通过 ``OmniGibsonSceneAccess`` 的
依赖注入口把假对象注册表、假重叠探针与记录型外部资产构建器喂进去，验证真实逻辑。
"""
from __future__ import annotations

import unittest

import numpy as np

from wbog.contracts.scene_entities import (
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
from wbog.sim.omnigibson_scene_access import OmniGibsonSceneAccess


class FakeLink:
    """假 link：提供 prim_path、碰撞几何标记与可读写位姿。"""

    def __init__(self, prim_path, with_geometry=True):
        """初始化假 link：保存 prim 路径与碰撞几何标记，并置零位姿。

        输入:
          · prim_path: link 的 prim 路径，保存为 prim_path 属性。
          · with_geometry: 为真时放入一个占位碰撞网格，默认 True。
        输出:
          · 无返回值；初始化位置、四元数与碰撞网格字段。
        失败行为:
          · 无显式失败行为。
        """
        self.prim_path = prim_path
        self.collision_meshes = {"mesh": object()} if with_geometry else {}
        self._position = np.zeros(3)
        self._quat = np.array([0.0, 0.0, 0.0, 1.0])

    def get_position_orientation(self):
        """返回初始化时给定的位置与四元数副本，不做物理计算。

        输入:
          · 无外部输入。
        输出:
          · 返回内部位置与四元数各自的副本。
        失败行为:
          · 无显式失败行为。
        """
        return self._position.copy(), self._quat.copy()

    def set_position_orientation(self, position, orientation):
        """把 link 位姿写入内部字段，仅做数组转换与拷贝，不刷新几何。

        输入:
          · position: 新的位置，转成 float 数组后保存。
          · orientation: 新的四元数，转成 float 数组后保存。
        输出:
          · 无返回值；更新写入内部字段供测试读取。
        失败行为:
          · 输入无法转成 float 数组时由 np.asarray 抛出转换异常。
        """
        self._position = np.asarray(position, dtype=float).copy()
        self._quat = np.asarray(orientation, dtype=float).copy()


class FakeObject:
    """假刚体对象：持有多条 link、根位姿与关节位置。"""

    def __init__(self, name, link_paths=(), with_geometry=True):
        """初始化假对象：按 link 路径建 link 表，并置零位姿与关节位置。

        输入:
          · name: 对象名称，保存为 name 属性。
          · link_paths: link 的 prim 路径序列，按末段名称建 FakeLink 表。
          · with_geometry: 是否给每条 link 放碰撞几何标记，默认 True。
        输出:
          · 无返回值；初始化供测试使用的内部字段。
        失败行为:
          · 无显式失败行为；路径格式异常时由 rsplit 处理，不额外校验。
        """
        self.name = name
        self.links = {path.rsplit("/", 1)[-1]: FakeLink(path, with_geometry)
                      for path in link_paths}
        self._position = np.zeros(3)
        self._quat = np.array([0.0, 0.0, 0.0, 1.0])
        self._joints = np.zeros(4)

    def get_position_orientation(self):
        """返回初始化时给定的根位置与四元数副本，不做物理计算。

        输入:
          · 无外部输入。
        输出:
          · 返回内部位置与四元数各自的副本。
        失败行为:
          · 无显式失败行为。
        """
        return self._position.copy(), self._quat.copy()

    def set_position_orientation(self, position, orientation):
        """把根位姿写入内部字段，仅做数组转换与拷贝，不刷新几何。

        输入:
          · position: 新的位置，转成 float 数组后保存。
          · orientation: 新的四元数，转成 float 数组后保存。
        输出:
          · 无返回值；更新写入内部字段供测试读取。
        失败行为:
          · 输入无法转成 float 数组时由 np.asarray 抛出转换异常。
        """
        self._position = np.asarray(position, dtype=float).copy()
        self._quat = np.asarray(orientation, dtype=float).copy()

    def get_joint_positions(self):
        """返回内部保存的关节位置数组的副本，不做物理计算。

        输入:
          · 无外部输入。
        输出:
          · 返回关节位置数组的副本。
        失败行为:
          · 无显式失败行为。
        """
        return self._joints.copy()


def wall_object():
    """构造一面墙对象，含两条不同 link，用于重叠粒度测试。

    输入:
      · 无外部输入。
    输出:
      · 返回名为 wall 的 FakeObject，含 lower_wall_link 与 upper_wall_link 两条 link。
    失败行为:
      · 无显式失败行为。
    """
    return FakeObject("wall", (
        "/World/wall/lower_wall_link",
        "/World/wall/upper_wall_link",
    ))


def semantic_key_access():
    """构造语义键绑定场景：键 cabinet.n.01_1 指向实际名 cabinet_actual_007 的对象。

    输入:
      · 无外部输入。
    输出:
      · 返回含该对象注册表与作用域映射的 OmniGibsonSceneAccess。
    失败行为:
      · 无显式失败行为。
    """
    obj = FakeObject("cabinet_actual_007", ("/World/cab/left_drawer",))
    return OmniGibsonSceneAccess(
        scene_objects={"cabinet_actual_007": obj},
        behavior_scopes={"cabinet.n.01_1": {"cabinet.n.01_1": obj}},
    )


class SceneAccessBehaviorTest(unittest.TestCase):
    """场景访问的真实行为测试集合。"""

    def test_scene_access_protocol_implemented(self):
        """断言 OmniGibsonSceneAccess 实现了 SceneAccess 全部十个方法。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        access = OmniGibsonSceneAccess()
        self.assertIsInstance(access, SceneAccess)
        required = (
            "resolve_scene_entity", "validate_frame_reference", "read_frame_pose_world",
            "read_articulated_joint_positions", "query_hand_contact_pairs",
            "query_external_overlaps", "list_contained_entities", "read_task_predicate",
            "set_entity_pose_world", "list_scene_entities",
        )
        for name in required:
            self.assertTrue(callable(getattr(access, name, None)), name)

    def test_same_wall_two_links_yields_one_new_path_pair(self):
        """同一面墙两个 link 的重叠应产生 1 条新路径对，压成对象集合后差为 0。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        wall = wall_object()
        subject = FakeObject("subject", ("/World/subject/link_a",))
        subject_ref = EntityRef("subject")
        before_pairs = {("/World/subject/link_a", "/World/wall/lower_wall_link")}
        after_pairs = {
            ("/World/subject/link_a", "/World/wall/lower_wall_link"),
            ("/World/subject/link_a", "/World/wall/upper_wall_link"),
        }
        access = OmniGibsonSceneAccess(
            scene_objects={"subject": subject, "wall": wall},
            overlap_probe=lambda obj: set(after_pairs if obj is subject else ()),
        )
        before = set(before_pairs)
        after = access.query_external_overlaps(subject_ref)
        self.assertNotIn(("/World/subject/link_a", "/World/subject/link_a"), after)
        new_pairs = after - before
        self.assertEqual(len(new_pairs), 1, new_pairs)
        # 把路径对压成对象集合（去掉 link 名）时，新增的同一面墙不体现为新对象。
        owning_object = lambda path: "/".join(path.split("/")[:-1])
        before_objects = {owning_object(body) for _, body in before}
        after_objects = {owning_object(body) for _, body in after}
        self.assertEqual(len(after_objects - before_objects), 0)

    def test_three_asset_sources_and_native_config_passthrough(self):
        """三种资产来源都能绑定，外部对象描述完整进入原生构建器。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        scope_object = FakeObject("scope_item", ("/World/scope/link",))
        scene_object = FakeObject("scene_item", ("/World/scene/link",))
        built = {}

        def builder(name, config):
            """外部资产构建器替身：记录名称与原生配置并返回一个假对象。

            输入:
              · name: 待构建对象的名称，写入 built 字典供测试断言。
              · config: 原生对象配置，按引用写入 built 字典，不做拷贝或校验。
            输出:
              · 返回一个仅含单条 link 的 FakeObject，其名称等于 name。
            失败行为:
              · 无显式失败行为；任何异常均由被测试的解析逻辑捕获或透传。
            """
            built["name"] = name
            built["config"] = config
            return FakeObject(name, ("/World/external/link",))

        access = OmniGibsonSceneAccess(
            scene_objects={"scene_item": scene_object},
            behavior_scopes={"scope_a": {"scope_item": scope_object}},
            external_asset_builder=builder,
        )
        self.assertEqual(ASSET_SOURCES, ("behavior_scope", "scene_object", "external_asset"))
        self.assertEqual(
            access.resolve_scene_entity(AssetDescription("behavior_scope", "scope_item")),
            EntityRef("scope_item"),
        )
        self.assertEqual(
            access.resolve_scene_entity(AssetDescription("scene_object", "scene_item")),
            EntityRef("scene_item"),
        )
        native = {"type": "DatasetObject", "name": "external_item", "scale": [1.0, 1.0, 1.0]}
        ref = access.resolve_scene_entity(
            AssetDescription("external_asset", "external_item", native_object_config=native)
        )
        self.assertEqual(ref, EntityRef("external_item"))
        self.assertEqual(built["name"], "external_item")
        self.assertIs(built["config"], native)

    def test_six_error_paths_are_raisable(self):
        """对象不存在、link 缺失、重名、来源不支持、无碰撞几何、谓词不支持各报一次。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        wall = wall_object()
        duplicate = FakeObject("dup", ("/World/dup/link",))
        access = OmniGibsonSceneAccess(
            scene_objects={"wall": wall, "dup": duplicate},
            behavior_scopes={"scope_a": {"dup": duplicate}},
            external_asset_builder=lambda name, config: FakeObject(name, ("/World/n/link",)),
        )
        with self.assertRaises(SceneBindingError):
            access.resolve_scene_entity(AssetDescription("scene_object", "missing"))
        with self.assertRaises(SceneBindingError):
            access.validate_frame_reference(FrameRef(EntityRef("wall"), "no_such_link"))
        with self.assertRaises(SceneBindingError):
            access.resolve_scene_entity(AssetDescription(
                "external_asset", "dup", native_object_config={"type": "X"}
            ))
        with self.assertRaises(SceneBindingError):
            access.resolve_scene_entity(AssetDescription("unknown_source", "wall"))
        no_geometry = FakeObject("flat", ("/World/flat/link",), with_geometry=False)
        access_no_geometry = OmniGibsonSceneAccess(
            scene_objects={"flat": no_geometry},
            overlap_probe=lambda obj: set(),
        )
        with self.assertRaises(SceneBindingError):
            access_no_geometry.query_external_overlaps(EntityRef("flat"))
        with self.assertRaises(SceneBindingError):
            access.read_task_predicate(
                PredicateSpec("UnsupportedPredicate", FrameRef(EntityRef("wall"))),
                None,
            )

    def test_scope_enumeration_and_pose_roundtrip(self):
        """枚举范围与位姿读写用假对象也能保持一致行为。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        obj = FakeObject("wall", ("/World/wall/lower_wall_link",))
        access = OmniGibsonSceneAccess(
            scene_objects={"wall": obj, "other": FakeObject("other", ())},
            behavior_scopes={"scope_a": {"wall": obj}},
        )
        scoped = access.list_scene_entities(SceneEnumerationScope("behavior_task_scope", "scope_a"))
        self.assertEqual(scoped, (EntityRef("wall"),))
        whole = access.list_scene_entities(SceneEnumerationScope("whole_scene"))
        self.assertEqual(set(whole), {EntityRef("wall"), EntityRef("other")})
        target = np.eye(4)
        target[:3, 3] = [1.0, 2.0, 3.0]
        access.set_entity_pose_world(EntityPoseUpdate(EntityRef("wall"), target))
        read_back = access.read_frame_pose_world(FrameRef(EntityRef("wall")))
        np.testing.assert_allclose(read_back, target, atol=1e-6)

    def test_objects_as_list_are_normalized(self):
        """列表形态的 env.scene.objects 按 .name 建表后 scene_object 能成功解析。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        obj_a = FakeObject("a", ("/World/a/link",))
        obj_b = FakeObject("b", ("/World/b/link",))
        env = type("Env", (), {})()
        env.scene = type("Scene", (), {"objects": [obj_a, obj_b]})()
        env.task = type("Task", (), {"object_scopes": []})()
        access = OmniGibsonSceneAccess(env=env)
        self.assertEqual(
            access.resolve_scene_entity(AssetDescription("scene_object", "a")),
            EntityRef("a"),
        )
        self.assertEqual(access._objects(), {"a": obj_a, "b": obj_b})

    def test_objects_as_mapping_still_work(self):
        """映射形态的注入对象注册表保持原有解析行为。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        obj_a = FakeObject("a", ("/World/a/link",))
        access = OmniGibsonSceneAccess(scene_objects={"a": obj_a})
        self.assertEqual(access._objects(), {"a": obj_a})
        self.assertEqual(
            access.resolve_scene_entity(AssetDescription("scene_object", "a")),
            EntityRef("a"),
        )

    def test_objects_list_without_name_raises(self):
        """对象列表里出现无 .name 的对象时抛 SceneBindingError，不用 str 兜底。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        class Nameless:
            """没有 name 属性的假对象。"""
        env = type("Env", (), {})()
        env.scene = type("Scene", (), {"objects": [FakeObject("ok", ()), Nameless()]})()
        access = OmniGibsonSceneAccess(env=env)
        with self.assertRaises(SceneBindingError):
            access.resolve_scene_entity(AssetDescription("scene_object", "ok"))

    def test_scopes_as_list_unique_hit(self):
        """作用域为列表时，behavior_scope selector 在唯一命中下成功解析。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        cabinet = FakeObject("cabinet", ("/World/cab/link",))
        other = FakeObject("other", ("/World/other/link",))
        env = type("Env", (), {})()
        env.scene = type("Scene", (), {"objects": []})()
        env.task = type("Task", (), {"object_scopes": [
            {"cabinet": cabinet}, {"other": other},
        ]})()
        access = OmniGibsonSceneAccess(env=env)
        self.assertEqual(
            access.resolve_scene_entity(AssetDescription("behavior_scope", "cabinet")),
            EntityRef("cabinet"),
        )

    def test_scope_ambiguous_across_mappings(self):
        """selector 同时出现在两个作用域中时报 ambiguous。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        obj1 = FakeObject("dup", ("/World/one/link",))
        obj2 = FakeObject("dup", ("/World/two/link",))
        env = type("Env", (), {})()
        env.scene = type("Scene", (), {"objects": []})()
        env.task = type("Task", (), {"object_scopes": [
            {"dup": obj1}, {"dup": obj2},
        ]})()
        access = OmniGibsonSceneAccess(env=env)
        with self.assertRaises(SceneBindingError) as ctx:
            access.resolve_scene_entity(AssetDescription("behavior_scope", "dup"))
        self.assertIn("ambiguous", str(ctx.exception))

    def test_scope_zero_hit(self):
        """selector 在所有作用域中都未出现时报 not found。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        env = type("Env", (), {})()
        env.scene = type("Scene", (), {"objects": []})()
        env.task = type("Task", (), {"object_scopes": [{"a": FakeObject("a", ())}]})()
        access = OmniGibsonSceneAccess(env=env)
        with self.assertRaises(SceneBindingError) as ctx:
            access.resolve_scene_entity(AssetDescription("behavior_scope", "missing"))
        self.assertIn("not found", str(ctx.exception))

    def test_list_scene_entities_with_list_scopes(self):
        """列表形态 scopes 下的 behavior_task_scope 枚举正常返回全部名称。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        obj_a = FakeObject("a", ())
        obj_b = FakeObject("b", ())
        env = type("Env", (), {})()
        env.scene = type("Scene", (), {"objects": []})()
        env.task = type("Task", (), {"object_scopes": [
            {"a": obj_a}, {"b": obj_b},
        ]})()
        access = OmniGibsonSceneAccess(env=env)
        listed = access.list_scene_entities(SceneEnumerationScope("behavior_task_scope"))
        self.assertEqual(listed, (EntityRef("a"), EntityRef("b")))
        by_key = access.list_scene_entities(
            SceneEnumerationScope("behavior_task_scope", "scope_0")
        )
        self.assertEqual(by_key, (EntityRef("a"),))

    def test_scope_objects_attribute_forms(self):
        """作用域元素带 .objects 属性时按其映射归一化。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        obj = FakeObject("inner", ())
        scope = type("Scope", (), {"objects": {"inner": obj}})()
        env = type("Env", (), {})()
        env.scene = type("Scene", (), {"objects": []})()
        env.task = type("Task", (), {"object_scopes": [scope]})()
        access = OmniGibsonSceneAccess(env=env)
        self.assertEqual(
            access.resolve_scene_entity(AssetDescription("behavior_scope", "inner")),
            EntityRef("inner"),
        )


    def test_behavior_scope_returns_actual_object_name(self):
        """语义键解析返回对象实际名而非语义键。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言解析结果与对象实际名相等。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        access = semantic_key_access()
        ref = access.resolve_scene_entity(AssetDescription("behavior_scope", "cabinet.n.01_1"))
        self.assertEqual(ref, EntityRef("cabinet_actual_007"))
        self.assertNotEqual(ref.object_name, "cabinet.n.01_1")

    def test_bound_entity_root_pose_is_readable(self):
        """语义键绑定后的实体根坐标系位姿可读，返回 4x4。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言根位姿矩阵形状为 (4, 4)。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        access = semantic_key_access()
        ref = access.resolve_scene_entity(AssetDescription("behavior_scope", "cabinet.n.01_1"))
        pose = access.read_frame_pose_world(FrameRef(entity=ref))
        self.assertEqual(pose.shape, (4, 4))

    def test_bound_entity_link_pose_is_readable(self):
        """语义键绑定后的 link 坐标系位姿可读，返回 4x4。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言 link 位姿矩阵形状为 (4, 4)。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        access = semantic_key_access()
        ref = access.resolve_scene_entity(AssetDescription("behavior_scope", "cabinet.n.01_1"))
        pose = access.read_frame_pose_world(FrameRef(entity=ref, link_name="left_drawer"))
        self.assertEqual(pose.shape, (4, 4))

    def test_scope_enumeration_returns_actual_names(self):
        """behavior_task_scope 枚举返回实际对象名集合而非语义键。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言枚举结果只含实际对象名。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        access = semantic_key_access()
        listed = access.list_scene_entities(SceneEnumerationScope("behavior_task_scope"))
        self.assertEqual(set(listed), {EntityRef("cabinet_actual_007")})
        self.assertNotIn(EntityRef("cabinet.n.01_1"), listed)

    def test_scope_hit_none_object_raises(self):
        """语义键命中值为 None 时抛 SceneBindingError。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言解析过程抛 SceneBindingError。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        access = OmniGibsonSceneAccess(behavior_scopes={"s": {"key": None}})
        with self.assertRaises(SceneBindingError):
            access.resolve_scene_entity(AssetDescription("behavior_scope", "key"))

    def test_scope_hit_empty_name_raises(self):
        """语义键命中对象名为空时抛 SceneBindingError。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言解析过程抛 SceneBindingError。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        empty = FakeObject("", ())
        access = OmniGibsonSceneAccess(behavior_scopes={"s": {"key": empty}})
        with self.assertRaises(SceneBindingError):
            access.resolve_scene_entity(AssetDescription("behavior_scope", "key"))

    def test_duplicate_names_across_scopes_raise(self):
        """两个作用域含同名但不同句柄的对象时按歧义报错。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言解析与枚举均抛 SceneBindingError。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        obj1 = FakeObject("dup_name", ())
        obj2 = FakeObject("dup_name", ())
        access = OmniGibsonSceneAccess(behavior_scopes=[
            {"key_a": obj1}, {"key_b": obj2},
        ])
        with self.assertRaises(SceneBindingError) as ctx:
            access.resolve_scene_entity(AssetDescription("behavior_scope", "key_a"))
        self.assertIn("ambiguous", str(ctx.exception))
        with self.assertRaises(SceneBindingError):
            access.list_scene_entities(SceneEnumerationScope("behavior_task_scope"))

if __name__ == "__main__":
    unittest.main()
