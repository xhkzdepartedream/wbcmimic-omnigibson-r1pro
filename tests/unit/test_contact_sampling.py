"""通用接触采样层单测：link 映射、部位归类、三组查询与降级语义。"""

from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

from wbog.runtime.sim.contact_sampling import (
    classify_robot_contact_part,
    empty_contact_result,
    link_object_map,
    object_for_prim,
    sample_body_contacts,
)


class _Link:
    """带 prim_path 的假 link。"""

    def __init__(self, prim_path: str) -> None:
        self.prim_path = prim_path


class _Obj:
    """带 name 与 links 的假物体。"""

    def __init__(self, name: str, prim_paths: tuple[str, ...]) -> None:
        self.name = name
        self.links = {f"link_{i}": _Link(path) for i, path in enumerate(prim_paths)}


class _FakeScene:
    def __init__(self, objects) -> None:
        self.objects = objects
        self.idx = 0


class _FakeEnv:
    def __init__(self, objects) -> None:
        self.scene = _FakeScene(objects)


class _FakeContactAPI:
    """按 (查询物体名, 目标物体名) 返回预设接触对，并记录场景序号。"""

    table: dict[tuple[str, str], list[tuple[str, str]]] = {}
    scene_indices: list[int] = []

    @classmethod
    def get_contact_pairs(cls, scene_idx, query_set, with_set, flag):
        cls.scene_indices.append(scene_idx)
        query = next(iter(query_set))
        other = next(iter(with_set))
        return cls.table.get((query.name, other.name), [])


class _RaisingContactAPI:
    """模拟接触 API 抛异常。"""

    @classmethod
    def get_contact_pairs(cls, *args, **kwargs):
        raise RuntimeError("physx contact query failed")


def _patch_usd_utils(api_cls):
    """把 ``omnigibson.utils.usd_utils.RigidContactAPI`` 换成假实现。"""
    omnigibson = types.ModuleType("omnigibson")
    utils = types.ModuleType("omnigibson.utils")
    usd_utils = types.ModuleType("omnigibson.utils.usd_utils")
    usd_utils.RigidContactAPI = api_cls
    return mock.patch.dict(sys.modules, {
        "omnigibson": omnigibson,
        "omnigibson.utils": utils,
        "omnigibson.utils.usd_utils": usd_utils,
    })


class LinkMappingTests(unittest.TestCase):
    """link→物体映射与部位归类是纯字符串逻辑，可离线全覆盖。"""

    def test_link_object_map_and_prefix_resolution(self):
        """映射覆盖所有 link；解析取最长匹配前缀，空路径返回 None。"""
        robot = _Obj("r1pro", ("/World/r1pro/base_link", "/World/r1pro/right_gripper_link"))
        target = _Obj("target_obj", ("/World/target_obj/main",))
        env = _FakeEnv([robot, target])
        mapping = link_object_map(env)
        self.assertEqual(mapping["/World/r1pro/base_link"], "r1pro")
        self.assertEqual(object_for_prim("/World/r1pro/right_gripper_link/inner", mapping), "r1pro")
        self.assertEqual(object_for_prim("/World/target_obj/main", mapping), "target_obj")
        self.assertIsNone(object_for_prim(None, mapping))
        self.assertIsNone(object_for_prim("/World/unknown", mapping))

    def test_longest_prefix_wins(self):
        """同一路径能匹配多个前缀时取最长者，避免物体名被父级覆盖。"""
        env = _FakeEnv([_Obj("a", ("/World/a",)), _Obj("b", ("/World/a/b",))])
        mapping = link_object_map(env)
        self.assertEqual(object_for_prim("/World/a/b/link", mapping), "b")

    def test_classify_robot_contact_part(self):
        """左右夹爪与指节归手臂，其余归 other_robot。"""
        self.assertEqual(classify_robot_contact_part("/World/r1pro/right_gripper_link"), "right_gripper")
        self.assertEqual(classify_robot_contact_part("/World/r1pro/right_finger_link_1"), "right_gripper")
        self.assertEqual(classify_robot_contact_part("/World/r1pro/left_gripper_link"), "left_gripper")
        self.assertEqual(classify_robot_contact_part("/World/r1pro/left_finger_link_2"), "left_gripper")
        self.assertEqual(classify_robot_contact_part("/World/r1pro/base_link"), "other_robot")

    def test_empty_result_is_independent(self):
        """空结果每次返回新字典，避免调用方互相污染。"""
        first, second = empty_contact_result(), empty_contact_result()
        first["pairs"]["robot_box"].append({"part": "x"})
        self.assertEqual(second["pairs"]["robot_box"], [])
        self.assertFalse(second["available"])


class SampleBodyContactsTests(unittest.TestCase):
    """三组查询：机器人／目标物／支撑物，支撑物可缺省。"""

    def _objects(self):
        robot = _Obj("r1pro", ("/World/r1pro/base_link", "/World/r1pro/right_gripper_link"))
        target = _Obj("target_obj", ("/World/target_obj/main",))
        support = _Obj("support_obj", ("/World/support_obj/main",))
        return robot, target, support

    def test_three_groups_with_support(self):
        """有支撑物时三组都查，部位与 prim 原样带出。"""
        robot, target, support = self._objects()
        env = _FakeEnv([robot, target, support])
        _FakeContactAPI.table = {
            ("r1pro", "support_obj"): [
                ("/World/r1pro/base_link", "/World/support_obj/main")],
            ("r1pro", "target_obj"): [
                ("/World/r1pro/right_gripper_link", "/World/target_obj/main")],
            ("target_obj", "support_obj"): [
                ("/World/target_obj/main", "/World/support_obj/main")],
        }
        _FakeContactAPI.scene_indices = []
        with _patch_usd_utils(_FakeContactAPI):
            result = sample_body_contacts(env, robot, target, support)

        self.assertTrue(result["available"])
        self.assertTrue(result["robot_box"])
        self.assertTrue(result["robot_object"])
        self.assertTrue(result["object_box"])
        self.assertEqual(result["pairs"]["robot_box"][0]["part"], "other_robot")
        self.assertEqual(result["pairs"]["robot_object"][0]["part"], "right_gripper")
        self.assertEqual(result["pairs"]["object_box"][0]["part"], "object")
        self.assertEqual(result["pairs"]["object_box"][0]["robot_prim"], "/World/target_obj/main")
        self.assertEqual(_FakeContactAPI.scene_indices, [0, 0, 0])

    def test_missing_support_object_is_allowed(self):
        """``support_object=None`` 时不报错，支撑物两组恒 False。"""
        robot, target, _ = self._objects()
        env = _FakeEnv([robot, target])
        _FakeContactAPI.table = {
            ("r1pro", "target_obj"): [
                ("/World/r1pro/right_gripper_link", "/World/target_obj/main")],
        }
        with _patch_usd_utils(_FakeContactAPI):
            result = sample_body_contacts(env, robot, target, None)

        self.assertTrue(result["available"])
        self.assertTrue(result["robot_object"])
        self.assertFalse(result["robot_box"])
        self.assertFalse(result["object_box"])
        self.assertEqual(result["pairs"]["robot_box"], [])

    def test_link_map_cache_is_reused(self):
        """传入 ``link_map`` 时不再重新遍历场景。"""
        robot, target, support = self._objects()
        env = _FakeEnv([robot, target, support])
        _FakeContactAPI.table = {}
        with _patch_usd_utils(_FakeContactAPI):
            result = sample_body_contacts(env, robot, target, support,
                                          link_map={"/World/r1pro/base_link": "r1pro"})
        self.assertTrue(result["available"])
        self.assertFalse(result["robot_box"])

    def test_degrades_without_omnigibson(self):
        """没有 omnigibson 时返回 available=False，不伪装为通过。"""
        robot, target, support = self._objects()
        env = _FakeEnv([robot, target, support])
        # 只屏蔽顶层包不够：被导入方是 ``omnigibson.utils.usd_utils``，若该子模块已在
        # sys.modules 里（远端真实环境跑过其它用例），``from`` 会命中缓存绕过顶层。
        hidden = {name: None for name in (
            "omnigibson", "omnigibson.utils", "omnigibson.utils.usd_utils")}
        with mock.patch.dict(sys.modules, hidden):
            result = sample_body_contacts(env, robot, target, support)
        self.assertEqual(result, empty_contact_result())

    def test_degrades_when_object_has_no_links(self):
        """对象缺少 links 属性时同样降级，不抛异常。"""
        robot, target, support = self._objects()
        env = _FakeEnv([robot, target, support])
        with _patch_usd_utils(_FakeContactAPI):
            result = sample_body_contacts(env, object(), target, support)
        self.assertFalse(result["available"])

    def test_degrades_when_contact_api_raises(self):
        """接触 API 抛异常时降级，不把失败当成无接触。"""
        robot, target, support = self._objects()
        env = _FakeEnv([robot, target, support])
        with _patch_usd_utils(_RaisingContactAPI):
            result = sample_body_contacts(env, robot, target, support)
        self.assertEqual(result, empty_contact_result())


if __name__ == "__main__":
    unittest.main()
