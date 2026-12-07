"""通用接触采样层单测：link 映射、部位归类、三组查询与降级语义。"""

from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

import numpy as np

from wbog.runtime.sim.scene_probe import (
    classify_robot_contact_part,
    empty_contact_result,
    link_object_map,
    object_for_prim,
    sample_body_contacts,
    settle_object_pose,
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


class _SettleBody:
    """可被 ``settle_object_pose`` 操纵的假刚体：沉降不改变位姿与速度，测试直接给定终态。"""

    def __init__(self, name, position=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0), *,
                 aabb=(-0.05, -0.05, 0.0, 0.05, 0.05, 0.10),
                 linear=(0.0, 0.0, 0.0), angular=(0.0, 0.0, 0.0)) -> None:
        self.name = name
        self.aabb = aabb
        self.position = np.asarray(position, dtype=np.float64)
        self.orientation = np.asarray(orientation, dtype=np.float64)
        self.linear = np.asarray(linear, dtype=np.float64)
        self.angular = np.asarray(angular, dtype=np.float64)

    def get_position(self):
        return self.position

    def get_orientation(self):
        return self.orientation

    def get_linear_velocity(self):
        return self.linear

    def get_angular_velocity(self):
        return self.angular

    def set_position_orientation(self, position, orientation) -> None:
        self.position = np.asarray(position, dtype=np.float64)
        self.orientation = np.asarray(orientation, dtype=np.float64)

    def set_linear_velocity(self, value) -> None:
        """假刚体忽略写入（终态速度由构造函数给定）。"""

    def set_angular_velocity(self, value) -> None:
        """假刚体忽略写入（终态速度由构造函数给定）。"""

    def wake(self) -> None:
        """假刚体无需唤醒。"""


class _SteppingSim:
    """记录物理步数的假 ``og.sim``。"""

    def __init__(self) -> None:
        self.steps = 0

    def step_physics(self) -> None:
        self.steps += 1


class _FakeOgModule:
    """只提供 ``sim.step_physics`` 的假 omnigibson 模块。"""

    def __init__(self) -> None:
        self.sim = _SteppingSim()


class SettleObjectPoseTests(unittest.TestCase):
    """``settle_object_pose`` 的阶段与阈值语义：pnp 与 r06 共用同一套门，阈值只由调用方透传。"""

    @staticmethod
    def _run(target, env_objects=(), target_orn=(0.0, 0.0, 0.0, 1.0), **kwargs):
        """在假 env/og 上跑一次沉降，返回结果与假 og（供步数断言）。"""
        og = _FakeOgModule()
        env = _FakeEnv(list(env_objects))
        result = settle_object_pose(
            og, env, target, (0.0, 0.0, 0.0), target_orn, **kwargs)
        return result, og

    def test_pnp_profile_uses_orientation_and_speed_gates(self):
        """pnp 口径：不判直立，改判与参考朝向的夹角与速度稳定。"""
        result, og = self._run(
            _SettleBody("object"), settle_steps=4, max_tilt_deg=None, max_slide_m=0.10,
            pre_overlap_check=False, reference_orn_xyzw=(0.0, 0.0, 0.0, 1.0),
            max_orientation_delta_deg=25.0, max_lin_speed=0.02, max_ang_speed=0.1,
            robot_diff_empty_is_inf=True)
        self.assertTrue(result["passed"], result["checks"])
        self.assertNotIn("upright", result["checks"])
        self.assertTrue(result["checks"]["orientation_ok"])
        self.assertTrue(result["checks"]["stable"])
        self.assertAlmostEqual(result["orientation_delta_deg"], 0.0, places=6)
        self.assertEqual(og.sim.steps, 4)
        self.assertTrue(result["details"]["overlap_checked_after_settling"])
        self.assertIn("robot_restore_diffs", result)

    def test_r06_pick_and_random_profiles_differ_only_by_tilt_threshold(self):
        """同一份 18° 倾角终态：15° 套装口径失败、20° 随机口径通过。"""
        half = np.radians(9.0)
        tilted = (float(np.sin(half)), 0.0, 0.0, float(np.cos(half)))
        strict, _ = self._run(
            _SettleBody("cup"), target_orn=tilted, max_tilt_deg=15.0, max_slide_m=0.05)
        self.assertFalse(strict["passed"])
        self.assertFalse(strict["checks"]["upright"])
        self.assertEqual(strict["failure_stage"], "after_settling")
        loose, _ = self._run(
            _SettleBody("cup"), target_orn=tilted, max_tilt_deg=20.0, max_slide_m=0.05)
        self.assertTrue(loose["checks"]["upright"])
        self.assertTrue(loose["passed"], loose["checks"])

    def test_orientation_delta_gate_uses_reference_quaternion(self):
        """参考朝向偏航 30°：25° 容差判失败，40° 容差判通过。"""
        ref = (0.0, 0.0, float(np.sin(np.radians(15.0))), float(np.cos(np.radians(15.0))))
        strict, _ = self._run(
            _SettleBody("object"), max_tilt_deg=None, pre_overlap_check=False,
            reference_orn_xyzw=ref, max_orientation_delta_deg=25.0)
        self.assertAlmostEqual(strict["orientation_delta_deg"], 30.0, places=6)
        self.assertFalse(strict["checks"]["orientation_ok"])
        self.assertFalse(strict["passed"])
        loose, _ = self._run(
            _SettleBody("object"), max_tilt_deg=None, pre_overlap_check=False,
            reference_orn_xyzw=ref, max_orientation_delta_deg=40.0)
        self.assertTrue(loose["passed"])

    def test_speed_gate_absent_without_thresholds(self):
        """未给速度阈值时不写 stable 键，也不拿速度判失败（r06 口径）。"""
        result, _ = self._run(
            _SettleBody("cup", linear=(0.5, 0.0, 0.0)), max_tilt_deg=15.0, max_slide_m=0.05)
        self.assertNotIn("stable", result["checks"])
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["settled_linear_speed"], 0.5, places=6)

    def test_overlap_gate_before_settling_versus_record_only(self):
        """穿模预检是 r06 的门、只是 pnp 的诊断：同一邻域两种口径的步数与结论不同。"""
        neighbor = _SettleBody("cup", position=(0.02, 0.0, 0.0))
        blocked, og = self._run(_SettleBody("object"), env_objects=[neighbor])
        self.assertEqual(blocked["failure_stage"], "before_settling")
        self.assertFalse(blocked["passed"])
        self.assertEqual(og.sim.steps, 0)
        recorded, og2 = self._run(
            _SettleBody("object"), env_objects=[neighbor],
            pre_overlap_check=False, max_tilt_deg=15.0)
        self.assertTrue(recorded["passed"], recorded["checks"])
        self.assertEqual(recorded["aabb_overlap_objects"], ["cup"])
        self.assertEqual(og2.sim.steps, 30)
