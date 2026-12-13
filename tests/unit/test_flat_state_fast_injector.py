"""``wbog.runtime.sim.environment.FlatStateFastInjector`` 的离线单测（不需要仿真器）。

用假注册表/假实体把扁平状态布局与直写语义钉在纯逻辑层：切片偏移、静态对象跳过、
复合注册表递归、宽度/布局不符回退、写入内容与 ``sync_physx_to_fabric`` 调用次数。
失败行为以断言体现，任何回退都必须带稳定原因码。
"""
from __future__ import annotations

import unittest

import torch

from wbog.runtime.sim.environment import FlatStateFastInjector

SCENE_BLOCK = 7
"""场景自身状态块长度：``pos(3) + ori(4)``。"""


class _FakeSim:
    """假仿真器：只提供设备与 PhysX→Fabric 同步钩子。"""

    def __init__(self) -> None:
        self.device = "cpu"
        self.syncs = 0

    def sync_physx_to_fabric(self) -> None:
        self.syncs += 1


class _FakeOG:
    """假 omnigibson 模块：``sim`` 上挂假仿真器。"""

    def __init__(self) -> None:
        self.sim = _FakeSim()


class _FakeRootLink:
    """假根连杆：记录最近一次写入的位姿。"""

    def __init__(self) -> None:
        self.pos = None
        self.ori = None

    def set_position_orientation(self, position=None, orientation=None) -> None:
        self.pos = None if position is None else torch.as_tensor(position).tolist()
        self.ori = None if orientation is None else torch.as_tensor(orientation).tolist()


class _FakeEntity:
    """假实体：``deserialize`` 与位姿/关节写接口与生产同名，记录调用。"""

    def __init__(self, name: str, *, fixed_base: bool = False, n_joints: int = 0) -> None:
        self.name = name
        self.fixed_base = fixed_base
        self.n_joints = int(n_joints)
        self.root_link = _FakeRootLink()
        self.joint_positions = None
        self.joint_velocities = None
        self.wakes = 0

    @property
    def state_width(self) -> int:
        """本实体的状态块长度：位姿 7 项 + 关节角 + 关节速度。"""
        return 7 + 2 * self.n_joints

    def deserialize(self, state) -> tuple[dict, int]:
        """按 OmniGibson 口径切出 ``pos/ori/joint_pos`` 并返回消耗长度。"""
        values = torch.as_tensor(state).reshape(-1)
        if values.numel() < self.state_width:
            raise ValueError(f"状态块不足：{values.numel()} < {self.state_width}")
        pos = values[0:3]
        ori = values[3:7]
        joint = values[7:7 + self.n_joints]
        return {"is_asleep": 0.0, "root_link": {"pos": pos, "ori": ori},
                "joint_pos": joint}, self.state_width

    def set_joint_positions(self, values) -> None:
        self.joint_positions = torch.as_tensor(values).tolist()

    def set_joint_velocities(self, values) -> None:
        self.joint_velocities = torch.as_tensor(values).tolist()

    def wake(self) -> None:
        self.wakes += 1


class _FakeRegistry:
    """假注册表：``objects`` 顺序与 ``state_size`` 一致；子项可再是注册表（复合结构）。"""

    def __init__(self, items=()) -> None:
        self.objects = list(items)

    @property
    def state_size(self):
        return len(self.objects)


def _entity_block(pos, joints=()) -> list[float]:
    """拼一个实体的状态块：``pos(3) + ori(4) + joint_pos + joint_vel(0)``。"""
    block = [float(value) for value in pos] + [0.0, 0.0, 0.0, 1.0]
    block.extend(float(value) for value in joints)
    block.extend(0.0 for _ in joints)
    return block


HASH_SLOT = 1.0
"""注册表里每个条目前固定的一个 ``hash_key`` 槽位（序列化只写 1 项）。"""


def _registry_block(*items) -> list[float]:
    """拼一个注册表状态块：``条目数(1)`` + 每项 ``hash(1) + 该项状态``。"""
    out = [float(len(items))]
    for item in items:
        out.append(HASH_SLOT)
        out.extend(float(value) for value in item)
    return out


def _flat(*blocks) -> list[float]:
    """把若干状态块拼成一条扁平向量。"""
    out: list[float] = []
    for block in blocks:
        out.extend(float(value) for value in block)
    return out


class _FakeScene:
    """假场景：场景自身状态块 + 注册表。"""

    def __init__(self, registry) -> None:
        self._registry = registry
        self.state_size = SCENE_BLOCK


class FlatStateFastInjectorLayoutTest(unittest.TestCase):
    """布局解析：偏移、静态对象过滤与复合注册表递归。"""

    def test_layout_offsets_follow_serialized_order(self) -> None:
        """位姿紧跟在场景块之后，关节紧随其后，顺序与 ``state_size`` 一致。"""
        carton = _FakeEntity("carton", n_joints=2)
        robot = _FakeEntity("robot", n_joints=3)
        scene = _FakeScene(_FakeRegistry([carton, robot]))
        flat = _flat([0] * SCENE_BLOCK,
                     _registry_block(_entity_block((1, 2, 3), (0.5, 0.25)),
                                     _entity_block((4, 5, 6), (0.1, 0.2, 0.3))))
        injector = FlatStateFastInjector(_FakeOG(), scene)
        layout = injector.layout_for(len(flat), flat)

        self.assertIsNotNone(layout, injector.stats())
        plans = {plan.name: plan for plan in layout.plans}
        carton_pos = SCENE_BLOCK + 2  # 注册表条目数 + 首个 hash 槽
        robot_pos = carton_pos + carton.state_width + 1  # 第二个条目的 hash 槽
        self.assertEqual(tuple(plans["carton"].pos),
                         (carton_pos, carton_pos + 1, carton_pos + 2))
        self.assertEqual(tuple(plans["carton"].ori),
                         tuple(carton_pos + 3 + offset for offset in range(4)))
        self.assertEqual(tuple(plans["carton"].joint_pos), (carton_pos + 7, carton_pos + 8))
        self.assertEqual(tuple(plans["robot"].pos),
                         (robot_pos, robot_pos + 1, robot_pos + 2))
        self.assertEqual(tuple(plans["robot"].ori),
                         tuple(robot_pos + 3 + offset for offset in range(4)))
        self.assertEqual(tuple(plans["robot"].joint_pos),
                         (robot_pos + 7, robot_pos + 8, robot_pos + 9))
        self.assertEqual(layout.width, len(flat))
        self.assertEqual(injector.stats()["layout_builds"], 1)

    def test_static_entities_are_skipped(self) -> None:
        """固定底座且无关节的静态物体不参与布局。"""
        rack = _FakeEntity("rack", fixed_base=True, n_joints=0)
        carton = _FakeEntity("carton", n_joints=1)
        scene = _FakeScene(_FakeRegistry([rack, carton]))
        flat = _flat([0] * SCENE_BLOCK,
                     _registry_block([9, 9, 9, 0, 0, 0, 1],
                                     _entity_block((1, 2, 3), (0.4,))))
        injector = FlatStateFastInjector(_FakeOG(), scene)
        layout = injector.layout_for(len(flat), flat)

        self.assertIsNotNone(layout, injector.stats())

        self.assertEqual([plan.name for plan in layout.plans], ["carton"])

    def test_children_registries_are_walked(self) -> None:
        """复合注册表的子注册表按父在前、子在后递归展开。"""
        left = _FakeEntity("left", n_joints=0)
        right = _FakeEntity("right", n_joints=1)
        scene = _FakeScene(_FakeRegistry([left, _FakeRegistry([right])]))
        flat = _flat(
            [0] * SCENE_BLOCK,
            _registry_block(_entity_block((1, 2, 3)),
                            _registry_block(_entity_block((9, 9, 9), (0.7,)))),
        )
        injector = FlatStateFastInjector(_FakeOG(), scene)
        layout = injector.layout_for(len(flat), flat)

        self.assertIsNotNone(layout, injector.stats())

        self.assertEqual([plan.name for plan in layout.plans], ["left", "right"])

    def test_layout_is_cached_per_width(self) -> None:
        """同一宽度只构建一次布局，重复注入不再遍历注册表。"""
        carton = _FakeEntity("carton", n_joints=0)
        scene = _FakeScene(_FakeRegistry([carton]))
        injector = FlatStateFastInjector(_FakeOG(), scene)
        flat = _flat([0] * SCENE_BLOCK, _registry_block(_entity_block((1, 2, 3))))

        self.assertTrue(injector.inject(flat))
        self.assertTrue(injector.inject(flat))
        self.assertEqual(injector.stats()["layout_builds"], 1)
        self.assertEqual(injector.stats()["fast_injects"], 2)

    def test_width_change_rebuilds_layout(self) -> None:
        """状态宽度变化（如吸附切换）时重建布局而不是沿用旧缓存。"""
        carton = _FakeEntity("carton", n_joints=0)
        registry = _FakeRegistry([carton])
        injector = FlatStateFastInjector(_FakeOG(), _FakeScene(registry))
        narrow = _flat([0] * SCENE_BLOCK, _registry_block(_entity_block((1, 2, 3))))
        self.assertTrue(injector.inject(narrow))
        # 吸附/放置会让场景多一个活动对象，state_size 随之变化。
        registry.objects.append(_FakeEntity("extra", n_joints=0))
        wide = _flat([0] * SCENE_BLOCK,
                     _registry_block(_entity_block((1, 2, 3)), _entity_block((4, 5, 6))))

        self.assertTrue(injector.inject(wide), injector.stats())
        self.assertEqual(injector.stats()["layout_builds"], 2)


class FlatStateFastInjectorWriteTest(unittest.TestCase):
    """直写语义：位姿/关节写入、零速清空、唤醒与同步调用。"""

    def _injector(self):
        carton = _FakeEntity("carton", n_joints=2)
        fixed = _FakeEntity("rack", fixed_base=True, n_joints=0)
        og = _FakeOG()
        injector = FlatStateFastInjector(og, _FakeScene(_FakeRegistry([fixed, carton])))
        flat = _flat([0] * SCENE_BLOCK,
                     _registry_block([9, 9, 9, 0, 0, 0, 1],
                                     _entity_block((1, 2, 3), (0.5, -0.25))))
        return injector, carton, og, flat

    def test_inject_writes_positions_joints_and_syncs(self) -> None:
        """一次注入把位姿、关节角与零关节速度写进活动对象，并同步一次 PhysX→Fabric。"""
        injector, carton, og, flat = self._injector()

        self.assertTrue(injector.inject(flat))
        self.assertEqual(carton.root_link.pos, [1.0, 2.0, 3.0])
        self.assertEqual(carton.root_link.ori, [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(carton.joint_positions, [0.5, -0.25])
        self.assertEqual(carton.joint_velocities, [0.0, 0.0])
        self.assertEqual(carton.wakes, 1)
        self.assertEqual(og.sim.syncs, 1)
        self.assertEqual(injector.stats()["fallbacks"], 0)

    def test_sync_can_be_disabled(self) -> None:
        """``sync=False`` 时不调用 ``sync_physx_to_fabric``（供上层批量控制）。"""
        carton = _FakeEntity("carton", n_joints=0)
        og = _FakeOG()
        injector = FlatStateFastInjector(og, _FakeScene(_FakeRegistry([carton])), sync=False)

        self.assertTrue(injector.inject(
            _flat([0] * SCENE_BLOCK, _registry_block(_entity_block((1, 2, 3))))))
        self.assertEqual(og.sim.syncs, 0)

    def test_short_flat_vector_falls_back(self) -> None:
        """扁平向量缺项时回退，且不写入任何对象。"""
        injector, carton, og, flat = self._injector()
        self.assertTrue(injector.inject(flat))

        self.assertFalse(injector.inject(flat[:-4]))
        stats = injector.stats()
        self.assertEqual(stats["fallbacks"], 1)
        self.assertTrue(stats["last_fallback_reason"])
        self.assertEqual(og.sim.syncs, 1)

    def test_layout_mismatch_falls_back_with_reason(self) -> None:
        """对象关节数与布局不符时回退，避免静默写错后续对象。"""
        injector, carton, og, flat = self._injector()
        self.assertTrue(injector.inject(flat))
        carton.n_joints = 2

        self.assertFalse(injector.inject(
            _flat([0] * SCENE_BLOCK,
                  _registry_block([9, 9, 9, 0, 0, 0, 1], _entity_block((1, 2, 3), (0.1,))))))
        self.assertEqual(injector.stats()["last_fallback_reason"], "layout_mismatch")

    def test_empty_layout_still_fails_closed(self) -> None:
        """一个活动对象都没解析到时不得假装成功（宁可回退走全量 load_state）。"""
        og = _FakeOG()
        injector = FlatStateFastInjector(og, _FakeScene(_FakeRegistry([])))

        self.assertFalse(injector.inject(_flat([0] * SCENE_BLOCK, _registry_block())))
        self.assertEqual(injector.stats()["last_fallback_reason"], "empty_layout")


if __name__ == "__main__":
    unittest.main()
