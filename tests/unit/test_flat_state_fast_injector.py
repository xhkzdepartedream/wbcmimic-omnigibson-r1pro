"""``wbog.runtime.sim.environment.FlatStateFastInjector`` 的离线单测（不需要仿真器）。

假注册表/假实体按 OmniGibson 的真实序列化格式拼扁平向量：``条目数(1)`` +
每个被 dump 到的条目 ``hash_key(1) + 状态``，实体状态为 ``pos(3)+ori(4)+关节角+关节速度``。
覆盖：hash 回查切片、dump 过滤后条目可少于 ``objects``、静态实体跳过、子注册表递归、
宽度/布局不符回退、写入内容与 ``sync_physx_to_fabric`` 调用次数。
"""
from __future__ import annotations

import unittest

import torch

from wbog.runtime.sim.environment import FlatStateFastInjector

SCENE_BLOCK = 7
"""场景自身状态块长度：``pos(3) + ori(4)``。"""

_UUID = {"next": 100}


def _next_uuid() -> int:
    """发一个递增的对象 uuid（注册表按 uuid 回查对象）。"""
    _UUID["next"] += 1
    return _UUID["next"]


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
    """假实体：``deserialize`` 按生产口径切 ``pos/ori/joint_pos``。"""

    def __init__(self, name: str, *, fixed_base: bool = False, n_joints: int = 0,
                 pos=(1.0, 2.0, 3.0), joints=()) -> None:
        self.name = name
        self.uuid = _next_uuid()
        self.fixed_base = fixed_base
        self.n_joints = int(n_joints)
        self.pos = tuple(float(value) for value in pos)
        self.joints = tuple(float(value) for value in joints)
        self.root_link = _FakeRootLink()
        self.joint_positions = None
        self.joint_velocities = None
        self.wakes = 0

    @property
    def state_width(self) -> int:
        """本实体的状态块长度：位姿 7 项 + 关节角 + 关节速度。"""
        return 7 + 2 * self.n_joints

    def block(self, velocities=None) -> list[float]:
        """按本实体字段拼出它的序列化状态块（关节速度默认全零）。"""
        digits = list(self.pos) + [0.0, 0.0, 0.0, 1.0]
        joints = list(self.joints) + (list(velocities) if velocities is not None
                                      else [0.0] * self.n_joints)
        return digits + joints

    def deserialize(self, state) -> tuple[dict, int]:
        """切出 ``root_link.pos/ori`` 与 ``joint_pos``，返回消耗长度。"""
        values = torch.as_tensor(state).reshape(-1)
        if values.numel() < self.state_width:
            raise ValueError(f"状态块不足：{values.numel()} < {self.state_width}")
        return ({"is_asleep": 0.0,
                 "root_link": {"pos": values[0:3], "ori": values[3:7]},
                 "joint_pos": values[7:7 + self.n_joints],
                 "joint_vel": values[7 + self.n_joints:self.state_width]},
                self.state_width)

    def set_joint_positions(self, values) -> None:
        self.joint_positions = torch.as_tensor(values).tolist()

    def set_joint_velocities(self, values) -> None:
        self.joint_velocities = torch.as_tensor(values).tolist()

    def wake(self) -> None:
        self.wakes += 1


class _FakeRegistry:
    """假注册表：``objects`` + ``hash_key`` 回查；子注册表同样由本类表示。"""

    hash_key = "uuid"

    def __init__(self, items=()) -> None:
        self.name = "scene_registry"
        self.uuid = _next_uuid()
        self.objects = list(items)
        self._by_uuid = {item.uuid: item for item in items}
        self._by_name = {item.name: item for item in items}

    def __call__(self, key, value):
        if key == self.hash_key:
            return self._by_uuid.get(int(value))
        return self._by_name.get(value)

    def block(self, dumped=None) -> list[float]:
        """拼注册表状态块；``dumped`` 可只写被 dump 到的子集（模拟 ``_dump_filter``）。"""
        items = list(self.objects if dumped is None else dumped)
        out = [float(len(items))]
        for item in items:
            out.append(float(item.uuid))
            out.extend(item.block())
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


def _registry_block(registry, dumped=None) -> list[float]:
    """拼一段场景注册表块（``pos``/``ori`` 之后的部分）。"""
    return registry.block(dumped)


class FlatStateFastInjectorLayoutTest(unittest.TestCase):
    """布局解析：hash 回查偏移、静态跳过、dump 过滤与子注册表递归。"""

    def test_layout_offsets_follow_serialized_order(self) -> None:
        """位姿紧跟在条目数+hash 之后，关节紧随位姿，偏移与写入长度一致。"""
        carton = _FakeEntity("carton", n_joints=2, joints=(0.5, 0.25))
        robot = _FakeEntity("robot", n_joints=3, pos=(4.0, 5.0, 6.0),
                            joints=(0.1, 0.2, 0.3))
        registry = _FakeRegistry([carton, robot])
        flat = _flat([0] * SCENE_BLOCK, _registry_block(registry))
        injector = FlatStateFastInjector(_FakeOG(), _FakeScene(registry))
        layout = injector.layout_for(len(flat), flat)

        self.assertIsNotNone(layout, injector.stats())
        plans = {plan.name: plan for plan in layout.plans}
        carton_pos = SCENE_BLOCK + 2
        robot_pos = carton_pos + carton.state_width + 1
        self.assertEqual(tuple(plans["carton"].pos),
                         (carton_pos, carton_pos + 1, carton_pos + 2))
        self.assertEqual(tuple(plans["carton"].ori),
                         (carton_pos + 3, carton_pos + 4, carton_pos + 5, carton_pos + 6))
        self.assertEqual(tuple(plans["carton"].joint_pos), (carton_pos + 7, carton_pos + 8))
        self.assertEqual(tuple(plans["robot"].pos),
                         (robot_pos, robot_pos + 1, robot_pos + 2))
        self.assertEqual(tuple(plans["robot"].joint_pos),
                         (robot_pos + 7, robot_pos + 8, robot_pos + 9))
        self.assertEqual(layout.width, len(flat))
        self.assertEqual(injector.stats()["layout_builds"], 1)

    def test_static_entities_are_skipped(self) -> None:
        """固定底座且无关节的静态物体不参与布局，但仍按长度跳过它的状态块。"""
        rack = _FakeEntity("rack", fixed_base=True, n_joints=0)
        carton = _FakeEntity("carton", n_joints=1, joints=(0.4,))
        registry = _FakeRegistry([rack, carton])
        flat = _flat([0] * SCENE_BLOCK, _registry_block(registry))
        injector = FlatStateFastInjector(_FakeOG(), _FakeScene(registry))
        layout = injector.layout_for(len(flat), flat)

        self.assertIsNotNone(layout, injector.stats())
        self.assertEqual([plan.name for plan in layout.plans], ["carton"])

    def test_dumped_subset_is_resolved_by_hash(self) -> None:
        """``_dump_filter`` 只写部分对象时，按 hash 回查仍能定位到正确的实体。"""
        frozen = _FakeEntity("frozen", n_joints=0)
        carton = _FakeEntity("carton", n_joints=0)
        registry = _FakeRegistry([frozen, carton])
        flat = _flat([0] * SCENE_BLOCK, _registry_block(registry, dumped=[carton]))
        injector = FlatStateFastInjector(_FakeOG(), _FakeScene(registry))
        layout = injector.layout_for(len(flat), flat)

        self.assertIsNotNone(layout, injector.stats())
        self.assertEqual([plan.name for plan in layout.plans], ["carton"])
        self.assertEqual(tuple(layout.plans[0].pos), (SCENE_BLOCK + 2,
                                                      SCENE_BLOCK + 3, SCENE_BLOCK + 4))

    def test_children_registries_are_walked(self) -> None:
        """场景注册表下的 ``system_registry`` / ``object_registry`` 递归展开。"""
        left = _FakeEntity("left", n_joints=0)
        right = _FakeEntity("right", n_joints=1, joints=(0.7,))
        systems = _FakeRegistry([left])
        objects = _FakeRegistry([right])
        registry = _FakeRegistry([systems, objects])
        flat = _flat([0] * SCENE_BLOCK, _registry_block(registry))
        injector = FlatStateFastInjector(_FakeOG(), _FakeScene(registry))
        layout = injector.layout_for(len(flat), flat)

        self.assertIsNotNone(layout, injector.stats())
        self.assertEqual([plan.name for plan in layout.plans], ["left", "right"])

    def test_layout_is_cached_per_width(self) -> None:
        """同一宽度只构建一次布局，重复注入不再遍历注册表。"""
        carton = _FakeEntity("carton", n_joints=0)
        registry = _FakeRegistry([carton])
        injector = FlatStateFastInjector(_FakeOG(), _FakeScene(registry))
        flat = _flat([0] * SCENE_BLOCK, _registry_block(registry))

        self.assertTrue(injector.inject(flat))
        self.assertTrue(injector.inject(flat))
        self.assertEqual(injector.stats()["layout_builds"], 1)
        self.assertEqual(injector.stats()["fast_injects"], 2)

    def test_width_change_rebuilds_layout(self) -> None:
        """状态宽度变化（场景多一个活动对象）时重建布局而不是沿用旧缓存。"""
        carton = _FakeEntity("carton", n_joints=0)
        registry = _FakeRegistry([carton])
        injector = FlatStateFastInjector(_FakeOG(), _FakeScene(registry))
        self.assertTrue(injector.inject(_flat([0] * SCENE_BLOCK, _registry_block(registry))))

        extra = _FakeEntity("extra", n_joints=0, pos=(4.0, 5.0, 6.0))
        registry.objects.append(extra)
        registry._by_uuid[extra.uuid] = extra
        registry._by_name[extra.name] = extra
        wide = _flat([0] * SCENE_BLOCK, _registry_block(registry))

        self.assertTrue(injector.inject(wide), injector.stats())
        self.assertEqual(injector.stats()["layout_builds"], 2)
        self.assertEqual(injector.stats()["n_active_objects"], 2)


class FlatStateFastInjectorWriteTest(unittest.TestCase):
    """直写语义：位姿/关节写入、零速清空、唤醒与同步调用。"""

    def _injector(self):
        rack = _FakeEntity("rack", fixed_base=True, n_joints=0)
        carton = _FakeEntity("carton", n_joints=2, joints=(0.5, -0.25))
        registry = _FakeRegistry([rack, carton])
        og = _FakeOG()
        injector = FlatStateFastInjector(og, _FakeScene(registry))
        return injector, carton, og, _flat([0] * SCENE_BLOCK, _registry_block(registry))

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

    def test_joint_velocities_follow_the_state_vector(self) -> None:
        """关节速度按状态向量写入，不再无条件清零（与 ``load_state`` 语义对齐）。"""
        carton = _FakeEntity("carton", n_joints=2, joints=(0.5, -0.25))
        registry = _FakeRegistry([carton])
        injector = FlatStateFastInjector(_FakeOG(), _FakeScene(registry))
        flat = _flat([0] * SCENE_BLOCK, _registry_block(registry))
        flat[-2:] = [1.5, -3.0]

        self.assertTrue(injector.inject(flat))
        self.assertEqual(carton.joint_velocities, [1.5, -3.0])

    def test_skip_only_exactly_unchanged_render_state(self) -> None:
        """同一轨重复姿态不重写；仅速度变化、变宽或重置后均须写入。"""
        injector, carton, og, flat = self._injector()
        self.assertTrue(injector.inject(flat))
        self.assertTrue(injector.inject(flat, previous=flat.copy()))
        self.assertEqual(carton.wakes, 1)
        changed = flat.copy()
        changed[-1] = 0.125
        self.assertTrue(injector.inject(changed, previous=flat))
        self.assertEqual(carton.joint_velocities, [0.0, 0.125])
        self.assertTrue(injector.inject(changed, previous=changed + [0.0]))
        self.assertTrue(injector.inject(changed))
        self.assertEqual(carton.wakes, 4)
        self.assertEqual(og.sim.syncs, 5)
        self.assertEqual(injector.stats()["unchanged_objects"], 1)

    def test_sync_can_be_disabled(self) -> None:
        """``sync=False`` 时不调用 ``sync_physx_to_fabric``（供上层批量控制）。"""
        carton = _FakeEntity("carton", n_joints=0)
        registry = _FakeRegistry([carton])
        og = _FakeOG()
        injector = FlatStateFastInjector(og, _FakeScene(registry), sync=False)

        self.assertTrue(injector.inject(_flat([0] * SCENE_BLOCK, _registry_block(registry))))
        self.assertEqual(og.sim.syncs, 0)

    def test_short_flat_vector_falls_back(self) -> None:
        """扁平向量缺项时回退，且不再同步 Fabric。"""
        injector, _carton, og, flat = self._injector()
        self.assertTrue(injector.inject(flat))

        self.assertFalse(injector.inject(flat[:-4]))
        stats = injector.stats()
        self.assertEqual(stats["fallbacks"], 1)
        self.assertTrue(stats["last_fallback_reason"])
        self.assertEqual(og.sim.syncs, 1)

    def test_layout_mismatch_falls_back_with_reason(self) -> None:
        """实体声明的关节数与状态块不符时回退，避免写错后续对象。"""
        injector, carton, _og, flat = self._injector()
        self.assertTrue(injector.inject(flat))
        carton.n_joints = 3

        self.assertFalse(injector.inject(flat))
        self.assertEqual(injector.stats()["last_fallback_reason"], "layout_mismatch")

    def test_unknown_hash_falls_back(self) -> None:
        """序列化里的 hash 在本注册表查不到对象时必须回退而不是猜位置。"""
        carton = _FakeEntity("carton", n_joints=0)
        registry = _FakeRegistry([carton])
        injector = FlatStateFastInjector(_FakeOG(), _FakeScene(registry))
        foreign = _flat([0] * SCENE_BLOCK, [1.0, 999999.0] + carton.block())

        self.assertFalse(injector.inject(foreign))
        self.assertEqual(injector.stats()["last_fallback_reason"], "layout_mismatch")

    def test_empty_layout_still_fails_closed(self) -> None:
        """一个活动对象都没解析到时不得假装成功（宁可回退走全量 load_state）。"""
        registry = _FakeRegistry([])
        injector = FlatStateFastInjector(_FakeOG(), _FakeScene(registry))

        self.assertFalse(injector.inject(_flat([0] * SCENE_BLOCK, _registry_block(registry))))
        self.assertEqual(injector.stats()["last_fallback_reason"], "empty_layout")


if __name__ == "__main__":
    unittest.main()
