"""通用连续随机初态采样的离线纯逻辑单测（不依赖 omnigibson / osqp / torch）。

覆盖三个层次:
  · ``wbog.core.geometry.random_init``：面积加权、避让框、净空与可达域、间距去重、
    显式 ``RuntimeError`` 与初始化报告阶段归因；
  · ``wbog.runtime.sim.scene_probe`` 的两个新接口（假对象，无仿真依赖）；
  · ``wbog.tasks.r06_tray`` 的 ``--mode random --dry-run`` 端到端离线样本生成。
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.core.geometry.planar_clearance import PlanarObstacle2D, compute_planar_obstacle_clearance
from wbog.core.geometry.random_init import (
    DEFAULT_MIN_SPACING_M,
    BaseSamplingSpec,
    InitializationReport,
    ObjectSamplingSpec,
    RandomInitProposal,
    SurfaceRegion,
    rotated_yaw_quaternion_xyzw,
    sample_base_delta,
    sample_weighted_region_xy,
    sample_random_init_suite,
    sample_surface_pose,
)
from wbog.core.geometry.rigid_transforms import quaternion_wxyz_to_matrix, rotation_z
from wbog.runtime.sim.scene_probe import query_aabb_overlaps, settle_object_pose
from wbog.tasks import r06_tray
from wbog.tasks.pnp_lunchbox import countertop_random as cr


class _Body:
    """带位置/朝向/速度/AABB 的假刚体，足以支撑几何与落定接口的纯逻辑测试。"""

    def __init__(self, name: str, pos, orn=(0.0, 0.0, 0.0, 1.0), half=(0.05, 0.05, 0.05)):
        self.name = name
        self.category = "fixture"
        self.fixed_base = False
        self.links = {}
        self._half = np.asarray(half, dtype=np.float64)
        self._pos = np.asarray(pos, dtype=np.float64).reshape(-1)[:3].copy()
        self._orn = np.asarray(orn, dtype=np.float64).reshape(-1)[:4].copy()
        self._resync()

    def _resync(self) -> None:
        """按当前位置与半宽重建 AABB，模拟物理引擎随位姿更新包围盒。"""
        self.aabb = np.vstack([self._pos - self._half, self._pos + self._half])

    def get_position(self):
        return self._pos.copy()

    def get_orientation(self):
        return self._orn.copy()

    def get_linear_velocity(self):
        return np.zeros(3, dtype=np.float64)

    def get_angular_velocity(self):
        return np.zeros(3, dtype=np.float64)

    def get_joint_positions(self):
        return np.zeros(0, dtype=np.float64)

    def get_joint_velocities(self):
        return np.zeros(0, dtype=np.float64)

    def set_position_orientation(self, position, orientation):
        self._pos = np.asarray(position, dtype=np.float64).reshape(-1)[:3].copy()
        self._orn = np.asarray(orientation, dtype=np.float64).reshape(-1)[:4].copy()
        self._resync()

    def set_linear_velocity(self, _velocity):
        return None

    def set_angular_velocity(self, _velocity):
        return None

    def wake(self):
        return None

    def dump_state(self, serialized=False):
        """返回足以恢复的最小状态快照（位置/朝向/零速度/关节）。"""
        return {"pos": self._pos.copy(), "orn": self._orn.copy()}

    def load_state(self, state, serialized=False):
        """按快照恢复位置与朝向；``transition`` 保持不动以模拟真实恢复开销为零。"""
        self._pos = np.asarray(state["pos"], dtype=np.float64).reshape(-1)[:3].copy()
        self._orn = np.asarray(state["orn"], dtype=np.float64).reshape(-1)[:4].copy()
        self._resync()


class _RaisingBody(_Body):
    """写位姿即抛异常的假刚体，用于 ``apply_updates`` 阶段归因。"""

    def set_position_orientation(self, position, orientation):
        raise RuntimeError("写入位姿失败")


class _Sim:
    """假 ``og.sim``：记录沉降步数，可选在步进时抛异常。"""

    def __init__(self, fail: bool = False):
        self.fail = bool(fail)
        self.steps = 0

    def step_physics(self):
        if self.fail:
            raise RuntimeError("物理步失败")
        self.steps += 1


class _Scene:
    """假场景：只提供 ``objects`` / ``robots`` / ``idx``。"""

    def __init__(self, objects, robots=()):
        self.objects = list(objects)
        self.robots = list(robots)
        self.idx = 0


class _Env:
    """假环境：包装 ``_Scene``。"""

    def __init__(self, objects, robots=()):
        self.scene = _Scene(objects, robots)


class _Og:
    """假 OmniGibson 模块对象。"""

    def __init__(self, fail: bool = False):
        self.sim = _Sim(fail=fail)


class SurfaceRegionGeometryTest(unittest.TestCase):
    """核验顶面可用区间的余量/半宽扣除与面积口径。"""

    def test_usable_bounds_subtract_margin_and_half_extent(self):
        """可用区间 = 顶面角点向内收缩 margin + 物体半宽。"""
        region = SurfaceRegion("counter", (0.0, 0.0), (1.0, 1.0), 0.9, margin_m=0.1)
        low, high = region.usable_bounds((0.2, 0.05))
        np.testing.assert_allclose(low, [0.3, 0.15])
        np.testing.assert_allclose(high, [0.7, 0.85])
        self.assertAlmostEqual(region.usable_area((0.2, 0.05)),
                               float(np.prod(high - low)), places=12)

    def test_degenerate_region_reports_zero_area(self):
        """顶面小于两倍余量时可用区间退化为 None、面积为 0，而不是负面积。"""
        region = SurfaceRegion("tiny", (0.0, 0.0), (0.05, 0.05), 0.5, margin_m=0.04)
        self.assertIsNone(region.usable_bounds())
        self.assertEqual(region.usable_area(), 0.0)

    def test_inverted_corner_raises(self):
        """角点顺序写反必须显式报错，避免静默采到镜像区域。"""
        with self.assertRaises(ValueError):
            SurfaceRegion("bad", (1.0, 0.0), (0.0, 1.0), 0.5).usable_bounds()


class SurfacePoseSamplingTest(unittest.TestCase):
    """核验面积加权、避让框、位移带与 yaw 连续区间。"""

    def test_area_weighting_favours_larger_surface(self):
        """两个顶面被抽中的频率应正比于可用面积。"""
        big = SurfaceRegion("big", (0.0, 0.0), (1.0, 1.0), 0.9, margin_m=0.1)
        small = SurfaceRegion("small", (5.0, 0.0), (5.5, 0.5), 0.8, margin_m=0.1)
        spec = ObjectSamplingSpec("cup", (big, small), (0.1, 0.1))
        rng = np.random.default_rng(7)
        names = [sample_surface_pose(rng, spec)[3] for _ in range(4000)]
        expected = big.usable_area((0.1, 0.1)) / (
            big.usable_area((0.1, 0.1)) + small.usable_area((0.1, 0.1)))
        self.assertAlmostEqual(names.count("big") / len(names), expected, delta=0.02)

    def test_keep_out_boxes_are_avoided(self):
        """避让框内部不得出现任何落点，且落点仍全部落在顶面内。"""
        region = SurfaceRegion("counter", (0.0, 0.0), (1.0, 0.4), 0.9, margin_m=0.0)
        spec = ObjectSamplingSpec(
            "cup", (region,), (0.05, 0.05),
            keep_out_boxes=((((0.4, 0.0), (1.0, 0.4))),))
        rng = np.random.default_rng(11)
        samples = [sample_surface_pose(rng, spec)[0] for _ in range(300)]
        for xy in samples:
            self.assertTrue(0.05 - 1e-9 <= xy[0] <= 0.95 + 1e-9)
            self.assertTrue(0.05 - 1e-9 <= xy[1] <= 0.35 + 1e-9)
            self.assertFalse(xy[0] + 0.05 > 0.4 and xy[0] - 0.05 < 1.0)

    def test_shift_band_bounds_distance_from_reference(self):
        """``min_shift_m``/``max_shift_m`` 必须把落点限制在环带内。"""
        region = SurfaceRegion("counter", (-1.0, -1.0), (1.0, 1.0), 0.9, margin_m=0.0)
        spec = ObjectSamplingSpec(
            "cup", (region,), (0.05, 0.05),
            reference_xy=(0.0, 0.0), min_shift_m=0.2, max_shift_m=0.3)
        rng = np.random.default_rng(13)
        for _ in range(50):
            xy = sample_surface_pose(rng, spec)[0]
            shift = float(np.linalg.norm(xy))
            self.assertGreaterEqual(shift, 0.2 - 1e-6)
            self.assertLessEqual(shift, 0.3 + 1e-6)

    def test_yaw_range_is_continuous_and_seed_reproducible(self):
        """yaw 在闭区间内连续取值；同种子逐位复现，零区间恒为 0。"""
        region = SurfaceRegion("counter", (0.0, 0.0), (1.0, 1.0), 0.9)
        spec = ObjectSamplingSpec("cup", (region,), (0.05, 0.05), yaw_range_deg=(-30.0, 30.0))
        first_rng = np.random.default_rng(21)
        second_rng = np.random.default_rng(21)
        first = [sample_surface_pose(first_rng, spec) for _ in range(5)]
        second = [sample_surface_pose(second_rng, spec) for _ in range(5)]
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left[0], right[0])
            self.assertEqual(left[2], right[2])
        yaws = [item[2] for item in first]
        self.assertTrue(all(-30.0 <= yaw <= 30.0 for yaw in yaws))
        self.assertGreater(len(set(yaws)), 1)
        fixed = ObjectSamplingSpec("cup", (region,), (0.05, 0.05))
        self.assertEqual(sample_surface_pose(np.random.default_rng(3), fixed)[2], 0.0)

    def test_impossible_spec_raises_instead_of_degrading(self):
        """避让框覆盖整个顶面时必须显式 RuntimeError，不返回非法点。"""
        region = SurfaceRegion("counter", (0.0, 0.0), (1.0, 1.0), 0.9, margin_m=0.0)
        spec = ObjectSamplingSpec(
            "cup", (region,), (0.05, 0.05),
            keep_out_boxes=(((-5.0, -5.0), (5.0, 5.0)),))
        with self.assertRaises(RuntimeError):
            sample_surface_pose(np.random.default_rng(5), spec, max_attempts=50)


class BaseDeltaSamplingTest(unittest.TestCase):
    """核验底盘连续采样：障碍净空、可达域、朝向偏差与不可行显式报错。"""

    def _spec(self, **overrides) -> BaseSamplingSpec:
        """以单位位姿为参考构造底盘采样规格，便于逐项覆盖默认值。"""
        params = dict(reference_pose=np.eye(4, dtype=np.float64))
        params.update(overrides)
        return BaseSamplingSpec(**params)

    def test_sampled_base_keeps_clearance_from_obstacles(self):
        """所有样本的底盘圆盘到障碍净空必须 >= 半径 + 余量。"""
        obstacle = PlanarObstacle2D("cabinet", (-0.2, -5.0), (0.2, 5.0))
        spec = self._spec(dx_range=(-1.0, 1.0), dy_range=(-0.4, 0.4), base_radius_m=0.4,
                          clearance_m=0.03)
        rng = np.random.default_rng(31)
        deltas = [sample_base_delta(rng, spec, [obstacle]) for _ in range(40)]
        for delta in deltas:
            gap, _normal = compute_planar_obstacle_clearance(np.asarray(delta[:2]), obstacle)
            self.assertGreaterEqual(gap, 0.43 - 1e-9)
            self.assertTrue(-1.0 <= delta[0] <= 1.0)
            self.assertTrue(-0.4 <= delta[1] <= 0.4)
            self.assertTrue(-5.0 <= delta[2] <= 5.0)

    def test_reach_band_and_face_tolerance_filter_samples(self):
        """``reach_min_m``/``reach_max_m``/``face_tol_deg`` 必须同时生效。"""
        spec = self._spec(dx_range=(-0.3, 0.3), dy_range=(-0.3, 0.3), dyaw_deg_range=(-5.0, 5.0),
                          focus_xy=(1.0, 0.0), reach_min_m=0.75, reach_max_m=0.85,
                          face_tol_deg=1.0)
        rng = np.random.default_rng(37)
        for _ in range(30):
            delta = sample_base_delta(rng, spec)
            reach = float(np.linalg.norm(np.array([delta[0] - 1.0, delta[1]])))
            self.assertGreaterEqual(reach, 0.75 - 1e-6)
            self.assertLessEqual(reach, 0.85 + 1e-6)
            self.assertLessEqual(abs(delta[2]), 1.0 + 1e-6)

    def test_unreachable_space_raises(self):
        """障碍包围参考位姿时必须抛 RuntimeError，而不是返回穿模样本。"""
        obstacle = PlanarObstacle2D("room", (-10.0, -10.0), (10.0, 10.0))
        spec = self._spec()
        with self.assertRaises(RuntimeError):
            sample_base_delta(np.random.default_rng(41), spec, [obstacle], max_attempts=40)

    def test_seed_reproducibility(self):
        """同一 seed 的底盘增量序列逐位一致，不同 seed 必须不同。"""
        spec = self._spec()
        first = np.array([sample_base_delta(np.random.default_rng(43), spec) for _ in range(5)])
        second = np.array([sample_base_delta(np.random.default_rng(43), spec) for _ in range(5)])
        third = np.array([sample_base_delta(np.random.default_rng(44), spec) for _ in range(5)])
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, third))


class SuiteSamplingTest(unittest.TestCase):
    """核验整批样本：条数、间距、互异性、位移口径与不足时的显式失败。"""

    def _specs(self):
        """构造物体起点 + 托盘落点 + 底盘三类规格。"""
        counter = SurfaceRegion("counter", (0.0, 0.0), (1.0, 1.0), 0.9, margin_m=0.05)
        tray = SurfaceRegion("tray", (0.2, 0.2), (0.8, 0.8), 0.95, margin_m=0.05)
        pick = ObjectSamplingSpec("cup", (counter,), (0.04, 0.04, 0.05),
                                  yaw_range_deg=(0.0, 30.0), required_supports=("counter",))
        place = ObjectSamplingSpec("cup_place", (tray,), (0.04, 0.04))
        base = BaseSamplingSpec(reference_pose=np.eye(4, dtype=np.float64))
        return pick, place, base

    def test_suite_generates_unique_spaced_samples(self):
        """样本数、标签编号、互异性、间距、支撑面与落点位移口径全部对齐。"""
        pick, place, base = self._specs()
        proposals = sample_random_init_suite(
            np.random.default_rng(53), count=12, pick_spec=pick, place_spec=place,
            place_reference_xy=(0.3, 0.3), base_spec=base, tag_prefix="rand")
        self.assertEqual(len(proposals), 12)
        self.assertEqual([item.tag for item in proposals],
                         [f"rand_{index:02d}" for index in range(12)])
        points = np.array([item.pick_xy for item in proposals], dtype=np.float64)
        # 默认最小间距必须真正生效：任意两样本的平面距离不小于 DEFAULT_MIN_SPACING_M。
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                distance = float(np.linalg.norm(points[i] - points[j]))
                self.assertGreaterEqual(
                    distance, DEFAULT_MIN_SPACING_M - 1e-9,
                    f"样本 {i}/{j} 间距 {distance:.6f} 小于最小间距 {DEFAULT_MIN_SPACING_M}")
        self.assertEqual(len({tuple(np.round(point, 6)) for point in points}), 12)
        for item in proposals:
            self.assertAlmostEqual(item.pick_z, 0.95, places=12)
            self.assertEqual(item.required_supports, ("counter",))
            place_xy = item.metadata["place_xy"]
            np.testing.assert_allclose(
                [place_xy[0] - 0.3, place_xy[1] - 0.3], item.place_delta_m[:2], atol=1e-12)
            self.assertEqual(item.place_delta_m[2], 0.0)
            self.assertEqual(item.pick_surface, "counter")
            self.assertEqual(item.place_surface, "tray")

    def test_suite_is_seed_reproducible(self):
        """同 seed 的整批样本逐字段一致。"""
        pick, place, base = self._specs()
        first = sample_random_init_suite(np.random.default_rng(59), count=6, pick_spec=pick,
                                          place_spec=place, place_reference_xy=(0.3, 0.3),
                                          base_spec=base)
        second = sample_random_init_suite(np.random.default_rng(59), count=6, pick_spec=pick,
                                           place_spec=place, place_reference_xy=(0.3, 0.3),
                                           base_spec=base)
        self.assertEqual([item.summary() for item in first], [item.summary() for item in second])

    def test_tiny_surface_cannot_satisfy_spacing(self):
        """顶面太小无法满足最小间距时必须抛 RuntimeError（不静默少给样本）。"""
        tiny = SurfaceRegion("tiny", (0.0, 0.0), (0.02, 0.02), 0.9, margin_m=0.0)
        pick = ObjectSamplingSpec("cup", (tiny,), (0.001, 0.001))
        with self.assertRaises(RuntimeError):
            sample_random_init_suite(np.random.default_rng(61), count=4, pick_spec=pick,
                                      min_spacing_m=0.03, max_attempts_per_sample=20)

    def test_place_spec_without_reference_raises(self):
        """给定落点规格却缺参考原点时显式 ValueError。"""
        _pick, place, _base = self._specs()
        with self.assertRaises(ValueError):
            sample_random_init_suite(np.random.default_rng(67), count=1, place_spec=place)

    def test_zero_count_raises(self):
        """``count<=0`` 属于调用错误，不返回空列表混淆下游。"""
        with self.assertRaises(ValueError):
            sample_random_init_suite(np.random.default_rng(71), count=0)


class ReportAndQuaternionTest(unittest.TestCase):
    """核验初始化报告的自洽约束与偏航四元数叠乘。"""

    def test_report_stage_consistency(self):
        """passed 与 failure_stage 必须自洽，非法阶段直接报错。"""
        self.assertTrue(InitializationReport(passed=True, checks={"a": True}).as_dict()["passed"])
        failed = InitializationReport(passed=False, failure_stage="before_settling",
                                      checks={"applied": True})
        self.assertEqual(failed.as_dict()["failure_stage"], "before_settling")
        with self.assertRaises(ValueError):
            InitializationReport(passed=True, failure_stage="settling")
        with self.assertRaises(ValueError):
            InitializationReport(passed=False)
        with self.assertRaises(ValueError):
            InitializationReport(passed=False, failure_stage="unknown_stage")

    def test_proposal_summary_is_json_serialisable(self):
        """样本摘要必须可直接 JSON 序列化（落盘审计依赖此性质）。"""
        proposal = RandomInitProposal(
            tag="rand_00", pick_xy=(0.1, 0.2), pick_z=0.9, pick_yaw_deg=12.0,
            pick_surface="counter", place_delta_m=(0.0, 0.01, 0.0), place_surface="tray",
            base_delta_xy_yaw=(0.01, -0.02, 3.0), required_supports=("counter",),
            metadata={"sample_index": 0})
        payload = json.loads(json.dumps(proposal.summary(), ensure_ascii=False))
        self.assertEqual(payload["tag"], "rand_00")
        self.assertEqual(payload["required_supports"], ["counter"])

    def test_rotated_yaw_quaternion_matches_world_z_rotation(self):
        """叠乘后旋转矩阵应等于 ``rotation_z(yaw) @ 原矩阵``。"""
        yaw = 90.0
        quat = rotated_yaw_quaternion_xyzw(yaw, (0.0, 0.0, 0.0, 1.0))
        matrix = quaternion_wxyz_to_matrix([quat[3], quat[0], quat[1], quat[2]])[:3, :3]
        np.testing.assert_allclose(matrix, rotation_z(yaw)[:3, :3], atol=1e-12)


class SceneProbeFakeObjectTest(unittest.TestCase):
    """核验 ``query_aabb_overlaps`` 与 ``settle_object_pose`` 的纯逻辑语义。"""

    def test_query_aabb_overlaps_filters_self_and_margin(self):
        """三轴同时重叠才计入；贴面与自身不构成穿模。"""
        target = _Body("target", (0.0, 0.0, 0.5))
        overlap = _Body("overlap", (0.02, 0.0, 0.5))
        touching = _Body("touching", (0.1005, 0.0, 0.5))
        far = _Body("far", (2.0, 0.0, 0.5))
        names = query_aabb_overlaps(target, [target, overlap, touching, far], margin_m=1e-3)
        self.assertEqual(names, ["overlap"])

    def test_query_aabb_overlaps_requires_target_aabb(self):
        """目标物无可解析 AABB 时显式 ValueError。"""
        class _NoAabb:
            name = "no_aabb"

        with self.assertRaises(ValueError):
            query_aabb_overlaps(_NoAabb(), [])

    def test_settle_object_pose_pass_path(self):
        """正常写入+沉降时四阶段全部通过，并记录步数与机器人恢复残差。"""
        obj = _Body("cup", (0.0, 0.0, 0.5))
        support = _Body("counter", (5.0, 5.0, 0.4))
        robot = _Body("robot", (0.0, -2.0, 0.0))
        env = _Env([obj, support], [robot])
        og = _Og()
        result = settle_object_pose(og, env, obj, (0.1, 0.2, 0.9), (0.0, 0.0, 0.0, 1.0),
                                     settle_steps=3)
        self.assertTrue(result["passed"])
        self.assertIsNone(result["failure_stage"])
        self.assertEqual(og.sim.steps, 3)
        self.assertEqual(result["robot_restore_max_diff"], 0.0)
        self.assertLess(result["slide_m"], 1e-6)  # float32 写位姿的舍入残差
        self.assertEqual(result["aabb_overlap_objects"], [])

    def test_settle_object_pose_apply_updates_failure(self):
        """写位姿异常必须归因到 ``apply_updates`` 且不向上抛。"""
        obj = _RaisingBody("cup", (0.0, 0.0, 0.5))
        result = settle_object_pose(_Og(), _Env([obj]), obj, (0.1, 0.2, 0.9),
                                     (0.0, 0.0, 0.0, 1.0), settle_steps=3)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failure_stage"], "apply_updates")

    def test_settle_object_pose_before_settling_overlap_failure(self):
        """邻域内已有穿模物体时必须在沉降之前拦下。"""
        obj = _Body("cup", (0.0, 0.0, 0.5))
        blocker = _Body("blocker", (0.1, 0.2, 0.9))
        og = _Og()
        result = settle_object_pose(og, _Env([obj, blocker]), obj, (0.1, 0.2, 0.9),
                                     (0.0, 0.0, 0.0, 1.0), settle_steps=3)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failure_stage"], "before_settling")
        self.assertEqual(result["aabb_overlap_objects"], ["blocker"])
        self.assertEqual(og.sim.steps, 0)

    def test_settle_object_pose_settling_failure(self):
        """物理步异常归因到 ``settling``。"""
        obj = _Body("cup", (0.0, 0.0, 0.5))
        result = settle_object_pose(_Og(fail=True), _Env([obj]), obj, (0.1, 0.2, 0.9),
                                     (0.0, 0.0, 0.0, 1.0), settle_steps=3)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failure_stage"], "settling")

    def test_settle_object_pose_after_settling_tilt_failure(self):
        """沉降后倾角超限归因到 ``after_settling``。"""
        tilt = math.radians(40.0)
        orn = (math.sin(tilt / 2.0), 0.0, 0.0, math.cos(tilt / 2.0))
        obj = _Body("cup", (0.0, 0.0, 0.5), orn=orn)
        result = settle_object_pose(_Og(), _Env([obj]), obj, (0.1, 0.2, 0.9), orn,
                                     settle_steps=2, max_tilt_deg=15.0)
        self.assertFalse(result["passed"])
        self.assertEqual(result["failure_stage"], "after_settling")
        self.assertGreater(result["tilt_deg"], 15.0)
        self.assertTrue(result["checks"]["settled"])


class R06RandomCliTest(unittest.TestCase):
    """核验 R06 ``--mode random --dry-run`` 的离线端到端行为与向后兼容。"""

    def _run_cli(self, argv):
        """执行 CLI 并解析其单行 JSON 输出。"""
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            status = r06_tray.main(argv)
        return status, json.loads(buffer.getvalue().strip().splitlines()[-1])

    def test_random_dry_run_generates_unique_samples(self):
        """``--count 16 --seed 42`` 必须产出 16 条两两互异的连续样本。"""
        status, payload = self._run_cli(
            ["--mode", "random", "--count", "16", "--seed", "42", "--dry-run"])
        self.assertEqual(status, 0)
        self.assertEqual(payload["mode"], "random")
        self.assertEqual(payload["samples"], 16)
        self.assertEqual(payload["tracks"], 0)
        summaries = payload["sample_summaries"]
        self.assertEqual(len(summaries), 16)
        points = {(round(item["pick_xy"][0], 6), round(item["pick_xy"][1], 6))
                  for item in summaries}
        self.assertEqual(len(points), 16)
        for item in summaries:
            self.assertAlmostEqual(item["pick_z"],
                                   r06_tray.DRY_RUN_CUP_SURFACE.rest_z
                                   + float(r06_tray.CUP_HALF_EXTENTS_M[2]), places=9)
            self.assertLessEqual(abs(item["pick_yaw_deg"]), r06_tray.DEFAULT_PICK_YAW_DEG)
            self.assertLessEqual(abs(item["base_delta_xy_yaw"][0]),
                                 r06_tray.DEFAULT_BASE_DX_MAX + 1e-9)
            self.assertLessEqual(abs(item["base_delta_xy_yaw"][1]),
                                 r06_tray.DEFAULT_BASE_DY_MAX + 1e-9)
            self.assertLessEqual(abs(item["base_delta_xy_yaw"][2]),
                                 r06_tray.DEFAULT_BASE_DYAW_DEG + 1e-9)

    def test_random_dry_run_seed_reproducible_and_varied(self):
        """同 seed 完全复现；换 seed 后样本集合必须变化。"""
        _status, first = self._run_cli(["--mode", "random", "--count", "5", "--seed", "7", "--dry-run"])
        _status, second = self._run_cli(["--mode", "random", "--count", "5", "--seed", "7", "--dry-run"])
        _status, third = self._run_cli(["--mode", "random", "--count", "5", "--seed", "8", "--dry-run"])
        self.assertEqual(first["sample_summaries"], second["sample_summaries"])
        self.assertNotEqual(first["sample_summaries"], third["sample_summaries"])

    def test_default_mode_still_runs_suite(self):
        """缺省参数仍是 suite 模式且只跑首条扰动（旧用法逐位一致）。"""
        status, payload = self._run_cli(["--dry-run"])
        self.assertEqual(status, 0)
        self.assertEqual(payload["mode"], "suite")
        self.assertEqual(payload["tracks"], 1)
        self.assertNotIn("samples", payload)

    def test_unknown_mode_rejected(self):
        """非法 mode 显式 ValueError，不静默退回 suite。"""
        with self.assertRaises(ValueError):
            r06_tray.run_suite([], out_dir="unused", dry_run=True, mode="bogus")


def _mock_countertop_geometry() -> dict:
    """构造与 ep120020 主台面布局一致的精简几何字典。"""
    return {
        "frame": 400,
        "named": {
            "countertop_kelker_0": {
                "aabb_min": [3.8681, -2.2010, 0.8514],
                "aabb_max": [4.4945, 1.2106, 0.8875],
            },
            "countertop_kelzer_0": {
                "aabb_min": [4.4836, -2.3610, 0.8514],
                "aabb_max": [7.5303, -1.5847, 0.8875],
            },
            "burner_mjvqii_0": {
                "aabb_min": [3.9189, -0.9130, 0.8860],
                "aabb_max": [4.4225, -0.1004, 0.9120],
            },
            "packing_box_210": {
                "aabb_min": [4.0863, -0.6037, 0.9115],
                "aabb_max": [4.3340, -0.3047, 1.0496],
            },
            "chopping_board_211": {
                "aabb_min": [3.8824, -0.2108, 0.8875],
                "aabb_max": [4.7211, 0.5509, 0.9533],
            },
            "microwave_abzvij_0": {
                "aabb_min": [4.0254, 0.5384, 0.8849],
                "aabb_max": [4.6324, 1.0439, 1.1903],
            },
        },
        "area_objects": {
            "walls_ivezzr_0": {
                "aabb_min": [3.6557, -2.1956, -0.0013],
                "aabb_max": [3.8824, 0.9998, 3.0528],
            },
            "walls_udqkcs_0": {
                "aabb_min": [3.6482, -2.6148, -0.0013],
                "aabb_max": [4.6577, -2.1879, 3.0528],
            },
            "top_cabinet_lkxmne_0": {
                "aabb_min": [3.8837, -2.1820, 1.4915],
                "aabb_max": [4.2369, -1.0500, 2.0919],
            },
            "bottom_cabinet_no_top_gjeoer_0": {
                "aabb_min": [3.8683, -1.6134, 0.1200],
                "aabb_max": [4.4852, 1.2010, 0.8514],
            },
        },
    }


class CountertopRandomSamplerTests(unittest.TestCase):
    """覆盖台面随机采样器的几何避让、种子确定性与 CLI 落盘。"""

    def test_samples_are_deterministic_clear_of_obstacles_and_avoid_step_straddle(self):
        """相同种子输出完全一致；所有起终点避开墙/砧板/微波炉，且主台面候选不骑跨炉灶边。"""
        geom = _mock_countertop_geometry()
        src_start = [4.2740, -1.8819, 0.9302]
        src_end = [4.2102, -0.4542, 0.9544]

        first = cr.sample_countertop_start_end_candidates(
            geom, source_start_pos=src_start, source_end_pos=src_end,
            count=6, seed=12345, min_carry_m=0.45,
        )
        second = cr.sample_countertop_start_end_candidates(
            geom, source_start_pos=src_start, source_end_pos=src_end,
            count=6, seed=12345, min_carry_m=0.45,
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first["proposals"]), 6)
        # 地柜与吊柜与齐平侧台面不应误入台面障碍列表
        self.assertNotIn("top_cabinet_lkxmne_0", first["obstacles_considered"])
        self.assertNotIn("bottom_cabinet_no_top_gjeoer_0", first["obstacles_considered"])
        self.assertNotIn("countertop_kelzer_0", first["obstacles_considered"])
        self.assertIn("chopping_board_211", first["obstacles_considered"])
        self.assertIn("microwave_abzvij_0", first["obstacles_considered"])

        half_xy = np.asarray(first["object_half_xy_m"])
        board_y_min = geom["named"]["chopping_board_211"]["aabb_min"][1]
        burner_y_min = geom["named"]["burner_mjvqii_0"]["aabb_min"][1]
        for item in first["proposals"]:
            self.assertFalse(item["reversed_direction"])
            self.assertGreaterEqual(item["carry_distance_m"], 0.45)
            self.assertGreaterEqual(item["pick_shift_norm_m"], 0.15)
            self.assertGreaterEqual(item["place_shift_norm_m"], 0.15)
            # 起终点均不得碰砧板
            self.assertLessEqual(item["proposal_xy"][1] + half_xy[1], board_y_min)
            self.assertLessEqual(item["place_xy"][1] + half_xy[1], board_y_min)
            # 若落在主台面上，不得骑跨炉灶南边
            if item["start_surface"] == "countertop_kelker_0":
                self.assertLessEqual(item["proposal_xy"][1] + half_xy[1], burner_y_min)
            if item["place_surface"] == "countertop_kelker_0":
                self.assertLessEqual(item["place_xy"][1] + half_xy[1], burner_y_min)
                self.assertAlmostEqual(item["place_z"], 0.9302, places=3)
            else:
                self.assertAlmostEqual(item["place_z"], 0.9547, places=2)
            # place_delta_m 与 place_xy/place_z 一致
            expected_delta = np.array([
                item["place_xy"][0] - src_end[0],
                item["place_xy"][1] - src_end[1],
                item["place_z"] - src_end[2],
            ])
            np.testing.assert_allclose(item["place_delta_m"], expected_delta, atol=1e-4)

    def test_allow_reverse_and_cli_roundtrip(self):
        """allow_reverse 允许生成北→南反向候选，且 CLI 可直接读几何 JSON 并写标准 candidates JSON。"""
        geom = _mock_countertop_geometry()
        with tempfile.TemporaryDirectory() as directory:
            geom_path = Path(directory) / "geom.json"
            out_path = Path(directory) / "cands.json"
            geom_path.write_text(json.dumps(geom), encoding="utf-8")
            rc = cr.main([
                "--geom", str(geom_path),
                "--out", str(out_path),
                "--source-start", "4.2740", "-1.8819", "0.9302",
                "--source-end", "4.2102", "-0.4542", "0.9544",
                "--count", "4",
                "--seed", "99",
                "--allow-reverse",
                "--pick-y-window", "-0.80", "-0.35",
                "--place-y-window", "-2.00", "-1.15",
            ])
            self.assertEqual(rc, 0)
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["proposals"]), 4)
            self.assertTrue(all(item["reversed_direction"] for item in loaded["proposals"]))

    def test_aisle_reach_filter_excludes_l_corner_unreachable_pocket(self):
        """启用走廊可达半径过滤后，所有起终点到 L 拐角走廊的最短距离严格 <= max_reach_from_aisle_m。"""
        geom = _mock_countertop_geometry()
        res = cr.sample_countertop_start_end_candidates(
            geom,
            source_start_pos=[4.2740, -1.8819, 0.9302],
            source_end_pos=[4.2102, -0.4542, 0.9544],
            count=6,
            seed=20261201,
            min_carry_m=0.50,
            min_pick_shift_m=0.20,
            min_place_shift_m=0.20,
            aisle_x=4.925,
            aisle_y_range=(-1.155, 1.0),
            max_reach_from_aisle_m=1.12,
        )
        self.assertEqual(len(res["proposals"]), 6)
        for item in res["proposals"]:
            self.assertLessEqual(item["pick_aisle_reach_m"], 1.12)
            self.assertLessEqual(item["place_aisle_reach_m"], 1.12)
        # 实测失败的 L 拐角点 [4.091, -2.005] 距走廊 1.191 m，必然被剔除
        self.assertGreater(cr._distance_to_aisle_segment(np.array([4.091, -2.005]), 4.925, (-1.155, 1.0)), 1.15)


if __name__ == "__main__":
    unittest.main()


class RegionSamplingPrimitiveTests(unittest.TestCase):
    """覆盖 ``sample_weighted_region_xy`` 的面积加权、拒绝循环与退化输入。"""

    def _regions(self) -> tuple[SurfaceRegion, SurfaceRegion]:
        small = SurfaceRegion("small", (0.0, 0.0), (1.0, 1.0), 0.90, 0.04)
        large = SurfaceRegion("large", (10.0, 10.0), (13.0, 13.0), 0.95, 0.04)
        return small, large

    def test_returns_none_without_usable_area(self) -> None:
        """顶面扣掉余量后无正面积时返回 ``None``，不抛异常。"""
        tiny = SurfaceRegion("tiny", (0.0, 0.0), (0.05, 0.05), 0.9, 0.04)
        self.assertIsNone(sample_weighted_region_xy(np.random.default_rng(0), [tiny]))

    def test_returns_none_when_every_sample_is_rejected(self) -> None:
        """``accept`` 恒为假且尝试次数耗尽时返回 ``None``。"""
        small, large = self._regions()
        picked = sample_weighted_region_xy(
            np.random.default_rng(0), [small, large], accept=lambda xy, region: False, max_attempts=25
        )
        self.assertIsNone(picked)

    def test_samples_follow_usable_area_weighting(self) -> None:
        """面积 9 : 1 的两块顶面里，大顶面被抽中次数应接近 90%。"""
        small, large = self._regions()
        rng = np.random.default_rng(20261207)
        hits = {"small": 0, "large": 0}
        for _ in range(2000):
            xy, region = sample_weighted_region_xy(rng, [small, large])
            low, high = region.usable_bounds()
            self.assertTrue(np.all(xy >= low) and np.all(xy <= high))
            hits[region.name] += 1
        self.assertGreater(hits["large"] / 2000.0, 0.85)
        self.assertLess(hits["small"] / 2000.0, 0.15)

    def test_accept_can_exclude_a_region_entirely(self) -> None:
        """``accept`` 否掉的顶面不会再出现在结果里。"""
        small, large = self._regions()
        rng = np.random.default_rng(7)
        for _ in range(50):
            picked = sample_weighted_region_xy(rng, [small, large], accept=lambda xy, region: region is small)
            self.assertIsNotNone(picked)
            self.assertEqual(picked[1].name, "small")

    def test_rejects_non_positive_attempts(self) -> None:
        """``max_attempts`` 非正属调用方错误，直接抛 ``ValueError``。"""
        small, large = self._regions()
        with self.assertRaises(ValueError):
            sample_weighted_region_xy(np.random.default_rng(0), [small, large], max_attempts=0)


if __name__ == "__main__":
    unittest.main()
