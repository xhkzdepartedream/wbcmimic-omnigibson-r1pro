"""房间级柜体搬运的测试摘录（已退役，历史存档，不可直接运行）。

来源：``tests/unit/test_random_initial_states.py`` 在提交 ``1b96c8e`` 中的第 1423–1933 行，
包含 ``RoomCandidateSamplingTest``、``RoomMapAdapterTest``、``RoomInitializerTest`` 与它们独占的
地图／张量替身。抽取原因：房间级米级搬运（``random_room_task_poses``／
``ranked_room_task_poses``／``constrained_room_task_poses``）已退役，相关实现归档在本目录。

本文件依赖已归档的 ``wbog.geometry.floor_candidate_sampling``、``wbog.geometry.room_layout_sampling``
与迁移前的 ``FakeGroupScene``（现仍在有效测试文件里），因此不能作为测试运行，也不能被正式代码导入；
保留它是为了在恢复归档实现时能对照原测试意图。
"""
from __future__ import annotations

import unittest

import numpy as np

# 原文件其余导入（wbog.config/cfg 断言、替身场景与任务清单）在摘录中被保留在原位置，
# 恢复时与有效测试文件里的同名定义一起使用。

class RoomCandidateSamplingTest(unittest.TestCase):
    """验证房间级采样：复现性、距离约束、整圈偏航与空集失败。"""

    def _grid(self, xs, ys):
        """把两组一维坐标展开成候选点阵。

        输入:
          · xs: x 坐标序列。
          · ys: y 坐标序列。
        输出:
          · 返回 (N, 2) 点阵。
        失败行为:
          · 无显式失败行为。
        """
        return np.array([[x, y] for x in xs for y in ys], dtype=float)

    def test_same_seed_reproduces_sample(self):
        """同候选域同种子得到同一组地点与偏航。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言两次采样完全一致。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.geometry.floor_candidate_sampling import sample_room_task_poses

        object_points = self._grid(np.arange(0.0, 3.0, 0.5), [0.0, 1.0])
        robot_points = self._grid(np.arange(0.0, 3.0, 0.5), [2.0, 3.0])
        first = sample_room_task_poses(object_points, robot_points, [0.0, 0.0], [0.0, 2.0],
                                      1.0, 1.0, 1.2, np.random.default_rng(1701))
        second = sample_room_task_poses(object_points, robot_points, [0.0, 0.0], [0.0, 2.0],
                                       1.0, 1.0, 1.2, np.random.default_rng(1701))
        self.assertTrue(np.array_equal(first.object_xy_world, second.object_xy_world))
        self.assertTrue(np.array_equal(first.robot_xy_world, second.robot_xy_world))
        self.assertEqual(first.object_yaw_rad, second.object_yaw_rad)

    def test_distances_and_yaw_range(self):
        """选中点满足源距离与间距，偏航落在整圈。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言距离门槛与偏航范围。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.geometry.floor_candidate_sampling import sample_room_task_poses

        object_points = self._grid(np.arange(0.0, 6.0, 0.5), np.arange(0.0, 6.0, 0.5))
        robot_points = self._grid(np.arange(0.0, 6.0, 0.5), np.arange(0.0, 6.0, 0.5))
        for seed in (0, 1, 42, 617, 2026, 9001):
            sample = sample_room_task_poses(
                object_points, robot_points, [0.0, 0.0], [1.0, 1.0],
                1.0, 1.0, 1.2, np.random.default_rng(seed))
            self.assertGreaterEqual(sample.object_source_distance_m, 1.0)
            self.assertGreaterEqual(sample.robot_source_distance_m, 1.0)
            self.assertGreaterEqual(sample.pair_distance_m, 1.2)
            self.assertGreaterEqual(sample.object_yaw_rad, -np.pi)
            self.assertLess(sample.object_yaw_rad, np.pi)
            self.assertGreaterEqual(sample.robot_yaw_rad, -np.pi)
            self.assertLess(sample.robot_yaw_rad, np.pi)

    def test_large_translation_and_wide_yaw_allowed(self):
        """米级平移与大于 90° 的偏航都是合法结果，不被写死的厘米范围拦下。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言采样出的位移与偏航可超过 1 m／90°。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.geometry.floor_candidate_sampling import sample_room_task_poses

        object_points = self._grid([0.0, 3.0, 6.0], [0.0, 3.0, 6.0])
        robot_points = self._grid([0.0, 3.0, 6.0], [0.0, 3.0, 6.0])
        sample = sample_room_task_poses(object_points, robot_points, [0.0, 0.0], [0.0, 0.0],
                                       1.0, 1.0, 1.2, np.random.default_rng(7))
        self.assertGreater(np.linalg.norm(sample.object_xy_world), 1.0)
        self.assertTrue(-np.pi <= sample.object_yaw_rad < np.pi)

    def test_empty_object_domain_fails(self):
        """柜体候选为空时明确失败，不回退到原位。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛错且消息说明柜体候选为空。
        失败行为:
          · 未抛错时断言失败。
        """
        from wbog.geometry.floor_candidate_sampling import FloorSamplingError, sample_room_task_poses

        with self.assertRaises(FloorSamplingError) as caught:
            sample_room_task_poses(np.zeros((0, 2)), np.zeros((4, 2)), [0.0, 0.0], [0.0, 0.0],
                                   1.0, 1.0, 1.2, np.random.default_rng(0))
        self.assertIn("柜体候选为空", str(caught.exception))

    def test_pair_distance_filters_robot(self):
        """机器人点离柜体过近时被排除，可能导致机器人候选为空。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛错。
        失败行为:
          · 未抛错时断言失败。
        """
        from wbog.geometry.floor_candidate_sampling import FloorSamplingError, sample_room_task_poses

        object_points = np.array([[5.0, 5.0]])
        robot_points = np.array([[5.2, 5.2]])
        with self.assertRaises(FloorSamplingError):
            sample_room_task_poses(object_points, robot_points, [0.0, 0.0], [0.0, 0.0],
                                   1.0, 1.0, 1.2, np.random.default_rng(0))


class FakeTorchTensor:
    """最小张量替身：只暴露 detach／cpu／numpy。"""

    def __init__(self, array):
        """保存数组。

        输入:
          · array: NumPy 数组。
        输出:
          · 返回替身。
        失败行为:
          · 无显式失败行为。
        """
        self.array = np.asarray(array, dtype=float)

    def detach(self):
        """返回自身。

        输入:
          · 无外部输入。
        输出:
          · 自身。
        失败行为:
          · 无显式失败行为。
        """
        return self

    def cpu(self):
        """返回自身。

        输入:
          · 无外部输入。
        输出:
          · 自身。
        失败行为:
          · 无显式失败行为。
        """
        return self

    def numpy(self):
        """返回底层数组。

        输入:
          · 无外部输入。
        输出:
          · NumPy 数组。
        失败行为:
          · 无显式失败行为。
        """
        return self.array


class FakeTorch:
    """最小 torch 替身：只把序列转成张量替身。"""

    float64 = "float64"

    def tensor(self, values, dtype=None):
        """把数组包成张量替身。

        输入:
          · values: 数值序列。
          · dtype: 忽略。
        输出:
          · 返回 ``FakeTorchTensor``。
        失败行为:
          · 无显式失败行为。
        """
        return FakeTorchTensor(values)


class FakeTravMap:
    """复刻 ``map_to_world`` 的翻转与半格偏移。"""

    def __init__(self, grid, resolution=0.1):
        """保存栅格与分辨率。

        输入:
          · grid: 方形栅格。
          · resolution: 分辨率，单位 m。
        输出:
          · 返回替身。
        失败行为:
          · 无显式失败行为。
        """
        self.floor_map = [np.asarray(grid)]
        self.map_resolution = resolution
        self.map_size = int(np.asarray(grid).shape[0])

    def map_to_world(self, pixels):
        """按 OG 公式把像素转成世界 xy。

        输入:
          · pixels: ``(N, 2)`` 像素坐标（行, 列）。
        输出:
          · 返回 ``FakeTorchTensor``，形状 ``(N, 2)``。
        失败行为:
          · 无显式失败行为。
        """
        array = pixels.array if isinstance(pixels, FakeTorchTensor) else np.asarray(pixels)
        return FakeTorchTensor(np.flip((array - self.map_size / 2.0) * self.map_resolution, axis=1))


class FakeSegMap:
    """提供房间实例 id 与房间掩码。"""

    def __init__(self, room_map, room_id=7):
        """保存掩码与 id。

        输入:
          · room_map: 房间掩码栅格。
          · room_id: 房间实例 id。
        输出:
          · 返回替身。
        失败行为:
          · 无显式失败行为。
        """
        self.room_ins_map = np.asarray(room_map)
        self.room_ins_name_to_ins_id = {"living_room_0": room_id}


class RoomMapAdapterTest(unittest.TestCase):
    """验证地图适配器的轴顺序、半格偏移与 clearance 过滤。"""

    def _access(self, grid, room):
        """构造只含地图能力的场景访问实现。

        输入:
          · grid: 通行图栅格。
          · room: 房间掩码栅格。
        输出:
          · 返回 ``OmniGibsonSceneAccess``。
        失败行为:
          · 无显式失败行为。
        """
        from wbog.sim.omnigibson_scene_access import OmniGibsonSceneAccess

        scene = type("S", (), {"trav_map": FakeTravMap(grid), "seg_map": FakeSegMap(room)})()
        env = type("E", (), {"scene": scene})()
        return OmniGibsonSceneAccess(env=env, torch=FakeTorch())

    def test_axis_order_and_half_cell_offset(self):
        """像素 (行, 列) 经 flip 与 map_size/2 偏移后得到正确世界 xy。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言两个非对称像素的世界坐标。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        grid = np.zeros((7, 7))
        grid[1:6, 1:6] = 255
        room = np.zeros((7, 7))
        room[1:6, 1:6] = 7
        candidates = self._access(grid, room).read_floor_placement_candidates("living_room_0", 0.0)
        points = {tuple(np.round(point, 10)) for point in candidates.xy_world_m}
        self.assertIn((-0.25, -0.25), points)
        self.assertIn((0.15, -0.25), points)
        self.assertEqual(candidates.xy_world_m.shape[0], 25)
        self.assertEqual(candidates.grid_resolution_m, 0.1)

    def test_clearance_erodes_candidates(self):
        """clearance 增大时候选点减少。"""
        grid = np.zeros((9, 9))
        grid[1:8, 1:8] = 255
        room = np.zeros((9, 9))
        room[1:8, 1:8] = 7
        access = self._access(grid, room)
        wide = access.read_floor_placement_candidates("living_room_0", 0.0)
        narrow = access.read_floor_placement_candidates("living_room_0", 0.3)
        self.assertGreater(wide.xy_world_m.shape[0], narrow.xy_world_m.shape[0])

    def test_unknown_room_and_missing_maps_fail(self):
        """房间名不存在或缺图能力时明确报错。"""
        grid = np.zeros((5, 5))
        room = np.zeros((5, 5))
        access = self._access(grid, room)
        with self.assertRaises(Exception):
            access.read_floor_placement_candidates("kitchen_0", 0.1)
        from wbog.sim.omnigibson_scene_access import OmniGibsonSceneAccess

        bare = OmniGibsonSceneAccess(env=type("E", (), {"scene": type("S", (), {})})(), torch=FakeTorch())
        with self.assertRaises(Exception):
            bare.read_floor_placement_candidates("living_room_0", 0.1)


class RoomInitializerTest(unittest.TestCase):
    """验证初始化器接上房间采样后仍走整组搬移，且旧策略不查地图。"""

    def _scene(self):
        """构造带地面候选域的场景。

        输入:
          · 无外部输入。
        输出:
          · 返回假场景。
        失败行为:
          · 无显式失败行为。
        """
        scene = scene_with_members()
        scene.object_domain = np.array([[4.0, 6.0], [2.0, 4.0], [3.0, 3.0], [5.5, 7.0]])
        scene.robot_domain = np.array([[3.0, 5.0], [1.5, 3.0], [2.5, 2.5], [4.5, 6.5]])
        scene.domain_reads = 0
        return scene

    def test_room_plan_moves_group_from_sampled_points(self):
        """房间采样点驱动整组搬移：平移大于 1 m，成员相对位姿不变。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言平移来源、成员相对位姿与偏航记录。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = self._scene()
        manifest = make_manifest("random_room_task_poses", {
            "room_instance": "living_room_0",
            "object_room_clearance_m": 0.65,
            "robot_room_clearance_m": 0.45,
            "min_source_distance_m": 1.0,
            "min_pair_distance_m": 1.2,
        })
        initializer = CloseDrawerInitializer(manifest)
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        request = InitializationRequest(strategy_id="random_room_task_poses",
                                        parameters={}, random_seed=1701)
        plan = initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(1701))
        room = plan.sampled_offsets["room_sampling"]
        object_xy = room["object_xy_world"]
        source = scene.poses[CABINET][:2, 3]
        self.assertGreaterEqual(room["object_source_distance_m"], 1.0)
        self.assertGreaterEqual(room["pair_distance_m"], 1.2)
        cabinet_update = next(u for u in plan.entity_pose_updates if u.entity.object_name == CABINET)
        self.assertTrue(np.allclose(cabinet_update.target_pose_world[:2, 3],
                                    np.array(object_xy)))
        self.assertGreater(np.linalg.norm(np.array(object_xy) - source), 1.0)
        # 成员与柜体走同一 D：相对位姿保持。
        delta = rigid_delta(scene.poses[CABINET], cabinet_update.target_pose_world)
        member_update = next(u for u in plan.entity_pose_updates if u.entity.object_name == BOX)
        expected = transform_group_poses({BOX: scene.poses[BOX]}, delta)[BOX]
        self.assertTrue(np.allclose(member_update.target_pose_world, expected))
        self.assertIn("robot_yaw_rad", room)
        self.assertEqual(scene.domain_reads, 2)

    def test_room_request_cannot_override_room_name(self):
        """请求不能覆盖房间名或 clearance。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛错。
        失败行为:
          · 未抛错时断言失败。
        """
        with self.assertRaises(UnsupportedInitializationStrategy):
            build_initialization_request({
                "strategy_id": "random_room_task_poses", "random_seed": 1,
                "parameters": {"room_instance": "kitchen_0"},
            })

    def test_room_request_requires_seed(self):
        """房间策略缺种子在加载阶段失败。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛错。
        失败行为:
          · 未抛错时断言失败。
        """
        with self.assertRaises(UnsupportedInitializationStrategy):
            build_initialization_request({"strategy_id": "random_room_task_poses"})

    def test_room_samples_reach_reproducible_plan(self):
        """同种子产生相同计划，写场景前不消耗其它随机源。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言两次计划一致。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = self._scene()
        manifest = make_manifest("random_room_task_poses", {
            "room_instance": "living_room_0",
            "object_room_clearance_m": 0.65,
            "robot_room_clearance_m": 0.45,
            "min_source_distance_m": 1.0,
            "min_pair_distance_m": 1.2,
        })
        initializer = CloseDrawerInitializer(manifest)
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        request = InitializationRequest(strategy_id="random_room_task_poses",
                                        parameters={}, random_seed=0)
        first = initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(0))
        second = initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(0))
        self.assertEqual(dict(first.sampled_offsets), dict(second.sampled_offsets))

    def test_old_strategy_does_not_read_floor_map(self):
        """旧策略不调用房间候选接口。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言候选域为空且计数为零。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = self._scene()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        self.assertEqual(baseline.sampling_domains, {})
        self.assertEqual(scene.domain_reads, 0)

    def test_old_strategy_runs_without_map_capability(self):
        """旧假运行时没有地图能力时旧策略照常运行。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言基线采集与计划都不碰地图接口。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()

        def unavailable(*args, **kwargs):
            """模拟后端没有地图能力。

            输入:
              · 任意参数。
            输出:
              · 不返回。
            失败行为:
              · 总是抛 ``AssertionError``。
            """
            raise AssertionError("floor map must not be queried by legacy strategies")

        scene.read_floor_placement_candidates = unavailable
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        plan = initializer.plan_initial_state_updates(
            baseline, explicit_request(object_xy=(-0.05, 0.0, 0.0)), np.random.default_rng(0))
        self.assertTrue(plan.entity_pose_updates)

    def test_room_archive_carries_sampling_source(self):
        """归档记录房间、分辨率、候选数与选中点。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言关键字段齐全且可序列化。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = self._scene()
        manifest = make_manifest("random_room_task_poses", {
            "room_instance": "living_room_0",
            "object_room_clearance_m": 0.65,
            "robot_room_clearance_m": 0.45,
            "min_source_distance_m": 1.0,
            "min_pair_distance_m": 1.2,
        })
        initializer = CloseDrawerInitializer(manifest)
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        request = InitializationRequest(strategy_id="random_room_task_poses",
                                        parameters={}, random_seed=617)
        plan = initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(617))
        for update in plan.entity_pose_updates:
            scene.set_entity_pose_world(update)
        robot = FakeRobot(scene)
        report = execute_initial_state_plan(
            scene, robot, request, plan, initializer, bindings, baseline,
            {"left": 1.0, "right": 1.0},
        )
        archive = _initialization_archive(report, plan, baseline, request)
        json.dumps(archive)
        sampling = archive["sampling"]
        self.assertEqual(sampling["room_instance"], "living_room_0")
        self.assertEqual(sampling["object_room_clearance_m"], 0.65)
        self.assertEqual(sampling["object_grid_resolution_m"], 0.1)
        self.assertIn("object_map_source", sampling)
        self.assertIn("object_candidates_after", sampling)
        self.assertIn("object_index", sampling)
        self.assertTrue(sampling["object_xy_world"])


