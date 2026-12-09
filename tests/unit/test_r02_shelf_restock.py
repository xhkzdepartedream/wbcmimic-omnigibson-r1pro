"""``wbog.tasks.r02_shelf_restock`` 的离线单元测试（零仿真依赖）。"""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from wbog.evaluation.collision_assessment import resolve_active_gripper_parts
from wbog.tasks import r02_shelf_restock as r02
from wbog.tasks import task_registry


class R02ShelfRestockOfflineTests(unittest.TestCase):
    """覆盖 R02 套件构造、随机采样、全脚印验收逻辑、dry-run CLI 与任务注册。"""

    def test_suite_deterministic_and_covers_all_groups(self):
        suite = r02.build_r02_perturbation_suite(seed=0)
        self.assertEqual(len(suite), 10)
        groups = [item.group for item in suite]
        self.assertEqual(groups.count("pick_only"), 3)
        self.assertEqual(groups.count("base_only"), 3)
        self.assertEqual(groups.count("place_only"), 2)
        self.assertEqual(groups.count("combo"), 2)
        self.assertEqual(suite, r02.build_r02_perturbation_suite(seed=0))

    def test_grasp_settle_keyframes_symmetric_and_ordered(self):
        """居中抓取-高位过沿-轻柔落槽曲线：纯竖直、步号递增、落在窗口内、端点归零后下沉。"""
        frames = r02.R02_GRASP_SETTLE_KEYFRAMES
        self.assertEqual([step for step, _ in frames], [0, 250, 665, 800, 1660, 1940])
        for step, delta in frames:
            self.assertEqual(tuple(delta[:2]), (0.0, 0.0))  # 纯竖直，不引入横向漂移
            self.assertGreaterEqual(step, 0)
            self.assertLess(step, r02.DEFAULT_END_FRAME - r02.DEFAULT_START_FRAME)
        dz = {step: delta[2] for step, delta in frames}
        self.assertEqual(dz[0], 0.0)          # 与 states[0] 零跳变
        self.assertEqual(dz[250], -0.09)      # 接触主箱前下沉 9 cm
        self.assertEqual(dz[665], -0.09)      # 夹持箱壁正中
        self.assertEqual(dz[800], 0.0)        # 缓升回人类搬运高度
        self.assertEqual(dz[1660], 0.0)       # 过道与越沿全程高位
        self.assertEqual(dz[1940], -0.08)     # 入槽同时下放 8 cm
        self.assertEqual(r02._keyframe_summary()[1], [250.0, 0.0, 0.0, -0.09])

    def test_arm_drive_uses_gentle_loaded_scales(self):
        """双臂驱动保持温和带载档 2.0/2.0/1.5，避免过刚把左右手微差灌进箱体。"""
        self.assertEqual(
            (r02.ARM_STIFFNESS_SCALE, r02.ARM_DAMPING_SCALE, r02.ARM_MAX_FORCE_SCALE),
            (2.0, 2.0, 1.5))
        self.assertEqual(len(r02.ARM_DRIVE_JOINTS), 14)
        self.assertIn("left_arm_joint1", r02.ARM_DRIVE_JOINTS)
        self.assertIn("right_arm_joint7", r02.ARM_DRIVE_JOINTS)

    def test_dry_run_suite_and_random_mode(self):
        res_suite = r02.run_suite(
            r02.build_r02_perturbation_suite(0),
            out_dir="/tmp/r02_dry_test",
            dry_run=True,
            mode="suite",
        )
        self.assertTrue(res_suite["dry_run"])
        self.assertEqual(len(res_suite["tracks"]), 10)
        self.assertEqual(res_suite["window"], [312, 2500])

        res_rand = r02.run_suite(
            [], out_dir="/tmp/r02_dry_rand", dry_run=True, mode="random", count=5, seed=7)
        self.assertTrue(res_rand["dry_run"])
        self.assertEqual(len(res_rand["samples"]), 5)

    def test_evaluate_r02_placement_passes_phase2g_evidence_and_rejects_overhang(self):
        rack_aabb = (np.array([5.20, 6.33, 0.71]), np.array([10.0, 7.20, 0.78]))
        slot_aabb = (np.array([8.116, 6.360, 0.780]), np.array([8.683, 7.080, 0.784]))
        init_n = {
            r02.NEIGHBOR_LEFT_NAME: [7.899, 6.867],
            r02.NEIGHBOR_RIGHT_NAME: [8.899, 6.867],
        }
        good_n = {
            r02.NEIGHBOR_LEFT_NAME: {"pos": [7.84, 6.867, 0.916], "tilt_deg": 0.01},
            r02.NEIGHBOR_RIGHT_NAME: {"pos": [8.92, 6.867, 0.916], "tilt_deg": 0.01},
        }
        # 复现 Phase 2G 实测全绿数值
        verdict_ok = r02.evaluate_r02_placement(
            carton_pos=[8.470, 6.633, 0.916],
            carton_quat_xyzw=[0.0, 0.0, 0.0, 1.0],
            carton_aabb=(np.array([8.196, 6.363, 0.780]), np.array([8.743, 6.903, 1.145])),
            rack_aabb=rack_aabb,
            slot_aabb=slot_aabb,
            post_settle_pos=[8.470, 6.633, 0.916],
            post_settle_quat_xyzw=[0.0, 0.0, 0.0, 1.0],
            neighbor_end=good_n,
            initial_neighbor_xy=init_n,
            base_max_tilt_deg=9.14,
            failure=None,
            initial_state_legal=True,
        )
        self.assertTrue(verdict_ok["passed"])
        self.assertTrue(verdict_ok["full_footprint_on_shelf"])
        self.assertAlmostEqual(verdict_ok["footprint_inside_frac"], 1.0)

        # 浅放悬空 36%（类似 Phase 2F）必须判失败
        verdict_bad = r02.evaluate_r02_placement(
            carton_pos=[8.441, 6.393, 0.915],
            carton_quat_xyzw=[0.0, 0.0, 0.0, 1.0],
            carton_aabb=(np.array([8.22, 6.175, 0.780]), np.array([8.66, 6.611, 1.144])),
            rack_aabb=rack_aabb,
            slot_aabb=slot_aabb,
            post_settle_pos=[8.441, 6.393, 0.915],
            post_settle_quat_xyzw=[0.0, 0.0, 0.0, 1.0],
            neighbor_end=good_n,
            initial_neighbor_xy=init_n,
            base_max_tilt_deg=12.0,
            failure=None,
            initial_state_legal=True,
        )
        self.assertFalse(verdict_bad["passed"])
        self.assertLess(verdict_bad["footprint_inside_frac"], 0.70)

    def test_resolve_r02_camera_specs_none_and_follow(self):
        # ``none`` 必须真的不开相机：返回空列表，否则批量物理跑会被渲染拖到超时。
        self.assertEqual(r02.resolve_r02_camera_specs("none"), [])
        self.assertEqual(r02.resolve_r02_camera_specs("NONE"), [])
        specs = r02.resolve_r02_camera_specs("base")
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0]["name"], "r1pro_base_follow")
        self.assertEqual(specs[0]["sensor_type"], "VisionSensor")
        with self.assertRaises(ValueError):
            r02.resolve_r02_camera_specs("no-such-view")

    def test_assess_entry_defaults_stage1_tolerance_for_physical_bimanual(self):
        seen: list[list[str]] = []

        def fake_assess(run_dir, argv):
            seen.append(list(argv))
            return "outcome"

        with mock.patch("wbog.evaluation.collision_assessment.assess_with_overrides",
                        fake_assess):
            self.assertEqual(
                task_registry._r02_shelf_restock_assess_entry("/tmp/run", ["--visibility"]),
                "outcome")
            task_registry._r02_shelf_restock_assess_entry(
                "/tmp/run", ["--stage1-obj-disp-tol", "0.05"])
        self.assertIn("--stage1-obj-disp-tol", seen[0])
        self.assertEqual(seen[0][seen[0].index("--stage1-obj-disp-tol") + 1], "0.15")
        self.assertIn("--active-arm", seen[0])
        self.assertEqual(seen[0][seen[0].index("--active-arm") + 1], "both")
        # 调用方显式给值时不覆盖。
        self.assertEqual(seen[1][seen[1].index("--stage1-obj-disp-tol") + 1], "0.05")
        self.assertEqual(seen[1].count("--stage1-obj-disp-tol"), 1)

    def test_task_registry_and_bimanual_assess_gripper_parts(self):
        self.assertIn("r02_shelf_restock", task_registry.registered_run_tasks())
        self.assertIn("r02_shelf_restock", task_registry.registered_assess_tasks())
        self.assertEqual(
            resolve_active_gripper_parts("/nonexistent", "both"),
            ("left_gripper", "right_gripper"),
        )
        self.assertEqual(
            r02.main(["--out", "/tmp/r02_cli_dry", "--all", "--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
