"""YAML 速度 QP 配置加载、多机位解析、左右手阶段检测与双端 Hermite 偏移的离线单测。

全部用例在无 OmniGibson / OSQP / DAQP 的本机纯 NumPy + PyYAML 环境下即可运行，
用于守卫参数覆盖优先级、白名单防拼错以及移动 PnP 扩展口的向后兼容性。
"""
from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.pipeline import run_task
from wbog.core.control.qp_config import (
    SolverConfig,
    WholeBodyQpConfig,
    apply_qp_overrides,
    resolve_qp_preset,
)
from wbog.core.geometry.end_effector_targets import build_delta_profile
from wbog.data.config.qp_config_loader import (
    build_qp_bundle,
    build_qp_config,
    load_qp_config_yaml,
    qp_bundle_snapshot,
    resolve_qp_config_bundle,
)
from wbog.runtime.sim import camera_specs as cameras
from wbog.runtime.sim.trajectory_source import detect_phase_steps

REPO_ROOT = Path(__file__).resolve().parents[2]


class QpConfigYamlLoaderTests(unittest.TestCase):
    """覆盖 apply_qp_overrides、YAML 加载与优先级合并。"""

    def test_apply_qp_overrides_merges_fields_and_solver_nested_mapping(self):
        """白名单覆盖只改声明字段，支持嵌套 solver 浅合并且不原地修改原对象。"""
        base = resolve_qp_preset("pink_t11")
        updated = apply_qp_overrides(
            base,
            {"cap_joint_revolute": 1.2, "solver": {"max_iter": 50000}},
        )
        self.assertEqual(base.cap_joint_revolute, 0.30)
        self.assertEqual(updated.cap_joint_revolute, 1.2)
        self.assertEqual(updated.solver.backend, "daqp")
        self.assertEqual(updated.solver.max_iter, 50000)

    def test_apply_qp_overrides_rejects_unknown_keys(self):
        """拼错顶层或 solver 字段名时立刻抛 ValueError，避免静默失效。"""
        base = WholeBodyQpConfig()
        with self.assertRaisesRegex(ValueError, "Unknown WholeBodyQpConfig"):
            apply_qp_overrides(base, {"cap_joint_revolte": 1.2})
        with self.assertRaisesRegex(ValueError, "Unknown SolverConfig"):
            apply_qp_overrides(base, {"solver": {"backnd": "daqp"}})

    def test_repo_pink_t11_capj12_yaml_loads_cleanly(self):
        """仓库示例 configs/control/pink_t11_capj12.yaml 可直接加载并匹配预期字段。"""
        yaml_path = REPO_ROOT / "configs" / "control" / "pink_t11_capj12.yaml"
        bundle = load_qp_config_yaml(yaml_path)
        self.assertEqual(bundle.preset, "pink_t11")
        self.assertEqual(bundle.frozen, ())
        self.assertEqual(bundle.config.cap_base_linear, 0.35)
        self.assertEqual(bundle.config.cap_joint_revolute, 1.2)
        self.assertEqual(bundle.config.solver.backend, "daqp")
        snapshot = qp_bundle_snapshot(bundle)
        self.assertEqual(snapshot["cap_joint_revolute"], 1.2)
        self.assertEqual(snapshot["preset"], "pink_t11")
        self.assertEqual(snapshot["frozen"], [])

    def test_priority_order_default_preset_yaml_cli(self):
        """优先级严格满足：默认 < preset < YAML < 显式 CLI 覆盖。"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom.yaml"
            path.write_text(
                "preset: pink_t11\n"
                "frozen: [6]\n"
                "overrides:\n"
                "  cap_base_linear: 0.35\n"
                "  cap_joint_revolute: 1.2\n"
                "  yaw_extra_weight: 5.0\n",
                encoding="utf-8",
            )
            bundle = resolve_qp_config_bundle(
                qp_config_path=path,
                cli_overrides={"cap_joint_revolute": 1.5},
            )
            self.assertEqual(bundle.config.cap_base_linear, 0.35)
            self.assertEqual(bundle.config.cap_joint_revolute, 1.5)
            self.assertEqual(bundle.config.yaw_extra_weight, 5.0)
            self.assertEqual(bundle.frozen, (6,))

            # 经 controller.build_qp_bundle 入口也保持同样优先级并透传 frozen。
            ctrl_bundle = build_qp_bundle(
                qp_config_path=str(path),
                cap_base_linear=0.40,
            )
            self.assertEqual(ctrl_bundle.config.cap_base_linear, 0.40)
            self.assertEqual(ctrl_bundle.config.cap_joint_revolute, 1.2)
            self.assertEqual(ctrl_bundle.frozen, (6,))

    def test_yaml_rejects_duplicate_and_invalid_frozen(self):
        """顶层与 overrides 重复定义同键、或 frozen 列号越界时抛 ValueError。"""
        with tempfile.TemporaryDirectory() as directory:
            dup = Path(directory) / "dup.yaml"
            dup.write_text("cap_base_linear: 0.2\noverrides:\n  cap_base_linear: 0.3\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_qp_config_yaml(dup)

            bad_frozen = Path(directory) / "bad_frozen.yaml"
            bad_frozen.write_text("preset: pink_t11\nfrozen: [25]\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "out of range"):
                load_qp_config_yaml(bad_frozen)

    def test_build_qp_config_legacy_defaults_unchanged(self):
        """不传 YAML 与预设时，build_qp_config 仍与历史 PnP 等价默认逐字段一致。"""
        cfg = build_qp_config()
        expected = apply_qp_overrides(
            WholeBodyQpConfig(),
            {"cap_base_linear": 0.35, "base_weight_cap": 1000.0, "manipulability_weight": 1.0},
        )
        self.assertEqual(asdict(cfg), asdict(expected))
        self.assertEqual(cfg.solver, SolverConfig())


class MobilePnpHooksAndCameraTests(unittest.TestCase):
    """覆盖多机位 YAML 路由、左右手阶段检测、双端 Hermite 与 run_task 透传。"""

    def test_resolve_pnp_camera_supports_center_alias_and_custom_key(self):
        """任务 YAML 支持 base/center/world 简写以及自定义机位键名。"""
        task_yaml = str(REPO_ROOT / "configs" / "tasks" / "pnp_lunchbox_v1.yaml")
        spec_center, key_center, mode_center = cameras.resolve_camera_from_task_config(task_yaml, "center")
        self.assertEqual(key_center, "center_follow_camera")
        self.assertEqual(mode_center, "mount")
        self.assertEqual(spec_center["name"], "pnp_center_follow")
        self.assertEqual(spec_center["position"], [-0.4, 0.0, 2.0])

        spec_world, key_world, mode_world = cameras.resolve_camera_from_task_config(task_yaml, "world")
        self.assertEqual(key_world, "review_camera")
        self.assertEqual(mode_world, "world")
        self.assertEqual(spec_world["pose_frame"], "world")

        with self.assertRaisesRegex(ValueError, "可用机位"):
            cameras.resolve_camera_from_task_config(task_yaml, "nonexistent_cam")

    def test_detect_phase_steps_supports_left_and_right_arms(self):
        """active_arm='left' 从列 0 检测闭爪与释放，默认仍查右手列 1。"""
        gripper = np.ones((10, 2), dtype=np.float64)
        gripper[2:7, 0] = 0.0  # 左手闭合，右手保持张开
        held = np.zeros(10, dtype=bool)
        held[4:7] = True
        self.assertEqual(detect_phase_steps(gripper, held, active_arm="left"), (2, 4, 7))
        with self.assertRaisesRegex(ValueError, "右手闭爪"):
            detect_phase_steps(gripper, held)

    def test_build_delta_profile_dual_end_hermite_and_backward_compat(self):
        """place_delta=None 与单端回零等价；传入终点偏移时搬运段平滑过渡并保持到末帧。"""
        src = np.eye(4)
        src[:3, 3] = [4.0, -1.8, 0.93]
        cand = np.eye(4)
        cand[:3, 3] = [4.0, -1.68, 0.93]  # Δ_pick = [0, +0.12, 0]
        place_delta = np.array([0.0, -0.18, 0.0])

        single, _ = build_delta_profile(src, cand, grasp_step=2, release_step=6, count=10)
        np.testing.assert_allclose(single[:3, :3, 3], np.tile([0.0, 0.12, 0.0], (3, 1)))
        np.testing.assert_allclose(single[6:, :3, 3], np.zeros((4, 3)))

        dual, delta = build_delta_profile(
            src, cand, grasp_step=2, release_step=6, count=10, place_delta=place_delta)
        np.testing.assert_allclose(delta[:3, 3], [0.0, 0.12, 0.0])
        np.testing.assert_allclose(dual[:3, :3, 3], np.tile([0.0, 0.12, 0.0], (3, 1)))
        # 中点 t=0.5 时 Hermite 权重为 0.5：0.5*0.12 + 0.5*(-0.18) = -0.03
        np.testing.assert_allclose(dual[4, :3, 3], [0.0, -0.03, 0.0])
        np.testing.assert_allclose(dual[6:, :3, 3], np.tile([0.0, -0.18, 0.0], (4, 1)))

    def test_run_task_forwards_qp_config_only_when_provided(self):
        """run_task 缺省不传 --qp-config，显式传入时原样透传给下游任务入口。"""
        args_default = run_task.build_parser().parse_args([])
        self.assertIsNone(args_default.qp_config)
        self.assertNotIn("--qp-config", run_task.build_task_arguments(args_default))

        recorded = {}

        def fake_entry(argv):
            recorded["argv"] = list(argv)
            return 0

        with patch.object(run_task, "task_run_entry", return_value=fake_entry):
            code = run_task.main([
                "--task", "pnp_lunchbox",
                "--qp-config", "configs/control/pink_t11_capj12.yaml",
                "--camera", "center",
            ])
        self.assertEqual(code, 0)
        self.assertIn("--qp-config", recorded["argv"])
        self.assertEqual(
            recorded["argv"][recorded["argv"].index("--qp-config") + 1],
            "configs/control/pink_t11_capj12.yaml",
        )
        self.assertEqual(
            recorded["argv"][recorded["argv"].index("--camera") + 1],
            "center",
        )

    def test_repo_pink_t11_upright_yaml_and_chest_pitch_posture_summary(self):
        """pink_t11_upright.yaml 可加载且 write_posture_artifacts 落盘 chest_pitch_deg 统计。"""
        import json
        from wbog.runtime.sim.trajectory_stepper import write_posture_artifacts

        yaml_path = REPO_ROOT / "configs" / "control" / "pink_t11_upright.yaml"
        bundle = load_qp_config_yaml(yaml_path)
        self.assertEqual(bundle.preset, "pink_t11")
        self.assertEqual(bundle.config.cap_joint_revolute, 1.2)
        self.assertEqual(bundle.config.trunk_posture_cost, 0.03)
        self.assertAlmostEqual(bundle.config.chest_pitch_min_rad, -0.035)
        self.assertAlmostEqual(bundle.config.chest_pitch_max_rad, 0.35)
        self.assertAlmostEqual(bundle.config.chest_pitch_gain, 0.5)

        q21 = np.zeros((3, 21), dtype=np.float64)
        q21[0, 3:6] = [0.45, -0.40, -0.08]
        q21[1, 3:6] = [0.20, -0.30, 0.10]
        q21[2, 3:6] = [0.50, -0.20, -0.10]
        base = np.repeat(np.eye(4)[None], 3, axis=0)
        with tempfile.TemporaryDirectory() as directory:
            write_posture_artifacts(directory, q21, base, [0, 1, 2])
            summary = json.loads((Path(directory) / "posture.json").read_text(encoding="utf-8"))
            self.assertIn("chest_pitch_deg", summary)
            self.assertEqual(summary["chest_pitch_deg"]["min_step"], 1)
            self.assertEqual(summary["chest_pitch_deg"]["max_step"], 2)
            self.assertAlmostEqual(summary["chest_pitch_deg"]["min"], np.degrees(-0.20), places=5)
            self.assertAlmostEqual(summary["chest_pitch_deg"]["max"], np.degrees(0.40), places=5)

    def test_repo_pink_t11_turn_yaml_loads_all_eight_overrides(self):
        """pink_t11_turn.yaml 可经 resolve_qp_config_bundle 加载且 8 项覆盖全部生效。"""
        yaml_path = REPO_ROOT / "configs" / "control" / "pink_t11_turn.yaml"
        bundle = resolve_qp_config_bundle(qp_config_path=yaml_path)
        self.assertEqual(bundle.preset, "pink_t11")
        self.assertEqual(bundle.frozen, ())
        cfg = bundle.config
        self.assertAlmostEqual(cfg.cap_base_linear, 0.35)
        self.assertAlmostEqual(cfg.cap_joint_revolute, 1.2)
        self.assertAlmostEqual(cfg.trunk_posture_cost, 0.03)
        self.assertAlmostEqual(cfg.chest_pitch_min_rad, -0.035)
        self.assertAlmostEqual(cfg.chest_pitch_max_rad, 1.45)
        self.assertAlmostEqual(cfg.cap_base_yaw, 0.8)
        self.assertAlmostEqual(cfg.yaw_extra_weight, 0.2)
        self.assertEqual(set(bundle.overrides), {
            "cap_base_linear", "cap_joint_revolute", "trunk_posture_cost",
            "chest_pitch_min_rad", "chest_pitch_max_rad",
            "cap_base_yaw", "yaw_extra_weight", "base_weight_cap",
        })

        # 大转向配置不得回写原 upright 配置。
        upright = resolve_qp_config_bundle(
            qp_config_path=REPO_ROOT / "configs" / "control" / "pink_t11_upright.yaml")
        self.assertAlmostEqual(upright.config.chest_pitch_max_rad, 0.35)
        self.assertAlmostEqual(upright.config.cap_base_yaw, 0.20)
        self.assertAlmostEqual(upright.config.yaw_extra_weight, 200.0)

    def test_repo_pink_t11_carry_yaml_matches_turn_with_r02_overrides(self):
        """carry YAML 与 turn YAML 叠加 R02 覆盖后逐字段一致。"""
        carry = load_qp_config_yaml(
            REPO_ROOT / "configs" / "control" / "pink_t11_carry.yaml")
        turn = resolve_qp_config_bundle(
            qp_config_path=REPO_ROOT / "configs" / "control" / "pink_t11_turn.yaml",
            cli_overrides={"base_weight_cap": 10.0, "chest_pitch_max_rad": 0.45})
        self.assertEqual(carry.config, turn.config)
        self.assertEqual(carry.frozen, turn.frozen)
        self.assertEqual(carry.overrides, turn.overrides)


if __name__ == "__main__":
    unittest.main()
