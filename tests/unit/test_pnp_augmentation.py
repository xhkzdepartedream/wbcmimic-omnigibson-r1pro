"""PnP 阶段等待与 PnP QP 配置的纯逻辑测试。

用假运行时和注入的 QP/动作映射验证：首路点与释放前路点各最多等待 wait_steps 步，
等待步记录源帧索引，wait_steps=0 时恢复逐帧推进；不启动 OmniGibson。
"""
import json
import tempfile
import unittest
from dataclasses import replace

import numpy as np

import wbog.runtime.sim.trajectory_stepper as flow
from wbog.runtime.sim.trajectory_source import DecodedSourcePath
from wbog.runtime.sim.trajectory_stepper import ExecutionConfig
from wbog.tasks.pnp_lunchbox.controller import QpRequest, run_controller_trajectory


class _Object:
    """最小物体替身：固定世界位姿。"""

    def __init__(self, name, position):
        self.name = name
        self._position = np.asarray(position, dtype=float)
        self._orientation = np.array([0., 0., 0., 1.])

    def get_position(self):
        return self._position.copy()

    def get_orientation(self):
        return self._orientation.copy()


class _Scene:
    """最小场景：一个机器人、被抓物和盒。"""

    def __init__(self, robot, objects):
        self.robots = [robot]
        self.objects = objects


class _Env:
    """最小环境容器。"""

    def __init__(self, scene):
        self.scene = scene


class _Robot:
    """最小机器人：无抓取，只暴露流程会读的字段。"""

    _ag_obj_in_hand = {}


class _Runtime:
    """最小运行时：读数固定，动作空转，便于精确计算等待步数。"""

    trunk_idx = [0, 1, 2, 3]
    arm_idx = {"left": list(range(4, 11)), "right": list(range(11, 18))}
    finger_idx = {"left": [18], "right": [19]}
    kinematic_model = None
    controller_contract = {}

    def read(self):
        return {
            "T_world_base": np.eye(4),
            "eef": {"left": np.eye(4), "right": np.eye(4)},
            "q": np.zeros(20),
        }

    def q21(self, reading):
        return np.zeros(21)

    def act(self, action):
        return False, False

    def relative_eef(self, arm):
        return np.eye(4)


def _source(count=7, release_step=5):
    """构造一条右手目标始终偏离实测 1 m 的源路径。"""
    targets = np.repeat(np.eye(4)[None, None], count, axis=0).repeat(2, axis=1)
    targets[:, 1, 0, 3] = 1.0
    return DecodedSourcePath(
        actions=np.zeros((count, 23)),
        targets=targets,
        targets_before=targets.copy(),
        targets_after=targets.copy(),
        measured_eef=np.repeat(np.eye(4)[None, None], count, axis=0).repeat(2, axis=1),
        object_pose=np.repeat(np.eye(4)[None], count, axis=0),
        box_pose=np.repeat(np.eye(4)[None], count, axis=0),
        base_pose=np.repeat(np.eye(4)[None], count, axis=0),
        gripper=np.ones((count, 2)),
        grasp_step=2,
        release_step=release_step,
        close_start=2, release_start=5,
    )


class PnpPhaseWaitTests(unittest.TestCase):
    """等待步数、源帧索引与 QP 配置的纯逻辑约束。"""

    def setUp(self):
        self.original_solve = flow.solve_whole_body_velocity
        self.original_map = flow.map_body_velocity_to_environment_action
        flow.solve_whole_body_velocity = lambda *args, **kwargs: {
            "status": "SOLVED", "u": np.zeros(21)}
        flow.map_body_velocity_to_environment_action = lambda *args, **kwargs: np.zeros(23)

    def tearDown(self):
        flow.solve_whole_body_velocity = self.original_solve
        flow.map_body_velocity_to_environment_action = self.original_map

    def _run(self, wait_steps, start_index=0, manipulability_weight=None, qp_backend=None,
             qp_preset=None, cameras=None, save_all_frames=False):
        sand = _Object("club_sandwich_209", (0., 0., 0.))
        box = _Object("packing_box_210", (1., 0., 0.))
        env = _Env(_Scene(_Robot(), [sand, box]))
        source = _source()
        execution_config = ExecutionConfig(
            wait_steps=wait_steps, start_index=start_index,
            save_all_frames=save_all_frames)
        qp_request = QpRequest(cap_base_linear=0.35, base_weight=0.01,
                               manipulability_weight=manipulability_weight,
                               backend=qp_backend, preset=qp_preset)
        execution_config = replace(execution_config, qp_bundle=qp_request.bundle(
            execution_config.control_dt))
        with tempfile.TemporaryDirectory() as run_dir:
            record = run_controller_trajectory(
                env, _Runtime(), source, source.targets, run_dir,
                "club_sandwich_209", "packing_box_210", cameras=cameras,
                execution_config=execution_config)
            with np.load(f"{run_dir}/trajectory.npz") as data:
                source_index = data["source_index"]
            with open(f"{run_dir}/posture.json", encoding="utf-8") as handle:
                posture = json.load(handle)
        return record, source_index, posture

    def test_first_and_pre_release_waits(self):
        """首路点与释放前路点各等 3 步；等待步 recorded source_index 保持所等源帧。"""
        record, source_index, _ = self._run(wait_steps=3)
        self.assertEqual(record["first_wait"]["executed_steps"], 3)
        self.assertFalse(record["first_wait"]["converged"])
        self.assertEqual(record["pre_release_wait"]["executed_steps"], 3)
        self.assertFalse(record["pre_release_wait"]["converged"])
        self.assertEqual(record["executed_actions"], 11)
        self.assertEqual(source_index.tolist(), [0, 0, 0, 1, 2, 3, 4, 4, 4, 5, 6])
        self.assertEqual(record["qp_config"]["cap_base_linear"], 0.35)
        self.assertEqual(record["qp_config"]["y_weight"], 0.01)

    def test_start_index_begins_at_close_start(self):
        """候选运行从 close_start 开始：等待与循环都不再触及 0..close_start-1。"""
        record, source_index, _ = self._run(wait_steps=3, start_index=2)
        self.assertEqual(record["start_index"], 2)
        self.assertEqual(record["first_wait"]["source_index"], 2)
        self.assertEqual(record["first_wait"]["executed_steps"], 3)
        self.assertEqual(source_index.tolist(), [2, 2, 2, 3, 4, 4, 4, 5, 6])
        self.assertTrue(all(i >= 2 for i in source_index.tolist()))

    def test_frames_submitted_once_per_step_and_elapsed_recorded(self):
        """每步最多提交一帧，且 record 暴露单轨控制执行墙钟秒数。"""
        submitted: list[int] = []
        original_async = flow.save_camera_frames_async

        def fake_async(run_dir, step, cameras, writer):
            submitted.append(step)
            return []

        flow.save_camera_frames_async = fake_async
        try:
            record, _, _ = self._run(
                wait_steps=0, cameras={"cam": object()}, save_all_frames=True)
        finally:
            flow.save_camera_frames_async = original_async
        self.assertEqual(submitted, list(range(record["executed_actions"])))
        self.assertIsInstance(record["elapsed_s"], float)
        self.assertGreaterEqual(record["elapsed_s"], 0.0)


    def test_posture_artifacts_written(self):
        """每次运行写出 posture.json/npz：腰部 4 轴与左右臂各 7 轴，步数等于执行步。"""
        record, _, posture = self._run(wait_steps=3)
        self.assertEqual(posture["steps"], record["executed_actions"])
        self.assertEqual(len(posture["joint_names"]), 21)
        self.assertEqual(posture["groups"]["waist"]["indices"], [3, 4, 5, 6])
        self.assertEqual(len(posture["groups"]["waist"]["joints"]), 4)
        self.assertEqual(len(posture["groups"]["arm_left"]["joints"]), 7)
        self.assertEqual(len(posture["groups"]["arm_right"]["joints"]), 7)
        self.assertIn("tilt_max_deg", posture["base"])
        self.assertIsNone(record["qp_config"]["waist_weight"])
        self.assertEqual(record["qp_config"]["base_weight_cap"], 1000.0)

    def test_qp_config_self_describing(self):
        """qp_config 记录全部生效求解参数：config 全字段 + 后端常量 + 实际 cap。"""
        record, _, _ = self._run(wait_steps=3)
        qp = record["qp_config"]
        expected = {
            "dt", "y_weight", "slack_weight_cap", "yaw_extra_weight", "gain_near",
            "gain_far", "gain_split_et", "angular_scale", "base_face_gain", "ps", "pi",
            "slack_bound", "max_solver_calls", "cap_base_linear", "cap_base_yaw",
            "cap_joint_revolute", "cap_joint_prismatic", "lock_base", "track_left",
            "track_right", "base_weight_cap", "waist_weight", "control_dt",
            "approach_replay", "solver", "manipulability_weight",
        }
        self.assertTrue(expected <= set(qp), expected - set(qp))
        self.assertEqual(qp["slack_weight_cap"], 1000.0)
        self.assertEqual(qp["solver"]["max_iter"], 200000)
        self.assertEqual(qp["solver"]["eps_abs"], 1e-8)
        self.assertEqual(qp["solver"]["eps_rel"], 1e-8)
        self.assertEqual(qp["solver"]["backend"], "osqp")
        self.assertEqual(qp["manipulability_weight"], 1.0)

    def test_manipulability_weight_reaches_recorded_config(self):
        """显式传入的 manipulability_weight 原样落盘到 qp_config。"""
        record, _, _ = self._run(wait_steps=3, manipulability_weight=0.0)
        self.assertEqual(record["qp_config"]["manipulability_weight"], 0.0)

    def test_qp_backend_defaults_to_osqp_and_records_override(self):
        """默认后端仍为 osqp；显式传 qp_backend 时 qp_config.solver.backend 准确落盘。"""
        default, _, _ = self._run(wait_steps=3)
        self.assertEqual(default["qp_config"]["solver"]["backend"], "osqp")
        # 桩化 solve 不关心后端名，只要名字被原样记录即可（真实后端由 QP 层单测覆盖）。
        override, _, _ = self._run(wait_steps=3, qp_backend="daqp")
        self.assertEqual(override["qp_config"]["solver"]["backend"], "daqp")

    def test_qp_preset_reaches_recorded_config(self):
        """显式预设原样落盘：记录预设名与预设生效值，显式覆盖项仍压过预设。

        输入: ``qp_preset="pink_t11"`` 与已显式给出的 cap/base_weight。
        输出: ``qp_config`` 含 preset 名、daqp 后端与预设策略值，显式 cap 生效。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        record, _, _ = self._run(wait_steps=3, qp_preset="pink_t11")
        qp = record["qp_config"]
        self.assertEqual(qp["preset"], "pink_t11")
        self.assertEqual(qp["solver"]["backend"], "daqp")
        self.assertEqual(qp["trunk_yaw_weight"], 0.015)
        self.assertEqual(qp["arm_proximal_weight"], 0.08)
        self.assertEqual(qp["arm_wrist_weight"], 0.002)
        self.assertEqual(qp["limit_recovery"], "inward")
        self.assertEqual(qp["elbow_min_bend_rad"], 0.10)
        self.assertEqual(qp["trunk_posture_cost"], 0.003)
        self.assertEqual(qp["arm_posture_cost"], 0.001)
        self.assertEqual(qp["manipulability_weight"], 0.0)
        self.assertEqual(qp["cap_base_linear"], 0.35)

    def test_posture_json_splits_arm_into_proximal_and_wrist(self):
        """``posture.json`` 增记大臂/手腕细分与手腕占比，原有分组保持不变。

        输入: 一次默认配置运行（关节角全零，故峰峰值全为 0）。
        输出: 四组细分索引正确、手腕占比为 0.0，且整臂分组仍是 7 轴。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        _, _, posture = self._run(wait_steps=3)
        groups = posture["groups"]
        self.assertEqual(groups["arm_left_proximal"]["indices"], [7, 8, 9, 10])
        self.assertEqual(groups["arm_left_wrist"]["indices"], [11, 12, 13])
        self.assertEqual(groups["arm_right_proximal"]["indices"], [14, 15, 16, 17])
        self.assertEqual(groups["arm_right_wrist"]["indices"], [18, 19, 20])
        self.assertEqual(groups["arm_left"]["indices"], list(range(7, 14)))
        self.assertEqual(groups["arm_right"]["indices"], list(range(14, 21)))
        self.assertEqual(posture["wrist_share"], {"left": 0.0, "right": 0.0})

    def test_peak_to_peak_sums_per_column_instead_of_global_range(self):
        """峰峰值必须逐列求极差再累加，不能被某列的全局极值放大。

        输入: 大臂 4 列各摆 0.5 rad，手腕 3 列各摆 0.5 rad 但整体带 2.0 rad 偏移
              （于是手腕覆盖了整条手臂的全局最大与最小角）。
        输出: ``_peak_to_peak`` 对整臂返回 7×0.5 = 3.5，对腕部返回 3×0.5 = 1.5，
              对应 ``wrist_share = 1.5 / 3.5 = 3/7``；旧实现（跨列全局极差）会得到 1.0。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        steps = 5
        swing = np.linspace(-0.25, 0.25, steps)
        q = np.zeros((steps, 21), dtype=float)
        q[:, 7:11] = swing[:, None]
        q[:, 11:14] = swing[:, None] + 2.0
        whole = flow._peak_to_peak(q, tuple(range(7, 14)))
        wrist = flow._peak_to_peak(q, tuple(range(11, 14)))
        self.assertAlmostEqual(whole, 3.5, places=12)
        self.assertAlmostEqual(wrist, 1.5, places=12)
        self.assertAlmostEqual(wrist / whole, 3.0 / 7.0, places=12)
        self.assertEqual(flow._peak_to_peak(q, ()), 0.0)

    def test_wrist_share_ignores_global_offset_of_wrist_joints(self):
        """端到端校验 ``posture.json::wrist_share`` 不被手腕关节的整体偏移污染。

        输入: 10 步关节角，大臂 4 列各摆 0.5 rad、手腕 3 列各摆 0.5 rad 但整体偏移 +2.0 rad。
        输出: ``wrist_share == {"left": 3/7, "right": 0.0}``（右侧全零故为 0.0）。
        失败行为: 断言不成立时由 assert 抛 AssertionError。
        """
        steps = 10
        swing = np.linspace(-0.25, 0.25, steps)
        q = np.zeros((steps, 21), dtype=float)
        q[:, 7:11] = swing[:, None]
        q[:, 11:14] = swing[:, None] + 2.0
        base = np.repeat(np.eye(4, dtype=float)[None, :, :], steps, axis=0)
        with tempfile.TemporaryDirectory() as tmp:
            flow.write_posture_artifacts(tmp, q, base, np.arange(steps))
            with open(f"{tmp}/posture.json", encoding="utf-8") as handle:
                posture = json.load(handle)
        self.assertAlmostEqual(posture["wrist_share"]["left"], 3.0 / 7.0, places=12)
        self.assertEqual(posture["wrist_share"]["right"], 0.0)
        proximal = posture["groups"]["arm_left_proximal"]["joints"]
        wrist = posture["groups"]["arm_left_wrist"]["joints"]
        self.assertAlmostEqual(proximal["left_arm_joint1"]["peak_to_peak"], 0.5, places=12)
        self.assertAlmostEqual(wrist["left_arm_joint5"]["peak_to_peak"], 0.5, places=12)
        self.assertAlmostEqual(wrist["left_arm_joint5"]["start"], 1.75, places=12)


if __name__ == "__main__":
    unittest.main()
