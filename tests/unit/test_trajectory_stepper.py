"""``wbog.runtime.sim.trajectory_stepper`` 的离线单测（不需要 omnigibson 与求解器）。

用假场景/假机器人/假求解器把执行内核钉在纯逻辑层：逐帧推进、抓取边沿、闲置臂解耦、
门控伺服不吞帧、非 SOLVED 早停、球体豁免掩码，以及 ``run_controller_trajectory`` 两种
调用方式产物一致。输入全部为 NumPy 数组与轻量假对象；失败行为以断言与 tmpdir 落盘检查。
"""
from __future__ import annotations

import os
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

import wbog.runtime.sim.trajectory_stepper as stepper_mod
from wbog.core.control.qp_config import WholeBodyQpConfig
from wbog.core.geometry.planar_clearance import PlanarObstacle2D
from wbog.data.config.qp_config_loader import QpConfigBundle
from wbog.runtime.sim.trajectory_source import ARMS
from wbog.runtime.sim.trajectory_stepper import (
    ExecutionConfig,
    TrajectoryStepper,
    write_posture_artifacts,
)


def _pose(xyz=(0.0, 0.0, 0.0)) -> np.ndarray:
    """构造平移为 ``xyz`` 的单位位姿。"""
    out = np.eye(4)
    out[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return out


class _Object:
    """假仿真物体：只需要名字与位姿读取接口。"""

    def __init__(self, name: str, position=(0.0, 0.0, 0.5)) -> None:
        self.name = name
        self._position = np.asarray(position, dtype=np.float64)

    def get_position(self) -> np.ndarray:
        return self._position

    def get_orientation(self) -> np.ndarray:
        return np.array([0.0, 0.0, 0.0, 1.0])


class _Robot:
    """假机器人：只暴露 ``_ag_obj_in_hand`` 供抓取判定使用。"""

    def __init__(self, holding=(), grasping_mode="assisted") -> None:
        self._ag_obj_in_hand = {f"link_{i}": item for i, item in enumerate(holding)}
        self.grasping_mode = grasping_mode


class _KinematicModel:
    """假运动学模型：连杆位姿固定在原点，雅可比为零。"""

    def compute_link_poses_world(self, base, q21, links):
        return {name: np.eye(4) for name in links}

    def compute_link_linear_jacobians_world(self, base, q21, links):
        return {name: np.zeros((3, 21)) for name in links}


class _Runtime:
    """假运行时：末端位姿由 ``eef`` 决定，``act`` 只推进计数。"""

    def __init__(self, eef=None, base=None) -> None:
        self.kinematic_model = _KinematicModel()
        self.controller_contract = {"action_idx": {}}
        self.base_pose = _pose() if base is None else np.asarray(base, dtype=np.float64)
        self.eef = {arm: _pose() for arm in ARMS} if eef is None else dict(eef)
        self.actions = 0

    def read(self):
        return {
            "eef": {arm: self.eef[arm].copy() for arm in ARMS},
            "base": self.base_pose.copy(),
            "q": np.zeros(21),
        }

    def q21(self, reading=None):
        return np.zeros(21)

    def act(self, action):
        self.actions += 1
        return False, False


class _Source:
    """假源路径：给定夹爪序列与可选释放步。"""

    def __init__(self, gripper, release_step=None) -> None:
        self.gripper = np.asarray(gripper, dtype=np.float64)
        self.release_step = release_step
        self.grasp_step = None
        self.close_start = 0


def _bundle() -> QpConfigBundle:
    """构造默认配置包（不读 YAML、不依赖求解器）。"""
    return QpConfigBundle(
        config=WholeBodyQpConfig(), preset=None, frozen=(),
        overrides={}, source_path=None)


def _targets(count: int, pose=None) -> np.ndarray:
    """构造 ``(count, 2, 4, 4)`` 双臂目标，双臂同位姿。"""
    base = _pose() if pose is None else np.asarray(pose, dtype=np.float64)
    return np.repeat(np.stack([base, base])[None], count, axis=0)


def _stepper(runtime, source, targets, *, config=None, solve_fn=None, action_fn=None, step_observer=None, robot=None):
    """装配一个不需要真环境语义的 stepper。"""
    env = types.SimpleNamespace(scene=types.SimpleNamespace(
        objects=[_Object("target_obj"), _Object("box_obj", (0.0, 1.0, 0.5))],
        robots=[robot or _Robot()]))
    fake_state = types.SimpleNamespace(base_pose_world=runtime.base_pose)
    patcher = mock.patch.object(stepper_mod, "capture_robot_state",
                                lambda runtime, reading=None, **_: fake_state)
    patcher.start()
    stepper = TrajectoryStepper(
        env=env, runtime=runtime, source=source, command_targets=targets,
        run_dir=tempfile.mkdtemp(), object_name="target_obj", box_name="box_obj",
        qp_bundle=_bundle(), config=config or ExecutionConfig(wait_steps=0),
        contact_probe=lambda: {"available": False, "robot_box": False,
                               "robot_object": False, "object_box": False},
        solve_fn=solve_fn or (lambda *a, **k: {"status": "SOLVED", "u": np.zeros(21)}),
        action_fn=action_fn or (lambda *a, **k: np.zeros(23)),
        step_observer=step_observer,
    )
    patcher.stop()
    # 生产代码在构造后不再调用 capture_robot_state 之外的注入点，故此处仍需要打补丁包住 run。
    stepper._fake_state = fake_state
    return stepper, patcher


class ExecutionConfigValidationTest(unittest.TestCase):
    """``ExecutionConfig`` 构造期校验：活动臂拼错与非法数值不得静默回落。"""

    def test_valid_active_arms_are_normalized(self) -> None:
        """``left`` / ``right`` / ``both`` 含大小写空格均合法且被规范化。"""
        for raw, normalized, indices in (
            (" LEFT ", "left", (0,)), ("Right", "right", (1,)),
            ("both", "both", (0, 1))):
            config = ExecutionConfig(active_arm=raw)
            self.assertEqual(config.active_arm, normalized)
            self.assertEqual(config.active_indices, indices)
            self.assertEqual(config.active_index, 0 if normalized == "left" else 1)

    def test_bad_active_arm_is_rejected(self) -> None:
        """拼错或空活动臂直接 ``ValueError``，不静默按右臂执行。"""
        for active_arm in ("lef", "LEFT_ARM", "", None):
            with self.subTest(active_arm=active_arm):
                with self.assertRaises(ValueError):
                    ExecutionConfig(active_arm=active_arm)

    def test_invalid_numeric_fields_are_rejected(self) -> None:
        """半径/时间步为 0、非负量/步数为负、门控等待与倾角上限非法时均构造失败。"""
        cases = (
            {"base_radius_m": 0.0}, {"base_obstacle_influence_m": -0.1},
            {"control_dt": 0.0}, {"wait_steps": -1}, {"start_index": -1},
            {"gate_wait_steps": -1}, {"max_base_tilt_abort_deg": 0.0},
            {"base_obstacle_margin_m": -0.01}, {"position_tol_m": -1e-3},
            {"base_smooth_tau_s": -0.05},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ExecutionConfig(**kwargs)


class UngraspedEarlyAbortTest(unittest.TestCase):
    """抓空早停：只在显式开启、非物理抓取且源路径给出抓取帧时生效。"""

    def _run(self, source, config, *, robot=None, count=6):
        """跑一条短轨迹并返回 stepper（不检查落盘产物）。"""
        runtime = _Runtime()
        stepper, patcher = _stepper(
            runtime, source, _targets(count), config=config, robot=robot)
        with patcher:
            stepper.run_sequence()
        return stepper

    def test_disabled_by_default_runs_all_frames(self) -> None:
        """缺省 ``None`` 时行为与旧版逐位一致：整条轨迹跑完且不置 failure。"""
        stepper = self._run(_Source([[0.5, 0.5]] * 6), ExecutionConfig(wait_steps=0))
        self.assertIsNone(stepper.failure)
        self.assertEqual(stepper.executed, 6)

    def test_aborts_after_grasp_step_plus_budget(self) -> None:
        """源抓取帧之后 N 步仍未抓上即早停，并记录专用失败码。"""
        source = _Source([[0.5, 0.5]] * 6)
        source.grasp_step = 1
        stepper = self._run(
            source, ExecutionConfig(wait_steps=0, abort_if_ungrasped_after_steps=2))
        self.assertEqual(stepper.failure, "UNGRASPED_EARLY_ABORT")
        self.assertEqual(stepper.executed, 3)

    def test_grasp_success_keeps_running(self) -> None:
        """真的抓上之后不再触发早停，整条轨迹照常执行。"""
        source = _Source([[0.5, 0.5]] * 6)
        source.grasp_step = 0
        stepper, patcher = _stepper(
            _Runtime(), source, _targets(6),
            config=ExecutionConfig(wait_steps=0, abort_if_ungrasped_after_steps=1))
        with patcher:
            stepper.robot._ag_obj_in_hand = {"grip": stepper.target_object}
            stepper.run_sequence()
        self.assertIsNone(stepper.failure)
        self.assertEqual(stepper.executed, 6)
        self.assertEqual(stepper.tracker.grasp_step, 0)

    def test_physical_grasping_never_aborts(self) -> None:
        """纯物理抓取没有辅助抓取边沿，早停开关不参与判定。"""
        source = _Source([[0.5, 0.5]] * 6)
        source.grasp_step = 0
        stepper = self._run(
            source, ExecutionConfig(wait_steps=0, abort_if_ungrasped_after_steps=1),
            robot=_Robot(grasping_mode="physical"))
        self.assertIsNone(stepper.failure)
        self.assertEqual(stepper.executed, 6)

    def test_negative_budget_is_rejected(self) -> None:
        """负步数与其它非负量一致地构造失败。"""
        with self.assertRaises(ValueError):
            ExecutionConfig(abort_if_ungrasped_after_steps=-1)


class StepOnceTest(unittest.TestCase):
    """单步推进：缓冲维度、误差统计与抓取边沿。"""

    def setUp(self) -> None:
        self.runtime = _Runtime()
        self.stepper, self.patcher = _stepper(
            self.runtime, _Source([[0.5, 0.5], [0.5, 0.5]]), _targets(2))
        self.patcher.start()

    def tearDown(self) -> None:
        self.patcher.stop()

    def test_step_once_appends_buffers(self) -> None:
        """一次成功推进写满全部逐帧缓冲，误差为两臂两个分量。"""
        result = self.stepper.step_once(_pose(), _pose((1.0, 0.0, 0.0)), [0.5, 0.5], 3)
        self.assertEqual(self.stepper.executed, 1)
        self.assertEqual(self.stepper.buffers["targets"][0].shape, (2, 4, 4))
        self.assertEqual(self.stepper.buffers["source_index"], [3])
        self.assertEqual(len(self.stepper.buffers["position_error_m"][0]), 2)
        self.assertEqual(len(self.stepper.buffers["rotation_error_rad"][0]), 2)
        # 右臂目标偏离实测 1 m，位置误差应为 1。
        self.assertAlmostEqual(result[0], 1.0, places=6)
        self.assertAlmostEqual(result[1], 0.0, places=9)
        self.assertEqual(self.stepper.buffers["gripper"], [[0.5, 0.5]])

    def test_tracker_records_grasp_and_release(self) -> None:
        """机器人手里出现目标物体即记抓取，消失即记释放。"""
        self.stepper.robot._ag_obj_in_hand = {"grip": self.stepper.target_object}
        self.stepper.step_once(_pose(), _pose(), [0.5, 0.5], 0)
        self.stepper.step_once(_pose(), _pose(), [0.5, 0.5], 1)
        self.stepper.robot._ag_obj_in_hand = {}
        self.stepper.step_once(_pose(), _pose(), [0.5, 0.5], 2)
        self.assertEqual(self.stepper.tracker.grasp_step, 0)
        self.assertEqual(self.stepper.tracker.release_step, 2)

    def test_physical_mode_record_clears_assisted_grasp_fields(self) -> None:
        """纯物理抓取下 finalize 记录 grasping_mode，并把辅助抓取字段清空。"""
        runtime = _Runtime()
        stepper, patcher = _stepper(
            runtime, _Source([[0.5, 0.5]] * 2), _targets(2),
            robot=_Robot(holding=[object()], grasping_mode="physical"))
        with patcher:
            record = stepper.run_sequence()
        self.assertEqual(record["grasping_mode"], "physical")
        for key in ("grasp_step", "grasp_source_index", "release_step",
                    "release_source_index", "grasp_triggered", "held_at_end"):
            self.assertIsNone(record[key], key)

    def test_missing_grasping_mode_keeps_assisted_boolean_defaults(self) -> None:
        """离线假机器人未定义 grasping_mode 时，record 如实写 None 且保留布尔抓取标记。"""
        runtime = _Runtime()
        bare_robot = types.SimpleNamespace(_ag_obj_in_hand={})
        stepper, patcher = _stepper(
            runtime, _Source([[0.5, 0.5]] * 2), _targets(2), robot=bare_robot)
        with patcher:
            record = stepper.run_sequence()
        self.assertIsNone(record["grasping_mode"])
        self.assertIs(record["grasp_triggered"], False)
        self.assertIs(record["held_at_end"], False)

    def test_solver_failure_stops_and_records(self) -> None:
        """求解器返回非 SOLVED 时立刻早停并写入 failure/failure_message。"""
        self.stepper.solve_fn = lambda *a, **k: {"status": "PRIMAL_INFEASIBLE",
                                                 "u": None, "message": "infeasible"}
        self.assertTrue(self.stepper.step_once(_pose(), _pose(), [0.5, 0.5], 0) is None)
        self.assertEqual(self.stepper.failure, "SOLVER_PRIMAL_INFEASIBLE")
        self.assertEqual(self.stepper.failure_message, "infeasible")
        self.assertEqual(self.stepper.executed, 0)


class StepObserverTest(unittest.TestCase):
    """``step_observer``：每步以执行步号与该步读取结果调用一次。"""

    def test_observer_receives_executed_step_and_reading(self) -> None:
        """两次推进依次传出步号 0/1，读取结果带本次 ``eef`` 与 ``base``。"""
        seen = []
        stepper, patcher = _stepper(
            _Runtime(), _Source([[0.5, 0.5], [0.5, 0.5]]), _targets(2),
            step_observer=lambda step, reading: seen.append((step, reading)))
        with patcher:
            stepper.step_once(_pose(), _pose(), [0.5, 0.5], 0)
            stepper.step_once(_pose(), _pose(), [0.5, 0.5], 1)
        self.assertEqual([step for step, _ in seen], [0, 1])
        self.assertEqual(sorted(seen[0][1]), ["base", "eef", "q"])

    def test_observer_absent_by_default(self) -> None:
        """不传回调时推进照常，且未设置观察者。"""
        stepper, patcher = _stepper(_Runtime(), _Source([[0.5, 0.5]]), _targets(1))
        with patcher:
            stepper.step_once(_pose(), _pose(), [0.5, 0.5], 0)
        self.assertIsNone(stepper.step_observer)
        self.assertEqual(stepper.executed, 1)


class IdleArmTest(unittest.TestCase):
    """闲置臂解耦：首帧锁定实测位姿，之后随底盘平移投影。"""

    def setUp(self) -> None:
        self.runtime = _Runtime(eef={"left": _pose((1.0, 0.0, 0.5)), "right": _pose()})
        self.stepper, self.patcher = _stepper(
            self.runtime, _Source([[0.5, 0.5]] * 2), _targets(2),
            config=ExecutionConfig(wait_steps=0, decouple_idle_arm=True, active_arm="right"))
        self.patcher.start()
        self.goals: list[dict[str, np.ndarray]] = []

        def _record(model, cfg, base, q21, goals, **kwargs):
            self.goals.append({arm: np.asarray(v, dtype=np.float64).copy()
                               for arm, v in goals.items()})
            return {"status": "SOLVED", "u": np.zeros(21)}

        self.stepper.solve_fn = _record

    def tearDown(self) -> None:
        self.patcher.stop()

    def test_first_frame_locks_measured_idle_pose(self) -> None:
        """首帧闲置目标是实测位姿本身（不依赖上一帧缓冲）。"""
        self.stepper.step_once(_pose(), _pose(), [0.5, 0.5], 0)
        np.testing.assert_allclose(self.goals[0]["left"], _pose((1.0, 0.0, 0.5)))

    def test_base_motion_projects_idle_target(self) -> None:
        """底盘平移后闲置目标随之平移（局部系保持）。"""
        self.stepper.step_once(_pose(), _pose(), [0.5, 0.5], 0)
        self.runtime.base_pose = _pose((0.3, 0.0, 0.0))
        self.stepper._fake_state.base_pose_world = self.runtime.base_pose
        self.stepper.step_once(_pose(), _pose(), [0.5, 0.5], 1)
        np.testing.assert_allclose(self.goals[1]["left"], _pose((1.3, 0.0, 0.5)), atol=1e-9)

    def test_active_arm_target_untouched(self) -> None:
        """活动臂目标原样透传，不被解耦改写。"""
        target = _pose((0.4, 0.5, 0.6))
        self.stepper.step_once(target, _pose((0.2, 0.1, 0.3)), [0.5, 0.5], 0)
        np.testing.assert_allclose(self.goals[0]["right"], _pose((0.2, 0.1, 0.3)))


class ConvergeTest(unittest.TestCase):
    """伺服收敛：已达标 0 步直通，未达标走到预算上限。"""

    def setUp(self) -> None:
        self.runtime = _Runtime()
        self.stepper, self.patcher = _stepper(
            self.runtime, _Source([[0.5, 0.5]] * 2), _targets(2),
            config=ExecutionConfig(wait_steps=3))
        self.patcher.start()

    def tearDown(self) -> None:
        self.patcher.stop()

    def test_allow_zero_returns_without_stepping(self) -> None:
        """上一步实测已在容差内时，0 额外步即判定收敛。"""
        self.stepper.step_once(_pose(), _pose(), [0.5, 0.5], 0)
        stats = self.stepper.converge(_pose(), _pose(), [0.5, 0.5], 0,
                                      budget=3, allow_zero=True)
        self.assertTrue(stats["converged"])
        self.assertEqual(stats["executed_steps"], 0)

    def test_converge_runs_until_budget_without_converging(self) -> None:
        """目标始终不可达时按预算走满，并标 converged=False。"""
        stats = self.stepper.converge(_pose(), _pose((2.0, 0.0, 0.0)), [0.5, 0.5], 0,
                                      budget=2, allow_zero=True)
        self.assertFalse(stats["converged"])
        self.assertEqual(stats["executed_steps"], 2)
        self.assertEqual(stats["requested_steps"], 2)


class GateTest(unittest.TestCase):
    """门控伺服：伺服后仍执行当前帧，帧序与 source_index 不平移。"""

    def test_gate_servo_keeps_frame_order(self) -> None:
        """``gate_steps=(2,)`` 只在第 2 帧前补伺服，随后照常执行该帧。"""
        runtime = _Runtime()
        stepper, patcher = _stepper(
            runtime, _Source([[0.5, 0.5]] * 5), _targets(5, _pose((1.0, 0.0, 0.0))),
            config=ExecutionConfig(wait_steps=0, gate_steps=(2,), gate_wait_steps=2))
        with patcher:
            record = stepper.run_sequence()
        self.assertIsNone(record["failure"])
        self.assertEqual(len(stepper.gate_waits), 1)
        self.assertEqual(stepper.gate_waits[0]["step"], 2)
        self.assertEqual(stepper.gate_waits[0]["executed_steps"], 2)
        indices = list(stepper.buffers["source_index"])
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 4)
        # 5 个源帧一个不少，且顺序保持；伺服步会重复其 source_index。
        self.assertEqual(sorted(set(indices)), [0, 1, 2, 3, 4])
        self.assertEqual(indices, sorted(indices))
        self.assertEqual(record["executed_actions"], len(indices))
        self.assertGreater(len(indices), 5)


class ExemptMaskTest(unittest.TestCase):
    """球体豁免掩码：按静态物体名与球体名豁免，不按时间窗口。"""

    def test_only_listed_spheres_are_exempt(self) -> None:
        """同名物体的指定球体豁免，未列出的球体与其他物体始终受保护。"""
        runtime = _Runtime()
        stepper, patcher = _stepper(
            runtime, _Source([[0.5, 0.5]]), _targets(1),
            config=ExecutionConfig(
                wait_steps=0,
                arm_obstacle_exempt={"counter": ("right_elbow",)}))
        self.addCleanup(patcher.stop)
        box = types.SimpleNamespace(name="counter")
        other = types.SimpleNamespace(name="wall")
        mask = stepper.exempt_mask(["right_elbow", "right_wrist"], [box, other])
        self.assertIsNotNone(mask)
        self.assertTrue(mask[0, 0])
        self.assertFalse(mask[1, 0])
        self.assertFalse(mask[0, 1])

    def test_guard_inequalities_without_obstacles(self) -> None:
        """没有臂部障碍时直接返回 (None, 0)，不调用运动学。"""
        stepper, patcher = _stepper(_Runtime(), _Source([[0.5, 0.5]]), _targets(1))
        self.addCleanup(patcher.stop)
        matrix, rows = stepper.guard_inequalities(
            types.SimpleNamespace(base_pose_world=_pose()), np.zeros(21))
        self.assertIsNone(matrix)
        self.assertEqual(rows, 0)


class PostureReferenceValidationTest(unittest.TestCase):
    """``ExecutionConfig.posture_reference`` 构造期校验与首帧回退。"""

    def test_explicit_reference_not_overwritten_by_first_frame(self) -> None:
        """显式 21 维参考不被首帧 q21 覆盖，且不共享调用方数组。"""
        reference = np.arange(21, dtype=np.float64)
        config = ExecutionConfig(wait_steps=0, posture_reference=reference)
        runtime = _Runtime()
        runtime.q21 = lambda _reading=None: np.full(21, -9.0)
        stepper, patcher = _stepper(runtime, _Source([[0.5, 0.5]]), _targets(1), config=config)
        self.addCleanup(patcher.stop)
        with patcher:
            stepper.step_once(_pose(), _pose(), [0.5, 0.5], 0)
        np.testing.assert_allclose(stepper.posture_reference, np.arange(21))
        np.testing.assert_allclose(config.posture_reference, np.arange(21))
        reference[0] = 123.0
        self.assertEqual(config.posture_reference[0], 0.0)

    def test_none_reference_uses_first_frame(self) -> None:
        """默认 None 时首帧读取一次 q21 作为参考。"""
        config = ExecutionConfig(wait_steps=0)
        runtime = _Runtime()
        runtime.q21 = lambda _reading=None: np.full(21, 7.0)
        stepper, patcher = _stepper(runtime, _Source([[0.5, 0.5]]), _targets(1), config=config)
        self.addCleanup(patcher.stop)
        with patcher:
            stepper.step_once(_pose(), _pose(), [0.5, 0.5], 0)
        self.assertIsNone(config.posture_reference)
        np.testing.assert_allclose(stepper.posture_reference, np.full(21, 7.0))

    def test_invalid_reference_is_rejected(self) -> None:
        """长度错误、二维、含 NaN/Inf 的参考直接拒绝。"""
        for bad in (np.zeros(20), np.zeros((21, 1)), np.array([np.nan] + [0.0] * 20),
                    np.array([np.inf] + [0.0] * 20)):
            with self.subTest(shape=np.shape(bad)):
                with self.assertRaises(ValueError):
                    ExecutionConfig(posture_reference=bad)


class PostureArtifactsTest(unittest.TestCase):
    """姿势产物：零步不写文件，有步写 npz/json 且含手腕占比。"""

    def test_empty_q_writes_nothing(self) -> None:
        """执行步为 0 时不落盘。"""
        directory = tempfile.mkdtemp()
        write_posture_artifacts(directory, np.zeros((0, 21)), np.zeros((0, 4, 4)), [])
        self.assertEqual(os.listdir(directory), [])

    def test_writes_npz_and_json(self) -> None:
        """有步时写 posture.npz 与 posture.json，并含 wrist_share 字段。"""
        directory = tempfile.mkdtemp()
        write_posture_artifacts(directory, np.zeros((3, 21)),
                                np.repeat(_pose()[None], 3, axis=0), [0, 1, 2])
        self.assertEqual(sorted(os.listdir(directory)),
                         ["posture.json", "posture.npz"])
        data = np.load(os.path.join(directory, "posture.npz"))
        self.assertEqual(data["q21"].shape, (3, 21))


class EntryAndSinkTest(unittest.TestCase):
    """``run_controller_trajectory`` 单一路径产物齐全，且帧写入可注入纯内存 sink。"""

    def _run(self, directory: str, frame_sink=None) -> dict:
        """按唯一调用风格（ExecutionConfig）调用入口，返回 record。"""
        controller = stepper_mod

        runtime = _Runtime()
        source = _Source([[0.5, 0.5]] * 3)
        env = types.SimpleNamespace(scene=types.SimpleNamespace(
            objects=[_Object("target_obj"), _Object("box_obj", (0.0, 1.0, 0.5))],
            robots=[_Robot()]))
        fake_state = types.SimpleNamespace(base_pose_world=runtime.base_pose)
        config = ExecutionConfig(wait_steps=0, start_index=1)
        with mock.patch.object(stepper_mod, "capture_robot_state",
                               lambda runtime, reading=None, **_: fake_state), \
                mock.patch.object(controller, "solve_whole_body_velocity",
                                  lambda *a, **k: {"status": "SOLVED", "u": np.zeros(21)}), \
                mock.patch.object(controller, "map_body_velocity_to_environment_action",
                                  lambda *a, **k: np.zeros(23)):
            if frame_sink is None:
                return stepper_mod.run_controller_trajectory(
                    env, runtime, source, _targets(3), directory,
                    "target_obj", "box_obj", execution_config=config)
            stepper = stepper_mod.TrajectoryStepper(
                env=env, runtime=runtime, source=source, command_targets=_targets(3),
                run_dir=directory, object_name="target_obj", box_name="box_obj",
                qp_bundle=QpConfigBundle(config=WholeBodyQpConfig()),
                cameras={"review_camera": object()}, config=config,
                frame_sink=frame_sink,
                solve_fn=lambda *a, **k: {"status": "SOLVED", "u": np.zeros(21)},
                action_fn=lambda *a, **k: np.zeros(23))
            return stepper.run_sequence()

    def test_single_call_style_writes_artifacts(self) -> None:
        """唯一入口风格下 record 键齐全、产物文件齐全、源帧索引按 start_index 递增。"""
        directory = tempfile.mkdtemp()
        record = self._run(directory)
        for key in ("executed_actions", "planned_actions", "start_index", "grasp_step",
                    "release_step", "qp_config", "gate_waits", "elapsed_s"):
            self.assertIn(key, record)
        self.assertEqual(record["start_index"], 1)
        for name in ("trajectory.npz", "contacts.json", "posture.npz", "posture.json"):
            self.assertTrue(os.path.isfile(os.path.join(directory, name)))
        data = np.load(os.path.join(directory, "trajectory.npz"))
        self.assertIn("targets", data.files)
        self.assertIn("source_index", data.files)
        self.assertEqual(list(data["source_index"]), [1, 2])

    def test_injected_frame_sink_receives_every_step(self) -> None:
        """注入纯内存 sink 时按步序收帧，且不产生 PNG 文件或写盘线程。"""
        directory = tempfile.mkdtemp()

        class _RecordingSink:
            """记录 (step, camera 名) 的离线 sink，不触碰磁盘。"""

            def __init__(self):
                self.calls = []
                self.finished = False

            def submit(self, run_dir, step, cameras):
                self.calls.append((step, tuple(sorted(cameras))))
                return []

            def finish(self):
                self.finished = True

        sink = _RecordingSink()
        record = self._run(directory, frame_sink=sink)
        self.assertTrue(sink.finished)
        self.assertEqual([step for step, _ in sink.calls],
                         list(range(record["executed_actions"])))
        self.assertTrue(all(cams == ("review_camera",) for _, cams in sink.calls))
        self.assertFalse(os.path.isdir(os.path.join(directory, "frames")))


class _FixedSceneObject:
    """假场景物体：只暴露障碍提取需要的名字、类别、固定基座与 AABB。"""

    def __init__(self, name, aabb, *, fixed_base=True, category=""):
        self.name = name
        self.category = category
        self.fixed_base = fixed_base
        self.aabb = np.asarray(aabb, dtype=np.float64)


class _ChainModel:
    """假运动学模型：只回答 ``link_chain``，用于过滤守卫球体规格。"""

    def __init__(self, known_prefixes=("left_", "right_")):
        self.known_prefixes = known_prefixes

    def link_chain(self, link):
        if str(link).startswith(self.known_prefixes):
            return [str(link)]
        raise KeyError(link)


class SafeStackConfigTest(unittest.TestCase):
    """校验安全栈装配器：障碍分层、活动臂豁免与硬编码参数不回退。"""

    def _env(self, objects):
        robot = types.SimpleNamespace(name="robot", get_position=lambda: np.zeros(3))
        return types.SimpleNamespace(scene=types.SimpleNamespace(objects=objects, robots=[robot]))

    def test_obstacle_split_exemption_and_frozen_defaults(self):
        env = self._env([
            _FixedSceneObject("cup", (0.2, 0.2, 0.7, 0.3, 0.3, 0.9), fixed_base=False),
            _FixedSceneObject("plate", (0.4, -0.2, 0.7, 0.6, 0.0, 0.75), fixed_base=False),
            _FixedSceneObject("cup_counter", (-0.8, -0.8, 0.0, 0.8, 0.8, 0.9)),
            _FixedSceneObject("wall", (1.5, 1.5, 0.0, 2.5, 2.5, 2.0)),
        ])
        runtime = types.SimpleNamespace(kinematic_model=_ChainModel())
        config, summary = stepper_mod.build_safe_stack_execution_config(
            env, runtime, _Source([1.0] * 10, release_step=6), qp_bundle=_bundle(),
            active_arm="left", planar_exclude=("cup",), spatial_exclude=("cup",),
            active_arm_exempt_names=("cup_counter", "wall"))
        self.assertEqual(config.active_arm, "left")
        self.assertEqual(config.gate_steps, (5,))
        self.assertEqual(summary["gate_steps"], [5])
        self.assertEqual(summary["planar_count"], 2)
        self.assertEqual(summary["spatial_count"], 3)
        self.assertEqual(set(summary["exempt"]), {"cup_counter", "wall"})
        self.assertTrue(all(n.startswith("left_") for n in summary["exempt"]["wall"]))
        self.assertEqual(config.base_obstacle_gain, 3.0)
        self.assertEqual(config.base_obstacle_influence_m, 0.25)
        self.assertEqual(config.base_radius_m, 0.4)
        self.assertEqual(config.arm_obstacle_gain, 1.0)
        self.assertEqual(config.arm_obstacle_influence_m, 0.12)
        self.assertEqual(config.gate_wait_steps, 30)
        self.assertFalse(config.save_all_frames)
        self.assertTrue(config.decouple_idle_arm)

    def test_exemption_needs_active_arm_spheres(self):
        env = self._env([_FixedSceneObject("cup_counter", (-0.8, -0.8, 0.0, 0.8, 0.8, 0.9))])
        runtime = types.SimpleNamespace(kinematic_model=_ChainModel(known_prefixes=("left_",)))
        config, summary = stepper_mod.build_safe_stack_execution_config(
            env, runtime, _Source([1.0] * 4, release_step=3), qp_bundle=_bundle(),
            active_arm="right", active_arm_exempt_names=("cup_counter",))
        self.assertEqual(summary["exempt"], {})
        self.assertEqual(config.arm_obstacle_exempt, {})

    def test_bimanual_both_active_disables_idle_and_exempts_both_arms(self):
        env = self._env([_FixedSceneObject("shelf", (-0.8, -0.8, 0.0, 0.8, 0.8, 0.9))])
        runtime = types.SimpleNamespace(kinematic_model=_ChainModel())
        config, summary = stepper_mod.build_safe_stack_execution_config(
            env, runtime, _Source([1.0] * 4, release_step=3), qp_bundle=_bundle(),
            active_arm="both", active_arm_exempt_names=("shelf",))
        self.assertEqual(config.active_indices, (0, 1))
        self.assertFalse(config.decouple_idle_arm)
        names = set(summary["exempt"]["shelf"])
        self.assertTrue(any(n.startswith("left_") for n in names))
        self.assertTrue(any(n.startswith("right_") for n in names))

    def test_base_velocity_smoother_caps_step_jerk_without_overshoot(self):
        smoother = stepper_mod.BaseVelocitySmoother(
            accel_mps2=0.36, decel_mps2=0.45, yaw_accel_rps2=0.70, yaw_decel_rps2=0.90,
            tau_s=0.08)
        dt = 1.0 / 30.0
        vx, vy, wz = smoother.step((0.35, -0.35, 0.80), dt)
        self.assertLessEqual(np.hypot(vx, vy), 0.36 * dt + 1e-9)
        self.assertLessEqual(abs(wz), 0.70 * dt + 1e-9)
        for _ in range(90):
            vx, vy, wz = smoother.step((0.18, 0.0, 0.0), dt)
            self.assertLessEqual(vx, 0.18 + 1e-9)
        self.assertAlmostEqual(vx, 0.18, places=3)
        self.assertAlmostEqual(vy, 0.0, places=3)
        self.assertAlmostEqual(wz, 0.0, places=3)

    def test_base_smoother_planar_projection_keeps_tangential_motion(self):
        # 障碍在 +x 方向：外向法线 n=(-1,0)，约束 u_x <= -low/gain = 0.54 m/s。
        obstacle = PlanarObstacle2D("rack", (0.6, -1.0), (1.0, 1.0))
        captured: list[np.ndarray] = []

        def fake_solve(*_args, **_kwargs):
            u = np.zeros(21)
            u[:3] = [2.0, 0.3, 0.0]
            return {"status": "SOLVED", "u": u}

        def fake_action(_state, u, *_args, **_kwargs):
            captured.append(np.asarray(u, dtype=float).copy())
            return np.zeros(23, dtype=np.float32)

        stepper, patcher = _stepper(
            _Runtime(), _Source([[1.0, 1.0]] * 120), _targets(120),
            config=ExecutionConfig(
                wait_steps=0, base_accel_limit_mps2=0.36,
                base_smooth_tau_s=0.08, base_obstacles=(obstacle,)),
            solve_fn=fake_solve, action_fn=fake_action)
        with patcher:
            record = stepper.run_sequence()

        self.assertIsNone(record["failure"])
        vx = np.array([abs(item[0]) for item in captured])
        vy = np.array([item[1] for item in captured])
        # 朝障碍方向的平滑速度被严格截断在半空间内（不靠 QP 硬约束，靠平滑后投影）。
        self.assertLessEqual(float(np.max(vx)), 0.54 + 1e-6)
        self.assertGreater(float(np.max(vx)), 0.5)
        # 切向分量不被投影改动，仍平滑爬升并保住了持续前进。
        self.assertTrue(np.all(np.diff(vy) >= -1e-12))
        self.assertGreater(float(vy[-1]), 0.1)
        self.assertLessEqual(float(np.max(vy)), 0.3 + 1e-9)
        projection = record["base_obstacle_avoidance"]["smoother_projection"]
        # 每步都投影 ⇒ 累积超调始终很小，但步骤数接近全程。
        self.assertGreater(int(projection["steps"]), 50)
        self.assertGreater(float(projection["max_violation_mps"]), 1e-4)

    def test_planar_projection_is_noop_without_violation(self):
        matrix = np.zeros((1, 21))
        matrix[0, 0] = -1.0
        projected, violation = stepper_mod.project_base_velocity_onto_halfspaces(
            (0.2, 0.4), matrix, np.array([-0.54]), np.array([np.inf]))
        self.assertEqual(float(violation), 0.0)
        np.testing.assert_allclose(projected, [0.2, 0.4])
        projected_empty, violation_empty = stepper_mod.project_base_velocity_onto_halfspaces(
            (0.2, 0.4), np.zeros((0, 21)), np.zeros(0), np.zeros(0))
        self.assertEqual(float(violation_empty), 0.0)
        np.testing.assert_allclose(projected_empty, [0.2, 0.4])

    def test_stepper_base_smoother_opt_in_and_tilt_abort(self):
        captured: list[np.ndarray] = []

        def fake_solve(*_args, **_kwargs):
            u = np.zeros(21)
            u[:3] = [0.35, -0.35, 0.80]
            return {"status": "SOLVED", "u": u}

        def fake_action(_state, u, *_args, **_kwargs):
            captured.append(np.asarray(u, dtype=float).copy())
            return np.zeros(23, dtype=np.float32)

        runtime = _Runtime()
        stepper, patcher = _stepper(
            runtime, _Source([[1.0, 1.0]] * 2), _targets(2),
            config=ExecutionConfig(
                wait_steps=0, base_accel_limit_mps2=0.36,
                base_yaw_accel_limit_rps2=0.70, base_smooth_tau_s=0.08),
            solve_fn=fake_solve, action_fn=fake_action)
        with patcher:
            record = stepper.run_sequence()
        self.assertIsNone(record["failure"])
        self.assertLess(np.hypot(captured[0][0], captured[0][1]), 0.02)
        self.assertLess(abs(captured[0][2]), 0.03)

        tilted = np.eye(4)
        tilted[1, 1] = np.cos(np.deg2rad(45.0))
        tilted[1, 2] = -np.sin(np.deg2rad(45.0))
        tilted[2, 1] = np.sin(np.deg2rad(45.0))
        tilted[2, 2] = np.cos(np.deg2rad(45.0))
        runtime_tilt = _Runtime()
        runtime_tilt.base_pose = tilted
        stepper_tilt, patcher_tilt = _stepper(
            runtime_tilt, _Source([[1.0, 1.0]] * 3), _targets(3),
            config=ExecutionConfig(wait_steps=0, max_base_tilt_abort_deg=30.0))
        with patcher_tilt:
            record_tilt = stepper_tilt.run_sequence()
        self.assertEqual(record_tilt["failure"], "BASE_TILT_EXCEEDED")
        self.assertEqual(record_tilt["executed_actions"], 0)


if __name__ == "__main__":
    unittest.main()
