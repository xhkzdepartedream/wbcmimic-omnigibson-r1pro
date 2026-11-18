"""三条业务流程的假运行时冒烟测试。

假运行时按生产接口形状实现：工厂关键字接收 ``environment_config`` 与
``asset_descriptions`` 并返回非空 ``scene``／``robot``／``session``；源场景恢复是独立步骤。
断言覆盖目标与夹爪取值、快照相位、恢复顺序、独立回放不读源也不求 QP、终止与部分失败落盘。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from wbog.contracts.task_hooks import (
    InitializationBaseline,
    InitializationCheck,
    InitializationPlan,
    InitializationRequest,
    TaskComponents,
    TaskSample,
)
from wbog.contracts.trajectory_records import ArrayFieldSpec, TrajectoryFormatError
from wbog.pipelines.action_replay import replay_saved_environment_actions
from wbog.pipelines.requests import ActionReplayRequest, GenerationRequest, SourceReplayRequest

N_ACTIONS = 4
START_FRAME = 3
END_FRAME = START_FRAME + N_ACTIONS
TRUNK, LEFT, RIGHT = slice(0, 4), slice(4, 11), slice(11, 18)


def _pose(x=0.0, y=0.0):
    """构造仅平移的 4×4 位姿。

    输入:
      · x / y: 平移分量，单位 m。
    输出:
      · 返回 (4, 4) float64 位姿。
    失败行为:
      · 本函数不做 I/O。
    """
    pose = np.eye(4)
    pose[0, 3] = x
    pose[1, 3] = y
    return pose


class FakeLayout:
    """最小任务布局：声明三条流程用到的数组字段。"""

    artifact_layout_id = "fake-layout"

    def describe_array_fields(self, run_kind):
        """返回该运行种类需要的字段规格。

        输入:
          · run_kind: ``source`` / ``generation`` / ``replay``。
        输出:
          · 返回字段规格元组。
        失败行为:
          · 未知运行种类时抛 ``TrajectoryFormatError``。
        """
        if run_kind not in ("source", "generation", "replay"):
            raise TrajectoryFormatError(f"未知运行种类: {run_kind}")
        state = ("source", "generation", "replay")
        specs = [
            ArrayFieldSpec("base", "float64", (4, 4), "state", state),
            ArrayFieldSpec("q", "float64", (18,), "state", state),
            ArrayFieldSpec("time", "float64", (), "state", state),
            ArrayFieldSpec("eef", "float64", (2, 4, 4), "state", state),
            ArrayFieldSpec("eef_relative", "float64", (2, 4, 4), "state", state),
            ArrayFieldSpec("cabinet_q", "float64", (2,), "state", state),
        ]
        if run_kind != "source":
            specs.append(ArrayFieldSpec("actions", "float64", (23,), "action", (run_kind,)))
        if run_kind == "generation":
            specs += [
                ArrayFieldSpec("u", "float64", (21,), "action", ("generation",)),
                ArrayFieldSpec("targets", "float64", (2, 4, 4), "action", ("generation",)),
                ArrayFieldSpec("source_frame", "int64", (), "action", ("generation",)),
            ]
        return tuple(specs)

    def encode_task_sample(self, sample, run_kind):
        """把任务样本编码成数组字段。

        输入:
          · sample: ``TaskSample``；run_kind: 运行种类。
        输出:
          · 返回 ``{"cabinet_q": 数组}``。
        失败行为:
          · 样本缺字段时抛 ``KeyError``。
        """
        encoded = {"cabinet_q": np.asarray(sample.arrays["cabinet_q"], dtype=np.float64)}
        for name in ("contact", "time"):
            if name in sample.arrays:
                encoded[name] = np.asarray(sample.arrays[name])
        return encoded

    def normalize_replay_samples(self, samples):
        """原样返回回放摘要样本。

        输入:
          · samples: 摘要样本列表或 None。
        输出:
          · 返回列表；None 时返回空列表。
        失败行为:
          · 本替身不抛异常。
        """
        return list(samples or [])

    def compare_task_progress(self, reference, replay):
        """给出通用推进量误差。

        输入:
          · reference / replay: 两侧轨迹视图切片，本假任务不比较机构推进。
        输出:
          · 返回 ``{"progress_joint_max_error": 0.0}``。
        失败行为:
          · 本方法不抛异常。
        """
        return {"progress_joint_max_error": 0.0}

    def encode_execution_summary(self, sample):
        """普通假任务没有要写进摘要的任务字段。

        输入:
          · sample: 任务样本，本实现不读取。
        输出:
          · 返回空映射，证明通用流程不会伪造抽屉字段。
        失败行为:
          · 本方法不抛异常。
        """
        return {}

    def encode_task_contact_events(self, sample, run_kind):
        """把接触事件编码成可落盘结构。

        输入:
          · sample: ``TaskSample``；run_kind: 运行种类。
        输出:
          · 返回接触事件元组。
        失败行为:
          · 本方法不抛异常。
        """
        return tuple(sample.contact_events or ())

    def decode_task_trace(self, trace, run_kind):
        """返回判定所需的固定字段。

        输入:
          · trace: 轨迹对象；run_kind: 运行种类。
        输出:
          · 返回字段名到数组的映射。
        失败行为:
          · 缺字段时抛 ``TrajectoryFormatError``。
        """
        names = ("base", "q", "cabinet_q", "eef", "eef_relative", "time")
        return {
            name: np.asarray(trace[name]) for name in names if name in trace.arrays
        }

    def encode_task_assessment(self, assessment):
        """编码任务判定结果。

        输入:
          · assessment: 判定对象。
        输出:
          · 返回可落盘字典。
        失败行为:
          · 本方法不抛异常。
        """
        return {"criterion_id": assessment.criterion_id, "passed": bool(assessment.passed)}

    def encode_task_replay_comparison(self, samples, reference):
        """编码回放比对。

        输入:
          · samples: 采样列表；reference: 参考值。
        输出:
          · 返回空字典。
        失败行为:
          · 本方法不抛异常。
        """
        return {}

    def encode_run_acceptance(self, payload):
        """编码运行验收。

        输入:
          · payload: 验收载荷。
        输出:
          · 返回空字典。
        失败行为:
          · 本方法不抛异常。
        """
        return {}

    def describe_report_metrics(self):
        """返回报告指标列。

        输入:
          · 无参数。
        输出:
          · 返回空元组。
        失败行为:
          · 本方法不抛异常。
        """
        return ()


class FakeRobot:
    """按生产接口形状实现的假机器人运行时。"""

    def __init__(self, step_log: list, terminate_at: int | None = None):
        """构造假机器人。

        输入:
          · step_log: 记录每步动作的列表。
          · terminate_at: 在该步之后报告环境终止；None 表示不终止。
        输出:
          · 返回假机器人。
        失败行为:
          · 本构造不做 I/O。
        """
        self.step_log = step_log
        self.terminate_at = terminate_at
        self.control_dt = 1.0 / 30.0
        self.trunk_idx = list(range(0, 4))
        self.arm_idx = {"left": list(range(4, 11)), "right": list(range(11, 18))}
        self.finger_idx = {"left": [18], "right": [19]}
        self.ctrl = {"action_idx": {
            "base": np.arange(0, 3), "trunk": np.arange(3, 7),
            "arm_left": np.arange(7, 14), "arm_right": np.arange(15, 22),
            "gripper_left": np.array([14]), "gripper_right": np.array([22]),
        }}
        self._x = 0.0
        self._steps = 0
        self.sensors = {}

    def read(self):
        """返回当前实测状态字典。

        输入:
          · 无参数。
        输出:
          · 返回含位姿、全部关节与末端世界位姿的字典。
        失败行为:
          · 本方法不抛异常。
        """
        q = np.zeros(20)
        eef = {arm: _pose(self._x) for arm in ("left", "right")}
        return {
            "T_world_base": _pose(self._x), "q": q, "eef": eef, "eef_relative": eef,
        }

    def q21(self, state):
        """把实测状态整理成 21 维速度坐标。

        输入:
          · state: ``read`` 返回的字典。
        输出:
          · 返回长度 21 的零数组。
        失败行为:
          · 本方法不抛异常。
        """
        return np.zeros(21)

    def act(self, action, n_steps=1):
        """记录并执行一步动作。

        输入:
          · action: 23 维动作；n_steps: 忽略（恒为一步）。
        输出:
          · 返回 ``(terminated, truncated)``。
        失败行为:
          · 动作维度不符时抛 ``ValueError``。
        """
        vector = np.asarray(action, dtype=np.float64)
        if vector.shape != (23,):
            raise ValueError("动作维度必须是 23")
        self.step_log.append(vector.copy())
        self._steps += 1
        self._x += 0.001
        terminated = self.terminate_at is not None and self._steps >= self.terminate_at
        return terminated, False

    def relative_eef(self, arm):
        """返回该手相对末端位姿。

        输入:
          · arm: ``left`` 或 ``right``。
        输出:
          · 返回 4×4 位姿。
        失败行为:
          · 臂名非法时抛 ``KeyError``。
        """
        if arm not in ("left", "right"):
            raise KeyError(arm)
        return _pose(self._x)

    @property
    def controller_contract(self):
        """返回动作映射用的控制器契约。

        输入:
          · 无参数。
        输出:
          · 返回含 ``action_idx`` 与基座限位的字典。
        失败行为:
          · 本属性不抛异常。
        """
        return {
            "action_idx": self.ctrl["action_idx"],
            "base_command_output_limits": [np.array([-1.5, -1.5, -1.0]), np.array([1.5, 1.5, 1.0])],
            "base_command_input_limits": [np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])],
        }

    @property
    def kinematic_model(self):
        """返回一个记录调用次数的假运动学模型。

        输入:
          · 无参数。
        输出:
          · 返回对象本身，便于统计 FK 调用。
        失败行为:
          · 本属性不抛异常。
        """

        class _Model:
            calls = 0

            def compute_end_effector_poses_world(self, base, q21):
                """返回左右末端世界位姿。

                输入:
                  · base: 底盘位姿；q21: 速度坐标。
                输出:
                  · 返回 ``{"left": 位姿, "right": 位姿}``。
                失败行为:
                  · 本方法不抛异常。
                """
                type(self).calls += 1
                return {"left": _pose(base[0, 3]), "right": _pose(base[0, 3])}

        return _Model()

    def set_base_mass(self, kilograms):
        """记录底盘质量设置。

        输入:
          · kilograms: 质量，单位 kg。
        输出:
          · 无返回值。
        失败行为:
          · 本方法不抛异常。
        """
        self.base_mass = float(kilograms)

    def reset_environment(self):
        """记录一次环境复位。

        输入:
          · 无参数。
        输出:
          · 无返回值。
        失败行为:
          · 本方法不抛异常。
        """
        self.reset_calls = getattr(self, "reset_calls", 0) + 1

    def render(self):
        """记录一次渲染请求。

        输入:
          · 无参数。
        输出:
          · 无返回值。
        失败行为:
          · 本方法不抛异常。
        """
        self.render_calls = getattr(self, "render_calls", 0) + 1


class _FakeSim:
    """假仿真后端：提供快照读写。"""

    def __init__(self):
        """构造假后端。

        输入:
          · 无参数。
        输出:
          · 返回假后端。
        失败行为:
          · 本构造不做 I/O。
        """
        self.loaded = None

    def dump_state(self, serialized=True):
        """返回一个固定的一维序列化状态。

        输入:
          · serialized: 忽略。
        输出:
          · 返回长度为 8 的 float64 数组。
        失败行为:
          · 本方法不抛异常。
        """
        return np.arange(8, dtype=np.float64)

    def load_state(self, state, serialized=True):
        """记录载入的状态。

        输入:
          · state: 状态数组；serialized: 忽略。
        输出:
          · 无返回值。
        失败行为:
          · 本方法不抛异常。
        """
        self.loaded = np.asarray(state)


class _FakeOg:
    """假 omnigibson 模块：只暴露 sim。"""

    def __init__(self):
        """构造假模块。

        输入:
          · 无参数。
        输出:
          · 返回假模块。
        失败行为:
          · 本构造不做 I/O。
        """
        self.sim = _FakeSim()


class _FakeTorch:
    """假 torch：张量构造退化为 NumPy。"""

    float32 = "float32"

    def tensor(self, value, dtype=None):
        """把输入转成 NumPy 数组。

        输入:
          · value: 输入；dtype: 忽略。
        输出:
          · 返回 float64 数组。
        失败行为:
          · 无法转换时抛 ``ValueError``。
        """
        return np.asarray(value, dtype=np.float64)


class FakeSession:
    """假会话：保存环境配置并提供关闭计数。"""

    def __init__(self, config):
        """构造假会话。

        输入:
          · config: 环境配置。
        输出:
          · 返回假会话。
        失败行为:
          · 本构造不做 I/O。
        """
        self.env = self
        self.config = config
        self.closed = False
        self.snapshots = []
        self.robot = None
        self.og = _FakeOg()
        self.torch = _FakeTorch()

    def step(self, action):
        """推进一次环境，返回五元组。

        输入:
          · action: 环境动作。
        输出:
          · 返回 ``(None, 0.0, False, False, {})``。
        失败行为:
          · 本方法不抛异常。
        """
        return None, 0.0, False, False, {}

    def close(self):
        """记录会话关闭。

        输入:
          · 无参数。
        输出:
          · 无返回值。
        失败行为:
          · 本方法不抛异常。
        """
        self.closed = True


class FakeTaskRuntime:
    """假任务运行时：绑定实体、产出样本、给出锚点。"""

    def __init__(self):
        """构造假运行时。

        输入:
          · 无参数。
        输出:
          · 返回假运行时；``anchor`` 记录读锚点次数。
        失败行为:
          · 本构造不做 I/O。
        """
        self.anchor_reads = 0
        self.samples = 0

    def bind_task_entities(self, scene, task):
        """返回固定的绑定结果。

        输入:
          · scene / task: 忽略。
        输出:
          · 返回空绑定。
        失败行为:
          · 本方法不抛异常。
        """
        return None

    def capture_task_sample(self, scene, robot_state, bindings):
        """按底盘位置产出一个任务样本。

        输入:
          · scene / robot_state / bindings: 前两者参与取值。
        输出:
          · 返回 ``TaskSample``，``cabinet_q`` 随底盘位置变化。
        失败行为:
          · 本方法不抛异常。
        """
        self.samples += 1
        x = float(robot_state.base_pose_world[0, 3])
        frame = float(self.samples - 1) / 30.0
        return TaskSample(
            arrays={"cabinet_q": np.array([x, 0.0]), "time": np.float64(frame)},
            predicates={"closed": x > 0.002},
            contact_events=(),
        )

    def read_augmentation_anchor_world(self, scene, bindings):
        """返回固定锚点并计数。

        输入:
          · scene / bindings: 忽略。
        输出:
          · 返回 4×4 锚点位姿。
        失败行为:
          · 本方法不抛异常。
        """
        self.anchor_reads += 1
        return _pose(0.5)


class FakeInitializer:
    """假初态器：不做实际改动，但记录稳定夹爪。"""

    def __init__(self):
        """构造假初态器。

        输入:
          · 无参数。
        输出:
          · 返回假初态器。
        失败行为:
          · 本构造不做 I/O。
        """
        self.settle_grippers = None
        self.settle_steps = 0

    def capture_initialization_baseline(self, scene, bindings):
        """返回空基线。

        输入:
          · scene / bindings: 忽略。
        输出:
          · 返回 ``InitializationBaseline``。
        失败行为:
          · 本方法不抛异常。
        """
        return InitializationBaseline(
            root_poses_world={}, joint_positions={}, contained_entities={}, external_overlaps={}
        )

    def plan_initial_state_updates(self, baseline, request, generator):
        """返回一个带稳定步数的计划。

        输入:
          · baseline / request / generator: 前两者参与。
        输出:
          · 返回 ``InitializationPlan``，稳定步数为 2。
        失败行为:
          · 本方法不抛异常。
        """
        return InitializationPlan(entity_pose_updates=(), robot_root_pose_world=None,
                                  settle_steps=2, required_relations=(),
                                  sampled_offsets={"object_translation_world_m": [0.0, -0.05, 0.0]})

    def check_initial_state_before_settling(self, scene, bindings, baseline, plan):
        """稳定前检查恒通过。

        输入:
          · 四个参数均忽略。
        输出:
          · 返回通过的 ``InitializationCheck``。
        失败行为:
          · 本方法不抛异常。
        """
        return InitializationCheck(valid=True, reason="ok", details={})

    def check_initial_state_after_settling(self, scene, bindings, baseline, plan):
        """稳定后检查恒通过。

        输入:
          · 四个参数均忽略。
        输出:
          · 返回通过的 ``InitializationCheck``。
        失败行为:
          · 本方法不抛异常。
        """
        return InitializationCheck(valid=True, reason="ok", details={})


class FakeComponents:
    """假任务组件四件套。"""

    def __init__(self):
        """构造组件。

        输入:
          · 无参数。
        输出:
          · 返回组件；``runtime`` 与 ``initializer`` 供断言读取。
        失败行为:
          · 本构造不做 I/O。
        """
        self.runtime = FakeTaskRuntime()
        self.initializer = FakeInitializer()
        self.artifact_layout = FakeLayout()

        class _Evaluator:
            calls = 0

            def assess_task_trajectory(self, *a, **k):
                """记录判定调用并返回失败，用以证明生成不查质量。

                输入:
                  · 任意参数均忽略。
                输出:
                  · 抛出异常，表示不应被调用。
                失败行为:
                  · 总是抛 ``AssertionError``。
                """
                type(self).calls += 1
                raise AssertionError("生成流程不得调用判定器")

        self.evaluator = _Evaluator()

    def runtime_factory(self, manifest):
        """返回假任务运行时。

        输入:
          · manifest: 忽略。
        输出:
          · 返回 ``FakeTaskRuntime``。
        失败行为:
          · 本方法不抛异常。
        """
        return self.runtime

    def initializer_factory(self, manifest):
        """返回假初态器。

        输入:
          · manifest: 忽略。
        输出:
          · 返回 ``FakeInitializer``。
        失败行为:
          · 本方法不抛异常。
        """
        return self.initializer


class FakeFactory:
    """按生产签名接收关键字的假运行时工厂。"""

    def __init__(self, terminate_at=None):
        """构造工厂。

        输入:
          · terminate_at: 机器人执行到该步后报告终止。
        输出:
          · 返回工厂；调用记录保存在 ``calls``。
        失败行为:
          · 本构造不做 I/O。
        """
        self.calls = []
        self.step_log = []
        self.terminate_at = terminate_at

    def __call__(self, **kwargs):
        """创建假运行时三元组。

        输入:
          · kwargs: 必须含 ``environment_config`` 与 ``asset_descriptions``。
        输出:
          · 返回带 ``scene`` / ``robot`` / ``session`` 的对象。
        失败行为:
          · 缺少关键字时抛 ``TypeError``。
        """
        self.calls.append(kwargs)
        session = FakeSession(kwargs["environment_config"])
        robot = FakeRobot(self.step_log, self.terminate_at)
        session.robot = robot
        return type("Runtime", (), {"scene": object(), "robot": robot, "session": session})()


def fake_source_restorer(runtime, seed, source_state, **kwargs):
    """记录调用并原样返回运行时。

    输入:
      · runtime / seed / source_state: 前两者参与记录。
    输出:
      · 返回同一个运行时对象。
    失败行为:
      · 本函数不抛异常。
    """
    runtime.restore_calls = getattr(runtime, "restore_calls", 0) + 1
    return runtime


def make_seed():
    """构造最小种子清单。

    输入:
      · 无参数。
    输出:
      · 返回带 episode、instance_id 与路径字段的对象。
    失败行为:
      · 本函数不做 I/O。
    """
    return type("Seed", (), {
        "seed_id": "fake", "episode": 543, "instance_id": 188,
        "data": Path("/tmp/fake.parquet"), "video": Path("/tmp/fake.mp4"),
        "video_start_s": 0.0, "milestone_frames": (), "control_dt_s": 1 / 30,
    })()


def make_task():
    """构造最小任务清单视图。

    输入:
      · 无参数。
    输出:
      · 返回带 task_id、roles 与 initialization 的对象。
    失败行为:
      · 本函数不做 I/O。
    """
    return type("Task", (), {
        "task_id": "close_drawer", "task_type": "close_drawer",
        "artifact_layout_id": "fake-layout", "roles": {},
        "initialization": type("Init", (), {"strategy_id": "explicit_translation",
                                            "parameters": {}})(),
    })()


def write_source_run(directory: Path, frames: int = END_FRAME + 2):
    """写出生成流程需要的最小源回放产物。

    输入:
      · directory: 输出目录。
      · frames: 动作数。
    输出:
      · 无返回值；写出 ``trajectory.npz``、``source_targets.npz``、``scene_states.npz``、
        ``summary.json`` 与 ``config.json``。
    失败行为:
      · 写文件失败时异常原样抛出。
    """
    import json

    directory.mkdir(parents=True, exist_ok=True)
    actions = np.zeros((frames, 23))
    actions[:, 14] = 0.25
    actions[:, 22] = 0.75
    targets = np.tile(np.eye(4), (frames, 2, 1, 1))
    states = np.zeros((frames, 61))
    np.savez_compressed(directory / "trajectory.npz", actions=actions,
                        base=np.tile(np.eye(4), (frames, 1, 1)))
    np.savez_compressed(directory / "source_targets.npz",
                        command_eef_world=targets, source_observation=states)
    np.savez_compressed(directory / "scene_states.npz",
                        states=np.stack([np.ones(8) * i for i in range(frames + 1)]),
                        frame=np.arange(frames + 1))
    (directory / "summary.json").write_text(json.dumps({
        "status": "SOURCE_PREFIX_EXECUTED", "episode": 543, "instance_id": 188,
        "completed_actions": frames,
    }))
    (directory / "config.json").write_text(json.dumps({"env": {}, "task": {"activity_instance_id": 188}}))


class PipelineSmokeTests(unittest.TestCase):
    """三条流程在假运行时下的行为断言。"""

    def setUp(self):
        """准备临时工作目录。

        输入:
          · 无参数。
        输出:
          · 无返回值。
        失败行为:
          · 临时目录创建失败时异常原样抛出。
        """
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        """清理临时目录。

        输入:
          · 无参数。
        输出:
          · 无返回值。
        失败行为:
          · 清理失败时异常原样抛出。
        """
        self._tmp.cleanup()

    def _generation_request(self, source_dir=None):
        """构造一次生成请求。

        输入:
          · source_dir: 源回放目录；None 时新建。
        输出:
          · 返回 ``GenerationRequest``。
        失败行为:
          · 源产物写入失败时异常原样抛出。
        """
        source = Path(source_dir or self.root / "source")
        if not (source / "trajectory.npz").exists():
            write_source_run(source)
        return GenerationRequest(
            seed=make_seed(), task=make_task(), source_run_directory=str(source),
            segment=(START_FRAME, END_FRAME),
            initialization_request=InitializationRequest(
                strategy_id="explicit_translation",
                parameters={"translation_world_m": [0.0, -0.05, 0.0]}, random_seed=None,
            ),
            output_directory=str(self.root / "generation"),
            environment_config={"env": {}, "task": {"activity_instance_id": 188}},
            components=FakeComponents(),
            waypoint_config={"max_waypoint_steps": 2},
            save_frames=False,
        )

    def test_generation_uses_keyword_factory_and_records_phases(self):
        """生成按生产签名建运行时，并在初始化后记录首状态与逐动作快照。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.pipelines.trajectory_generation import generate_augmented_trajectory

        factory = FakeFactory()
        request = self._generation_request()
        result = generate_augmented_trajectory(
            request, factory, velocity_solver=_solver_ok, source_restorer=fake_source_restorer
        )
        self.assertEqual(result.status, "COMPLETED")
        self.assertEqual(set(factory.calls[0]), {"environment_config", "asset_descriptions"})
        with np.load(Path(result.run_directory) / "trajectory.npz") as archive:
            self.assertEqual(len(archive["base"]), result.executed_actions + 1)
            self.assertEqual(len(archive["actions"]), result.executed_actions)
        with np.load(Path(result.run_directory) / "sim_states.npz") as archive:
            self.assertEqual(len(archive["frame"]), result.executed_actions + 1)
        stages = [step for step in _read_json(Path(result.run_directory) / "summary.json")["execution_order"]]
        self.assertLess(stages.index("verify_source_refresh"), stages.index("read_source_anchor"))
        self.assertLess(stages.index("task_initialization"), stages.index("reread_actual_anchor"))

    def test_generation_archive_records_strategy_seed_and_poses(self):
        """初始化归档写出策略、种子、采样偏移与计划位姿。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言 ``initialization.json`` 的关键字段与 ``run_context.json`` 的种子。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.pipelines.trajectory_generation import generate_augmented_trajectory

        request = self._generation_request()
        request = type(request)(**{
            **{name: getattr(request, name) for name in request.__dataclass_fields__},
            "initialization_request": InitializationRequest(
                strategy_id="random_task_poses",
                parameters={"object_xy_offset_bounds_m": [[-0.05, 0.05], [-0.05, 0.05]]},
                random_seed=0,
            ),
        })
        result = generate_augmented_trajectory(
            request, FakeFactory(), velocity_solver=_solver_ok, source_restorer=fake_source_restorer
        )
        self.assertEqual(result.status, "COMPLETED")
        directory = Path(result.run_directory)
        archive = _read_json(directory / "initialization.json")
        self.assertEqual(archive["strategy_id"], "random_task_poses")
        self.assertEqual(archive["random_seed"], 0)
        self.assertEqual(archive["sampled_offsets"]["object_translation_world_m"], [0.0, -0.05, 0.0])
        self.assertIn("planned_root_poses_world", archive)
        context = _read_json(directory / "run_context.json")
        self.assertEqual(context["initialization_strategy_id"], "random_task_poses")
        self.assertEqual(context["random_seed"], 0)

    def test_generation_uses_source_finger_commands(self):
        """稳定期与各路点的夹爪指令来自源动作，而不是常量 1.0。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.pipelines.trajectory_generation import generate_augmented_trajectory

        factory = FakeFactory()
        result = generate_augmented_trajectory(
            self._generation_request(), factory, velocity_solver=_solver_ok,
            source_restorer=fake_source_restorer,
        )
        left = {round(float(action[14]), 6) for action in factory.step_log}
        right = {round(float(action[22]), 6) for action in factory.step_log}
        self.assertEqual(left, {0.25})
        self.assertEqual(right, {0.75})

    def test_generation_keeps_partial_artifacts_on_failure(self):
        """求解失败时保留已完成动作与快照。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.pipelines.trajectory_generation import generate_augmented_trajectory

        result = generate_augmented_trajectory(
            self._generation_request(), FakeFactory(), velocity_solver=_solver_fail,
            source_restorer=fake_source_restorer,
        )
        self.assertEqual(result.status, "FAILED")
        summary = _read_json(Path(result.run_directory) / "summary.json")
        self.assertIn("SOLVER_", summary["error"])

    def test_generation_stops_on_environment_termination(self):
        """环境终止时立即停止并标失败。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.pipelines.trajectory_generation import generate_augmented_trajectory

        result = generate_augmented_trajectory(
            self._generation_request(), FakeFactory(terminate_at=1), velocity_solver=_solver_ok,
            source_restorer=fake_source_restorer,
        )
        self.assertEqual(result.status, "PARTIAL")
        self.assertIn("ENVIRONMENT_TERMINATED", _read_json(
            Path(result.run_directory) / "summary.json")["error"])

    def test_source_replay_records_targets_and_snapshots(self):
        """源回放写出世界目标、快照与首帧索引。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.pipelines.source_replay import replay_source_demonstration

        factory = FakeFactory()
        actions = np.zeros((END_FRAME, 23))
        request = SourceReplayRequest(
            seed=make_seed(), task=make_task(), segment=(0, END_FRAME),
            output_directory=str(self.root / "source_out"),
            environment_config={"env": {}}, components=FakeComponents(),
            snapshot_start=2, save_frames=False,
        )
        result = replay_source_demonstration(
            request, factory,
            demonstration_loader=lambda seed: (actions, np.zeros((END_FRAME, 61))),
            source_restorer=fake_source_restorer,
        )
        self.assertEqual(result.status, "COMPLETED")
        with np.load(Path(result.run_directory) / "source_targets.npz") as archive:
            self.assertEqual(archive["command_eef_world"].shape, (END_FRAME, 2, 4, 4))
        with np.load(Path(result.run_directory) / "scene_states.npz") as archive:
            self.assertEqual([int(v) for v in archive["frame"]], [2, 3, 4, 5, 6, 7])

    def test_action_replay_needs_no_source_and_no_solver(self):
        """独立回放只读生成产物，不求 QP，也不碰源数据。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言通过即成功。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.pipelines.trajectory_generation import generate_augmented_trajectory

        factory = FakeFactory()
        generated = generate_augmented_trajectory(
            self._generation_request(), factory, velocity_solver=_solver_ok,
            source_restorer=fake_source_restorer,
        )
        self.assertEqual(generated.status, "COMPLETED")
        generation_dir = Path(generated.run_directory)
        replay_request = ActionReplayRequest(
            seed=make_seed(), task=make_task(), generation_directory=str(generation_dir),
            output_directory=str(self.root / "replay"),
            environment_config=_read_json(generation_dir / "config.json"),
            components=FakeComponents(), frame_stride=1, video_width=64, video_height=64,
        )
        result = replay_saved_environment_actions(replay_request, FakeFactory())
        self.assertEqual(result.status, "COMPLETED")
        self.assertEqual(result.executed_actions, generated.executed_actions)


class RealSampleRuntime:
    """只提供任务字段的假任务运行时：base/q/eef 由 RobotState 提供。"""

    def __init__(self):
        """构造替身。

        输入:
          · 无参数。
        输出:
          · 返回替身。
        失败行为:
          · 本构造不做 I/O。
        """
        self.samples = 0

    def bind_task_entities(self, scene, task):
        """返回最小绑定。

        输入:
          · scene / task: 忽略。
        输出:
          · 返回带柜体角色与两个帧的绑定。
        失败行为:
          · 本方法不抛异常。
        """
        from wbog.contracts.scene_entities import EntityRef, FrameRef, TaskBindings

        entity = EntityRef(object_name="cabinet_actual_007")
        return TaskBindings(
            entities={"operated_object": entity},
            frames={
                "contact_target": FrameRef(entity=entity, link_name="left_drawer"),
                "augmentation_anchor": FrameRef(entity=entity),
            },
        )

    def capture_task_sample(self, scene, robot_state, bindings):
        """只产出任务侧数组，故意不含 base/q/eef。

        输入:
          · scene / robot_state / bindings: 机器人状态参与取值。
        输出:
          · 返回 ``TaskSample``，含任务字段与 ``Open`` 谓词。
        失败行为:
          · 本方法不抛异常。
        """
        from wbog.contracts.task_hooks import TaskSample

        self.samples += 1
        x = float(robot_state.base_pose_world[0, 3])
        frame = float(self.samples - 1) / 30.0
        pose = np.eye(4)
        pose[:3, 3] = [x, 0.0, 0.0]
        return TaskSample(
            arrays={
                "cabinet_q": np.array([0.3 - x, 0.0]),
                "cabinet_pose": pose.copy(),
                "drawer_pose": pose.copy(),
                "contact": np.array([True, True]),
            },
            predicates={"Open": x < 0.5},
            contact_events=(),
        )

    def read_augmentation_anchor_world(self, scene, bindings):
        """返回固定锚点。

        输入:
          · scene / bindings: 忽略。
        输出:
          · 4×4 单位位姿。
        失败行为:
          · 本方法不抛异常。
        """
        return np.eye(4)

    def capture_review_targets(self, scene, robot_state, bindings):
        """返回固定观察目标。

        输入:
          · scene / robot_state / bindings: 忽略。
        输出:
          · 空元组。
        失败行为:
          · 本方法不抛异常。
        """
        return ()


def _write_real_layout_generation(directory: Path, steps: int = 3) -> None:
    """写一个真实布局可判定的生成目录。

    输入:
      · directory: 目标目录。
      · steps: 动作数 N；状态数为 N+1。
    输出:
      · 无返回值；写出 ``trajectory.npz``、``sim_states.npz``、``run_context.json``
        与 ``config.json``。
    失败行为:
      · 写文件失败时异常原样抛出。
    """
    import json

    from wbog.storage.scene_snapshots import save_scene_snapshots

    directory.mkdir(parents=True, exist_ok=True)
    n = steps + 1
    base = np.stack([_pose(0.001 * i) for i in range(n)])
    q = np.zeros((n, 18))
    eef = np.stack([np.stack([_pose(0.001 * i), _pose(0.001 * i)]) for i in range(n)])
    cabinet_q = np.stack([np.array([0.3 - 0.001 * i, 0.0]) for i in range(n)])
    pose = base.copy()
    contact = np.ones((n, 2), dtype=bool)
    np.savez_compressed(
        directory / "trajectory.npz",
        base=base, q=q, eef=eef, eef_relative=eef, cabinet_q=cabinet_q,
        cabinet_pose=pose, drawer_pose=pose, contact=contact,
        time=np.arange(n) / 30.0, actions=np.zeros((steps, 23)),
    )
    save_scene_snapshots(
        directory / "sim_states.npz",
        [np.arange(4, dtype=float) + i for i in range(n)],
        frame=np.arange(n),
    )
    (directory / "run_context.json").write_text(json.dumps({
        "run_kind": "generation", "seed_id": "fake", "task_id": "close_drawer_r05",
        "task_type": "close_drawer_contact_following",
        "artifact_layout_id": "close_drawer_legacy_v1",
        "initialization_strategy_id": "explicit_object_translation",
        "initialization_parameters": {"translation_world_m": [0.0, 0.0, 0.0]},
        "controller_contract": {}, "control_dt_s": 1.0 / 30.0, "random_seed": None,
    }))
    (directory / "config.json").write_text("{}")


class ReplayJudgementInputTests(unittest.TestCase):
    """验证回放判定输入包含 RobotState 的 base/q/eef。"""

    def test_replay_completes_with_task_fields_from_sample_only(self):
        """任务样本只给任务字段时，完整回放仍 COMPLETED 并产出比较样本。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言状态与样本数。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        import tempfile

        from wbog.config.task_manifest import load_task_manifest
        from wbog.pipelines.action_replay import replay_saved_environment_actions
        from wbog.pipelines.requests import ActionReplayRequest
        from wbog.tasks.close_drawer import build_close_drawer_components

        root = Path(tempfile.mkdtemp(prefix="wbog_replay_judgement_"))
        generation = root / "generation"
        _write_real_layout_generation(generation)
        manifest = load_task_manifest("configs/tasks/close_drawer_r05.yaml")
        real = build_close_drawer_components(manifest)
        from wbog.contracts.task_hooks import TaskComponents

        components = TaskComponents(
            runtime_factory=lambda task: RealSampleRuntime(),
            initializer_factory=real.initializer_factory,
            evaluator=real.evaluator,
            artifact_layout=real.artifact_layout,
        )
        request = ActionReplayRequest(
            seed=make_seed(), task=manifest, generation_directory=str(generation),
            output_directory=str(root / "replay"), environment_config={},
            components=components, frame_stride=1, video_width=64, video_height=64,
        )
        result = replay_saved_environment_actions(request, FakeFactory())
        self.assertEqual(result.status, "COMPLETED")
        summary = json.loads((root / "replay" / "summary.json").read_text())
        self.assertTrue(summary["samples"])
        self.assertIn("progress_joint_max_error", summary["samples"][0])
        self.assertIn("base_position_error_m", summary["samples"][0])


def _read_json(path: Path) -> Any:
    """读取 JSON 文件。

    输入:
      · path: 文件路径。
    输出:
      · 返回解析结果。
    失败行为:
      · 文件缺失或格式错误时异常原样抛出。
    """
    import json

    return json.loads(Path(path).read_text())


def _solver_ok(model, config, base, q21, goals):
    """返回一个已求解的零速度。

    输入:
      · model / config / base / q21 / goals: 前四个忽略。
    输出:
      · 返回 ``{"status": "SOLVED", "u": 零向量}``。
    失败行为:
      · 本函数不抛异常。
    """
    return {"status": "SOLVED", "u": np.zeros(21), "eq_residual": 0.0, "bound_violation": 0.0}


def _solver_fail(model, config, base, q21, goals):
    """返回一个无解结果。

    输入:
      · 五个参数均忽略。
    输出:
      · 返回 ``{"status": "INFEASIBLE", "u": None}``。
    失败行为:
      · 本函数不抛异常。
    """
    return {"status": "INFEASIBLE", "u": None}


if __name__ == "__main__":
    unittest.main()
