"""轨迹记录、运行上下文与存档布局的接口类型。

本模块声明"一段运行怎么被描述和保存"：机器人状态包含哪些量、只读轨迹数组怎么取、运行上下文记录什么、任务布局怎样声明字段与编码判定结果。

依赖方向：只依赖标准库与 NumPy 数组类型。``storage/`` 实现落盘与加载，``evaluation/``与 ``pipelines/`` 消费本模块的类型。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np


class TrajectoryFormatError(ValueError):
    """轨迹文件缺字段、形状不符或长度不一致时抛出。

    不得用默认零数组、空字典或单位矩阵补齐缺失内容冒充实测数据。
    """


#: 末端顺序。所有 (2, 4, 4) 的末端数组都按此顺序排列。
END_EFFECTOR_ORDER = ("left", "right")

#: 数组长度归属。``state`` 为 N+1 项，``action`` 为 N 项。
LENGTH_BASES = ("state", "action")

#: 轨迹种类，决定任务样本的字段集合与长度归属。
RUN_KINDS = ("source", "generation", "replay")


@dataclass(frozen=True)
class TaskSample:
    """某一时刻的任务状态。

    属性:
      · arrays: 任务数组名到固定形状数值的映射。形状在一次运行内不得变化；各字段的形状尾由 ``TaskArtifactLayout.describe_array_fields`` 声明。
      · predicates: 谓词名到布尔值的映射，例如抽屉是否 ``Open``。
      · contact_events: 可 JSON 序列化的接触事件元组。源回放查整柜、生成与回放查运动 link，两者语义不同，不能在这一层统一。

    本类型不含 OmniGibson 句柄，可跨进程传递与落盘。``frozen`` 只禁止字段重绑定，内部数组与字典仍可被持有者改；消费者不得修改借入数据，实现若要强制只读须自行复制并单独测试。
    """

    arrays: Mapping[str, np.ndarray]
    predicates: Mapping[str, bool] = field(default_factory=dict)
    contact_events: tuple[Mapping[str, object], ...] = ()


@dataclass(frozen=True)
class MetricColumn:
    """扫描汇总里的一列指标。

    属性:
      · column: 汇总表列名。
      · unit: 单位，纯量写 ``-``。
      · metric_key: 在 ``TaskAssessment.metrics`` 里取值的键名。
      · description: 中文说明，写进报告表头。

    读取方按键名取值，不解析任意表达式，也不对整个报告猜路径。
    """

    column: str
    unit: str
    metric_key: str
    description: str


@dataclass(frozen=True)
class TaskAssessment:
    """一段轨迹的任务级判定结果。

    属性:
      · criterion_id: 判据标识，由任务自己的判定器定义，通用层只透传不改写。
      · passed: 任务判据是否通过。
      · subtask_success: 子任务是否完成，与 ``passed`` 分别保留。
      · checks: 逐项布尔检查。
      · thresholds: 本次实际使用的阈值，单位随判据定义。
      · metrics: 指标名到数值的映射，单位由 ``MetricColumn`` 声明。
      · detail: 更细的结果（接触段、子窗口等），必须可 JSON 序列化。

    本类型由任务判定器产出，写文件由 ``TaskArtifactLayout.encode_task_assessment`` 负责。
    """

    criterion_id: str
    passed: bool
    subtask_success: bool
    checks: Mapping[str, bool]
    thresholds: Mapping[str, float]
    metrics: Mapping[str, float]
    detail: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class RobotState:
    """某一时刻的机器人实测状态。

    属性:
      · base_pose_world: (4, 4) 底盘世界位姿，平移单位 m。
      · controlled_joint_positions: 18 维受控关节位置，顺序为躯干 4 + 左臂 7 + 右臂 7。
      · all_joint_positions: 全部关节位置，顺序由机器人模型决定。
      · eef_poses_world: 形状 (2, 4, 4) 的末端世界位姿，按 ``END_EFFECTOR_ORDER``。
      · eef_poses_relative: 形状 (2, 4, 4) 的末端相对位姿，参考系固定为原``robot.get_relative_eef_pose(arm)`` 的定义，记录方不得另定基准。

    全身求解配置向量由 R1Pro 层显式组装为"前三项占位零 + 18 个实际关节位置"，底盘世界位姿另外传递；不得把前三项当作底盘位置或实测速度。
    """

    base_pose_world: np.ndarray
    controlled_joint_positions: np.ndarray
    all_joint_positions: np.ndarray
    eef_poses_world: np.ndarray
    eef_poses_relative: np.ndarray


@dataclass(frozen=True)
class ArrayFieldSpec:
    """一个轨迹数组字段的形状与长度约定。

    属性:
      · name: 数组名，例如 ``base``、``actions``。
      · dtype: NumPy dtype 字符串。
      · shape_tail: 单帧形状，例如 ``(4, 4)``；纯量字段为空元组。
      · length_basis: 取 ``LENGTH_BASES`` 之一，声明该字段是 N 项还是 N+1 项。
      · run_kinds: 需要该字段的轨迹种类；不在其中的种类不要求补齐。
    """

    name: str
    dtype: str
    shape_tail: tuple[int, ...]
    length_basis: str
    run_kinds: tuple[str, ...]


@dataclass(frozen=True)
class TrajectoryArrays:
    """只读的轨迹数组集合。

    属性:
      · arrays: 数组名到数组的映射，加载后不再修改。

    旧 source、generation、replay 的字段集合并不相同；调用方按任务布局声明的字段访问，不要假设三个阶段都有同一套键。

    ``frozen`` 只禁止字段重绑定，不使内部数组变成物理只读。这里的"只读"是契约要求：消费者不得修改借入数据；实现若需要强制只读，必须自己复制或返回只读视图，并为此单独给出边界与测试，不能拿 frozen 当证据。
    """

    arrays: Mapping[str, np.ndarray]

    def __getitem__(self, name: str) -> np.ndarray:
        try:
            return self.arrays[name]
        except KeyError as exc:
            raise TrajectoryFormatError(f"轨迹缺少数组: {name}") from exc

    def files(self) -> tuple[str, ...]:
        """列出全部数组名。

        输出: 返回按名称排序的元组。
        失败行为: 本方法不做 I/O，正常路径不抛异常。
        """
        return tuple(sorted(self.arrays))

    def __contains__(self, name: str) -> bool:
        return name in self.arrays


@dataclass(frozen=True)
class RunContext:
    """一次运行的解析后身份，用于离线重检与独立回放。

    属性:
      · run_kind: 取 ``source``／``generation``／``replay``。
      · seed_id: 种子标识。
      · task_id: 任务标识。
      · task_type: 任务类型标识。
      · artifact_layout_id: 存档布局标识，例如 ``close_drawer_legacy_v1``。
      · initialization_strategy_id: 本次使用的初始化策略。
      · initialization_parameters: 该策略的请求参数。
      · controller_contract: 控制器契约（维度、缩放、周期来源）。
      · control_dt_s: 控制周期，单位 s。
      · random_seed: 随机初始化策略的种子；显式策略为 None。零是合法种子，不用 0 顶替缺值。

    本类型写入 ``run_context.json``，不含任何 live 仿真对象。旧保留区没有该文件，读取时按明确的旧布局识别，不写回文件。
    """

    run_kind: str
    seed_id: str
    task_id: str
    task_type: str
    artifact_layout_id: str
    initialization_strategy_id: str
    initialization_parameters: Mapping[str, object]
    controller_contract: Mapping[str, object]
    control_dt_s: float
    random_seed: int | None = None


def make_run_context(
    run_kind: str,
    request: Any,
    *,
    control_dt_s: float,
    initialization: Any = None,
    generation_context: Mapping[str, Any] | None = None,
    controller_contract: Mapping[str, Any] | None = None,
) -> RunContext:
    """Build one RunContext for source, generation and replay runs alike.

    Inputs:
      · run_kind: ``source`` / ``generation`` / ``replay``.
      · request: object carrying ``seed`` and ``task`` (attribute access, no type dependency).
      · initialization: the request's initialization request, when the kind is generation.
      · generation_context: saved ``run_context.json`` for replay; its fields take precedence.
      · controller_contract: the real control contract when known; empty mapping otherwise.
    Output: a RunContext with every field sourced explicitly.
    Failure: KeyError on a required generation_context field; AttributeError on a missing request field.
    """
    prior = generation_context or {}
    seed = getattr(request, "seed", None)
    task = getattr(request, "task", None)
    seed_id = str(prior.get("seed_id", getattr(seed, "seed_id", "")))
    task_id = str(prior.get("task_id", getattr(task, "task_id", "")))
    task_type = str(prior.get("task_type", getattr(task, "task_type", "")))
    layout_id = str(prior.get("artifact_layout_id", getattr(task, "artifact_layout_id", "")))

    if run_kind == "generation":
        strategy = str(initialization.strategy_id) if initialization is not None else "identity"
        parameters = dict(initialization.parameters) if initialization is not None else {}
        random_seed = initialization.random_seed if initialization is not None else None
    elif run_kind == "replay":
        strategy = str(prior.get("initialization_strategy_id", "identity"))
        parameters = dict(prior.get("initialization_parameters", {}))
        raw_seed = prior.get("random_seed")
        random_seed = None if raw_seed is None else int(raw_seed)
    else:  # source replay always records identity
        strategy = "identity"
        parameters = {}
        random_seed = None

    contract = prior.get("controller_contract", {}) if prior else {}
    if controller_contract is not None:
        contract = controller_contract
    return RunContext(
        run_kind=run_kind,
        seed_id=seed_id,
        task_id=task_id,
        task_type=task_type,
        artifact_layout_id=layout_id,
        initialization_strategy_id=strategy,
        initialization_parameters=parameters,
        controller_contract=dict(contract),
        control_dt_s=float(prior.get("control_dt_s", control_dt_s)),
        random_seed=random_seed,
    )


#: 通用层独占的摘要字段。任务布局不得通过 ``encode_execution_summary`` 改写这些值。
COMMON_EXECUTION_FIELDS = frozenset({
    "stage", "status", "executed_actions", "completed_waypoints", "source_waypoints",
    "wall_seconds", "source", "source_episode", "source_instance", "segment",
    "source_start_frame", "source_end_frame", "translation", "max_steps",
    "execution_order", "error", "traceback", "artifact_write_error",
    "restored_after_refresh_error", "max_qp_equality_residual", "max_qp_bound_violation",
    "solver_failure", "failed_waypoint", "termination_info", "scope", "target_semantics",
})


def merge_execution_summary(
    summary: dict[str, object],
    task_fields: Mapping[str, object],
    reserved: frozenset[str] = COMMON_EXECUTION_FIELDS,
) -> None:
    """把任务侧摘要字段并入运行摘要，拒绝覆盖通用字段。

    输入:
      · summary: 运行摘要字典，就地修改。
      · task_fields: 布局 ``encode_execution_summary`` 给出的字段。
      · reserved: 通用层独占字段集合。
    失败行为: 任务字段命中保留名时抛 ``ValueError``，避免任务改写执行状态或输入身份。
    """
    for name, value in task_fields.items():
        if name in reserved:
            raise ValueError(f"任务摘要不得覆盖通用字段: {name}")
        summary[name] = value


@dataclass(frozen=True)
class IntegrityReport:
    """通用结构与映射检查的结果。

    属性:
      · checks: 检查名到检查值（布尔、数值或结构）的映射。
      · passed: 全部通用检查是否通过。

    本类型不含任务判据；抽屉关闭、接触跟随等结论由 ``TaskAssessment`` 承载。
    """

    checks: Mapping[str, object]
    passed: bool


@runtime_checkable
class TrajectoryRecorder(Protocol):
    """按 N／N+1 语义增量记录一段运行。

    实现可用普通记录器类，不需要线程或写入服务。记录顺序由调用方保证；异常退出时已记录部分仍需落盘。
    """

    def append_initial_state(self, robot_state: RobotState, task_sample: TaskSample, snapshot: object) -> None:
        """记录第一帧状态。

        输入:
          · robot_state: 首帧机器人实测状态。
          · task_sample: 首帧任务样本。
          · snapshot: 首帧场景快照。
        失败行为: 已存在动作记录时抛 ``TrajectoryFormatError``：初始化只能在无动作时执行一次。
        """
        ...

    def append_executed_step(
        self,
        action: np.ndarray,
        next_robot_state: RobotState,
        next_task_sample: TaskSample,
        snapshot: object,
        generation_diagnostics: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        """记录一步实际执行的结果。

        输入:
          · action: 实际交给环境的 23 维动作。
          · next_robot_state: 执行后的机器人实测状态。
          · next_task_sample: 执行后的任务样本。
          · snapshot: 执行后的场景快照，可为 None。
          · generation_diagnostics: 生成阶段的目标、速度解与源帧号；回放阶段为 None。
        失败行为: 动作或状态形状不符、或诊断数组长度与动作数不一致时抛 ``TrajectoryFormatError``。
        """
        ...

    def save_partial_run_artifacts(
        self, run_directory: str, summary: Mapping[str, object], context: RunContext
    ) -> None:
        """把已完成部分落盘。

        输入:
          · run_directory: 输出目录。
          · summary: 摘要字典。
          · context: 运行上下文。
        失败行为: 目录不可写时向上抛出 OSError，不吞掉。
        """
        ...


@runtime_checkable
class TaskArtifactLayout(Protocol):
    """一个任务的存档字段与编解码规则。

    通用层只通过本接口判断"这段运行该有哪些字段、该写成什么形状"，不硬编码抽屉字段。
    """

    def describe_array_fields(self, run_kind: str) -> tuple[ArrayFieldSpec, ...]:
        """声明某类运行需要哪些数组字段。

        输入: run_kind: 取 ``RUN_KINDS`` 之一。
        输出: 返回字段说明元组；各阶段字段集合可以不同，不要求补齐到同一套。
        失败行为: 未知运行类型时抛 ``TrajectoryFormatError``。
        """
        ...

    def encode_task_sample(self, task_sample: TaskSample, run_kind: str) -> Mapping[str, np.ndarray]:
        """把任务样本编码成待写入的数组映射。

        输入:
          · task_sample: 某时刻的任务样本。
          · run_kind: 运行种类。
        输出: 返回数组名到数组的映射，须与 ``describe_array_fields`` 一致。
        失败行为: 样本缺必需数组或形状不符时抛 ``TrajectoryFormatError``。
        """
        ...

    def encode_task_contact_events(self, task_sample: TaskSample, run_kind: str) -> object:
        """把任务样本里的接触事件编码成 JSON 可序列化结构。

        输入:
          · task_sample: 任务样本。
          · run_kind: 运行种类。
        输出: 返回可落盘的接触事件结构，保留源整物体与生成运动 link 的区别。
        失败行为: 事件结构不可序列化时抛 ``TrajectoryFormatError``。
        """
        ...

    def compare_task_progress(self, reference: object, replay: object) -> Mapping[str, float]:
        """比较生成与回放的机构推进量，给出通用跟踪误差。

        输入:
          · reference: 生成侧只读轨迹视图。
          · replay: 回放侧只读轨迹视图。
        输出: 返回 ``{"progress_joint_max_error": 米}``；任务可另加旧字段供旧报告使用。
        失败行为: 两侧缺该任务的推进数组时抛 ``TrajectoryFormatError``。
        """
        ...

    def normalize_replay_samples(self, samples: object) -> list:
        """把历史回放摘要里的误差字段归一化成本轮使用的通用字段。

        输入: samples: 回放摘要的 ``samples`` 列表，可能是旧字段集合。
        输出: 返回新列表；每项补上通用字段并保留原有键，无法转换的项原样返回。
        失败行为: 输入不是列表时抛 ``TrajectoryFormatError``。
        """
        ...

    def encode_execution_summary(self, task_sample: TaskSample) -> Mapping[str, object]:
        """把已经观测到的任务状态编码进运行摘要。

        输入: task_sample: 本次运行的末次任务样本；只读，不调用验收器。
        输出: 返回任务侧摘要字段，例如由 ``Open`` 谓词得出的闭合标志；没有可写字段时返回空映射。
        失败行为: 样本缺该任务声明要用的谓词时抛 ``TrajectoryFormatError``，不得用默认值冒充读数。
        """
        ...

    def decode_task_trace(self, trajectory_arrays: TrajectoryArrays, run_kind: str) -> object:
        """把只读轨迹数组解码成任务判定视图。

        输入:
          · trajectory_arrays: 已加载的轨迹数组。
          · run_kind: 运行种类。
        输出: 返回任务判定所需的只读视图。
        失败行为:
          · 缺必需字段时抛 ``TrajectoryFormatError``；不用默认零数组填补。
        """
        ...

    def encode_task_assessment(self, task_assessment: TaskAssessment) -> Mapping[str, object]:
        """把任务判定编码成旧 CLI 要求的 JSON 字典。

        输入: task_assessment: 任务判定结果。
        输出: 返回可落盘的字典，字段集合由任务决定。
        失败行为: 判定结果缺必需字段时抛 ``TrajectoryFormatError``。
        """
        ...

    def encode_task_replay_comparison(self, comparison: Mapping[str, object]) -> Mapping[str, object]:
        """把回放任务一致性结果编码成报告字段。

        输入: comparison: 任务判定器给出的比较结果。
        输出: 返回可落盘的字典，字段集合由任务决定。
        失败行为: 输入含不可序列化值时抛 ``TrajectoryFormatError``。
        """
        ...

    def encode_run_acceptance(
        self, common_report: Mapping[str, object], task_report: Mapping[str, object]
    ) -> Mapping[str, object]:
        """把通用结论与任务结论合成最终报告。

        输入:
          · common_report: 通用层结论。
          · task_report: 任务层结论。
        输出: 返回该任务布局的最终报告字典；通用结论不得被任务编码器改写。
        失败行为: 两侧必需字段缺失时抛 ``TrajectoryFormatError``。
        """
        ...
