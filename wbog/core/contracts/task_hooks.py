"""任务组件的接口类型：记录、初始化、判定与注册。

本模块定义"一个任务要为通用流程提供什么"：怎么把一个时刻的任务状态取成样本、怎么把初始位姿改动计划化并校验、怎么离线判定一段轨迹、怎么声明扫描需要的指标列。

依赖方向：只依赖标准库与 NumPy 数组类型，不导入 OmniGibson、torch 或具体任务实现。``tasks/task_registry.py`` 用显式工厂表装配本模块的类型；``pipelines/`` 与``evaluation/`` 只依赖这里声明的接口，不按任务名分支。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Mapping, Protocol, runtime_checkable

import numpy as np

from wbog.core.contracts.scene_entities import (
    EntityPoseUpdate,
    EntityRef,
    RigidBodyPathPair,
    SceneAccess,
    TaskBindings,
)
from wbog.core.contracts.task_configuration import InitializationStrategySpec, TaskManifestView

if TYPE_CHECKING:
    from wbog.core.contracts.trajectory_records import RobotState


class UnsupportedInitializationStrategy(RuntimeError):
    """请求的初始化策略尚未实现时抛出。

    必须在开始修改场景之前抛出。不允许返回原场景并声称随机化成功，也不允许忽略不支持的参数（例如接受旋转参数后静默只做平移）。
    """


#: 本次实现覆盖的初始化策略。``identity`` 不移动实体；``explicit_object_translation``
#: 是既有 ``--translation`` 的正式名称，只平移被操作对象；``explicit_task_poses`` 同时给
#: 出被操作对象与机器人的平面偏移；``random_task_poses`` 按显式种子从区间独立采样两者。
INITIALIZATION_STRATEGIES = (
    "identity",
    "explicit_object_translation",
    "explicit_task_poses",
    "random_task_poses",
)


def validate_initialization_strategy(strategy_id: str) -> str:
    """Return ``strategy_id`` when it is implemented; reject it before any scene change.

    Input: strategy_id: an initialization strategy name from a manifest or CLI request.
    Output: the same strategy id, for callers that want a checked value.
    Failure: raises ``UnsupportedInitializationStrategy`` when the name is not implemented.
    """
    if strategy_id not in INITIALIZATION_STRATEGIES:
        raise UnsupportedInitializationStrategy(
            f"未实现的初始化策略: {strategy_id!r}；可用: {', '.join(INITIALIZATION_STRATEGIES)}"
        )
    return strategy_id


#: 轨迹种类，决定任务样本的字段集合与长度归属。
RUN_KINDS = ("source", "generation", "replay")


@dataclass(frozen=True)
class TaskSample:
    """某一时刻的任务状态。

    属性:
      · arrays: 任务数组名到固定形状数值的映射。形状在一次运行内不得变化；各字段的形状尾由 ``TaskArtifactLayout.describe_array_fields`` 声明。
      · predicates: 谓词名到布尔值的映射，例如抽屉是否 ``Open``。
      · contact_events: 可 JSON 序列化的接触事件元组。源回放查整柜、生成与回放查运动link，两者语义不同，不能在这一层统一。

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
class InitializationRequest:
    """一次初态改动的请求。

    属性:
      · strategy_id: 取 ``INITIALIZATION_STRATEGIES`` 之一。
      · parameters: 策略参数，例如显式平移的 ``translation_world_m``。
      · random_seed: 随机策略必须提供；非随机策略为 None。

    任务实现不得使用全局随机状态，随机数一律由调用方传入的生成器产生。
    """

    strategy_id: str
    parameters: Mapping[str, object] = field(default_factory=dict)
    random_seed: int | None = None


@dataclass(frozen=True)
class InitializationBaseline:
    """改动前的实测基线，用于计划与前后校验。

    属性:
      · root_poses_world: 角色名到 (4, 4) 世界位姿。
      · joint_positions: 角色名到关节位置数组。
      · contained_entities: 角色名到内部成员元组。
      · entities: 角色名到已绑定实体引用；计划阶段据此写出真实对象名，而不是回填角色名。
      · external_overlaps: 角色名到外部重叠的**刚体路径对**集合。
      · entity_baselines: 实体引用到数值型基线（``pose_world`` 刚体变换等）；随搬运的成员位姿
        存在这里，不能只留在初始化器的实例缓存里。

    重叠保留 ``RigidBodyPathPair`` 原始粒度，不合并成对象。同一面墙上新增另一个 link 的碰撞因此表现为新的路径对，未注册成任务角色的墙面或地面也能进入比较。

    全部取实测值；不得用配置里的请求值填充。
    """

    root_poses_world: Mapping[str, np.ndarray]
    joint_positions: Mapping[str, np.ndarray]
    contained_entities: Mapping[str, tuple[EntityRef, ...]]
    external_overlaps: Mapping[str, frozenset[RigidBodyPathPair]]
    entities: Mapping[str, EntityRef] = field(default_factory=dict)
    entity_baselines: Mapping[EntityRef, Mapping[str, object]] = field(default_factory=dict)


@dataclass(frozen=True)
class InitializationPlan:
    """待执行的初态改动计划。

    属性:
      · entity_pose_updates: 有序的根位姿更新，元素类型为 ``EntityPoseUpdate``。
      · robot_root_pose_world: 可选的机器人根位姿；None 表示不动。
      · settle_steps: 写完后保持机器人并推进的步数。
      · required_relations: 需要保持的任务关系描述，供前后校验使用。
      · zero_velocity_entities: 搬移后需要显式清零根速度与关节速度的实体；旧策略为空。
      · sampled_offsets: 本次实际采到的偏移，可 JSON 序列化；无采样时为空映射。
      · replay_physics_after_pose_write: 是否用“停止物理 → 写 USD 位姿与关节状态 →
        重播”的方式落地位姿。为 True 时物理端会在重播时重建碰撞几何，场景查询才能看到
        新位姿；旧策略保持 False，仍走运行态写入。

    本计划只描述改动，不执行；执行由通用层完成。元素类型必须写明，不能留裸 tuple 让调用者猜。
    """

    entity_pose_updates: tuple[EntityPoseUpdate, ...] = ()
    robot_root_pose_world: np.ndarray | None = None
    settle_steps: int = 0
    required_relations: tuple[Mapping[str, object], ...] = ()
    zero_velocity_entities: tuple[EntityRef, ...] = ()
    sampled_offsets: Mapping[str, object] = field(default_factory=dict)
    replay_physics_after_pose_write: bool = False


@dataclass(frozen=True)
class InitializationCheck:
    """一次初态合法性检查的结果。

    属性:
      · valid: 是否合法。
      · reason: 不合法时的原因；合法时为 ``ok``。
      · details: 逐项检查值与依据，必须可 JSON 序列化。
    """

    valid: bool
    reason: str
    details: Mapping[str, object] = field(default_factory=dict)


#: 初始化失败阶段。成功时为 None；稳定前拒绝记 ``before_settling``，不会伪造后置检查。
FAILURE_STAGES = (
    "planning",
    "apply_updates",
    "before_settling",
    "settling",
    "after_settling",
)


@dataclass(frozen=True)
class InitializationReport:
    """初态改动的完整记录，覆盖成功与各阶段失败。

    属性:
      · valid: 最终是否允许继续生成。
      · reason: 不通过的原因；通过时为 ``ok``。
      · failure_stage: 取 ``FAILURE_STAGES`` 之一；成功时为 None。
      · request: 原始请求。
      · requested_root_poses_world: 计划里请求写入的位姿。
      · applied_root_poses_world: 退出初始化时最后一次实际读回的位姿；阶段未到达或读取失败时只含已取得的部分，绝不填入请求值。
      · requested_robot_root_pose_world: 计划中的机器人根位姿；计划不动机器人时为 None。
      · applied_robot_root_pose_world: 退出初始化时实际读回的机器人根位姿；未请求或读取失败时为 None。
      · joint_positions_after_settling: 稳定后的实测关节位置；未经稳定时为 None，不能声称已有稳定后实测值。
      · settle_steps_executed: 实际完成的稳定步数；稳定前拒绝时为 0。
      · relation_checks: 关系检查结果，只含实际执行过的检查。
      · before_settling: 稳定前检查；未执行时为 None。
      · after_settling: 稳定后检查；因稳定前拒绝或其他原因未执行时为 None。

    None 只表示"该检查没有执行"，不能改写成"已检查且失败"。典型的稳定前拒绝形态是：``valid=False``、``failure_stage='before_settling'``、``settle_steps_executed=0``、``after_settling=None``、``joint_positions_after_settling=None``。
    """

    valid: bool
    reason: str
    request: InitializationRequest
    requested_root_poses_world: Mapping[str, np.ndarray]
    applied_root_poses_world: Mapping[str, np.ndarray]
    relation_checks: Mapping[str, bool]
    failure_stage: str | None = None
    settle_steps_executed: int = 0
    joint_positions_after_settling: Mapping[str, np.ndarray] | None = None
    before_settling: InitializationCheck | None = None
    after_settling: InitializationCheck | None = None
    requested_robot_root_pose_world: np.ndarray | None = None
    applied_robot_root_pose_world: np.ndarray | None = None


@runtime_checkable
class TaskRuntime(Protocol):
    """任务与场景的运行时适配：绑定实体、取任务样本、给出锚点与观察点。

    实例由工厂在真正执行场景流程时创建；离线加载不得调用工厂，也不得导入或启动仿真器。
    """

    def bind_task_entities(self, scene: SceneAccess, task_manifest: TaskManifestView) -> TaskBindings:
        """把配置里的角色与帧解析成实际实体。

        输入:
          · scene: 场景访问实现。
          · task_manifest: 已校验的任务配置。
        输出: 返回本次运行的绑定结果。
        失败行为: 角色缺失、对象不存在、link 缺失、谓词不支持时抛 ``SceneBindingError``。
        """
        ...

    def capture_task_sample(self, scene: SceneAccess, robot_state: RobotState, bindings: TaskBindings) -> TaskSample:
        """读取当前时刻的任务状态。

        输入:
          · scene: 场景访问实现。
          · robot_state: 机器人实测状态。
          · bindings: 本次运行的绑定结果。
        输出: 返回任务数组、谓词与接触事件；不求控制动作。
        失败行为: 必需数组或谓词读不到时抛 ``SceneBindingError``。
        """
        ...

    def read_augmentation_anchor_world(self, scene: SceneAccess, bindings: TaskBindings) -> np.ndarray:
        """读取用于搬运末端目标的实际锚点世界位姿。

        输入:
          · scene: 场景访问实现。
          · bindings: 本次运行的绑定结果。
        输出: 返回 (4, 4) 世界位姿，必须在初态改动之后重新读取。
        失败行为: 锚点帧不可读时抛 ``SceneBindingError``。
        """
        ...

    def read_review_focus_points_world(
        self, scene: SceneAccess, robot_state: RobotState, bindings: TaskBindings
    ) -> tuple[np.ndarray, ...]:
        """返回展示相机所需的观察目标点。

        输入:
          · scene: 场景访问实现。
          · robot_state: 机器人实测状态。
          · bindings: 本次运行的绑定结果。
        输出: 返回世界系观察点元组，顺序由任务决定。
        失败行为: 目标实体不可读时抛 ``SceneBindingError``。
        """
        ...


@runtime_checkable
class TaskInitializer(Protocol):
    """任务初态改动的计划与校验。

    调用顺序固定为：取基线 → 计划 → 通用层执行 → 稳定前检查 → 通用层稳定 →稳定后检查。本协议不执行写入，写入与推进由通用执行层负责。
    """

    def capture_initialization_baseline(
        self, scene: SceneAccess, bindings: TaskBindings
    ) -> InitializationBaseline:
        """读取改动前的实测基线。

        输入:
          · scene: 场景访问实现。
          · bindings: 本次运行的绑定结果。
        输出: 返回根位姿、关节位置、内部成员与外部重叠。
        失败行为: 任一必需读数缺失时抛 ``SceneBindingError``。
        """
        ...

    def plan_initial_state_updates(
        self, baseline: InitializationBaseline, request: InitializationRequest, rng: np.random.Generator
    ) -> InitializationPlan:
        """根据基线、请求与随机数生成器产生改动计划。

        输入:
          · baseline: 改动前实测基线。
          · request: 初始化请求。
          · rng: 显式传入的随机数生成器；非随机策略不得使用它。
        输出: 返回有序的位姿更新计划。
        失败行为:
          · 策略未实现或参数不受支持时抛 ``UnsupportedInitializationStrategy``；不得静默忽略参数或返回空计划冒充成功。
        """
        ...

    def check_initial_state_before_settling(
        self,
        scene: SceneAccess,
        bindings: TaskBindings,
        baseline: InitializationBaseline,
        plan: InitializationPlan,
    ) -> InitializationCheck:
        """在推进仿真之前检查改动是否可接受。

        输入:
          · scene: 场景访问实现。
          · bindings: 本次运行的绑定结果。
          · baseline: 改动前基线。
          · plan: 已执行的改动计划。
        输出: 返回检查结果；新增外部重叠必须在这一阶段被拒绝。
        失败行为:
          · 场景查询失败时抛 ``SceneBindingError``；本方法不推进仿真。
        """
        ...

    def check_initial_state_after_settling(
        self,
        scene: SceneAccess,
        bindings: TaskBindings,
        baseline: InitializationBaseline,
        plan: InitializationPlan,
    ) -> InitializationCheck:
        """在稳定步数执行之后检查关系是否保持。

        输入:
          · scene: 场景访问实现。
          · bindings: 本次运行的绑定结果。
          · baseline: 改动前基线。
          · plan: 已执行的改动计划。
        输出: 返回检查结果；内部物体关系丢失、根漂移或机构关节变化超限必须判为不合法。
        失败行为: 场景查询失败时抛 ``SceneBindingError``。
        """
        ...


@runtime_checkable
class TaskEvaluator(Protocol):
    """离线任务判定：只读已保存轨迹，不创建环境。"""

    def assess_task_trajectory(
        self, trace: object, acceptance_config: Mapping[str, object]
    ) -> TaskAssessment:
        """判定一段已保存轨迹是否满足任务判据。

        输入:
          · trace: 由任务布局解码出的只读任务视图。
          · acceptance_config: 判据参数。
        输出: 返回任务级判定结果，不写文件。
        失败行为:
          · 轨迹缺少必需字段时抛格式错误；不得用默认零数组填补。
        """
        ...

    def compare_replay_task_state(
        self, reference: object, replay: object, replay_config: Mapping[str, object]
    ) -> Mapping[str, object]:
        """比较回放任务状态与生成任务状态。

        输入:
          · reference: 生成侧任务视图。
          · replay: 回放侧任务视图。
          · replay_config: 容差等参数。
        输出: 返回可 JSON 序列化的一致性指标与检查结果。
        失败行为: 任一侧缺字段时抛格式错误。
        """
        ...

    def describe_report_metrics(self) -> tuple[MetricColumn, ...]:
        """声明扫描汇总需要的指标列。

        输出: 返回指标列元组，顺序即汇总表列顺序与报告说明顺序。
        失败行为: 本方法不做 I/O，正常路径不抛异常。
        """
        ...


@dataclass(frozen=True)
class TaskComponents:
    """一个任务装配出来的四件套。

    属性:
      · runtime_factory: 接收已校验任务配置、返回 ``TaskRuntime`` 的延迟工厂。
      · initializer_factory: 接收已校验任务配置、返回 ``TaskInitializer`` 的延迟工厂。
      · evaluator: 纯离线判定器，可在无仿真环境下构造。
      · artifact_layout: 该任务的存档与报告编码器。

    前两项是工厂而非实例：离线加载路径不得触发仿真器创建。
    """

    runtime_factory: Callable[[TaskManifestView], TaskRuntime]
    initializer_factory: Callable[[TaskManifestView], TaskInitializer]
    evaluator: TaskEvaluator
    artifact_layout: "TaskArtifactLayout"
