"""按任务布局驱动的轨迹数组加载与增量记录。

本模块承接轨迹存取职责：``load_trajectory_arrays`` 按
``contracts.trajectory_records.TaskArtifactLayout`` 声明的 ``ArrayFieldSpec`` 从 NPZ
读取字段，校验形状与 N/N+1 长度归属；``LayoutDrivenTrajectoryRecorder`` 实现
``TrajectoryRecorder`` 协议，写入哪些任务数组由布局的 ``encode_task_sample`` 决定，
本模块不判断任务类型、不写死任务专有字段名。

通用状态字段从 ``RobotState`` 读取：``base`` / ``q`` / ``eef`` / ``eef_relative``
为通用记录契约的一部分；任务数组以布局 ``encode_task_sample`` 返回的字段名直接写入，
由布局负责不与通用字段重名。``actions`` 取自执行动作，其余动作长度字段取自
``generation_diagnostics``。写入顺序按布局声明顺序，不自行排序。

记录器同时按状态帧顺序保存场景快照：快照为 None 时跳过，其余逐帧保留；落盘时写到
运行目录下独立的 ``sim_states.npz``，格式由 ``storage.scene_snapshots`` 决定，兼容
等长与变长快照。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from wbog.contracts.trajectory_records import (
    LENGTH_BASES,
    ArrayFieldSpec,
    RobotState,
    RunContext,
    TrajectoryArrays,
    TrajectoryFormatError,
    TrajectoryRecorder,
)
#: 场景快照归档文件名，与旧流程 ``generate_trajectory`` 的 ``sim_states.npz`` 一致。
_SCENE_SNAPSHOTS_FILENAME = "sim_states.npz"


#: 通用状态字段到 ``RobotState`` 属性的映射，属于通用记录契约，不含任务专名。
_ROBOT_STATE_FIELDS = {
    "base": "base_pose_world",
    "q": "controlled_joint_positions",
    "eef": "eef_poses_world",
    "eef_relative": "eef_poses_relative",
}


def robot_state_arrays(state) -> dict[str, np.ndarray]:
    """把一次实测机器人状态映射成记录器使用的通用数组。

    算法与依据:
      · 字段名与 ``_ROBOT_STATE_FIELDS`` 一致，即记录器写盘时用的同一套映射；
        调用方据此拼出与 ``trajectory.npz`` 同构的判定输入，不必自己猜字段名。
    输入:
      · state: 含 ``base_pose_world``、``controlled_joint_positions``、
        ``eef_poses_world``、``eef_poses_relative`` 的机器人状态。
    输出:
      · 返回字段名到 NumPy 数组的映射，不修改输入。
    失败行为:
      · 状态缺字段时抛 ``AttributeError``。
    """
    return {
        name: np.asarray(getattr(state, attribute), dtype=np.float64)
        for name, attribute in _ROBOT_STATE_FIELDS.items()
    }


def _validate_field_spec(spec: ArrayFieldSpec, position: int) -> None:
    """校验一个数组字段声明本身是否合法。

    输入:
      · spec: 待校验的 ``ArrayFieldSpec``。
      · position: 字段在声明序列中的位置，用于错误信息。
    输出:
      · 无返回值；校验通过即返回。
    失败行为:
      · ``length_basis`` 非法时抛 ``TrajectoryFormatError``。
    """
    if spec.length_basis not in LENGTH_BASES:
        raise TrajectoryFormatError(
            f"字段 {position} length_basis 非法: {spec.length_basis}"
        )


def _build_run_arrays(
    specs: tuple[ArrayFieldSpec, ...],
    values: Mapping[str, np.ndarray],
    n_actions: int,
) -> dict[str, np.ndarray]:
    """按布局声明顺序装配一次运行的数组集合并校验长度、dtype 与形状。

    输入:
      · specs: 布局声明的字段序列。
      · values: 字段名到数组的映射。
      · n_actions: 动作数 N；``state`` 字段应为 N+1，``action`` 字段应为 N。
    输出:
      · 返回字段名到数组的字典，顺序与 ``specs`` 一致。
    失败行为:
      · 字段缺失、长度不符、dtype 或形状尾不符时抛 ``TrajectoryFormatError``。
    """
    result: dict[str, np.ndarray] = {}
    for spec in specs:
        _validate_field_spec(spec, len(result))
        if spec.name not in values:
            raise TrajectoryFormatError(f"轨迹缺少数组: {spec.name}")
        array = np.asarray(values[spec.name])
        if array.dtype != np.dtype(spec.dtype):
            raise TrajectoryFormatError(
                f"字段 {spec.name} dtype 不符: {array.dtype} != {spec.dtype}"
            )
        expected_tail = tuple(spec.shape_tail)
        if array.shape[1:] != expected_tail:
            raise TrajectoryFormatError(
                f"字段 {spec.name} 形状不符: {array.shape[1:]} != {expected_tail}"
            )
        expected_len = n_actions + 1 if spec.length_basis == "state" else n_actions
        if len(array) != expected_len:
            raise TrajectoryFormatError(
                f"字段 {spec.name} 长度不符: {len(array)} != {expected_len}"
            )
        result[spec.name] = array
    return result


def _resolve_run_kind(
    run_directory: Path, artifact_layout: Any, run_kind: str | None
) -> str:
    """确定加载轨迹时使用的运行种类。

    输入:
      · run_directory: 运行目录。
      · artifact_layout: 实现 ``TaskArtifactLayout`` 的布局对象。
      · run_kind: 显式运行种类；None 时从 ``run_context.json`` 读取。
    输出:
      · 返回运行种类字符串。
    失败行为:
      · 未提供且运行目录没有 ``run_context.json`` 时抛 ``TrajectoryFormatError``。
    """
    if run_kind is not None:
        return run_kind
    context_path = run_directory / "run_context.json"
    if not context_path.is_file():
        raise TrajectoryFormatError(
            "缺少 run_context.json，需显式传 run_kind"
        )
    from wbog.storage.json_files import read_json

    context = read_json(context_path)
    resolved = context.get("run_kind")
    if not isinstance(resolved, str) or not resolved:
        raise TrajectoryFormatError("run_context.json 缺少 run_kind")
    return resolved


def load_trajectory_arrays(
    run_directory: str | Path,
    artifact_layout: Any,
    run_kind: str | None = None,
) -> TrajectoryArrays:
    """按任务布局从运行目录加载轨迹数组。

    运行种类有三种确定方式：两参数调用且目录内有 ``run_context.json`` 时从中读取
    ``run_kind``；两参数调用且没有该文件时直接报错，不猜默认值、不退化成读取全部
    字段；三参数调用时显式 ``run_kind`` 覆盖任何文件内取值。

    输入:
      · run_directory: 运行目录，含 ``trajectory.npz``；两参数调用时还须含
        ``run_context.json``。
      · artifact_layout: 实现 ``TaskArtifactLayout`` 的布局对象。
      · run_kind: 运行种类显式覆盖；None 时按上述三种方式解析。
    输出:
      · 返回按布局声明字段装配的只读 ``TrajectoryArrays``。
    失败行为:
      · 两参数调用且缺少 ``run_context.json`` 时抛 ``TrajectoryFormatError``，
        消息写明"缺少 run_context.json，需显式传 run_kind"；NPZ 缺失、动作长度字段
        缺失或不一致、字段缺失、形状/dtype/长度不符时同样抛 ``TrajectoryFormatError``；
        未知运行种类由布局抛 ``TrajectoryFormatError``。
    """
    directory = Path(run_directory)
    npz_path = directory / "trajectory.npz"
    if not npz_path.is_file():
        raise TrajectoryFormatError(f"轨迹文件不存在: {npz_path}")
    resolved_kind = _resolve_run_kind(directory, artifact_layout, run_kind)
    specs = tuple(artifact_layout.describe_array_fields(resolved_kind))
    with np.load(npz_path, allow_pickle=False) as archive:
        values = {name: np.asarray(archive[name]) for name in archive.files}
        action_names = [spec.name for spec in specs if spec.length_basis == "action"]
        missing_actions = [name for name in action_names if name not in values]
        if missing_actions:
            raise TrajectoryFormatError(f"轨迹缺少动作长度字段: {missing_actions[0]}")
        if not action_names:
            raise TrajectoryFormatError("布局未声明任何 action 长度字段，无法确定 N")
        lengths = {len(values[name]) for name in action_names}
        if len(lengths) != 1:
            raise TrajectoryFormatError("动作长度字段的 N 不一致")
        n_actions = next(iter(lengths))
        arrays = _build_run_arrays(specs, values, n_actions)
    return TrajectoryArrays(arrays=arrays)


def validate_trajectory_arrays(
    arrays: Mapping[str, np.ndarray],
    specs: tuple[ArrayFieldSpec, ...],
    n_actions: int,
) -> None:
    """校验一组轨迹数组是否满足布局声明。

    输入:
      · arrays: 字段名到数组的映射。
      · specs: 布局声明的字段序列。
      · n_actions: 动作数 N。
    输出:
      · 无返回值；校验通过即返回。
    失败行为:
      · 字段缺失、形状/dtype/长度不符时抛 ``TrajectoryFormatError``。
    """
    _build_run_arrays(specs, arrays, n_actions)


def encode_robot_state_fields(robot_state: RobotState) -> dict[str, np.ndarray]:
    """从机器人实测状态提取通用状态字段。

    输入:
      · robot_state: 某一时刻的机器人实测状态。
    输出:
      · 返回通用字段名到数组的字典。
    失败行为:
      · 属性缺失时向上抛出 ``AttributeError``。
    """
    return {
        name: np.asarray(getattr(robot_state, attribute))
        for name, attribute in _ROBOT_STATE_FIELDS.items()
    }


def encode_task_sample_fields(
    artifact_layout: Any, task_sample: Any, run_kind: str
) -> dict[str, np.ndarray]:
    """按布局把任务样本编码成任务数组。

    输入:
      · artifact_layout: 实现 ``TaskArtifactLayout`` 的布局对象。
      · task_sample: 某时刻任务样本。
      · run_kind: 运行种类。
    输出:
      · 返回字段名到数组的字典，字段名与布局 ``describe_array_fields`` 一致。
    失败行为:
      · 样本缺数组或布局编码失败时抛 ``TrajectoryFormatError``。
    """
    encoded = artifact_layout.encode_task_sample(task_sample, run_kind)
    return {name: np.asarray(value) for name, value in encoded.items()}


class LayoutDrivenTrajectoryRecorder:
    """按任务布局增量记录 N 动作与 N+1 状态的轨迹记录器。

    属性:
      · artifact_layout: 任务布局对象，决定任务数组字段与编码规则。
      · run_kind: 运行种类。
      · specs: 布局声明的字段序列。

本记录器是该运行 ``sim_states.npz`` 的唯一写入者；pipeline 不得另行写入同名文件。
同一记录器重复保存时用当前完整快照序列覆盖归档，并以运行目录所有权校验防止写串。
落盘已记录部分与已记录快照。本类只处理通用状态、动作、诊断与布局编码后的任务数组。
    """

    def __init__(self, artifact_layout: Any, run_kind: str) -> None:
        """初始化记录器。

        输入:
          · artifact_layout: 实现 ``TaskArtifactLayout`` 的布局对象。
          · run_kind: 运行种类。
        输出:
          · 返回空记录器。
        失败行为:
          · 布局声明字段非法时抛 ``TrajectoryFormatError``。
        """
        self.artifact_layout = artifact_layout
        self.run_kind = run_kind
        self.specs = tuple(artifact_layout.describe_array_fields(run_kind))
        for position, spec in enumerate(self.specs):
            _validate_field_spec(spec, position)
        self._state_frames: list[dict[str, np.ndarray]] = []
        self._actions: list[np.ndarray] = []
        self._diagnostics: list[dict[str, np.ndarray]] = []
        self._snapshots: list[np.ndarray] = []
        #: 与 ``_snapshots`` 平行，逐项保存快照对应的原始状态帧号。
        self._snapshot_frames: list[int] = []
        #: 首次保存时记录的运行目录，后续保存必须仍是该目录。
        self._owned_directory: Path | None = None

    @property
    def snapshot_count(self) -> int:
        """返回已记录的非空快照帧数。

        输入:
          · 无外部输入。
        输出:
          · 返回已保存快照数量，等于实际写入 ``sim_states.npz`` 的帧数。
        失败行为:
          · 本属性不做 I/O，正常路径不抛异常。
        """
        return len(self._snapshots)

    def append_initial_state(
        self, robot_state: RobotState, task_sample: Any, snapshot: object
    ) -> None:
        """记录第一帧状态。

        输入:
          · robot_state: 首帧机器人实测状态。
          · task_sample: 首帧任务样本。
          · snapshot: 首帧场景快照，为一维序列化状态数组或 None；None 时跳过不记录。
        输出:
          · 无返回值；状态帧数加一，快照非 None 时快照数加一并记录其原始状态帧号 0。
        失败行为:
          · 已存在动作记录时抛 ``TrajectoryFormatError``。
        """
        if self._state_frames or self._actions:
            raise TrajectoryFormatError("初始化只能在无动作时执行一次")
        frame = encode_robot_state_fields(robot_state)
        frame.update(encode_task_sample_fields(self.artifact_layout, task_sample, self.run_kind))
        self._state_frames.append(frame)
        if snapshot is not None:
            self._snapshots.append(np.asarray(snapshot))
            self._snapshot_frames.append(len(self._state_frames) - 1)

    def append_executed_step(
        self,
        action: np.ndarray,
        next_robot_state: RobotState,
        next_task_sample: Any,
        snapshot: object,
        generation_diagnostics: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        """记录一步实际执行的结果。

        输入:
          · action: 实际执行的动作数组。
          · next_robot_state: 执行后的机器人实测状态。
          · next_task_sample: 执行后的任务样本。
          · snapshot: 执行后的场景快照，为一维序列化状态数组或 None；None 时跳过不记录。
          · generation_diagnostics: 生成阶段诊断的单帧数组；回放阶段为 None。
        输出:
          · 无返回值；动作数与状态帧数各加一，快照非 None 时快照数加一并记录其原始状态帧号。
        失败行为:
          · 尚未记录初始状态、动作不是一维、或诊断值含非有限数时抛
            ``TrajectoryFormatError``。
        """
        if not self._state_frames:
            raise TrajectoryFormatError("必须先记录初始状态")
        array = np.asarray(action)
        if array.ndim != 1:
            raise TrajectoryFormatError("动作必须是一维数组")
        frame = encode_robot_state_fields(next_robot_state)
        frame.update(
            encode_task_sample_fields(self.artifact_layout, next_task_sample, self.run_kind)
        )
        self._state_frames.append(frame)
        if snapshot is not None:
            self._snapshots.append(np.asarray(snapshot))
            self._snapshot_frames.append(len(self._state_frames) - 1)
        self._actions.append(array)
        diagnostics = {
            name: np.asarray(value)
            for name, value in (generation_diagnostics or {}).items()
        }
        if any(not np.isfinite(value).all() for value in diagnostics.values()):
            raise TrajectoryFormatError("诊断数组含非有限值")
        self._diagnostics.append(diagnostics)

    def _all_diagnostic_names(self) -> set[str]:
        """列出所有已记录诊断字段名。

        输入:
          · 无外部输入。
        输出:
          · 返回诊断字段名集合。
        失败行为:
          · 本方法不做 I/O，正常路径不抛异常。
        """
        names: set[str] = set()
        for entry in self._diagnostics:
            names.update(entry)
        return names

    def _assemble_arrays(self) -> dict[str, np.ndarray]:
        """把已记录帧按布局声明装配成数组映射。

        输入:
          · 无外部输入。
        输出:
          · 返回字段名到数组的字典，顺序按布局声明。
        失败行为:
          · 字段来源不明或形状不符时抛 ``TrajectoryFormatError``。
        """
        diagnostic_names = self._all_diagnostic_names()
        first_frame = self._state_frames[0]
        values: dict[str, np.ndarray] = {}
        for spec in self.specs:
            if spec.length_basis == "state" and spec.name in first_frame:
                values[spec.name] = np.stack(
                    [frame[spec.name] for frame in self._state_frames]
                )
            elif spec.name == "actions":
                values[spec.name] = np.asarray(self._actions)
            elif spec.name == "time":
                # 布局可以声明时间轴但不由任务样本提供；按控制周期等间隔生成，
                # 与旧产物的 ``np.arange(N+1)/30`` 一致。
                values[spec.name] = np.arange(len(self._state_frames)) * (1.0 / 30.0)
            elif spec.length_basis == "action" and spec.name in diagnostic_names:
                values[spec.name] = np.stack(
                    [entry[spec.name] for entry in self._diagnostics]
                )
            else:
                raise TrajectoryFormatError(f"记录器无法为字段 {spec.name} 提供数组")
        return _build_run_arrays(self.specs, values, len(self._actions))

    def save_partial_run_artifacts(
        self,
        run_directory: str,
        summary: Mapping[str, object],
        context: RunContext,
    ) -> None:
        """把已记录部分写入运行目录。
        输入:
          · run_directory: 输出目录，同一记录器只能对应首次保存时的那一个目录。
          · summary: 摘要字典。
          · context: 运行上下文。
        输出:
          · 无返回值；写入 ``trajectory.npz``、``summary.json`` 与 ``run_context.json``，有快照时另写入 ``sim_states.npz``。
          · 本记录器是 ``sim_states.npz`` 的唯一写入者；重复保存用当前完整快照序列覆盖，frame 取原始状态帧号。
        失败行为:
          · 尚无状态帧、快照非法或保存目录与已拥有目录不同时抛 ``TrajectoryFormatError``；目录不可写时向上抛 ``OSError``。
        """

        from wbog.storage.scene_snapshots import save_scene_snapshots
        from wbog.storage.json_files import write_json

        if not self._state_frames:
            raise TrajectoryFormatError("没有可落盘的状态帧")
        directory = Path(run_directory).resolve()
        if self._owned_directory is not None and directory != self._owned_directory:
            raise TrajectoryFormatError(
                f"记录器只能写入一个运行目录: {self._owned_directory} != {directory}"
            )
        self._owned_directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        arrays = self._assemble_arrays()
        np.savez_compressed(directory / "trajectory.npz", **arrays)
        snapshot_path = directory / _SCENE_SNAPSHOTS_FILENAME
        if self._snapshots:
            save_scene_snapshots(snapshot_path, self._snapshots, frame=self._snapshot_frames)
        write_json(directory / "summary.json", dict(summary))
        context_obj = {
            "run_kind": context.run_kind,
            "seed_id": context.seed_id,
            "task_id": context.task_id,
            "task_type": context.task_type,
            "artifact_layout_id": context.artifact_layout_id,
            "initialization_strategy_id": context.initialization_strategy_id,
            "initialization_parameters": dict(context.initialization_parameters),
            "controller_contract": dict(context.controller_contract),
            "control_dt_s": context.control_dt_s,
            # 随机策略的种子必须落盘；零是合法种子，显式策略写 None。
            "random_seed": context.random_seed,
        }
        write_json(directory / "run_context.json", context_obj)


def make_trajectory_recorder(
    artifact_layout: Any, run_kind: str
) -> TrajectoryRecorder:
    """构造满足 ``TrajectoryRecorder`` 的记录器。

    输入:
      · artifact_layout: 实现 ``TaskArtifactLayout`` 的布局对象。
      · run_kind: 运行种类。
    输出:
      · 返回 ``LayoutDrivenTrajectoryRecorder`` 实例。
    失败行为:
      · 布局声明非法时抛 ``TrajectoryFormatError``。
    """
    return LayoutDrivenTrajectoryRecorder(artifact_layout, run_kind)
