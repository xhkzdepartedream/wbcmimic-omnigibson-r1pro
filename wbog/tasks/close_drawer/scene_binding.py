"""关抽屉任务的场景绑定与旧字段编码。

本模块把通用的 ``TaskRuntime`` / ``TaskArtifactLayout`` 契约落到 R05 关抽屉任务：
按任务清单的 ``roles`` 与 ``frames`` 解析实体和坐标系，按旧字段名（``cabinet_q``、
``drawer_pose``、``cabinet_pose``、``contact``）产出任务样本，并把判定结果与报告
编码成旧 CLI 要求的 JSON 结构。

依赖方向：只依赖 ``wbog.contracts`` 与 NumPy；本模块不导入 OmniGibson、torch 或
``wbog.sim``，场景操作全部经 ``SceneAccess`` 协议完成。固定对象语义只从任务清单的
角色解析，通用层看不到这里的具体名字。
"""
from __future__ import annotations

import json
from typing import Any, Mapping

import numpy as np

from wbog.contracts.scene_entities import (
    AssetDescription,
    EntityRef,
    FrameRef,
    PredicateSpec,
    SceneAccess,
    SceneBindingError,
    TaskBindings,
)
from wbog.contracts.task_configuration import FrameBindingSpec, TaskManifestView
from wbog.contracts.task_hooks import (
    RUN_KINDS,
    MetricColumn,
    TaskAssessment,
    TaskSample,
)
from wbog.contracts.trajectory_records import (
    ArrayFieldSpec,
    TrajectoryArrays,
    TrajectoryFormatError,
)

#: 本任务使用的固定语义名，只在本任务模块与配置内出现。
OPERATED_ROLE = "operated_object"
DRAWER_LINK = "left_drawer"
CONTACT_FRAME = "contact_target"
ANCHOR_FRAME = "augmentation_anchor"
SOURCE_CONTACT_FRAME = "source_contact_target"
ACTIVE_END_EFFECTOR_KEY = "active_end_effector"

#: 旧评估输出必须原样保留的顶层字段。
#: 离线判定实际读取的轨迹字段。缺失时按格式错误处理，不使用默认数组填补。
_TRACE_FIELDS = ("base", "q", "cabinet_q", "eef", "drawer_pose", "contact", "time")


_LEGACY_ASSESSMENT_FIELDS = (
    "assessment_criterion",
    "assessment_profile",
    "thresholds",
    "passed",
    "accepted_interval",
    "contact_spans",
    "final_drawer_q_m",
    "closed",
    "reference_link",
    "active_arm",
    "control_dt",
)

#: 历史结论里由通用层掌握的字段；任务编码器只读，不得改写。
_COMMON_CONCLUSION_FIELDS = ("overall", "checks")


def _frame_for(manifest: TaskManifestView, name: str) -> FrameBindingSpec:
    """取任务清单中一个已校验的坐标系选择。

    输入:
      · manifest: 已校验任务配置。
      · name: 坐标系键名。
    输出:
      · 返回该键对应的 ``FrameBindingSpec``。
    失败行为:
      · 键不存在时抛 ``SceneBindingError``。
    """
    try:
        return manifest.frames[name]
    except KeyError as exc:
        raise SceneBindingError(f"任务清单缺少坐标系: {name}") from exc


def _root_frame(bindings: TaskBindings, role: str) -> FrameRef:
    """取某角色绑定实体的根坐标系。

    输入:
      · bindings: 本次运行的绑定结果。
      · role: 角色名。
    输出:
      · 返回该角色实体的根 ``FrameRef``。
    失败行为:
      · 角色未绑定时抛 ``SceneBindingError``。
    """
    try:
        entity = bindings.entities[role]
    except KeyError as exc:
        raise SceneBindingError(f"绑定缺少角色: {role}") from exc
    return FrameRef(entity=entity)


class CloseDrawerRuntime:
    """R05 关抽屉任务的场景运行时适配。"""

    def bind_task_entities(
        self, scene: SceneAccess, task_manifest: TaskManifestView
    ) -> TaskBindings:
        """把配置里的角色与帧解析成实际实体。

        输入:
          · scene: 场景访问实现。
          · task_manifest: 已校验的任务配置。
        输出:
          · 返回清单声明的全部角色实体与三个坐标系的 ``TaskBindings``。
        失败行为:
          · 角色缺失、对象不存在、``left_drawer`` link 不存在、锚点或源接触帧不是根帧、
            活动手配置非法时抛 ``SceneBindingError``。
        """
        if OPERATED_ROLE not in task_manifest.roles:
            raise SceneBindingError(f"任务清单缺少角色: {OPERATED_ROLE}")
        # 按清单迭代绑定额外角色：新策略声明 controlled_robot，旧清单没有该角色时行为不变。
        entities: dict[str, EntityRef] = {}
        for role_name, description in task_manifest.roles.items():
            if not isinstance(description, AssetDescription):
                raise SceneBindingError(f"角色 {role_name} 的资产描述非法")
            entities[role_name] = scene.resolve_scene_entity(description)

        frames: dict[str, FrameRef] = {}
        for name, spec in task_manifest.frames.items():
            if spec.role not in entities:
                raise SceneBindingError(f"坐标系 {name} 引用未绑定角色: {spec.role}")
            frame = FrameRef(entity=entities[spec.role], link_name=spec.link_name)
            scene.validate_frame_reference(frame)
            frames[name] = frame

        for required in (CONTACT_FRAME, ANCHOR_FRAME, SOURCE_CONTACT_FRAME):
            if required not in frames:
                raise SceneBindingError(f"任务清单缺少坐标系: {required}")
        if frames[CONTACT_FRAME].link_name != DRAWER_LINK:
            raise SceneBindingError(f"接触目标必须是 link {DRAWER_LINK}")
        if frames[ANCHOR_FRAME].link_name is not None:
            raise SceneBindingError("增广锚点必须是对象根帧")
        if frames[SOURCE_CONTACT_FRAME].link_name is not None:
            raise SceneBindingError("源回放接触目标必须是对象根帧")

        active = task_manifest.task_parameters.get(ACTIVE_END_EFFECTOR_KEY)
        if active not in ("left", "right"):
            raise SceneBindingError(f"活动末端非法: {active!r}")
        return TaskBindings(entities=entities, frames=frames)

    def capture_task_sample(
        self, scene: SceneAccess, robot_state: Any, bindings: TaskBindings
    ) -> TaskSample:
        """读取当前时刻的任务状态。

        输入:
          · scene: 场景访问实现。
          · robot_state: 机器人实测状态；其受控关节作为 ``q`` 写入旧字段。
          · bindings: 本次运行的绑定结果。
        输出:
          · 返回含旧字段数组、``Open`` 谓词与两类接触事件的 ``TaskSample``。
        失败行为:
          · 必需数组、谓词或接触查询读不到时抛 ``SceneBindingError``。
        """
        try:
            cabinet_q = np.asarray(
                scene.read_articulated_joint_positions(bindings.entities[OPERATED_ROLE]),
                dtype=np.float64,
            )
        except KeyError as exc:
            raise SceneBindingError(f"绑定缺少角色: {OPERATED_ROLE}") from exc
        cabinet_q = np.atleast_1d(cabinet_q)
        if cabinet_q.size < 1:
            raise SceneBindingError("柜体没有可读的关节位置")
        drawer_pose = scene.read_frame_pose_world(bindings.frames[CONTACT_FRAME])
        cabinet_pose = scene.read_frame_pose_world(bindings.frames[ANCHOR_FRAME])

        # 每只手对运动 link 的当前接触既是 ``contact`` 数组的来源，也是接触事件的第一类；
        # 先算接触，再装配数组，避免顺序耦合。
        contact_events: list[dict[str, object]] = []
        contact_flags: list[bool] = []
        for arm in ("left", "right"):
            moving_pairs = scene.query_hand_contact_pairs(
                arm, bindings.frames[CONTACT_FRAME], current_only=True
            )
            contact_flags.append(bool(moving_pairs))
            source_pairs = scene.query_hand_contact_pairs(
                arm, bindings.frames[SOURCE_CONTACT_FRAME], current_only=True
            )
            contact_events.append(
                {
                    "end_effector": arm,
                    "contact_target": "moving_link_contact",
                    "pairs": [list(pair) for pair in moving_pairs],
                }
            )
            contact_events.append(
                {
                    "end_effector": arm,
                    "contact_target": "source_whole_object_contact",
                    "pairs": [list(pair) for pair in source_pairs],
                }
            )

        q = np.asarray(robot_state.controlled_joint_positions, dtype=np.float64)
        eef = np.asarray(robot_state.eef_poses_world, dtype=np.float64)
        arrays = {
            "contact": np.asarray(contact_flags, dtype=bool),
            "cabinet_q": cabinet_q.copy(),
            "drawer_pose": np.asarray(drawer_pose, dtype=np.float64).copy(),
            "cabinet_pose": np.asarray(cabinet_pose, dtype=np.float64).copy(),
            "q": q.copy(),
            "eef": eef.copy(),
        }

        predicate_spec = PredicateSpec(name="Open", subject=bindings.frames[CONTACT_FRAME])
        predicates = {"Open": bool(scene.read_task_predicate(predicate_spec, bindings))}
        return TaskSample(
            arrays=arrays, predicates=predicates, contact_events=tuple(contact_events)
        )

    def read_augmentation_anchor_world(
        self, scene: SceneAccess, bindings: TaskBindings
    ) -> np.ndarray:
        """读取初始化后的柜体锚点世界位姿。

        输入:
          · scene: 场景访问实现。
          · bindings: 本次运行的绑定结果。
        输出:
          · 返回 (4, 4) 世界位姿，取自对象根帧的当前实测值。
        失败行为:
          · 锚点帧不可读时抛 ``SceneBindingError``。
        """
        pose = scene.read_frame_pose_world(bindings.frames[ANCHOR_FRAME])
        matrix = np.asarray(pose, dtype=np.float64)
        if matrix.shape != (4, 4):
            raise SceneBindingError("增广锚点位姿不是 4x4")
        return matrix

    def read_review_focus_points_world(
        self, scene: SceneAccess, robot_state: Any, bindings: TaskBindings
    ) -> tuple[np.ndarray, ...]:
        """返回展示相机需要的观察点。

        输入:
          · scene: 场景访问实现。
          · robot_state: 机器人实测状态。
          · bindings: 本次运行的绑定结果。
        输出:
          · 返回抽屉几何中心与机械臂末端位置组成的世界系观察点元组。
        失败行为:
          · 抽屉位姿或末端位姿不可读时抛 ``SceneBindingError``。
        """
        drawer = np.asarray(
            scene.read_frame_pose_world(bindings.frames[CONTACT_FRAME]), dtype=np.float64
        )
        eef = np.asarray(robot_state.eef_poses_world, dtype=np.float64)
        if eef.shape != (2, 4, 4):
            raise SceneBindingError("末端位姿数组形状不符")
        return (drawer[:3, 3].copy(), eef[0, :3, 3].copy(), eef[1, :3, 3].copy())


class CloseDrawerArtifactLayout:
    """关抽屉任务的存档字段与编解码规则。"""

    @staticmethod
    def _require_run_kind(run_kind: str) -> None:
        """确认运行种类受支持。

        输入:
          · run_kind: 运行种类字符串。
        输出:
          · 无返回值；合法时静默返回。
        失败行为:
          · 未知运行种类时抛 ``TrajectoryFormatError``。
        """
        if run_kind not in RUN_KINDS:
            raise TrajectoryFormatError(f"未知运行种类: {run_kind}")

    @staticmethod
    def _state_field(name: str, tail: tuple[int, ...]) -> ArrayFieldSpec:
        """声明一个状态侧数组字段。

        输入:
          · name: 字段名。
          · tail: 单帧形状。
        输出:
          · 返回 ``length_basis='state'`` 的 ``ArrayFieldSpec``。
        失败行为:
          · 本方法不做 I/O，正常路径不抛异常。
        """
        return ArrayFieldSpec(name, "float64", tail, "state", RUN_KINDS)

    def describe_array_fields(self, run_kind: str) -> tuple[ArrayFieldSpec, ...]:
        """声明某类运行需要的任务数组字段。

        输入:
          · run_kind: 取 ``source`` / ``generation`` / ``replay`` 之一。
        输出:
          · 返回字段说明元组；``source`` 没有接触字段，三类都有旧字段数组。
        失败行为:
          · 未知运行种类时抛 ``TrajectoryFormatError``。
        """
        self._require_run_kind(run_kind)
        fields = [
            self._state_field("base", (4, 4)),
            self._state_field("cabinet_q", (2,)),
            self._state_field("drawer_pose", (4, 4)),
            self._state_field("cabinet_pose", (4, 4)),
            self._state_field("q", (18,)),
            self._state_field("eef", (2, 4, 4)),
            self._state_field("eef_relative", (2, 4, 4)),
        ]
        if run_kind != "source":
            fields.append(ArrayFieldSpec("contact", "bool", (2,), "state", (run_kind,)))
            fields.append(ArrayFieldSpec("time", "float64", (), "state", (run_kind,)))
        fields.append(ArrayFieldSpec("actions", "float64", (23,), "action", (run_kind,)))
        if run_kind == "generation":
            fields.append(ArrayFieldSpec("targets", "float64", (2, 4, 4), "action", ("generation",)))
            fields.append(ArrayFieldSpec("u", "float64", (21,), "action", ("generation",)))
            fields.append(ArrayFieldSpec("source_frame", "int64", (), "action", ("generation",)))
        return tuple(fields)

    def encode_task_sample(
        self, task_sample: TaskSample, run_kind: str
    ) -> Mapping[str, np.ndarray]:
        """把任务样本编码成待写入的数组映射。

        输入:
          · task_sample: 某时刻的任务样本。
          · run_kind: 运行种类。
        输出:
          · 返回字段名到数组的映射，只取该运行种类声明的字段。
        失败行为:
          · 样本缺必需数组、形状不符或运行种类未知时抛 ``TrajectoryFormatError``。
        """
        specs = self.describe_array_fields(run_kind)
        # base/q/eef/eef_relative 由记录器从 RobotState 编码，任务样本只负责任务侧数组；
        # 这里必须跳过，否则会让样本提供它本来没有的机器人字段。
        robot_owned = {"base", "q", "eef", "eef_relative"}
        state_fields = {
            spec.name: spec for spec in specs
            if spec.length_basis == "state"
            and spec.name not in ("contact", "time")
            and spec.name not in robot_owned
        }
        result: dict[str, np.ndarray] = {}
        for name, spec in state_fields.items():
            if name not in task_sample.arrays:
                raise TrajectoryFormatError(f"任务样本缺数组: {name}")
            array = np.asarray(task_sample.arrays[name])
            if array.shape != spec.shape_tail:
                raise TrajectoryFormatError(
                    f"任务样本数组 {name} 形状不符: {array.shape} != {spec.shape_tail}"
                )
            if array.dtype != np.dtype(spec.dtype):
                raise TrajectoryFormatError(
                    f"任务样本数组 {name} dtype 不符: {array.dtype} != {spec.dtype}"
                )
            result[name] = array.copy()
        for name in ("contact", "time"):
            if name in task_sample.arrays:
                result[name] = np.asarray(task_sample.arrays[name]).copy()
        return result

    def encode_task_contact_events(
        self, task_sample: TaskSample, run_kind: str
    ) -> object:
        """把接触事件编码成 JSON 可序列化结构。

        输入:
          · task_sample: 任务样本。
          · run_kind: 运行种类。
        输出:
          · 返回事件结构列表，保留源整柜与生成运动 link 的区别。
        失败行为:
          · 事件含不可序列化值时抛 ``TrajectoryFormatError``。
        """
        self._require_run_kind(run_kind)
        try:
            return json.loads(json.dumps(list(task_sample.contact_events)))
        except (TypeError, ValueError) as exc:
            raise TrajectoryFormatError(f"接触事件不可序列化: {exc}") from exc

    def compare_task_progress(self, reference: object, replay: object) -> dict[str, float]:
        """比较生成与回放的抽屉推进量。

        输入:
          · reference / replay: 两侧轨迹视图，需含 ``cabinet_q``。
        输出:
          · 返回 ``{"progress_joint_max_error": 米, "cabinet_joint_max_error_m": 米}``；
            前者是通用验收字段，后者留给旧报告。
        失败行为:
          · 任一侧缺 ``cabinet_q`` 或形状不符时抛 ``TrajectoryFormatError``。
        """
        reference_q = np.asarray(reference["cabinet_q"], dtype=np.float64)
        replay_q = np.asarray(replay["cabinet_q"], dtype=np.float64)
        if reference_q.shape != replay_q.shape or reference_q.ndim < 2:
            raise TrajectoryFormatError(
                f"cabinet_q 形状不一致: {reference_q.shape} vs {replay_q.shape}"
            )
        error = float(np.max(np.abs(reference_q - replay_q)))
        return {"progress_joint_max_error": error, "cabinet_joint_max_error_m": error}

    def normalize_replay_samples(self, samples: object) -> list:
        """把旧回放摘要里的 ``cabinet_joint_max_error_m`` 补成通用字段。

        输入:
          · samples: 回放摘要的 ``samples`` 列表。
        输出:
          · 返回新列表；缺 ``progress_joint_max_error`` 且有旧字段的项被补齐，旧字段保留。
        失败行为:
          · 输入不是列表时抛 ``TrajectoryFormatError``。
        """
        if samples is None:
            return []
        if not isinstance(samples, list):
            raise TrajectoryFormatError(f"samples 必须是列表: {type(samples)!r}")
        normalized = []
        for item in samples:
            if not isinstance(item, dict):
                normalized.append(item)
                continue
            entry = dict(item)
            if "progress_joint_max_error" not in entry and "cabinet_joint_max_error_m" in entry:
                entry["progress_joint_max_error"] = entry["cabinet_joint_max_error_m"]
            normalized.append(entry)
        return normalized

    def encode_execution_summary(self, task_sample: TaskSample) -> dict[str, object]:
        """把本任务实测到的闭合谓词写成旧摘要字段。

        输入:
          · task_sample: 末次任务样本，必须含 ``Open`` 的实测读数。
        输出:
          · 返回 ``{"closed_predicate": 是否已闭合}``；闭合定义为 ``Open`` 为假。
        失败行为:
          · 样本没有 ``Open`` 谓词时抛 ``TrajectoryFormatError``，不默认成未闭合。
        """
        if "Open" not in task_sample.predicates:
            raise TrajectoryFormatError("任务样本缺少 Open 谓词，无法写出 closed_predicate")
        return {"closed_predicate": not bool(task_sample.predicates["Open"])}

    def decode_task_trace(
        self, trajectory_arrays: TrajectoryArrays, run_kind: str
    ) -> object:
        """把只读轨迹数组解码成任务判定视图。

        输入:
          · trajectory_arrays: 已加载的轨迹数组。
          · run_kind: 运行种类。
        输出:
          · 返回仅含状态字段的只读字典视图，供评估器按名访问。
        失败行为:
          · 必需字段缺失或运行种类未知时抛 ``TrajectoryFormatError``。
        """
        self._require_run_kind(run_kind)
        # 判定器只消费这几个字段；布局声明的其它状态字段（关节全量、相对位姿等）
        # 属于记录用途，缺它们不影响离线判定，不能因此拒绝历史运行或合成的测试运行。
        names = _TRACE_FIELDS
        view: dict[str, np.ndarray] = {}
        for name in names:
            if name not in trajectory_arrays.arrays:
                if name == "time":
                    # 回放不总是保存时间轴；不合成数组，交给判定器按 1/30 的等间隔回退。
                    # 合成 ``arange(N)/30`` 会让相邻差的中位数偏离 1/30 约 1e-16，
                    # 使同一轨迹的时长与旧产物出现 1e-15 级差异。
                    continue
                raise TrajectoryFormatError(f"轨迹缺少数组: {name}")
            view[name] = trajectory_arrays.arrays[name]
        return view

    def encode_task_assessment(
        self, task_assessment: TaskAssessment
    ) -> Mapping[str, object]:
        """把任务判定编码成旧 CLI 要求的 JSON 字典。

        输入:
          · task_assessment: 任务判定结果。
        输出:
          · 返回含九项阈值、五项检查与旧字段的字典。
        失败行为:
          · 必需字段缺失时抛 ``TrajectoryFormatError``。
        """
        detail = task_assessment.detail
        for field in _LEGACY_ASSESSMENT_FIELDS:
            if field not in detail:
                raise TrajectoryFormatError(f"判定详情缺字段: {field}")
        return {
            "assessment_criterion": task_assessment.criterion_id,
            "assessment_profile": detail["assessment_profile"],
            "thresholds": dict(task_assessment.thresholds),
            "passed": bool(task_assessment.passed),
            "accepted_interval": detail["accepted_interval"],
            "contact_spans": detail["contact_spans"],
            "final_drawer_q_m": detail["final_drawer_q_m"],
            "closed": bool(detail["closed"]),
            "reference_link": detail["reference_link"],
            "active_arm": detail["active_arm"],
            "control_dt": detail["control_dt"],
            "subtask_closed": bool(task_assessment.subtask_success),
        }

    def encode_task_replay_comparison(
        self, comparison: Mapping[str, object]
    ) -> Mapping[str, object]:
        """把回放一致性比较结果编码成报告字段。

        输入:
          · comparison: 判定器给出的比较结果。
        输出:
          · 返回可落盘的字典，字段原样保留。
        失败行为:
          · 含不可序列化值时抛 ``TrajectoryFormatError``。
        """
        try:
            return json.loads(json.dumps(dict(comparison)))
        except (TypeError, ValueError) as exc:
            raise TrajectoryFormatError(f"回放比较结果不可序列化: {exc}") from exc

    def encode_run_acceptance(
        self, common_report: Mapping[str, object], task_report: Mapping[str, object]
    ) -> Mapping[str, object]:
        """把通用结论与任务结论合成最终报告。

        输入:
          · common_report: 通用层结论，含 ``overall`` 与 ``checks``。
          · task_report: 任务层判定字典。
        输出:
          · 返回合并后的最终报告，通用结论逐字段原样保留。
        失败行为:
          · 任一侧缺必需字段，或任务编码器改写/删除通用结论时抛 ``TrajectoryFormatError``。
        """
        for field in _COMMON_CONCLUSION_FIELDS:
            if field not in common_report:
                raise TrajectoryFormatError(f"通用结论缺字段: {field}")
        for field in _LEGACY_ASSESSMENT_FIELDS:
            if field not in task_report:
                raise TrajectoryFormatError(f"任务结论缺字段: {field}")
        merged: dict[str, object] = {}
        merged.update(common_report)
        for key, value in task_report.items():
            if key in _COMMON_CONCLUSION_FIELDS:
                if key not in merged or merged[key] != value:
                    raise TrajectoryFormatError(f"任务编码器不得改写通用结论: {key}")
                continue
            merged[key] = value
        return merged

    def describe_report_metrics(self) -> tuple[MetricColumn, ...]:
        """声明扫描汇总需要的指标列。

        输入:
          · 无外部输入。
        输出:
          · 返回五个指标列，列名与旧扫描汇总一致。
        失败行为:
          · 本方法不做 I/O，正常路径不抛异常。
        """
        return (
            MetricColumn("contact_duration_s", "s", "contact_duration_s", "连续接触时长"),
            MetricColumn("base_net_m", "m", "base_net_m", "底盘净位移"),
            MetricColumn("drawer_progress_m", "m", "drawer_progress_m", "抽屉关闭行程"),
            MetricColumn("arm_net_rad", "rad", "arm_net_rad", "机械臂关节净变化"),
            MetricColumn("hand_drawer_drift_m", "m", "hand_drawer_drift_m", "手相对抽屉漂移"),
        )
