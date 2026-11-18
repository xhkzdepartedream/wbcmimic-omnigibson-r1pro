"""轨迹结构与动作映射的通用完整性检查。

本模块只做与任务无关的检查：长度相位（N 动作 / N+1 状态）、数值有限、控制周期、源帧顺序与
覆盖、保存目标与种子文件一致、物体相对位姿在增广前后保持、关节与底盘的动作映射、目标与实际
末端的偏差。

它不判断抽屉是否关闭，不导入任务判定器，不写任何文件。任务级结论由 ``TaskAssessment`` 承载。

依赖方向：只依赖标准库、NumPy、SciPy 与契约类型；不导入 OmniGibson、torch 或具体任务。
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
from scipy.spatial.transform import Rotation

from wbog.contracts.trajectory_records import (
    IntegrityReport,
    TrajectoryArrays,
    TrajectoryFormatError,
)

#: 底盘动作到归一化速度的默认分母，与官方 23 维配置一致：±0.75 m/s、±0.75 m/s、±1 rad/s。
DEFAULT_BASE_ACTION_SCALE = (0.75, 0.75, 1.0)

#: 23 维动作里躯干与双臂的关节位置区间，顺序为躯干 4、左臂 7、右臂 7。
JOINT_ACTION_SEGMENTS = ((3, 7), (7, 14), (15, 22))

#: 关节位置与速度解的列偏移：求解向量前 3 项是底盘速度，其后 18 项对应受控关节。
SOLVED_JOINT_OFFSET = 3

#: 结构检查的容差，沿用旧实现：时间步、目标序列、相对位置、相对角度、动作映射。
TIME_STEP_TOLERANCE_S = 1e-8
TARGET_SEQUENCE_TOLERANCE = 1e-10
RELATIVE_POSITION_TOLERANCE_M = 1e-8
RELATIVE_ANGLE_TOLERANCE_RAD = 1e-6
ACTION_MAPPING_TOLERANCE = 1e-9


def _field_lengths(artifact_layout, run_kind):
    """按布局声明把字段分成状态侧与动作侧。

    输入:
      · artifact_layout: 提供 ``describe_array_fields`` 的任务布局。
      · run_kind: 运行种类。
    输出:
      · 返回 (状态字段名元组, 动作字段名元组)。
    失败行为:
      · 布局返回未知长度归属时抛 ``TrajectoryFormatError``。
    """
    state_fields = []
    action_fields = []
    for spec in artifact_layout.describe_array_fields(run_kind):
        if spec.length_basis == "state":
            state_fields.append(spec.name)
        elif spec.length_basis == "action":
            action_fields.append(spec.name)
        else:
            raise TrajectoryFormatError(f"未知的长度归属: {spec.length_basis} ({spec.name})")
    return tuple(state_fields), tuple(action_fields)


def _relative_pair_error(source_object_world, source_targets, target_object_world, transformed_targets):
    """计算物体相对位姿在增广前后的位置与角度偏差。

    输入:
      · source_object_world: 源锚点 4×4 世界位姿。
      · source_targets: 形状 (T, 4, 4) 的源末端目标。
      · target_object_world: 新锚点 4×4 世界位姿。
      · transformed_targets: 形状 (T, 4, 4) 的搬运后目标。
    输出:
      · 返回 (位置最大偏差 m, 角度最大偏差 rad)。
    失败行为:
      · 形状不符时由 NumPy 抛 ValueError。
    """
    source_relative = np.linalg.solve(source_object_world, source_targets)
    new_relative = np.linalg.solve(target_object_world, transformed_targets)
    position_error = float(
        np.max(np.linalg.norm(source_relative[..., :3, 3] - new_relative[..., :3, 3], axis=-1))
    )
    rotation = np.swapaxes(source_relative[..., :3, :3], -1, -2) @ new_relative[..., :3, :3]
    angle_error = float(np.max(Rotation.from_matrix(rotation.reshape(-1, 3, 3)).magnitude()))
    return position_error, angle_error


def _joint_command_from_action(actions):
    """把 23 维动作里的关节位置段拼成 N×18 命令矩阵。

    输入:
      · actions: 形状 (N, 23) 的动作数组。
    输出:
      · 返回形状 (N, 18) 的关节位置命令，顺序为躯干 4 + 左臂 7 + 右臂 7。
    失败行为:
      · 动作维数不是 23 时抛 IndexError 或 ValueError。
    """
    return np.concatenate(
        [actions[:, start:stop] for start, stop in JOINT_ACTION_SEGMENTS], axis=1
    )


def check_trajectory_integrity(
    trace: TrajectoryArrays,
    seed_targets: Mapping[str, np.ndarray],
    action_contract: Mapping[str, object],
    artifact_layout,
    run_summary: Mapping[str, object] | None = None,
    run_kind: str = "generation",
) -> IntegrityReport:
    """检查一段已保存轨迹的结构与动作映射是否一致。

    输入:
      · trace: 只读轨迹数组，含布局声明的状态侧与动作侧字段。
      · seed_targets: 种子目标数组，需含 ``source_object_world``、``target_object_world``、
        ``source_targets``、``transformed_targets``。
      · action_contract: 动作契约，可选键 ``base_action_scale``（默认 0.75/0.75/1.0）、
        ``control_dt_s``（默认 1/30）。
      · artifact_layout: 提供 ``describe_array_fields`` 的任务布局。
      · run_summary: 运行摘要；提供 ``source_start_frame`` 与 ``source_end_frame`` 时用于检查
        源帧覆盖，缺失时跳过该两项检查。
      · run_kind: 运行种类，默认 ``generation``。
    输出:
      · 返回 ``IntegrityReport``，``checks`` 含各检查值与阈值，``passed`` 表示全部通用检查通过。
    失败行为:
      · 布局声明缺字段、数组形状不符或动作维数错误时抛 ``TrajectoryFormatError``。
    """
    state_fields, action_fields = _field_lengths(artifact_layout, run_kind)
    try:
        actions = np.asarray(trace["actions"])
    except KeyError as exc:
        raise TrajectoryFormatError("轨迹缺少 actions 数组") from exc
    count = len(actions)
    if count == 0:
        raise TrajectoryFormatError("轨迹没有任何动作")

    checks: dict[str, object] = {"action_count": count}
    checks["complete_state_lengths"] = all(
        len(np.asarray(trace[name])) == count + 1 for name in state_fields
    )
    checks["complete_action_lengths"] = all(
        len(np.asarray(trace[name])) == count for name in action_fields
    )
    checks["all_numeric_finite"] = all(
        np.isfinite(np.asarray(trace[name])).all() for name in trace.files()
    )

    if not (checks["complete_state_lengths"] and checks["complete_action_lengths"]):
        # 长度相位不对时后续映射计算会直接广播失败，这里先给出结构性结论。
        return IntegrityReport(checks=checks, passed=False)

    control_dt = float(action_contract.get("control_dt_s", 1.0 / 30.0))
    times = np.asarray(trace["time"])
    checks["time_step_error_s"] = float(np.max(np.abs(np.diff(times) - control_dt)))

    frames = np.asarray(trace["source_frame"])
    checks["source_frames_in_order"] = bool(
        np.all(np.diff(frames) >= 0) and np.all(np.diff(frames) <= 1)
    )
    if run_summary is not None and "source_start_frame" in run_summary:
        start = int(run_summary["source_start_frame"])
        end = int(run_summary["source_end_frame"])
        checks["all_source_waypoints_visited"] = bool(
            np.array_equal(np.unique(frames), np.arange(start, end))
        )
    else:
        checks["all_source_waypoints_visited"] = True

    transformed = np.asarray(seed_targets["transformed_targets"])
    targets = np.asarray(trace["targets"])
    start_index = (
        int(run_summary["source_start_frame"])
        if run_summary is not None and "source_start_frame" in run_summary
        else int(frames[0])
    )
    offsets = frames - start_index
    if offsets.min() < 0 or offsets.max() >= len(transformed):
        # 源帧越界说明记录与种子文件不对应，直接判失败，不索引越界崩溃。
        checks["saved_target_sequence_error"] = float("inf")
    else:
        checks["saved_target_sequence_error"] = float(
            np.max(np.abs(targets - transformed[offsets]))
        )

    position_error, angle_error = _relative_pair_error(
        np.asarray(seed_targets["source_object_world"]),
        np.asarray(seed_targets["source_targets"]),
        np.asarray(seed_targets["target_object_world"]),
        transformed,
    )
    checks["object_relative_position_error_m"] = position_error
    checks["object_relative_angle_error_rad"] = angle_error

    solved = np.asarray(trace["u"])
    joint_command = _joint_command_from_action(actions)
    checks["joint_action_mapping_error_rad"] = float(
        np.max(np.abs(joint_command - (np.asarray(trace["q"])[:-1] + solved[:, SOLVED_JOINT_OFFSET:] / (1.0 / control_dt))))
    )
    base_scale = np.asarray(action_contract.get("base_action_scale", DEFAULT_BASE_ACTION_SCALE), dtype=float)
    checks["base_action_mapping_error"] = float(
        np.max(np.abs(actions[:, :3] - solved[:, :3] / base_scale))
    )
    eef = np.asarray(trace["eef"])
    checks["target_vs_actual_eef_rms_m"] = [
        float(np.sqrt(np.mean(np.linalg.norm(targets[:, j, :3, 3] - eef[1:, j, :3, 3], axis=1) ** 2)))
        for j in range(targets.shape[1])
    ]

    passed = bool(
        checks["complete_state_lengths"]
        and checks["complete_action_lengths"]
        and checks["all_numeric_finite"]
        and checks["time_step_error_s"] < TIME_STEP_TOLERANCE_S
        and checks["source_frames_in_order"]
        and checks["all_source_waypoints_visited"]
        and checks["saved_target_sequence_error"] < TARGET_SEQUENCE_TOLERANCE
        and checks["object_relative_position_error_m"] <= RELATIVE_POSITION_TOLERANCE_M
        and checks["object_relative_angle_error_rad"] <= RELATIVE_ANGLE_TOLERANCE_RAD
        and checks["joint_action_mapping_error_rad"] < ACTION_MAPPING_TOLERANCE
        and checks["base_action_mapping_error"] < ACTION_MAPPING_TOLERANCE
    )
    return IntegrityReport(checks=checks, passed=passed)


def load_trace_arrays(run_directory) -> TrajectoryArrays:
    """从一个运行目录读出轨迹数组。

    输入:
      · run_directory: 含 ``trajectory.npz`` 的目录。
    输出:
      · 返回 ``TrajectoryArrays``；数组按文件内名称保存。
    失败行为:
      · 文件不存在或无法读取时抛 ``TrajectoryFormatError``。
    """
    from pathlib import Path

    path = Path(run_directory) / "trajectory.npz"
    if not path.is_file():
        raise TrajectoryFormatError(f"轨迹文件不存在: {path}")
    with np.load(path) as archive:
        return TrajectoryArrays(arrays={name: np.asarray(archive[name]) for name in archive.files})


def load_seed_targets(run_directory) -> dict[str, np.ndarray]:
    """从一个运行目录读出种子目标数组。

    输入:
      · run_directory: 含 ``seed_targets.npz`` 的目录。
    输出:
      · 返回名称到数组的字典。
    失败行为:
      · 文件不存在或无法读取时抛 ``TrajectoryFormatError``。
    """
    from pathlib import Path

    path = Path(run_directory) / "seed_targets.npz"
    if not path.is_file():
        raise TrajectoryFormatError(f"种子目标文件不存在: {path}")
    with np.load(path) as archive:
        return {name: np.asarray(archive[name]) for name in archive.files}
