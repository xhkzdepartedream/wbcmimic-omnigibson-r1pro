"""通用源轨迹紧凑化：裁掉连续静止段并给出步骤重映射。

本模块只对逐帧数组做索引层面的筛选，不读文件、不建仿真、不依赖任何任务专名。输入是
逐帧运动信号（动作、末端目标、底盘位姿等）、可选夹爪命令与可选保护帧，输出保留帧索引、
压缩前后统计与 ``remap_step`` 映射；算法保证首末帧、夹爪状态变化窗口、保护帧窗口与
全部活跃运动帧永不丢弃。逐帧信号既可传长度 N 的一维数组，也可传末两维为 ``(4, 4)``
的位姿数组（此时按平移范数与旋转角判定是否运动）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

#: 默认运动容差：逐元素最大绝对变化量；位姿信号按米 / 弧度解释。
DEFAULT_MOTION_TOL = 1e-3

#: 默认夹爪命令变化容差：小于该值的相邻帧差不算状态变化。
DEFAULT_GRIPPER_TOL = 0.02


def _as_pose_blocks(array: np.ndarray) -> np.ndarray | None:
    """判断数组是否为逐帧齐次位姿块，是则返回 ``(N, ..., 4, 4)`` 视图。

    输入: array: 形状任意的逐帧数组。
    输出: 末两维为 ``(4, 4)`` 时原样返回，否则返回 ``None``。
    """
    if array.ndim >= 3 and array.shape[-2:] == (4, 4):
        return array
    return None


def frame_deltas(signal: Any) -> np.ndarray:
    """计算逐帧信号相对前一帧的变化量，首帧记 0。

    算法与依据:
      · 逐帧位姿块（末两维 ``4x4``）取平移范数与旋转矩阵最大元素差两者的较大值，
        避免纯旋转被判成静止，且容差单位与其它信号同一量级。
      · 其余信号展平成 ``(N, -1)`` 后取各分量绝对差的最大值。
    输入: signal: 形状 ``(N,)``/``(N, C)``/``(N, ..., 4, 4)`` 的逐帧数组。
    输出: 形状 ``(N,)`` 的 float64 变化量数组，``[0]`` 恒为 0。
    失败行为: 输入非一维以上、含 NaN 或帧数为 0 时抛 ``ValueError``。
    """
    array = np.asarray(signal, dtype=np.float64)
    if array.ndim == 0 or array.shape[0] == 0:
        raise ValueError("signal 至少需要一帧")
    if not np.isfinite(array).all():
        raise ValueError("signal 含 NaN 或无穷值")
    poses = _as_pose_blocks(array)
    if poses is not None:
        flat = poses.reshape(poses.shape[0], -1, 4, 4)
        translation = np.linalg.norm(flat[1:, :, :3, 3] - flat[:-1, :, :3, 3], axis=-1)
        rotation = np.abs(flat[1:, :, :3, :3] - flat[:-1, :, :3, :3]).reshape(flat.shape[0] - 1, -1)
        deltas = np.maximum(translation.max(axis=-1), rotation.max(axis=-1))
    else:
        flat = array.reshape(array.shape[0], -1)
        deltas = np.abs(np.diff(flat, axis=0)).max(axis=-1)
    return np.r_[0.0, deltas].astype(np.float64)


def frame_magnitudes(signal: Any) -> np.ndarray:
    """计算逐帧信号幅值（展平取每帧各分量绝对值的最大值）。

    算法与依据:
      · 速度指令通道（如底盘线速度/偏航角速度）在恒速阶段相邻帧差接近零，
        不能只靠 ``frame_deltas`` 判运动；按帧内最大绝对幅值可保活非零恒速段。
    输入: signal: 形状 ``(N,)``/``(N, C)``/``(N, ...)`` 的逐帧数组。
    输出: 形状 ``(N,)`` 的 float64 幅值数组。
    失败行为: 输入非一维以上、含 NaN/无穷或帧数为 0 时抛 ``ValueError``。
    """
    array = np.asarray(signal, dtype=np.float64)
    if array.ndim == 0 or array.shape[0] == 0:
        raise ValueError("signal 至少需要一帧")
    if not np.isfinite(array).all():
        raise ValueError("signal 含 NaN 或无穷值")
    flat = array.reshape(array.shape[0], -1)
    return np.abs(flat).max(axis=-1).astype(np.float64)


def _resolve_tol(motion_tol: Mapping[str, float] | float | None, name: str) -> float:
    """把逐信号或统一的运动容差解析成单个浮点容差。

    输入: motion_tol: ``None``、统一浮点值或 ``{信号名: 容差}`` 映射；name: 信号名。
    输出: 该信号使用的非负容差浮点值。
    失败行为: 容差为负或非有限时抛 ``ValueError``。
    """
    if motion_tol is None:
        value = DEFAULT_MOTION_TOL
    elif isinstance(motion_tol, Mapping):
        value = float(motion_tol.get(name, DEFAULT_MOTION_TOL))
    else:
        value = float(motion_tol)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"motion_tol 必须是有限非负数，收到 {value!r}")
    return value


def gripper_changes(gripper: Any, tolerance: float = DEFAULT_GRIPPER_TOL) -> np.ndarray:
    """返回夹爪命令发生状态变化的帧号（变化帧即新状态的首帧）。

    输入:
      · gripper: 形状 ``(N,)`` 或 ``(N, k)`` 的逐帧夹爪命令。
      · tolerance: 任一通道相邻帧差超过该值即视为状态变化。
    输出: 升序 int64 帧号数组；无变化时为空数组。
    失败行为: 数组维度非法、帧数为 0 或容差非正时抛 ``ValueError``。
    """
    array = np.asarray(gripper, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError("gripper 必须是非空的 (N,) 或 (N, k) 数组")
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError(f"tolerance 必须是有限正数，收到 {tolerance!r}")
    changed = np.abs(np.diff(array, axis=0)).max(axis=-1) > tolerance
    return (np.flatnonzero(changed) + 1).astype(np.int64)


def gripper_states(gripper: Any, dead_band: float = DEFAULT_GRIPPER_TOL) -> np.ndarray:
    """把逐帧夹爪命令量化成三态（闭 / 中间 / 开）。

    算法与依据:
      · 命令绝对值不超过 ``dead_band`` 视为中间态 0，否则按符号取 -1（闭合）/ +1（张开）。
      · 遥操作夹爪是平滑模拟量，单帧变化量往往极小（零点几毫弧/帧），只有电平翻转才是真正的抓放事件。
    输入: gripper: 形状 ``(N,)`` 或 ``(N, k)`` 的逐帧夹爪命令；dead_band: 中间带半宽。
    输出: ``(N, k)`` int8 三态矩阵。
    失败行为: 数组维度非法、帧数为 0 或 dead_band 非正时抛 ``ValueError``。
    """
    array = np.asarray(gripper, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] == 0:
        raise ValueError("gripper 必须是非空的 (N,) 或 (N, k) 数组")
    if not np.isfinite(dead_band) or dead_band <= 0.0:
        raise ValueError(f"dead_band 必须是有限正数，收到 {dead_band!r}")
    if not np.isfinite(array).all():
        raise ValueError("gripper 含 NaN 或无穷值")
    states = np.sign(np.where(np.abs(array) <= dead_band, 0.0, array))
    return states.astype(np.int8)


def gripper_state_changes(gripper: Any, dead_band: float = DEFAULT_GRIPPER_TOL) -> np.ndarray:
    """返回夹爪命令电平翻转的帧号（翻转帧即新状态的首帧）。

    输入: gripper: 逐帧夹爪命令 ``(N,)`` 或 ``(N, k)``；dead_band: 中间带半宽（见 ``gripper_states``）。
    输出: 升序 int64 帧号数组；无翻转时为空数组。
    失败行为: 同 ``gripper_states``。
    """
    states = gripper_states(gripper, dead_band=dead_band)
    changed = (states[1:] != states[:-1]).any(axis=-1)
    return (np.flatnonzero(changed) + 1).astype(np.int64)


def _window(center: int, before: int, after: int, frames: int) -> range:
    """把保护窗口裁剪到合法帧区间内。

    输入: center: 窗口中心帧；before/after: 向前、向后帧数；frames: 总帧数。
    输出: 半开区间 ``range``，落在 ``[0, frames)`` 内。
    """
    return range(max(0, center - before), min(frames, center + after + 1))


@dataclass(frozen=True)
class TrajectoryCompaction:
    """一次紧凑化的结果：保留帧、保留原因与压缩统计。

    属性:
      · keep_indices: 升序去重的保留帧索引，保证包含首帧与末帧。
      · reasons: 与 ``keep_indices`` 等长的保留原因标签（首末帧/活跃运动/夹爪变化窗口/保护帧/静止段缓冲）。
      · stats: 压缩前后统计字典，含帧数、压缩比、各类保留计数与最长被裁静止段长度。
    """

    keep_indices: np.ndarray
    reasons: tuple[str, ...] = field(default=())
    stats: Mapping[str, Any] = field(default_factory=dict)

    def remap_step(self, step: int) -> int:
        """把原轨迹帧号映射到压缩后帧号（未保留帧落到其前方最近的保留帧）。

        输入: step: 原轨迹帧号，允许越界。
        输出: 压缩后 0 基帧号。
        """
        return remap_step(self.keep_indices, step)

    def apply(self, **arrays: Any) -> dict[str, np.ndarray]:
        """按保留索引切片给定的逐帧数组。

        输入: arrays: 关键字参数，每个值是形状 ``(N, ...)`` 的逐帧数组。
        输出: 同名关键字字典，每个数组沿第 0 轴按 ``keep_indices`` 切片。
        失败行为: 某数组第 0 轴长度与轨迹帧数不一致时抛 ``ValueError``。
        """
        frames = int(self.stats.get("frames", 0))
        out: dict[str, np.ndarray] = {}
        for name, value in arrays.items():
            array = np.asarray(value)
            if array.ndim == 0 or array.shape[0] != frames:
                raise ValueError(f"{name} 第 0 轴长度应为 {frames}，收到 {array.shape}")
            out[name] = array[self.keep_indices]
        return out


def remap_step(keep_indices: Sequence[int], step: int) -> int:
    """把原轨迹帧号映射到压缩后帧号。

    算法与依据: 在保留索引上做右插查找，命中帧取自身位置，未保留帧落到其前方最近的保留帧，
    因此压缩轨迹第 ``remap_step(k)`` 步与原轨迹第 ``k`` 步对应同一物理时刻（或其后最近的可执行帧）。
    输入: keep_indices: 升序保留索引；step: 原轨迹帧号（允许越界，负值钳到 0）。
    输出: 压缩后 0 基帧号。
    失败行为: ``keep_indices`` 为空时抛 ``ValueError``。
    """
    keep = np.asarray(keep_indices, dtype=np.int64).ravel()
    if keep.size == 0:
        raise ValueError("keep_indices 不能为空")
    position = int(np.searchsorted(keep, int(step), side="right")) - 1
    return max(0, position)


def compact_trajectory(
    frames: int,
    *,
    motion: Mapping[str, Any] | None = None,
    motion_tol: Mapping[str, float] | float | None = None,
    velocity: Mapping[str, Any] | None = None,
    velocity_tol: Mapping[str, float] | float | None = None,
    gripper: Any | None = None,
    gripper_dead_band: float = DEFAULT_GRIPPER_TOL,
    pin_indices: Iterable[int] = (),
    still_run_min: int = 3,
    run_keep_head: int = 1,
    run_keep_tail: int = 1,
    gripper_window: int = 2,
    pin_window: int = 2,
) -> TrajectoryCompaction:
    """裁剪连续静止段，返回保留帧索引与压缩统计。

    算法与依据:
      · 逐帧运动信号按 ``frame_deltas`` 判定活跃帧；一次位移跨相邻两帧，故两帧都算活跃，
        位移段首尾不被截掉。
      · 可选速度信号按 ``frame_magnitudes`` 判定非零速度活跃帧；动作 ``t`` 推动状态 ``t→t+1``，
        故同时保留 ``t`` 与 ``t+1``，保证恒速段及结束边界完整不被误裁。
      · 夹爪状态变化帧前后各保留 ``gripper_window`` 帧，``pin_indices`` 前后各保留 ``pin_window`` 帧，首末帧恒保留。
      · 仅当连续静止段长度达到 ``still_run_min`` 时才裁剪，每段只留首部 ``run_keep_head`` 与尾部 ``run_keep_tail`` 帧；
        段内已被夹爪/保护帧窗口覆盖的帧仍保留，因此事件零丢失。
    输入:
      · frames: 原轨迹帧数。
      · motion: ``{信号名: 逐帧数组}``，任一信号在该帧有变化即视为活跃。
      · motion_tol: 统一容差或 ``{信号名: 容差}``；缺省按 ``DEFAULT_MOTION_TOL``。
      · velocity: ``{速度信号名: 逐帧数组}``，任一速度幅值超过容差即视该步为活跃。
      · velocity_tol: 统一速度容差或 ``{信号名: 容差}``；缺省按 ``DEFAULT_MOTION_TOL``。
      · gripper: 逐帧夹爪命令 ``(N,)`` 或 ``(N, k)``，``None`` 表示不参与。
      · gripper_dead_band: 夹爪电平判定的中间带半宽；电平翻转（闭↔开）帧才算状态变化。
      · pin_indices: 必须保留的帧号（如抓取帧、放盘帧）。
      · still_run_min / run_keep_head / run_keep_tail: 静止段最小裁剪长度与首尾缓冲帧数。
      · gripper_window / pin_window: 夹爪变化帧与保护帧的前后保留帧数。
    输出: ``TrajectoryCompaction``，``keep_indices`` 升序去重且包含首末帧。
    失败行为: 帧数非正、信号长度与帧数不符、保护帧越界或窗口参数为负时抛 ``ValueError``。
    """
    total = int(frames)
    if total <= 0:
        raise ValueError(f"frames 必须为正整数，收到 {frames!r}")
    for name, value in (("still_run_min", still_run_min), ("run_keep_head", run_keep_head),
                        ("run_keep_tail", run_keep_tail), ("gripper_window", gripper_window),
                        ("pin_window", pin_window)):
        if int(value) < 0:
            raise ValueError(f"{name} 不能为负，收到 {value!r}")

    signals: dict[str, np.ndarray] = {}
    for name, signal in (motion or {}).items():
        deltas = frame_deltas(signal)
        if deltas.shape[0] != total:
            raise ValueError(f"信号 {name} 帧数应为 {total}，收到 {deltas.shape[0]}")
        signals[str(name)] = deltas

    velocity_signals: dict[str, np.ndarray] = {}
    for name, signal in (velocity or {}).items():
        magnitudes = frame_magnitudes(signal)
        if magnitudes.shape[0] != total:
            raise ValueError(f"速度信号 {name} 帧数应为 {total}，收到 {magnitudes.shape[0]}")
        velocity_signals[str(name)] = magnitudes

    active = np.zeros(total, dtype=bool)
    motion_active = np.zeros(total, dtype=bool)
    active_tol: dict[str, float] = {}
    for name, deltas in signals.items():
        tolerance = _resolve_tol(motion_tol, name)
        active_tol[name] = tolerance
        moving = deltas > tolerance
        motion_active |= moving | np.r_[moving[1:], False]

    vel_active = np.zeros(total, dtype=bool)
    vel_tol: dict[str, float] = {}
    for name, magnitudes in velocity_signals.items():
        tolerance = _resolve_tol(velocity_tol, name)
        vel_tol[name] = tolerance
        moving = magnitudes > tolerance
        # 动作 t 驱动状态 t→t+1：同时保活动作帧 t 与落地后状态帧 t+1。
        vel_active |= moving | np.r_[False, moving[:-1]]

    active = motion_active | vel_active

    keep_reason: dict[int, set[str]] = {}

    def mark(indices: Iterable[int], reason: str) -> None:
        """把帧号记入保留集合，并累加保留原因。"""
        for index in indices:
            frame_index = int(index)
            if 0 <= frame_index < total:
                keep_reason.setdefault(frame_index, set()).add(reason)

    mark((0, total - 1), "boundary")
    mark(np.flatnonzero(motion_active), "motion")
    mark(np.flatnonzero(vel_active), "velocity")

    change_frames = np.zeros(0, dtype=np.int64)
    if gripper is not None:
        change_frames = gripper_state_changes(gripper, dead_band=gripper_dead_band)
        if np.asarray(gripper).shape[0] != total:
            raise ValueError(f"gripper 帧数应为 {total}，收到 {np.asarray(gripper).shape[0]}")
        for frame in change_frames:
            mark(_window(int(frame), gripper_window, gripper_window, total), "gripper_change_window")

    pins = sorted({int(index) for index in pin_indices})
    for pin in pins:
        if not 0 <= pin < total:
            raise ValueError(f"pin_indices 越界：{pin} 不在 0..{total - 1}")
        mark(_window(pin, pin_window, pin_window, total), "pin_window")

    static = ~active
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index in range(total):
        if static[index] and start is None:
            start = index
        elif not static[index] and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, total - 1))

    trimmed_runs = 0
    longest_trimmed = 0
    for run_start, run_end in runs:
        length = run_end - run_start + 1
        if length < max(1, int(still_run_min)):
            mark(range(run_start, run_end + 1), "short_static_run")
            continue
        trimmed_runs += 1
        longest_trimmed = max(longest_trimmed, length)
        mark(range(run_start, run_start + int(run_keep_head)), "static_run_head")
        mark(range(run_end - int(run_keep_tail) + 1, run_end + 1), "static_run_tail")

    keep = np.asarray(sorted(keep_reason), dtype=np.int64)
    reasons = tuple("+".join(sorted(keep_reason[int(index)])) for index in keep)
    counts: dict[str, int] = {}
    for labels in reasons:
        for label in labels.split("+"):
            counts[label] = counts.get(label, 0) + 1
    stats = {
        "frames": total,
        "kept": int(keep.size),
        "dropped": int(total - keep.size),
        "ratio": float(keep.size) / float(total),
        "motion_signals": sorted(signals),
        "motion_tol": active_tol,
        "velocity_signals": sorted(velocity_signals),
        "velocity_tol": vel_tol,
        "gripper_change_frames": [int(frame) for frame in change_frames],
        "pin_indices": pins,
        "static_runs": len(runs),
        "trimmed_static_runs": trimmed_runs,
        "longest_trimmed_static_run": longest_trimmed,
        "reason_counts": dict(sorted(counts.items())),
    }
    return TrajectoryCompaction(keep_indices=keep, reasons=reasons, stats=stats)


__all__ = [
    "DEFAULT_GRIPPER_TOL",
    "DEFAULT_MOTION_TOL",
    "TrajectoryCompaction",
    "compact_trajectory",
    "frame_deltas",
    "frame_magnitudes",
    "gripper_changes",
    "gripper_state_changes",
    "gripper_states",
    "remap_step",
]
