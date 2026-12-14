"""通用源轨迹解码：逐帧动作/真值状态 → 世界系末端目标与抓取边界。

本模块复用 core 几何、机器人状态读取、环境快径与媒体导出，不导入任务包、不含单任务实体名；
具体被搬运物与放置容器由调用方以 ``object_name`` / ``box_name`` 传入。阶段边界检测与
抓取边沿跟踪都是纯逻辑（NumPy 即可），因此与仿真解耦，可被任意任务复用。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from wbog.core.geometry.rigid_transforms import end_effector_error, pose_to_matrix_xyzw
from wbog.data.media.rgb_video_export import save_camera_frames
from wbog.runtime.robots.r1pro_state import (
    END_EFFECTOR_ARMS,
    capture_robot_state,
    command_eef_targets,
    finger_command_from_action,
)

ARMS = END_EFFECTOR_ARMS
"""双臂固定顺序；数组列序、目标堆叠顺序一律以此为准。"""

_ARM_COLUMN = {"left": 0, "right": 1}


def to_numpy(value: Any) -> np.ndarray:
    """把 torch 张量或数组转成 NumPy（只做转换，不做拷贝语义假设）。"""
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def arm_targets(targets: dict[str, np.ndarray]) -> np.ndarray:
    """把左右末端目标字典堆成 ``(2, 4, 4)``，顺序固定为 ``ARMS``。"""
    return np.stack([np.asarray(targets[arm], dtype=np.float64) for arm in ARMS])


def detect_phase_steps(
    gripper: np.ndarray,
    held: np.ndarray,
    *,
    active_arm: str = "right",
) -> tuple[int, int, int]:
    """从指定手臂的夹爪命令与 assisted 抓取状态切出三个边界。

    输入:
      · gripper: 形状 (N, 2)，列顺序为 left/right；开爪值 >=0.5，闭爪值 <0.5。
      · held: 形状 (N,)，表示该帧抓取是否挂上。
      · active_arm: 执行抓取的手臂名（`'left'` 或 `'right'`），默认 `'right'` 以兼容既有调用。
    输出: 返回 ``(close_start, grasp_latch, release_start)``。
    失败行为: 手臂名非法、数组形状不匹配或任一边界缺失时抛 ``ValueError``。
    """
    arm_key = str(active_arm).strip().lower()
    if arm_key not in _ARM_COLUMN:
        raise ValueError(f"active_arm 必须是 'left' 或 'right'，收到 {active_arm!r}")
    col = _ARM_COLUMN[arm_key]
    arm_label = "左手" if arm_key == "left" else "右手"
    commands = np.asarray(gripper, dtype=np.float64)
    if commands.ndim != 2 or commands.shape[1] != 2:
        raise ValueError("gripper 必须是 (N, 2)")
    flags = np.asarray(held, dtype=bool)
    if flags.ndim != 1 or flags.shape[0] != commands.shape[0]:
        raise ValueError("held 必须是一维且与 gripper 等长")
    closed = np.where(commands[:, col] < 0.5)[0]
    if closed.size == 0:
        raise ValueError(f"未检测到{arm_label}闭爪起点")
    close_start = int(closed[0])
    latched = np.where(flags)[0]
    if latched.size == 0:
        raise ValueError("未检测到 assisted grasp 挂起")
    grasp_latch = int(latched[0])
    after = np.where((np.arange(len(flags)) > grasp_latch) & (commands[:, col] >= 0.5))[0]
    if after.size == 0:
        raise ValueError(f"未检测到抓取后的{arm_label}开爪起点")
    return close_start, grasp_latch, int(after[0])


@dataclass
class GraspEdgeTracker:
    """跟踪一次抓放周期：首次挂上记 ``grasp_step``，之后首次脱手记 ``release_step``。

    只在 ``held`` 由 False 变 True 时记抓取，由 True 变 False 时记释放；未抓取前的脱手
    （``grasp_step is None``）忽略，重复挂上/脱手不覆写已记录的边界。这样多段抖动不会
    把一次搬运切碎。``*_source`` 用于记录该边沿对应的源轨迹帧号。
    """

    held_before: bool = False
    grasp_step: int | None = None
    release_step: int | None = None
    grasp_source: int | None = None
    release_source: int | None = None

    def update(self, held: bool, step: int, source_index: int | None = None) -> tuple[bool, bool]:
        """喂入一帧的抓取状态，返回本帧是否产生抓取/释放边沿。

        输入: held: 本帧是否挂上 assisted grasp；step: 执行步号；source_index: 对应源帧号。
        输出: ``(grasped, released)`` 两个布尔量，仅在边界首次成立的那一帧为 True。
        失败行为: 不抛异常；``held`` 按 ``bool()`` 解释。
        """
        current = bool(held)
        grasped = released = False
        if current and not self.held_before and self.grasp_step is None:
            self.grasp_step = int(step)
            self.grasp_source = None if source_index is None else int(source_index)
            grasped = True
        elif self.held_before and not current and self.grasp_step is not None \
                and self.release_step is None:
            self.release_step = int(step)
            self.release_source = None if source_index is None else int(source_index)
            released = True
        self.held_before = current
        return grasped, released


@dataclass
class DecodedSourcePath:
    """一次源动作回放解码出的逐帧目标、实测状态与抓取/释放边界。"""

    actions: np.ndarray
    targets: np.ndarray
    targets_before: np.ndarray
    targets_after: np.ndarray
    measured_eef: np.ndarray
    object_pose: np.ndarray
    box_pose: np.ndarray
    base_pose: np.ndarray
    gripper: np.ndarray
    grasp_step: int | None
    release_step: int | None
    decode_errors: dict[str, Any] = field(default_factory=dict)
    close_start: int | None = None
    release_start: int | None = None


def gate_steps_for(source: DecodedSourcePath) -> tuple[int, ...]:
    """给出闭爪前与开爪前的两个门控帧。

    输入: source: 已解码源路径（读 ``close_start`` 与 ``release_step``）。
    输出: 去重排序后的门控帧号元组；阶段步为 None 或首帧时自动跳过。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    candidates = [
        (source.close_start or 0) - 1,
        (source.release_step if source.release_step is not None else 0) - 1,
    ]
    return tuple(sorted({int(step) for step in candidates if step > 0}))


def save_source_path_npz(run_dir: str, path: DecodedSourcePath) -> str:
    """把源路径逐帧数组落盘为 ``source_path.npz``。

    输入: run_dir: 产物目录；path: 待落盘的 ``DecodedSourcePath``。
    输出: 返回写出的 npz 绝对路径；字段集合与历史产物保持一致。
    失败行为: 目录不可写时异常原样抛出。
    """
    target = os.path.join(run_dir, "source_path.npz")
    np.savez_compressed(
        target,
        actions=path.actions, targets=path.targets,
        targets_before=path.targets_before, targets_after=path.targets_after,
        measured_eef=path.measured_eef, object_pose=path.object_pose,
        box_pose=path.box_pose, base_pose=path.base_pose, gripper=path.gripper,
        grasp_step=-1 if path.grasp_step is None else path.grasp_step,
        release_step=-1 if path.release_step is None else path.release_step,
        close_start=path.close_start, release_start=path.release_start,
    )
    return target


def load_source_path_npz(path: str) -> DecodedSourcePath:
    """从 ``source_path.npz`` 还原 ``DecodedSourcePath``（前摇缓存命中时使用）。

    输入: path: npz 文件路径。
    输出: 返回等价的 ``DecodedSourcePath``；``grasp_step``/``release_step`` 的 -1 还原为 None，
        ``decode_errors`` 为空字典（该字段落在 ``source_path.json``，由调用方另行恢复）。
    失败行为: 文件缺失或缺少必需数组时抛 ``FileNotFoundError`` / ``KeyError``。
    """
    with np.load(path, allow_pickle=True) as loaded:
        grasp = int(loaded["grasp_step"])
        release = int(loaded["release_step"])
        close_start = loaded["close_start"].item() if "close_start" in loaded else None
        release_start = loaded["release_start"].item() if "release_start" in loaded else None
        return DecodedSourcePath(
            actions=loaded["actions"], targets=loaded["targets"],
            targets_before=loaded["targets_before"], targets_after=loaded["targets_after"],
            measured_eef=loaded["measured_eef"], object_pose=loaded["object_pose"],
            box_pose=loaded["box_pose"], base_pose=loaded["base_pose"],
            gripper=loaded["gripper"],
            grasp_step=None if grasp < 0 else grasp,
            release_step=None if release < 0 else release,
            decode_errors={},
            close_start=None if close_start is None or close_start == -1 else int(close_start),
            release_start=(None if release_start is None or release_start == -1
                           else int(release_start)),
        )


def record_source_path(
    env: Any,
    runtime: Any,
    actions: np.ndarray,
    object_name: str,
    box_name: str,
    run_dir: str,
    cameras: dict[str, Any] | None = None,
    *,
    active_arm: str = "right",
) -> DecodedSourcePath:
    """从当前基线快照回放源动作，解码逐帧世界系末端目标并记录实测状态。

    ``close_start`` 为指定手臂夹爪闭合起点，``release_start`` 为抓取后开爪起点；
    两者由 ``detect_phase_steps`` 从实测夹爪命令与抓取状态检测。

    输入: env/runtime 为仿真与机器人运行时；actions 形状 (N, 23)；object_name/box_name 为
        被搬运物与放置容器名；cameras 非空时按首末帧与抓取帧存图。
    输出: 含逐帧目标与抓取边界的 ``DecodedSourcePath``，并落盘 ``source_path.npz``。
    失败行为: 回放未触发 assisted grasp 时抛 ``RuntimeError``；物体名不存在时抛 ``KeyError``。
    """
    by_name = {obj.name: obj for obj in env.scene.objects}
    target_object, support_object = by_name[object_name], by_name.get(box_name)
    robot = env.scene.robots[0]
    count = len(actions)
    targets_before = np.zeros((count, 2, 4, 4))
    targets_after = np.zeros((count, 2, 4, 4))
    measured = np.zeros((count, 2, 4, 4))
    object_pose = np.zeros((count, 4, 4))
    box_pose = np.zeros((count, 4, 4))
    base_pose = np.zeros((count, 4, 4))
    gripper = np.zeros((count, 2))
    held_flags = np.zeros(count, dtype=bool)
    tracker = GraspEdgeTracker()

    for index, action in enumerate(actions):
        reading = runtime.read()
        state = capture_robot_state(runtime, reading=reading)
        before = command_eef_targets(action, runtime, state.base_pose_world)
        targets_before[index] = arm_targets(before)
        base_pose[index] = state.base_pose_world
        object_pose[index] = pose_to_matrix_xyzw(to_numpy(target_object.get_position()),
                                                 to_numpy(target_object.get_orientation()))
        if support_object is not None:
            box_pose[index] = pose_to_matrix_xyzw(to_numpy(support_object.get_position()),
                                                  to_numpy(support_object.get_orientation()))
        gripper[index] = [finger_command_from_action(action, runtime, arm) for arm in ARMS]

        runtime.act(action)
        after_reading = runtime.read()
        targets_after[index] = arm_targets(command_eef_targets(
            action, runtime, after_reading["T_world_base"]))
        measured[index] = arm_targets({arm: after_reading["eef"][arm] for arm in ARMS})

        held = target_object in (getattr(robot, "_ag_obj_in_hand", {}) or {}).values()
        held_flags[index] = held
        tracker.update(held, index)
        if cameras and (index == 0 or index == count - 1 or index == tracker.grasp_step):
            save_camera_frames(run_dir, index, cameras)

    if tracker.grasp_step is None:
        raise RuntimeError("源动作回放未触发 assisted grasp，无法建立目标路径")
    close_start, _, release_start = detect_phase_steps(
        gripper, held_flags, active_arm=active_arm)

    def errors(targets):
        """逐帧逐臂位置/转角误差，返回 ``{mean,max}``。"""
        error_pairs = [[end_effector_error(measured[k, a], targets[k, a])
                       for a in range(2)] for k in range(count)]
        pair_array = np.array(error_pairs, dtype=np.float64)
        position, rotation = pair_array[..., 0], pair_array[..., 1]
        return {
            "position_mean_m": float(position.mean()),
            "position_max_m": float(position.max()),
            "rotation_mean_rad": float(rotation.mean()),
            "rotation_max_rad": float(rotation.max()),
        }

    errors_before, errors_after = errors(targets_before), errors(targets_after)
    targets = targets_before if errors_before["position_mean_m"] <= errors_after["position_mean_m"] else targets_after
    path = DecodedSourcePath(
        actions=np.asarray(actions, dtype=np.float64),
        targets=targets,
        targets_before=targets_before,
        targets_after=targets_after,
        measured_eef=measured,
        object_pose=object_pose,
        box_pose=box_pose,
        base_pose=base_pose,
        gripper=gripper,
        grasp_step=tracker.grasp_step,
        release_step=tracker.release_step,
        decode_errors={
            "before": errors_before,
            "after": errors_after,
            "chosen": "before" if targets is targets_before else "after",
        },
        close_start=close_start,
        release_start=release_start,
    )
    save_source_path_npz(run_dir, path)
    return path


def record_source_path_from_hdf5_states(
    env: Any,
    runtime: Any,
    actions: np.ndarray,
    states: Any,
    object_name: str,
    box_name: str | None,
    run_dir: str,
    cameras: dict[str, Any] | None = None,
    *,
    active_arm: str = "right",
    motion_grasp_tol_m: float = 0.015,
    phase_override: tuple[int, int | None] | None = None,
) -> DecodedSourcePath:
    """直接由 HDF5 逐帧真值 ``state`` 解码零底盘漂移的世界系末端目标。

    算法与依据:
      · 长程移动 PnP 开环重放 ``action`` 会累积底盘速度积分漂移；本函数逐帧恢复真值状态读取真实底盘位姿 ``T_world_base``，再叠加 ``action[k]`` 的绝对关节目标经正运动学解码 ``targets[k]``。
      · 若 ``load_state`` 未恢复 ``_ag_obj_in_hand`` 标记，单臂模式在指定手臂闭爪窗口内按物体相对首帧位移超过 ``motion_grasp_tol_m`` 兜底定位；双臂纯物理模式（``active_arm='both'``，夹爪可全程保持张开）支持显式 ``phase_override=(grasp_step, release_step)`` 或按物体起动与两手张开间距兜底定位。
    输入: env/runtime 为仿真与机器人运行时；actions 形状 (N, 23)；states 为长度 N 的逐帧序列化状态；object_name/box_name 为被搬运物与可选放置容器名；active_arm 为 `'left'`、`'right'` 或 `'both'`；phase_override 为可选 ``(grasp_step, release_step)``。
    输出: 含零漂移 ``targets`` 与抓取边界的 ``DecodedSourcePath``，并落盘 ``source_path.npz``。
    失败行为: ``actions`` 与 ``states`` 长度不等、手臂名非法或无法检测到抓取边界时抛 ``ValueError`` / ``RuntimeError``。
    """
    import omnigibson as og
    import torch

    count = len(actions)
    if len(states) != count or count == 0:
        raise ValueError("actions 与 states 必须非空且等长")
    by_name = {obj.name: obj for obj in env.scene.objects}
    target_object = by_name[object_name]
    support_object = by_name.get(box_name) if box_name else None
    robot = env.scene.robots[0]

    targets = np.zeros((count, 2, 4, 4))
    measured = np.zeros((count, 2, 4, 4))
    object_pose = np.zeros((count, 4, 4))
    box_pose = np.zeros((count, 4, 4))
    base_pose = np.zeros((count, 4, 4))
    gripper = np.zeros((count, 2))
    held_flags = np.zeros(count, dtype=bool)
    tracker = GraspEdgeTracker()

    # 只加速显式分段的纯物理双臂：不以辅助吸附标记推断抓放边界。
    # 首尾全量恢复，保留下一阶段接手的完整末帧仿真状态。
    from wbog.runtime.sim.environment import L3_REVIEW, FlatStateFastInjector

    injector = None
    fast = L3_REVIEW.get() is not None or os.environ.get("WBOG_FAST_L3") == "1"
    if (fast and not cameras
            and active_arm == "both" and phase_override is not None
            and getattr(robot, "grasping_mode", None) == "physical"):
        injector = FlatStateFastInjector(og, env.scene)
    previous = None
    for index, (action, frame_state) in enumerate(zip(actions, states)):
        if (injector is None or index == 0 or index == count - 1
                or not injector.inject(frame_state, previous=previous)):
            og.sim.load_state(torch.tensor(frame_state, dtype=torch.float32), serialized=True)
            previous = None
        else:
            # 此段只读真值，不推进物理，连续成功注入间可复用未移动的对象。
            previous = frame_state
        reading = runtime.read()
        state = capture_robot_state(runtime, reading=reading, include_relative_eef=False)
        decoded = command_eef_targets(action, runtime, state.base_pose_world)
        targets[index] = arm_targets(decoded)
        measured[index] = arm_targets({arm: reading["eef"][arm] for arm in ARMS})
        base_pose[index] = state.base_pose_world
        object_pose[index] = pose_to_matrix_xyzw(
            to_numpy(target_object.get_position()), to_numpy(target_object.get_orientation()))
        if support_object is not None:
            box_pose[index] = pose_to_matrix_xyzw(
                to_numpy(support_object.get_position()), to_numpy(support_object.get_orientation()))
        else:
            box_pose[index] = np.eye(4)
        gripper[index] = [finger_command_from_action(action, runtime, arm) for arm in ARMS]

        held = target_object in (getattr(robot, "_ag_obj_in_hand", {}) or {}).values()
        held_flags[index] = held
        tracker.update(held, index)
        if cameras and (index == 0 or index == count - 1 or index == tracker.grasp_step):
            save_camera_frames(run_dir, index, cameras)

    arm_mode = str(active_arm).strip().lower()
    if arm_mode not in ("left", "right", "both"):
        raise ValueError(f"active_arm 必须是 'left'、'right' 或 'both'，收到 {active_arm!r}")

    grasp_source = "assisted_flag"
    if phase_override is not None:
        grasp_step = int(phase_override[0])
        release_step = None if phase_override[1] is None else int(phase_override[1])
        if not 0 <= grasp_step < count:
            raise ValueError(f"phase_override grasp_step 越界: {grasp_step}")
        if release_step is not None and not grasp_step < release_step < count:
            raise ValueError(f"phase_override release_step 非法: {release_step}")
        end_hold = count if release_step is None else release_step
        held_flags[grasp_step:end_hold] = True
        grasp_source = "phase_override"
    elif tracker.grasp_step is None:
        disp = np.linalg.norm(object_pose[:, :3, 3] - object_pose[0, :3, 3], axis=1)
        if arm_mode == "both":
            # 双臂纯物理抱持（无二值闭爪沿）：按物体首次离开初态定位 grasp，按两手间距显著张开定位 release。
            moved = np.where(disp >= float(motion_grasp_tol_m))[0]
            if moved.size == 0:
                raise RuntimeError("HDF5 真值状态未检测到物体移动，无法建立双臂目标路径")
            grasp_step = int(moved[0])
            hand_dist = np.linalg.norm(targets[:, 0, :3, 3] - targets[:, 1, :3, 3], axis=1)
            hold_end_probe = min(count, grasp_step + max(30, (count - grasp_step) // 3))
            hold_width = float(np.median(hand_dist[grasp_step:hold_end_probe]))
            widened = np.where((np.arange(count) > grasp_step) & (hand_dist >= hold_width + 0.08))[0]
            release_step = int(widened[0]) if widened.size else None
            end_hold = count if release_step is None else release_step
            held_flags[grasp_step:end_hold] = True
            grasp_source = "bimanual_motion_fallback"
        else:
            # 兜底：部分 HDF5 load_state 不还原 assisted 锁存字典，按指定手臂闭爪 + 物体离位定位抓取窗口。
            arm_col = 0 if arm_mode == "left" else 1
            moved_while_closed = np.where((gripper[:, arm_col] < 0.5) & (disp >= float(motion_grasp_tol_m)))[0]
            if moved_while_closed.size == 0:
                raise RuntimeError("HDF5 真值状态未检测到 assisted grasp 或闭爪持物移动，无法建立目标路径")
            grasp_step = int(moved_while_closed[0])
            release_candidates = np.where((np.arange(count) > grasp_step) & (gripper[:, arm_col] >= 0.5))[0]
            release_step = int(release_candidates[0]) if release_candidates.size else None
            end_hold = count if release_step is None else release_step
            held_flags[grasp_step:end_hold] = True
            grasp_source = "object_motion_fallback"
    else:
        grasp_step = tracker.grasp_step
        release_step = tracker.release_step

    if arm_mode == "both":
        close_start = grasp_step
        release_start = release_step
    else:
        close_start, _, release_start = detect_phase_steps(gripper, held_flags, active_arm=active_arm)
    error_pairs = [[end_effector_error(measured[k, a], targets[k, a])
                   for a in range(2)] for k in range(count)]
    pair_array = np.array(error_pairs, dtype=np.float64)
    position, rotation = pair_array[..., 0], pair_array[..., 1]
    decode_errors = {
        "mode": "hdf5_states",
        "grasp_source": grasp_source,
        "position_mean_m": float(position.mean()),
        "position_max_m": float(position.max()),
        "rotation_mean_rad": float(rotation.mean()),
        "rotation_max_rad": float(rotation.max()),
    }
    if injector is not None:
        decode_errors["fast_state"] = injector.stats()
    path = DecodedSourcePath(
        actions=np.asarray(actions, dtype=np.float64),
        targets=targets,
        targets_before=targets,
        targets_after=targets,
        measured_eef=measured,
        object_pose=object_pose,
        box_pose=box_pose,
        base_pose=base_pose,
        gripper=gripper,
        grasp_step=grasp_step,
        release_step=release_step,
        decode_errors=decode_errors,
        close_start=close_start,
        release_start=release_start,
    )
    save_source_path_npz(run_dir, path)
    return path
