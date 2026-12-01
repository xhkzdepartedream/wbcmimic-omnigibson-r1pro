"""PnP 源动作回放解码：逐帧世界系末端目标与实测状态。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from wbog.core.geometry.rigid_transforms import pose_to_matrix_xyzw
from wbog.data.media.rgb_video_export import save_camera_frames
from wbog.core.geometry.rigid_transforms import end_effector_error
from wbog.runtime.robots.r1pro_state import (
    capture_robot_state,
    command_eef_targets,
    finger_command_from_action,
)
from .._common import ARMS, _arm_targets, _numpy
from .phases import detect_phase_steps


@dataclass
class PnpSourcePath:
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
    decode_errors: dict[str, float] = field(default_factory=dict)
    close_start: int | None = None
    release_start: int | None = None


def save_source_path_npz(run_dir: str, path: PnpSourcePath) -> str:
    """把源路径逐帧数组落盘为 ``source_path.npz``。

    输入: run_dir: 产物目录；path: 待落盘的 ``PnpSourcePath``。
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


def load_source_path_npz(path: str) -> PnpSourcePath:
    """从 ``source_path.npz`` 还原 ``PnpSourcePath``（前摇缓存命中时使用）。

    输入: path: npz 文件路径。
    输出: 返回等价的 ``PnpSourcePath``；``grasp_step``/``release_step`` 的 -1 还原为 None，
        ``decode_errors`` 为空字典（该字段落在 ``source_path.json``，由调用方另行恢复）。
    失败行为: 文件缺失或缺少必需数组时抛 ``FileNotFoundError`` / ``KeyError``。
    """
    with np.load(path, allow_pickle=True) as loaded:
        grasp = int(loaded["grasp_step"])
        release = int(loaded["release_step"])
        close_start = loaded["close_start"].item() if "close_start" in loaded else None
        release_start = loaded["release_start"].item() if "release_start" in loaded else None
        return PnpSourcePath(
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
) -> PnpSourcePath:
    """从当前基线快照回放源动作，解码逐帧世界系末端目标并记录实测状态。

    ``close_start`` 为指定手臂夹爪闭合起点，``release_start`` 为抓取后开爪起点；
    两者由 ``phases.detect_phase_steps`` 从实测夹爪命令与抓取状态检测。
    """
    by_name = {obj.name: obj for obj in env.scene.objects}
    sand, box = by_name[object_name], by_name.get(box_name)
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
    grasp_step = release_step = None
    held_before = False

    for index, action in enumerate(actions):
        reading = runtime.read()
        state = capture_robot_state(runtime, reading=reading)
        before = command_eef_targets(action, runtime, state.base_pose_world)
        targets_before[index] = _arm_targets(before)
        base_pose[index] = state.base_pose_world
        object_pose[index] = pose_to_matrix_xyzw(_numpy(sand.get_position()),
                                                 _numpy(sand.get_orientation()))
        if box is not None:
            box_pose[index] = pose_to_matrix_xyzw(_numpy(box.get_position()),
                                                  _numpy(box.get_orientation()))
        gripper[index] = [finger_command_from_action(action, runtime, arm) for arm in ARMS]

        runtime.act(action)
        after_reading = runtime.read()
        targets_after[index] = _arm_targets(command_eef_targets(
            action, runtime, after_reading["T_world_base"]))
        measured[index] = _arm_targets({arm: after_reading["eef"][arm] for arm in ARMS})

        held = sand in (getattr(robot, "_ag_obj_in_hand", {}) or {}).values()
        held_flags[index] = held
        if held and not held_before:
            grasp_step = index
        if held_before and not held and grasp_step is not None and release_step is None:
            release_step = index
        held_before = held
        if cameras and (index == 0 or index == count - 1 or index == grasp_step):
            save_camera_frames(run_dir, index, cameras)

    if grasp_step is None:
        raise RuntimeError("源动作回放未触发 assisted grasp，无法建立目标路径")
    close_start, _, release_start = detect_phase_steps(gripper, held_flags, active_arm=active_arm)

    def errors(targets):
        """逐帧逐臂位置/转角误差，返回 ``{mean,max}``。"""
        position = np.array([[end_effector_error(measured[k, a], targets[k, a])[0]
                              for a in range(2)] for k in range(count)])
        rotation = np.array([[end_effector_error(measured[k, a], targets[k, a])[1]
                              for a in range(2)] for k in range(count)])
        return {
            "position_mean_m": float(position.mean()),
            "position_max_m": float(position.max()),
            "rotation_mean_rad": float(rotation.mean()),
            "rotation_max_rad": float(rotation.max()),
        }

    errors_before, errors_after = errors(targets_before), errors(targets_after)
    targets = targets_before if errors_before["position_mean_m"] <= errors_after["position_mean_m"] else targets_after
    path = PnpSourcePath(
        actions=np.asarray(actions, dtype=np.float64),
        targets=targets,
        targets_before=targets_before,
        targets_after=targets_after,
        measured_eef=measured,
        object_pose=object_pose,
        box_pose=box_pose,
        base_pose=base_pose,
        gripper=gripper,
        grasp_step=grasp_step,
        release_step=release_step,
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
) -> PnpSourcePath:
    """直接由 HDF5 逐帧真值 ``state`` 解码零底盘漂移的世界系末端目标。

    算法与依据:
      · 长程移动 PnP 开环重放 ``action`` 会累积底盘速度积分漂移；本函数逐帧调用 ``og.sim.load_state`` 读取真实底盘位姿 ``T_world_base``，再叠加 ``action[k]`` 的绝对关节目标经正运动学解码 ``targets[k]``。
      · 若 ``load_state`` 未恢复 ``_ag_obj_in_hand`` 标记，则在指定手臂闭爪窗口内按物体相对首帧位移超过 ``motion_grasp_tol_m`` 兜底定位 ``grasp_step`` 与 ``release_step``，并在 ``decode_errors['grasp_source']`` 标注来源。
    输入: env/runtime 为仿真与机器人运行时；actions 形状 (N, 23)；states 为长度 N 的逐帧序列化状态；object_name/box_name 为被搬运物与可选放置容器名；active_arm 为 `'left'` 或 `'right'`。
    输出: 含零漂移 ``targets`` 与抓取边界的 ``PnpSourcePath``，并落盘 ``source_path.npz``。
    失败行为: ``actions`` 与 ``states`` 长度不等、手臂名非法或无法检测到抓取边界时抛 ``ValueError`` / ``RuntimeError``。
    """
    import omnigibson as og
    import torch

    count = len(actions)
    if len(states) != count or count == 0:
        raise ValueError("actions 与 states 必须非空且等长")
    by_name = {obj.name: obj for obj in env.scene.objects}
    sand = by_name[object_name]
    box = by_name.get(box_name) if box_name else None
    robot = env.scene.robots[0]

    targets = np.zeros((count, 2, 4, 4))
    measured = np.zeros((count, 2, 4, 4))
    object_pose = np.zeros((count, 4, 4))
    box_pose = np.zeros((count, 4, 4))
    base_pose = np.zeros((count, 4, 4))
    gripper = np.zeros((count, 2))
    held_flags = np.zeros(count, dtype=bool)
    grasp_step = release_step = None
    held_before = False

    for index, (action, frame_state) in enumerate(zip(actions, states)):
        og.sim.load_state(torch.tensor(frame_state, dtype=torch.float32), serialized=True)
        reading = runtime.read()
        state = capture_robot_state(runtime, reading=reading)
        decoded = command_eef_targets(action, runtime, state.base_pose_world)
        targets[index] = _arm_targets(decoded)
        measured[index] = _arm_targets({arm: reading["eef"][arm] for arm in ARMS})
        base_pose[index] = state.base_pose_world
        object_pose[index] = pose_to_matrix_xyzw(
            _numpy(sand.get_position()), _numpy(sand.get_orientation()))
        if box is not None:
            box_pose[index] = pose_to_matrix_xyzw(
                _numpy(box.get_position()), _numpy(box.get_orientation()))
        else:
            box_pose[index] = np.eye(4)
        gripper[index] = [finger_command_from_action(action, runtime, arm) for arm in ARMS]

        held = sand in (getattr(robot, "_ag_obj_in_hand", {}) or {}).values()
        held_flags[index] = held
        if held and not held_before:
            grasp_step = index
        if held_before and not held and grasp_step is not None and release_step is None:
            release_step = index
        held_before = held
        if cameras and (index == 0 or index == count - 1 or index == grasp_step):
            save_camera_frames(run_dir, index, cameras)

    grasp_source = "assisted_flag"
    if grasp_step is None:
        # 兜底：部分 HDF5 load_state 不还原 assisted 锁存字典，按指定手臂闭爪 + 物体离位定位抓取窗口。
        arm_col = 0 if str(active_arm).strip().lower() == "left" else 1
        disp = np.linalg.norm(object_pose[:, :3, 3] - object_pose[0, :3, 3], axis=1)
        moved_while_closed = np.where((gripper[:, arm_col] < 0.5) & (disp >= float(motion_grasp_tol_m)))[0]
        if moved_while_closed.size == 0:
            raise RuntimeError("HDF5 真值状态未检测到 assisted grasp 或闭爪持物移动，无法建立目标路径")
        grasp_step = int(moved_while_closed[0])
        release_candidates = np.where((np.arange(count) > grasp_step) & (gripper[:, arm_col] >= 0.5))[0]
        release_step = int(release_candidates[0]) if release_candidates.size else None
        end_hold = count if release_step is None else release_step
        held_flags[grasp_step:end_hold] = True
        grasp_source = "object_motion_fallback"

    close_start, _, release_start = detect_phase_steps(gripper, held_flags, active_arm=active_arm)
    position = np.array([[end_effector_error(measured[k, a], targets[k, a])[0]
                          for a in range(2)] for k in range(count)])
    rotation = np.array([[end_effector_error(measured[k, a], targets[k, a])[1]
                          for a in range(2)] for k in range(count)])
    decode_errors = {
        "mode": "hdf5_states",
        "grasp_source": grasp_source,
        "position_mean_m": float(position.mean()),
        "position_max_m": float(position.max()),
        "rotation_mean_rad": float(rotation.mean()),
        "rotation_max_rad": float(rotation.max()),
    }
    path = PnpSourcePath(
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
