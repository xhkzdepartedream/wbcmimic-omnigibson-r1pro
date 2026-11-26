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


def record_source_path(
    env: Any,
    runtime: Any,
    actions: np.ndarray,
    object_name: str,
    box_name: str,
    run_dir: str,
    cameras: dict[str, Any] | None = None,
) -> PnpSourcePath:
    """从当前基线快照回放源动作，解码逐帧世界系末端目标并记录实测状态。

    ``close_start`` 为右手夹爪闭合起点， ``release_start`` 为抓取后开爪起点；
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
    close_start, _, release_start = detect_phase_steps(gripper, held_flags)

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
    np.savez_compressed(
        os.path.join(run_dir, "source_path.npz"),
        actions=path.actions, targets=path.targets,
        targets_before=path.targets_before, targets_after=path.targets_after,
        measured_eef=path.measured_eef, object_pose=path.object_pose,
        box_pose=path.box_pose, base_pose=path.base_pose, gripper=path.gripper,
        grasp_step=-1 if grasp_step is None else grasp_step,
        release_step=-1 if release_step is None else release_step,
        close_start=close_start, release_start=release_start,
    )
    return path
