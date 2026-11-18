"""源示范回放流程：恢复源场景、逐动作回放并记录源目标与实测状态。

本模块只做执行与记录，不判定增广是否合格。所有重量级组件经 ``RuntimeFactory`` 注入：
工厂只建会话，源场景恢复由 ``source_restorer`` 完成。失败时仍把已完成部分写入输出目录，
会话关闭由流程负责。
"""
from __future__ import annotations

import time
import traceback
from typing import Any, Mapping

import numpy as np

from wbog.contracts.trajectory_records import RunContext, merge_execution_summary
from wbog.pipelines.requests import SourceReplayRequest
from wbog.pipelines.run_result import RunResult
from wbog.robots.r1pro_state import END_EFFECTOR_ARMS, capture_robot_state
from wbog.storage.json_files import write_json
from wbog.storage.scene_snapshots import save_scene_snapshots
from wbog.storage.trajectory_arrays import make_trajectory_recorder

#: 源状态数组里 18 个受控关节的分段，顺序与 ``RobotState.controlled_joint_positions`` 一致。
SOURCE_CONTROLLED_SLICES = ((53, 57), (3, 10), (28, 35))

#: 源状态数组里左右末端相对位置的起点。
SOURCE_RELATIVE_EEF_OFFSETS = (17, 42)

#: 每多少控制步打印一次进度并写一张图。
PROGRESS_INTERVAL = 150

#: 每多少控制步落盘一次已完成部分。
FLUSH_INTERVAL = 500

#: 回放前多少步做源末端分叉检查。
DIVERGENCE_WINDOW = 600

#: 分叉检查允许的源末端误差，单位 m。
DIVERGENCE_TOLERANCE_M = 0.10


def _source_controlled_positions(source_state: np.ndarray) -> np.ndarray:
    """从 61 维源状态里取出 18 维受控关节位置。

    输入:
      · source_state: 形状 (61,) 的源状态。
    输出:
      · 返回形状 (18,) 的受控关节位置，顺序为躯干 4 + 左臂 7 + 右臂 7。
    失败行为:
      · 数组维度不足时抛 ``IndexError``。
    """
    values = np.asarray(source_state, dtype=np.float64)
    return np.concatenate([values[a:b] for a, b in SOURCE_CONTROLLED_SLICES])


def _build_context(request: SourceReplayRequest) -> RunContext:
    """从源回放请求构造运行上下文。

    输入:
      · request: 源回放请求，提供任务与种子标识。
    输出:
      · 返回 ``RunContext``，初始化策略记为 identity。
    失败行为:
      · 任务字段缺失时抛 ``AttributeError``。
    """
    return RunContext(
        run_kind="source",
        seed_id=str(getattr(request.seed, "seed_id", "")),
        task_id=str(getattr(request.task, "task_id", "")),
        task_type=str(getattr(request.task, "task_type", "")),
        artifact_layout_id=str(getattr(request.task, "artifact_layout_id", "")),
        initialization_strategy_id="identity",
        initialization_parameters={},
        controller_contract={},
        control_dt_s=float(getattr(request.seed, "control_dt_s", 0.0) or (1.0 / 30.0)),
    )


def _close_runtime(runtime) -> None:
    """关闭一次运行持有的会话，兼容测试假会话的 ``close`` 方法。

    输入:
      · runtime: 运行时对象，``session`` 可为会话或替身。
    输出:
      · 无返回值；资源已释放。
    失败行为:
      · 关闭过程抛出的异常向上传播。
    """
    from wbog.sim.omnigibson_session import close_simulation_session

    session = getattr(runtime, "session", runtime)
    close = getattr(session, "close", None)
    if callable(close):
        close()
    else:
        close_simulation_session(session)


def _head_camera(robot):
    """取头部相机，用于进度图。

    输入:
      · robot: OmniGibson 机器人句柄。
    输出:
      · 返回名字含 ``zed_link`` 的传感器；没有时返回 None，进度图与首帧对照随之跳过。
    失败行为:
      · 机器人没有 ``sensors`` 映射时抛 ``AttributeError``。
    """
    return next(
        (sensor for name, sensor in robot.sensors.items() if "zed_link" in name), None
    )


def replay_source_demonstration(request, runtime_factory, demonstration_loader=None,
                                source_restorer=None):
    """按请求逐动作回放源示范并保存实测轨迹、源目标与快照。

    输入:
      · request: ``SourceReplayRequest``，含种子、任务、区间、任务组件与输出目录。
      · runtime_factory: 关键字接收 ``environment_config`` 与 ``asset_descriptions`` 的工厂。
      · demonstration_loader: 可选示范数组加载器；None 时从种子清单读取 parquet。
      · source_restorer: 可选的源场景恢复步骤；None 时用生产实现。
    输出:
      · 返回 ``RunResult``；成功写 ``COMPLETED``，中途失败写 ``PARTIAL`` 且保留已完成记录。
    失败行为:
      · 工厂、恢复、绑定、场景读取或记录失败时异常被转成失败结果与部分产物。
    """
    if demonstration_loader is None:
        from wbog.storage.behavior_r1pro_demonstrations import (
            load_behavior_demonstration_arrays,
        )
        demonstration_loader = load_behavior_demonstration_arrays
    if source_restorer is None:
        from wbog.pipelines.source_restore import restore_source_demonstration_initial_state
        source_restorer = restore_source_demonstration_initial_state

    out_dir = request.output_directory
    write_json(f"{out_dir}/config.json", dict(request.environment_config))
    frames_dir = f"{out_dir}/frames"
    if request.save_frames:
        import os
        os.makedirs(frames_dir, exist_ok=True)

    summary: dict[str, object] = {
        "stage": "SOURCE_REPLAY",
        "episode": int(request.seed.episode),
        "instance_id": int(request.seed.instance_id),
        "requested_actions": int(request.segment[1]),
        "source_data": str(request.seed.data),
        "source_video": str(request.seed.video),
        "source_video_start_s": float(request.seed.video_start_s),
        "snapshot_start": int(request.snapshot_start),
        "completed_actions": 0,
        "status": "STARTING",
        "target_semantics": "FK of source absolute joint-position command at actual replayed base pose",
        "whole_task_success": False,
        "camera_head_aperture": 40.0,
        "collection_base_mass_kg": 250.0,
    }
    artifact_paths: dict[str, str] = {}
    start = time.monotonic()
    runtime = None
    recorder = None
    executed = 0
    status = "FAILED"
    error: str | None = None
    command_goals: list[np.ndarray] = []
    snapshots: list[np.ndarray] = []
    snapshot_frames: list[int] = []
    contact_events: list[dict[str, object]] = []
    loop_error: BaseException | None = None
    source_holder: dict[str, Any] = {"states": None}

    def flush() -> None:
        """把已完成部分写入磁盘。

        输入:
          · 无参数，读取闭包里的记录。
        输出:
          · 无返回值；已写出的文件路径在调用后可用。
        失败行为:
          · 记录器或快照写入失败时异常向上抛出。
        """
        summary["completed_actions"] = int(executed)
        if snapshots:
            lengths = [len(item) for item in snapshots]
            summary["snapshot_state_length_range"] = [min(lengths), max(lengths)]
        summary["wall_seconds"] = time.monotonic() - start
        if recorder is not None:
            recorder.save_partial_run_artifacts(out_dir, summary, _build_context(request))
        if snapshots:
            save_scene_snapshots(f"{out_dir}/scene_states.npz", snapshots,
                                 frame=np.asarray(snapshot_frames))
        if command_goals and source_holder["states"] is not None:
            observations = np.asarray(source_holder["states"])[: len(command_goals)]
            np.savez_compressed(
                f"{out_dir}/source_targets.npz",
                command_eef_world=np.asarray(command_goals),
                source_observation=observations,
            )
        write_json(f"{out_dir}/contact_events.json", contact_events)

    try:
        components = request.components
        asset_descriptions = tuple(request.task.roles.values())
        runtime = runtime_factory(
            environment_config=request.environment_config,
            asset_descriptions=asset_descriptions,
        )
        actions, source_states = demonstration_loader(request.seed)
        start_frame, end_frame = request.segment
        if not 0 <= start_frame < end_frame <= len(actions):
            raise ValueError("Invalid source segment")
        source_holder["states"] = source_states
        runtime = source_restorer(runtime, request.seed, source_states[0])

        task_runtime = components.runtime_factory(request.task)
        bindings = task_runtime.bind_task_entities(runtime.scene, request.task)
        recorder = make_trajectory_recorder(components.artifact_layout, "source")

        from wbog.sim.omnigibson_session import capture_simulation_snapshot
        initial_snapshot = capture_simulation_snapshot(runtime.session, serialized=True)
        np.savez_compressed(f"{out_dir}/initial_sim_state.npz", state=np.asarray(initial_snapshot))

        first_state = capture_robot_state(runtime.robot)
        first_sample = task_runtime.capture_task_sample(runtime.scene, first_state, bindings)
        recorder.append_initial_state(first_state, first_sample, None)
        expected = _source_controlled_positions(source_states[0])
        summary["initial_actual_joint_max_error_rad"] = float(np.max(
            np.abs(first_state.controlled_joint_positions - expected)
        ))
        summary["initial_relative_eef_error_m"] = [
            float(np.linalg.norm(
                first_state.eef_poses_relative[arm_index][:3, 3]
                - np.asarray(source_states[0])[offset:offset + 3]
            ))
            for arm_index, offset in enumerate(SOURCE_RELATIVE_EEF_OFFSETS)
        ]
        head = _head_camera(runtime.session.robot)
        if head is not None:
            summary["head_camera_actual"] = {
                "aperture": float(head.horizontal_aperture),
                "focal_length": float(head.focal_length),
            }

        def image(frame: int):
            """把头部相机当前画面写成 PNG 并返回数组。

            输入:
              · frame: 帧号，用作文件名。
            输出:
              · 返回 RGB 数组；未启用保存时返回 None。
            失败行为:
              · 相机取值或写文件失败时异常向上抛出。
            """
            if head is None:
                return None
            observation, _ = head.get_obs()
            rgb = np.asarray(observation["rgb"])[..., :3].astype(np.uint8)
            if request.save_frames:
                from PIL import Image
                Image.fromarray(rgb).save(f"{frames_dir}/{frame:06d}.png")
            return rgb

        rgb = image(0)
        reference = None
        try:
            if head is None or rgb is None:
                raise RuntimeError("no head camera")
            from wbog.storage.source_video import read_source_frame
            reference, decoded_frame, decoded_ms = read_source_frame(
                str(request.seed.video), float(request.seed.video_start_s)
            )
            summary["source_video_decoded_frame"] = int(decoded_frame)
            summary["source_video_decoded_ms"] = float(decoded_ms)
            from PIL import Image, ImageDraw
            source_image = Image.fromarray(reference).resize((512, 512))
            sim_image = Image.fromarray(rgb).resize((512, 512))
            panel = Image.new("RGB", (1024, 540), "white")
            panel.paste(source_image, (0, 28))
            panel.paste(sim_image, (512, 28))
            draw = ImageDraw.Draw(panel)
            draw.text((10, 6), f"Source ep{request.seed.episode} first frame", fill="black")
            draw.text((522, 6), "Restored; head aperture=40.0", fill="black")
            panel.save(f"{out_dir}/first_frame_comparison.png")
            artifact_paths["first_frame_comparison"] = f"{out_dir}/first_frame_comparison.png"
        except BaseException as exc:  # noqa: BLE001  对照图失败不阻断回放
            summary["first_frame_comparison_error"] = repr(exc)

        if (summary["initial_actual_joint_max_error_rad"] > 0.005
                or max(summary["initial_relative_eef_error_m"]) > 0.01):
            raise RuntimeError("Initial source joint/eef state mismatch")
        summary["status"] = "RUNNING"
        write_json(f"{out_dir}/summary.json", summary)

        model = runtime.robot.kinematic_model
        last_sample = first_sample
        for frame in range(end_frame - start_frame):
            index = start_frame + frame
            state = capture_robot_state(runtime.robot)
            q21 = np.asarray(runtime.robot.q21(runtime.robot.read()), dtype=np.float64)
            forward = model.compute_end_effector_poses_world(state.base_pose_world, q21)
            command_goals.append(np.stack([forward[arm] for arm in END_EFFECTOR_ARMS]))
            terminated, truncated = runtime.robot.act(np.asarray(actions[index], dtype=np.float64))
            next_state = capture_robot_state(runtime.robot)
            next_sample = task_runtime.capture_task_sample(runtime.scene, next_state, bindings)
            snapshot = None
            completed = frame + 1
            if completed >= request.snapshot_start:
                snapshot = capture_simulation_snapshot(runtime.session, serialized=True)
                snapshots.append(np.asarray(snapshot))
                snapshot_frames.append(completed)
                contact_events.append({
                    "frame": completed,
                    "contacts": [dict(event) for event in (next_sample.contact_events or ())],
                })
            last_sample = next_sample
            recorder.append_executed_step(
                np.asarray(actions[index], dtype=np.float64), next_state, next_sample, snapshot
            )
            executed = completed
            summary["completed_actions"] = executed
            if completed % PROGRESS_INTERVAL == 0 or completed in (
                *request.seed.milestone_frames, end_frame - start_frame
            ):
                image(completed)
                errors = [
                    float(np.linalg.norm(
                        next_state.eef_poses_relative[arm][:3, 3]
                        - np.asarray(source_states[min(index + 1, len(source_states) - 1)])[
                            offset:offset + 3
                        ]
                    ))
                    for arm, offset in enumerate(SOURCE_RELATIVE_EEF_OFFSETS)
                ]
                print("REPLAY_PROGRESS", completed, "sim_s", completed / 30.0,
                      "source_eef_error_m", errors, flush=True)
                if completed <= DIVERGENCE_WINDOW and max(errors) > DIVERGENCE_TOLERANCE_M:
                    raise RuntimeError(f"Source replay diverged within first 20 s: eef errors {errors}")
            if completed % FLUSH_INTERVAL == 0:
                flush()
            if terminated or truncated:
                summary["termination_info"] = f"terminated={terminated} truncated={truncated}"
                summary["status"] = "SOURCE_TERMINATED"
                break
        else:
            summary["status"] = (
                "SOURCE_EPISODE_EXECUTED" if end_frame == len(actions) else "SOURCE_PREFIX_EXECUTED"
            )
        merge_execution_summary(
            summary, components.artifact_layout.encode_execution_summary(last_sample))
        summary["final_source_error_m"] = [
            float(np.linalg.norm(
                next_state.eef_poses_relative[arm][:3, 3]
                - np.asarray(source_states[min(end_frame - 1, len(source_states) - 1)])[
                    offset:offset + 3
                ]
            ))
            for arm, offset in enumerate(SOURCE_RELATIVE_EEF_OFFSETS)
        ]
        status = "COMPLETED"
    except BaseException as exc:  # noqa: BLE001  失败仍保存已完成部分
        loop_error = exc
        error = repr(exc)
        summary.update(status="FAILED", error=error, traceback=traceback.format_exc())
        status = "PARTIAL" if recorder is not None and executed > 0 else "FAILED"
    finally:
        summary["wall_seconds"] = time.monotonic() - start
        if recorder is not None:
            try:
                flush()
                artifact_paths.update({
                    "trajectory": f"{out_dir}/trajectory.npz",
                    "summary": f"{out_dir}/summary.json",
                    "run_context": f"{out_dir}/run_context.json",
                })
                if snapshots:
                    artifact_paths["scene_states"] = f"{out_dir}/scene_states.npz"
                if command_goals:
                    artifact_paths["source_targets"] = f"{out_dir}/source_targets.npz"
            except BaseException as exc:  # noqa: BLE001  落盘失败不能吞会话关闭
                summary["artifact_write_error"] = repr(exc)
                status = "FAILED"
                error = error or repr(exc)
                write_json(f"{out_dir}/summary.json", summary)
        else:
            write_json(f"{out_dir}/summary.json", summary)
        if runtime is not None:
            _close_runtime(runtime)
    if loop_error is not None:
        raise loop_error
    return RunResult(
        status=status,
        run_directory=out_dir,
        executed_actions=executed,
        error=error,
        artifact_paths=artifact_paths,
    )
