"""独立动作回放流程：复原保存的初始快照，再按保存的动作重放一遍。

不使用 QP、不读源示范、不在步与步之间重置状态。回放结束后抽 5 个时间点比较底盘位姿、
关节角与机构关节相对生成轨迹的误差，并按 ``frame_stride`` 保存真实图像。
"""
from __future__ import annotations

import time
import traceback
from typing import Any, Mapping

import numpy as np

from wbog.contracts.trajectory_records import (
    RunContext,
    TrajectoryArrays,
    TrajectoryFormatError,
    merge_execution_summary,
)
from wbog.pipelines.requests import ActionReplayRequest
from wbog.pipelines.run_result import RunResult
from wbog.robots.r1pro_state import capture_robot_state
from wbog.sim.omnigibson_session import (
    capture_simulation_snapshot,
    close_simulation_session,
    restore_simulation_snapshot,
    step_environment_action,
)
from wbog.storage.json_files import read_json, write_json
from wbog.storage.scene_snapshots import count_scene_snapshots, read_scene_snapshot
from wbog.storage.trajectory_arrays import make_trajectory_recorder

#: 采集阶段显式设定的底盘质量，单位 kg。
BASE_LINK_MASS_KG = 250.0

#: 每多少控制步打印一次进度。
PROGRESS_INTERVAL = 150


def _read_initial_snapshot(generation_directory: str) -> np.ndarray:
    """读取生成运行的第一个场景快照。

    输入:
      · generation_directory: 生成运行目录。
    输出:
      · 返回一维序列化初始状态数组。
    失败行为:
      · 快照文件缺失或第 0 帧不可读时抛 ``ValueError`` 或 ``IndexError``。
    """
    with np.load(f"{generation_directory}/sim_states.npz", allow_pickle=False) as archive:
        count = count_scene_snapshots(archive)
        frames = np.asarray(archive["frame"]) if "frame" in archive else np.arange(count)
        matches = np.flatnonzero(frames == 0)
        if len(matches) != 1:
            raise ValueError("Initial scene snapshot is missing or ambiguous")
        return read_scene_snapshot(archive, int(matches[0]))


def oblique_review_camera(trajectory_path: str, width: int, height: int) -> dict[str, Any]:
    """按生成轨迹的起始位姿构造一台斜侧相机配置。

    输入:
      · trajectory_path: 生成运行的 ``trajectory.npz`` 路径。
      · width / height: 图像尺寸，单位像素。
    输出:
      · 返回可直接追加到 ``env.external_sensors`` 的相机配置字典。
    失败行为:
      · 轨迹缺 ``base`` 或 ``cabinet_pose`` 时抛 ``KeyError``；两物体重合时抛 ``ValueError``。
    """
    from scipy.spatial.transform import Rotation

    with np.load(trajectory_path, allow_pickle=False) as archive:
        base_position = np.asarray(archive["base"])[0, :3, 3]
        cabinet_position = np.asarray(archive["cabinet_pose"])[0, :3, 3]
    away = base_position - cabinet_position
    away[2] = 0.0
    norm = float(np.linalg.norm(away))
    if norm < 1e-9:
        raise ValueError("底盘与机构位置重合，无法构造回放相机")
    away /= norm
    side = np.cross([0.0, 0.0, 1.0], away)
    look = (base_position + cabinet_position) / 2.0
    look[2] = 0.65
    camera = look + 1.5 * away + 1.7 * side + np.array([0.0, 0.0, 1.2])
    z = (camera - look) / np.linalg.norm(camera - look)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return {
        "sensor_type": "VisionSensor",
        "name": "contact_review",
        "position": camera.tolist(),
        "orientation": Rotation.from_matrix(np.column_stack([x, y, z])).as_quat().tolist(),
        "pose_frame": "world",
        "include_in_obs": False,
        "modalities": ["rgb"],
        "sensor_kwargs": {
            "image_height": int(height), "image_width": int(width), "horizontal_aperture": 40.0,
        },
    }


def _build_context(request: ActionReplayRequest, generation_context: Mapping[str, Any]) -> RunContext:
    """从回放请求与生成运行上下文构造本次运行的 ``RunContext``。

    输入:
      · request: 动作回放请求。
      · generation_context: 生成目录的 ``run_context.json`` 内容。
    输出:
      · 返回 ``RunContext``，run_kind 记为 replay。
    失败行为:
      · 必需字段缺失时抛 ``KeyError``。
    """
    return RunContext(
        run_kind="replay",
        seed_id=str(generation_context.get("seed_id", getattr(request.seed, "seed_id", ""))),
        task_id=str(generation_context.get("task_id", request.task.task_id)),
        task_type=str(generation_context.get("task_type", request.task.task_type)),
        artifact_layout_id=str(generation_context.get("artifact_layout_id", request.task.artifact_layout_id)),
        initialization_strategy_id=str(generation_context.get("initialization_strategy_id", "identity")),
        initialization_parameters=dict(generation_context.get("initialization_parameters", {})),
        controller_contract=dict(generation_context.get("controller_contract", {})),
        control_dt_s=float(generation_context.get("control_dt_s", 1.0 / 30.0)),
        # 生成时用的种子必须随回放一起保留；零是合法种子，不用 or 0 顶替。
        random_seed=(
            None if generation_context.get("random_seed") is None
            else int(generation_context["random_seed"])
        ),
    )


def _validate_identity(request: ActionReplayRequest, generation_context: Mapping[str, Any]) -> None:
    """断言回放请求的任务身份与生成目录一致。

    输入:
      · request: 含已解析任务的回放请求。
      · generation_context: 生成目录的 ``run_context.json`` 内容。
    输出:
      · 无返回值；身份一致时静默返回。
    失败行为:
      · ``task_id`` 或 ``artifact_layout_id`` 不一致时抛 ``TrajectoryFormatError``。
    """
    if generation_context.get("task_id") != request.task.task_id:
        raise TrajectoryFormatError(
            f"回放身份与生成目录不符: run_context.task_id={generation_context.get('task_id')} "
            f"request.task.task_id={request.task.task_id}"
        )
    if generation_context.get("artifact_layout_id") != request.task.artifact_layout_id:
        raise TrajectoryFormatError(
            f"回放布局与生成目录不符: run_context.artifact_layout_id="
            f"{generation_context.get('artifact_layout_id')} "
            f"request.task.artifact_layout_id={request.task.artifact_layout_id}"
        )


def _close_runtime(runtime) -> None:
    """关闭一次运行持有的会话，兼容测试假会话的 ``close`` 方法。

    输入:
      · runtime: 带 ``session`` 属性的运行对象。
    输出:
      · 无返回值；创建运行时后必须在 finally 中调用。
    失败行为:
      · 会话关闭失败时异常原样抛出。
    """
    session = getattr(runtime, "session", runtime)
    close = getattr(session, "close", None)
    if callable(close):
        close()
    else:
        close_simulation_session(session)


def validate_replay_input(original, saved_states) -> np.ndarray:
    """要求 N 个动作配 N+1 个实际状态与 N+1 个序列化场景状态。

    输入:
      · original: 生成运行的 ``trajectory.npz`` 归档。
      · saved_states: 生成运行的 ``sim_states.npz`` 归档。
    输出:
      · 返回动作数组。
    失败行为:
      · 计数不匹配时抛 ``ValueError``。
    """
    actions = np.asarray(original["actions"])
    if count_scene_snapshots(saved_states) != len(actions) + 1 or len(original["q"]) != len(actions) + 1:
        raise ValueError("Require N actions and N+1 saved states")
    return actions


def replay_saved_environment_actions(request, runtime_factory):
    """独立回放一次生成运行的动作序列，不重新求解也不逐帧恢复状态。

    输入:
      · request: ``ActionReplayRequest``，含种子、任务、生成目录、任务组件与环境配置。
      · runtime_factory: 关键字接收 ``environment_config`` 与 ``asset_descriptions`` 的工厂。
    输出:
      · 返回 ``RunResult``；失败时保存已完成部分并标 ``PARTIAL``。
    失败行为:
      · 读取产物、身份不符、恢复初态或动作执行失败时不再继续，已完成记录在 finally 落盘。
    """
    out_dir = request.output_directory
    if request.frame_stride < 1 or min(request.video_width, request.video_height) < 16:
        raise ValueError("Frame stride must be positive and image dimensions at least 16")
    import os
    os.makedirs(f"{out_dir}/frames", exist_ok=True)
    summary: dict[str, object] = {
        "stage": "INDEPENDENT_ACTION_REPLAY",
        "status": "RUNNING",
        "input": request.generation_directory,
        "whole_task_success": False,
        "executed_actions": 0,
    }
    artifact_paths: dict[str, str] = {}
    start = time.monotonic()
    runtime = None
    recorder = None
    executed = 0
    status = "FAILED"
    error: str | None = None
    loop_error: BaseException | None = None
    generation_context: dict[str, Any] = {}
    camera_config: dict[str, Any] | None = None

    try:
        generation_context = read_json(f"{request.generation_directory}/run_context.json")
        _validate_identity(request, generation_context)
        with np.load(f"{request.generation_directory}/trajectory.npz", allow_pickle=False) as archive:
            reference_arrays = {name: np.asarray(archive[name]) for name in archive.files}
        original = reference_arrays
        with np.load(f"{request.generation_directory}/sim_states.npz", allow_pickle=False) as archive:
            actions = validate_replay_input(original, archive)

        environment_config = dict(request.environment_config)
        try:
            camera_config = oblique_review_camera(
                f"{request.generation_directory}/trajectory.npz",
                request.video_width, request.video_height,
            )
            environment_config["env"] = dict(environment_config.get("env") or {})
            environment_config["env"]["external_sensors"] = [camera_config]
        except BaseException as exc:  # noqa: BLE001  相机只影响视频，不阻断回放
            summary["review_camera_error"] = repr(exc)
        write_json(f"{out_dir}/config.json", environment_config)

        components = request.components
        runtime = runtime_factory(
            environment_config=environment_config,
            asset_descriptions=tuple(request.task.roles.values()),
        )
        task_runtime = components.runtime_factory(request.task)
        bindings = task_runtime.bind_task_entities(runtime.scene, request.task)
        recorder = make_trajectory_recorder(components.artifact_layout, "replay")

        runtime.robot.set_base_mass(BASE_LINK_MASS_KG)
        runtime.robot.reset_environment()
        restore_simulation_snapshot(runtime.session, _read_initial_snapshot(
            request.generation_directory), serialized=True)
        runtime.robot.render()

        first_state = capture_robot_state(runtime.robot)
        first_sample = task_runtime.capture_task_sample(runtime.scene, first_state, bindings)
        recorder.append_initial_state(first_state, first_sample, None)

        review = None
        if camera_config is not None:
            review = runtime.session.env._external_sensors[0][camera_config["name"]]
            write_json(f"{out_dir}/video_capture.json", {
                "control_dt": float(runtime.robot.control_dt),
                "frame_stride": int(request.frame_stride),
                "fps": 1.0 / (float(runtime.robot.control_dt) * int(request.frame_stride)),
                "camera": "external_oblique",
                "width": int(request.video_width),
                "height": int(request.video_height),
            })

        def image(step: int) -> None:
            """写一张回放相机画面。

            输入:
              · step: 已执行动作数，用作文件名。
            输出:
              · 无返回值；没有相机时跳过。
            失败行为:
              · 相机取值或写文件失败时异常向上抛出。
            """
            if review is None:
                return
            observation, _ = review.get_obs()
            from PIL import Image
            Image.fromarray(np.asarray(observation["rgb"])[..., :3].astype(np.uint8)).save(
                f"{out_dir}/frames/{step:06d}.png"
            )

        image(0)
        records: list[tuple[Any, Any]] = [(first_state, first_sample)]
        for index, action in enumerate(actions):
            vector = np.asarray(action, dtype=np.float64)
            terminated, truncated = runtime.robot.act(vector)
            next_state = capture_robot_state(runtime.robot)
            next_sample = task_runtime.capture_task_sample(runtime.scene, next_state, bindings)
            records.append((next_state, next_sample))
            recorder.append_executed_step(vector, next_state, next_sample, None)
            executed = index + 1
            summary["executed_actions"] = executed
            if executed % request.frame_stride == 0 or executed == len(actions):
                image(executed)
            if executed % PROGRESS_INTERVAL == 0:
                print("REPLAY_PROGRESS", executed, flush=True)
            if terminated or truncated:
                raise RuntimeError("ENVIRONMENT_TERMINATED")

        from scipy.spatial.transform import Rotation

        reference_trace = components.artifact_layout.decode_task_trace(
            TrajectoryArrays(arrays=reference_arrays), "generation")
        # 判定输入必须与记录器写盘同构：任务样本只提供任务字段，base/q/eef 在 RobotState 里，
        # 只遍历 task_sample.arrays 会漏掉通用字段，decode_task_trace 随即报缺数组。
        from wbog.storage.trajectory_arrays import robot_state_arrays

        replay_arrays: dict[str, list[Any]] = {}
        for state, task_sample in records:
            step_values = dict(robot_state_arrays(state))
            step_values.update({
                name: np.asarray(value) for name, value in task_sample.arrays.items()
            })
            for name, value in step_values.items():
                replay_arrays.setdefault(name, []).append(value)
        replay_trace = components.artifact_layout.decode_task_trace(
            TrajectoryArrays(arrays={name: np.stack(values) for name, values in replay_arrays.items()}),
            "replay",
        )
        checks = []
        for step in np.linspace(0, len(actions), 5, dtype=int):
            actual = records[int(step)][0]
            expected_base = original["base"][int(step)]
            angle = float(Rotation.from_matrix(
                expected_base[:3, :3].T @ actual.base_pose_world[:3, :3]
            ).magnitude())
            sample = {
                "step": int(step),
                "base_position_error_m": float(np.linalg.norm(
                    actual.base_pose_world[:3, 3] - expected_base[:3, 3])),
                "base_orientation_error_rad": angle,
                "joint_max_error_rad": float(np.max(np.abs(
                    actual.controlled_joint_positions - original["q"][int(step)]))),
            }
            # 推进量误差由任务布局给出：通用流程只写通用字段，旧字段由任务编码附带。
            sample.update(components.artifact_layout.compare_task_progress(
                {name: value[int(step):int(step) + 1] for name, value in reference_trace.items()},
                {name: value[int(step):int(step) + 1] for name, value in replay_trace.items()},
            ))
            checks.append(sample)
        merge_execution_summary(
            summary, components.artifact_layout.encode_execution_summary(records[-1][1]))
        summary.update(status="COMPLETED", samples=checks)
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
                recorder.save_partial_run_artifacts(out_dir, summary, _build_context(request, generation_context))
                artifact_paths.update({
                    "trajectory": f"{out_dir}/trajectory.npz",
                    "summary": f"{out_dir}/summary.json",
                    "run_context": f"{out_dir}/run_context.json",
                })
            except BaseException as exc:  # noqa: BLE001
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
