"""目标增广生成流程：恢复源初态、初始化、目标变换、逐路点求解与记录。

本模块严格保留生成顺序：恢复源初态 → 加载源起点快照并用源上一动作刷新 → 误差校验并读取
源锚点 → 任务初始化（写位姿→稳定前检查→稳定→后置检查）→ 重新读取实际锚点 → 目标变换 →
逐路点求解 → 记录。速度与动作由注入的 ``velocity_solver`` 与任务组件提供，本模块不调用
质量判定器。
"""
from __future__ import annotations

import time
import traceback
from typing import Any, Mapping

import numpy as np

from wbog.augmentation.end_effector_targets import transform_end_effector_targets
from wbog.contracts.task_hooks import InitializationReport
from wbog.contracts.trajectory_records import RunContext, merge_execution_summary
from wbog.control.whole_body_velocity_qp import solve_whole_body_velocity
from wbog.pipelines.requests import GenerationRequest
from wbog.pipelines.run_result import RunResult
from wbog.robots.r1pro_action_mapping import map_body_velocity_to_environment_action
from wbog.robots.r1pro_state import (
    END_EFFECTOR_ARMS,
    capture_robot_state,
    finger_command_from_action,
)
from wbog.sim.initial_state_updates import execute_initial_state_plan
from wbog.sim.omnigibson_session import (
    capture_simulation_snapshot,
    close_simulation_session,
    restore_simulation_snapshot,
    step_environment_action,
)
from wbog.storage.json_files import write_json
from wbog.storage.scene_snapshots import count_scene_snapshots, read_scene_snapshot
from wbog.storage.trajectory_arrays import make_trajectory_recorder

#: 源状态数组里 18 个受控关节的分段，顺序与 ``RobotState.controlled_joint_positions`` 一致。
SOURCE_CONTROLLED_SLICES = ((53, 57), (3, 10), (28, 35))

#: 每多少控制步打印进度并落盘一次。
FLUSH_INTERVAL = 150

#: 每多少控制步写一张进度图。
IMAGE_INTERVAL = 15


def _source_controlled_positions(source_state: np.ndarray) -> np.ndarray:
    """从 61 维源状态里取出 18 维受控关节位置。

    输入:
      · source_state: 形状 (61,) 的源状态。
    输出:
      · 返回形状 (18,) 的受控关节位置。
    失败行为:
      · 数组维度不足时抛 ``IndexError``。
    """
    values = np.asarray(source_state, dtype=np.float64)
    return np.concatenate([values[a:b] for a, b in SOURCE_CONTROLLED_SLICES])


def end_effector_error(actual: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """计算末端到目标的位置误差与转角误差。

    输入:
      · actual: 实测 4×4 末端位姿。
      · target: 目标 4×4 末端位姿。
    输出:
      · 返回 ``(位置误差 m, 转角误差 rad)``；转角用旋转矩阵相对旋转的轴角模长，不是 Frobenius 范数。
    失败行为:
      · 形状不符时由 NumPy 抛 ``ValueError``。
    """
    from scipy.spatial.transform import Rotation

    position = float(np.linalg.norm(np.asarray(target)[:3, 3] - np.asarray(actual)[:3, 3]))
    rotation = float(Rotation.from_matrix(
        np.asarray(actual)[:3, :3].T @ np.asarray(target)[:3, :3]
    ).magnitude())
    return position, rotation


def _read_source_archive(source_directory: str):
    """读取源回放的动作、世界目标、源状态序列与实测底盘位姿。

    输入:
      · source_directory: 已完成的源回放目录。
    输出:
      · 返回 ``(actions, targets, source_states, source_base)``；目标与观测优先取新产物，
        缺失时回退旧归档。``source_base`` 是逐帧实测底盘位姿，不能拿 61 维源状态的前三项顶替。
    失败行为:
      · 缺字段时抛 ``ValueError`` 或 ``OSError``。
    """
    import os

    with np.load(f"{source_directory}/trajectory.npz", allow_pickle=False) as archive:
        actions = np.asarray(archive["actions"])
        targets = np.asarray(archive["command_eef_world"]) if "command_eef_world" in archive else None
        states = np.asarray(archive["source_observation"]) if "source_observation" in archive else None
        source_base = np.asarray(archive["base"]) if "base" in archive else None
    extra = f"{source_directory}/source_targets.npz"
    if os.path.isfile(extra):
        with np.load(extra, allow_pickle=False) as archive:
            if "command_eef_world" in archive:
                targets = np.asarray(archive["command_eef_world"])
            if "source_observation" in archive:
                states = np.asarray(archive["source_observation"])
    if targets is None:
        raise ValueError("源产物缺少 command_eef_world")
    if states is None:
        raise ValueError("源产物缺少 source_observation")
    if source_base is None:
        raise ValueError("源产物缺少逐帧实测 base 位姿")
    return actions, targets, states, source_base


def _read_snapshot_at(source_directory: str, source_frame: int) -> np.ndarray:
    """按源帧号读取一个序列化场景快照。

    输入:
      · source_directory: 源回放目录，含 ``scene_states.npz`` 或 ``sim_states.npz``。
      · source_frame: 源帧号。
    输出:
      · 返回一维序列化状态数组。
    失败行为:
      · 快照缺失、帧号重复或不存在时抛 ``ValueError``。
    """
    import os
    for name in ("scene_states.npz", "sim_states.npz"):
        path = f"{source_directory}/{name}"
        if os.path.isfile(path):
            with np.load(path, allow_pickle=False) as archive:
                count = count_scene_snapshots(archive)
                frames = np.asarray(archive["frame"]) if "frame" in archive else np.arange(count)
                matches = np.flatnonzero(frames == source_frame)
                if len(matches) != 1:
                    raise ValueError("The exact source start snapshot is missing or ambiguous")
                return read_scene_snapshot(archive, int(matches[0]))
    raise ValueError("Source run has no scene snapshot archive")


def _build_context(request: GenerationRequest, control_dt_s: float) -> RunContext:
    """从生成请求构造运行上下文。

    输入:
      · request: 生成请求，提供任务与初始化请求。
      · control_dt_s: 本次运行控制周期，单位 s。
    输出:
      · 返回 ``RunContext``。
    失败行为:
      · 任务字段缺失时抛 ``AttributeError``。
    """
    initialization = request.initialization_request
    return RunContext(
        run_kind="generation",
        seed_id=getattr(request.seed, "seed_id", ""),
        task_id=request.task.task_id,
        task_type=request.task.task_type,
        artifact_layout_id=request.task.artifact_layout_id,
        initialization_strategy_id=initialization.strategy_id,
        initialization_parameters=dict(initialization.parameters),
        controller_contract={},
        control_dt_s=control_dt_s,
        random_seed=initialization.random_seed,
    )


def _initialization_archive(report, plan, baseline, request, robot_baseline_pose=None) -> dict[str, Any]:
    """把初始化请求、计划、基线与实测结果合成一个可落盘字典。

    输入:
      · report: 本次初始化的 ``InitializationReport``。
      · plan: 本次执行的 ``InitializationPlan``。
      · baseline: 改动前实测基线。
      · request: 原始初始化请求。
      · robot_baseline_pose: 初始化前实测的机器人根位姿，缺省时保存为 None。
    输出:
      · 返回可 JSON 序列化的字典；旧字段保持不变，新增策略、种子、采样偏移与成员信息。
    失败行为:
      · 报告、计划或基线缺字段时向上抛 ``AttributeError``。
    """
    def check(value):
        """把一次检查转成字典，None 原样返回。

        输入:
          · value: ``InitializationCheck`` 或 None。
        输出:
          · 返回含 ``valid`` / ``reason`` / ``details`` 的字典或 None。
        失败行为:
          · 对象缺字段时抛 ``AttributeError``。
        """
        if value is None:
            return None
        return {"valid": bool(value.valid), "reason": value.reason, "details": dict(value.details)}

    def pose_or_none(matrix):
        """把可选位姿转成列表，None 原样返回。

        输入:
          · matrix: (4, 4) 位姿或 None。
        输出:
          · 返回嵌套列表或 None。
        失败行为:
          · 形状不符时由 NumPy 抛 ``ValueError``。
        """
        if matrix is None:
            return None
        return np.asarray(matrix).tolist()

    baseline_poses = {}
    for ref, entry in dict(getattr(baseline, "entity_baselines", {}) or {}).items():
        pose = entry.get("pose_world") if isinstance(entry, dict) else None
        if pose is not None:
            baseline_poses[ref.object_name] = np.asarray(pose).tolist()
    planned_poses = {
        update.entity.object_name: np.asarray(update.target_pose_world).tolist()
        for update in plan.entity_pose_updates
    }
    # 成员名单由任务计划声明，通用层不写任务角色名。
    members: list[str] = []
    for relation in plan.required_relations:
        if isinstance(relation, Mapping) and relation.get("kind") == "task_poses_group":
            members = [str(name) for name in relation.get("members", ())]
            break
    return {
        "valid": report.valid,
        "reason": report.reason,
        "failure_stage": report.failure_stage,
        "settle_steps_executed": report.settle_steps_executed,
        "before_settling": check(report.before_settling),
        "after_settling": check(report.after_settling),
        "strategy_id": request.strategy_id,
        "random_seed": request.random_seed,
        "request_parameters": dict(request.parameters),
        "sampled_offsets": dict(plan.sampled_offsets),
        "sampling": dict(plan.sampled_offsets.get("room_sampling", {})),
        "members": members,
        "zero_velocity_entities": [ref.object_name for ref in plan.zero_velocity_entities],
        "baseline_root_poses_world": baseline_poses,
        "planned_root_poses_world": planned_poses,
        "planned_robot_root_pose_world": pose_or_none(plan.robot_root_pose_world),
        "baseline_robot_root_pose_world": pose_or_none(robot_baseline_pose),
        "requested_root_poses_world": {
            name: np.asarray(pose).tolist() for name, pose in report.requested_root_poses_world.items()
        },
        "applied_root_poses_world": {
            name: np.asarray(pose).tolist() for name, pose in report.applied_root_poses_world.items()
        },
        "requested_robot_root_pose_world": pose_or_none(report.requested_robot_root_pose_world),
        "applied_robot_root_pose_world": pose_or_none(report.applied_robot_root_pose_world),
    }


def _initial_geometry(report: InitializationReport, translation, source_anchor,
                      target_anchor, grippers) -> dict[str, Any]:
    """按离线链期望的字段写出初态几何记录。

    输入:
      · report: 初始化报告。
      · translation: 请求的世界平移，单位 m。
      · source_anchor: 改动前实测锚点世界位姿。
      · target_anchor: 改动后实测锚点世界位姿。
      · grippers: 稳定期使用的夹爪指令。
    输出:
      · 返回 ``initial_geometry.json`` 内容的字典。
    失败行为:
      · 位姿形状不符时由 NumPy 抛 ``ValueError``。
    """
    details = dict(getattr(report.after_settling, "details", {}) or {}) if report.after_settling else {}
    before_details = dict(getattr(report.before_settling, "details", {}) or {}) if report.before_settling else {}
    return {
        "translation": [float(value) for value in translation],
        "grippers": {arm: float(value) for arm, value in grippers.items()},
        "source_object_world": np.asarray(source_anchor).tolist(),
        "target_object_world": np.asarray(target_anchor).tolist(),
        "valid": bool(report.valid),
        "reason": report.reason,
        "new_external_overlaps": details.get("new_external_overlaps", []),
        "lost_inside": details.get("lost_inside", []),
        "settled_root_error_m": details.get("settled_root_error_m"),
        "settled_joint_change": details.get("settled_joint_change"),
        "baseline_external_overlaps": before_details.get("external_overlaps", []),
        "settle_steps_executed": int(report.settle_steps_executed),
    }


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


def generate_augmented_trajectory(request, runtime_factory, velocity_solver=solve_whole_body_velocity,
                                  source_restorer=None):
    """执行目标增广生成并保存轨迹、变换与执行摘要，不调用质量判定器。

    输入:
      · request: ``GenerationRequest``，含源运行、区间、初始化、任务组件与输出目录。
      · runtime_factory: 关键字接收 ``environment_config`` 与 ``asset_descriptions`` 的工厂。
      · velocity_solver: 与 ``solve_whole_body_velocity`` 同签名；测试可注入记录型替身。
      · source_restorer: 可选的源场景恢复步骤；None 时用生产实现。
    输出:
      · 返回 ``RunResult``；失败时保存已完成部分并标 ``PARTIAL``。
    失败行为:
      · 恢复、刷新校验、初始化或求解失败不再继续后续阶段，已完成记录在 finally 落盘。
    """
    if source_restorer is None:
        from wbog.pipelines.source_restore import restore_source_demonstration_initial_state
        source_restorer = restore_source_demonstration_initial_state

    out_dir = request.output_directory
    if request.save_frames:
        import os
        os.makedirs(f"{out_dir}/frames", exist_ok=True)
    order: list[str] = []
    summary: dict[str, object] = {
        "stage": "WBC_IDENTITY",
        "status": "RUNNING",
        "source": request.source_run_directory,
        "source_episode": int(request.seed.episode),
        "source_instance": int(request.seed.instance_id),
        "segment": list(request.segment),
        "target_semantics": "FK of source joint-position command at measured source base",
        "whole_task_success": False,
        "executed_actions": 0,
        "completed_waypoints": 0,
        "scope": "complete close-drawer subtask, not the complete BEHAVIOR episode",
    }
    artifact_paths: dict[str, str] = {}
    waypoint_config = dict(request.waypoint_config or {})
    position_tolerance = float(waypoint_config.get("waypoint_position_tolerance", 0.010))
    rotation_tolerance = float(waypoint_config.get("waypoint_rotation_tolerance", np.deg2rad(3.0)))
    max_waypoint_steps = int(waypoint_config.get("max_waypoint_steps", 150))
    slack_weight_cap = float(waypoint_config.get("slack_weight_cap", 1000.0))
    control_dt_s = float(waypoint_config.get("control_dt_s", 1.0 / 30.0))
    start = time.monotonic()
    phase_wall: dict[str, float] = {}
    t_restore_done: float | None = None
    t_init_done: float | None = None
    runtime = None
    recorder = None
    executed = 0
    status = "FAILED"
    error: str | None = None
    start_frame, end_frame = int(request.segment[0]), int(request.segment[1])
    waypoint_count = max(0, end_frame - start_frame)
    # 旧入口的总步数预算：按源时长给 3 倍余量，下限 60 s、上限 600 s，再换成控制步。
    budget_s = min(600.0, max(60.0, 3.0 * waypoint_count / 30.0 + 30.0))
    max_steps = int(waypoint_config.get("max_steps", budget_s * 30.0))
    summary.update(
        source_start_frame=start_frame,
        source_end_frame=end_frame,
        source_waypoints=waypoint_count,
        waypoint_position_tolerance_m=position_tolerance,
        translation=[float(value) for value in request.initialization_request.parameters.get(
            "translation_world_m", (0.0, 0.0, 0.0)
        )],
        max_steps=max_steps,
    )
    if (float(np.linalg.norm(summary["translation"])) > 0
            or request.initialization_request.strategy_id != "identity"):
        summary["stage"] = "WBC_AUGMENTATION"

    try:
        components = request.components
        asset_descriptions = tuple(request.task.roles.values())
        runtime = runtime_factory(
            environment_config=request.environment_config,
            asset_descriptions=asset_descriptions,
        )
        task_runtime = components.runtime_factory(request.task)
        initializer = components.initializer_factory(request.task)

        # 阶段 1：恢复源初态，加载源起点快照并用源上一动作刷新。
        order.append("restore_source_initial_state")
        actions, targets, source_states, source_base = _read_source_archive(
            request.source_run_directory)
        if not 0 <= start_frame < end_frame <= min(len(actions), len(targets)):
            raise ValueError("Invalid source segment")
        targets = targets[start_frame:end_frame]
        if not np.isfinite(targets).all():
            raise ValueError("Bad source target range")
        runtime = source_restorer(runtime, request.seed, source_states[0])
        bindings = task_runtime.bind_task_entities(runtime.scene, request.task)
        recorder = make_trajectory_recorder(components.artifact_layout, "generation")
        write_json(f"{out_dir}/config.json", dict(request.environment_config))
        order.append("load_source_snapshot")
        restore_simulation_snapshot(runtime.session, _read_snapshot_at(
            request.source_run_directory, start_frame), serialized=True)
        # load_state 之后必须走一步仿真，OG 的空间状态缓存才会刷新；用紧邻的上一条源指令。
        step_environment_action(runtime.session, np.asarray(actions[max(0, start_frame - 1)]), 1)

        # 阶段 2：刷新后误差校验；通过后才读源锚点。
        order.append("verify_source_refresh")
        first_state = capture_robot_state(runtime.robot)
        base_error = float(np.linalg.norm(
            first_state.base_pose_world[:3, 3] - np.asarray(source_base[start_frame])[:3, 3]
        ))
        joint_error = float(np.max(np.abs(
            first_state.controlled_joint_positions - _source_controlled_positions(source_states[start_frame])
        )))
        summary["restored_after_refresh_error"] = {"base_m": base_error, "joint_rad": joint_error}
        if base_error > 0.02 or joint_error > 0.03:
            raise RuntimeError("Snapshot restoration mismatch")
        order.append("read_source_anchor")
        source_anchor = np.asarray(
            task_runtime.read_augmentation_anchor_world(runtime.scene, bindings), dtype=float
        )
        stable_grippers = {
            arm: finger_command_from_action(actions[start_frame], runtime.robot, arm)
            for arm in END_EFFECTOR_ARMS
        }

        # 阶段 3：任务初始化，稳定期用源区间起点夹爪指令。
        order.append("task_initialization")
        t_restore_done = time.monotonic()
        phase_wall["restore_source_s"] = t_restore_done - start
        baseline = initializer.capture_initialization_baseline(runtime.scene, bindings)
        if request.geometry_snapshot_out:
            from wbog.sim.geometry_snapshot_export import export_geometry_snapshot

            group_builder = getattr(initializer, "placement_groups_from_baseline", None)
            if not callable(group_builder):
                raise RuntimeError(
                    "当前任务初始化器不提供 placement_groups_from_baseline，无法导出几何快照"
                )
            groups = group_builder(baseline)
            snapshot = export_geometry_snapshot(
                runtime.scene, groups, request.geometry_exclude_paths
            )
            write_json(request.geometry_snapshot_out, snapshot)
            order.append("geometry_snapshot_export")
        # 零是合法种子；随机策略缺种子时由初始化器在写入场景前抛出，这里不静默补 0。
        seed = request.initialization_request.random_seed
        generator = np.random.default_rng(0 if seed is None else seed)
        plan = initializer.plan_initial_state_updates(
            baseline, request.initialization_request, generator
        )
        report = execute_initial_state_plan(
            runtime.scene, runtime.robot, request.initialization_request, plan, initializer,
            bindings, baseline, stable_grippers,
        )
        write_json(f"{out_dir}/initialization.json", _initialization_archive(
            report, plan, baseline, request.initialization_request, first_state.base_pose_world))
        summary["initialization"] = {"valid": bool(report.valid), "reason": report.reason}
        t_init_done = time.monotonic()
        if t_restore_done is not None:
            phase_wall["initialization_s"] = t_init_done - t_restore_done
        if not report.valid:
            raise RuntimeError(f"Initialization rejected: {report.reason}")

        # 阶段 4：初始化完成后读实际锚点、写初态几何并变换目标。
        order.append("reread_actual_anchor")
        target_anchor = np.asarray(
            task_runtime.read_augmentation_anchor_world(runtime.scene, bindings), dtype=float
        )
        transformed = np.stack([
            transform_end_effector_targets(targets[:, arm], source_anchor, target_anchor)
            for arm in range(2)
        ], axis=1)
        write_json(f"{out_dir}/initial_geometry.json", _initial_geometry(
            report, summary["translation"], source_anchor, target_anchor, stable_grippers))
        np.savez_compressed(
            f"{out_dir}/seed_targets.npz",
            source_targets=targets,
            transformed_targets=transformed,
            source_object_world=source_anchor,
            target_object_world=target_anchor,
        )

        # 阶段 5：记录初始化完成后的真实首状态与首快照。
        order.append("record_initial_state")
        first_state = capture_robot_state(runtime.robot)
        first_sample = task_runtime.capture_task_sample(runtime.scene, first_state, bindings)
        initial_snapshot = np.asarray(capture_simulation_snapshot(runtime.session, serialized=True))
        recorder.append_initial_state(first_state, first_sample, initial_snapshot)

        from wbog.control.whole_body_velocity_qp import WholeBodyQpConfig
        model = runtime.robot.kinematic_model
        controller_contract = runtime.robot.controller_contract
        write_json(f"{out_dir}/wbc_config.json", {
            "dt": control_dt_s, "slack_weight_cap": slack_weight_cap,
            "waypoint_position_tolerance_m": position_tolerance,
            "waypoint_rotation_tolerance_rad": rotation_tolerance,
            "max_waypoint_steps": max_waypoint_steps, "max_steps": max_steps,
        })
        qp_config = WholeBodyQpConfig(dt=control_dt_s, slack_weight_cap=slack_weight_cap)
        contact_events: list[dict[str, object]] = [{
            "step": 0, "contacts": [dict(event) for event in (first_sample.contact_events or ())],
        }]
        head = next(
            (sensor for name, sensor in runtime.session.robot.sensors.items() if "zed_link" in name), None
        )
        max_equality = max_bound = 0.0

        def image(step: int) -> None:
            """写一张头部相机进度图。

            输入:
              · step: 已执行动作数，用作文件名。
            输出:
              · 无返回值；未启用或没有头相机时跳过。
            失败行为:
              · 相机取值或写文件失败时异常向上抛出。
            """
            if not request.save_frames or head is None:
                return
            observation, _ = head.get_obs()
            from PIL import Image
            Image.fromarray(np.asarray(observation["rgb"])[..., :3].astype(np.uint8)).save(
                f"{out_dir}/frames/{step:06d}.png"
            )

        last_sample = first_sample

        def flush() -> None:
            """把已完成部分写入磁盘。

            输入:
              · 无参数，读取闭包里的记录。
            输出:
              · 无返回值；摘要、轨迹、快照与接触事件均已写出。
            失败行为:
              · 记录器或 JSON 写入失败时异常向上抛出。
            """
            summary["executed_actions"] = int(executed)
            summary["wall_seconds"] = time.monotonic() - start
            summary["execution_order"] = list(order)
            if recorder is not None:
                recorder.save_partial_run_artifacts(out_dir, summary, _build_context(request, control_dt_s))
            write_json(f"{out_dir}/contact_events.json", contact_events)

        image(0)
        order.append("solve_waypoints")
        for waypoint_index, pair in enumerate(transformed):
            goals = {arm: pair[index] for index, arm in enumerate(END_EFFECTOR_ARMS)}
            source_frame = start_frame + waypoint_index
            grippers = {
                arm: finger_command_from_action(actions[source_frame], runtime.robot, arm)
                for arm in END_EFFECTOR_ARMS
            }
            for _attempt in range(max_waypoint_steps):
                if executed >= max_steps:
                    raise RuntimeError("EPISODE_TIME_LIMIT")
                state = capture_robot_state(runtime.robot)
                q21 = np.asarray(runtime.robot.q21(runtime.robot.read()), dtype=np.float64)
                solution = velocity_solver(model, qp_config, state.base_pose_world, q21, goals)
                if solution.get("status") != "SOLVED" or solution.get("u") is None:
                    summary["solver_failure"] = dict(solution)
                    raise RuntimeError(f"SOLVER_{solution.get('status')}")
                action = map_body_velocity_to_environment_action(
                    state, solution["u"], controller_contract, control_dt_s, grippers,
                )
                terminated, truncated = runtime.robot.act(action)
                next_state = capture_robot_state(runtime.robot)
                next_sample = task_runtime.capture_task_sample(runtime.scene, next_state, bindings)
                snapshot = np.asarray(capture_simulation_snapshot(runtime.session, serialized=True))
                
                recorder.append_executed_step(
                    action, next_state, next_sample, snapshot, {
                        "targets": np.asarray(pair),
                        "u": np.asarray(solution["u"]),
                        "source_frame": np.asarray(source_frame),
                    },
                )
                contact_events.append({
                    "step": executed + 1,
                    "contacts": [dict(event) for event in (next_sample.contact_events or ())],
                })
                executed += 1
                summary["executed_actions"] = executed
                max_equality = max(max_equality, float(solution.get("eq_residual", 0.0)))
                max_bound = max(max_bound, float(solution.get("bound_violation", 0.0)))
                errors = [
                    end_effector_error(next_state.eef_poses_world[index], pair[index])
                    for index in range(2)
                ]
                if executed % IMAGE_INTERVAL == 0:
                    image(executed)
                last_sample = next_sample
                if executed % FLUSH_INTERVAL == 0:
                    summary["completed_waypoints"] = waypoint_index
                    flush()
                if terminated or truncated:
                    raise RuntimeError("ENVIRONMENT_TERMINATED")
                if all(
                    position <= position_tolerance and rotation <= rotation_tolerance
                    for position, rotation in errors
                ):
                    break
            else:
                summary["failed_waypoint"] = {
                    "source_frame": source_frame,
                    "errors": [[float(a), float(b)] for a, b in errors],
                }
                raise RuntimeError("WAYPOINT_TIME_LIMIT")
            summary["completed_waypoints"] = waypoint_index + 1
        image(executed)
        merge_execution_summary(summary, components.artifact_layout.encode_execution_summary(last_sample))
        summary.update(
            status="COMPLETED",
            max_qp_equality_residual=max_equality,
            max_qp_bound_violation=max_bound,
        )
        if t_init_done is not None:
            phase_wall["generation_s"] = time.monotonic() - t_init_done
        status = "COMPLETED"
    except BaseException as exc:  # noqa: BLE001  失败仍保存已完成部分
        error = repr(exc)
        summary.update(status="FAILED", error=error, traceback=traceback.format_exc())
        status = "PARTIAL" if recorder is not None and executed > 0 else "FAILED"
    finally:
        summary["execution_order"] = list(order)
        summary["phase_wall_seconds"] = dict(phase_wall)
        summary["wall_seconds"] = time.monotonic() - start
        if recorder is not None:
            try:
                recorder.save_partial_run_artifacts(out_dir, summary, _build_context(request, control_dt_s))
                artifact_paths.update({
                    "trajectory": f"{out_dir}/trajectory.npz",
                    "sim_states": f"{out_dir}/sim_states.npz",
                    "summary": f"{out_dir}/summary.json",
                    "run_context": f"{out_dir}/run_context.json",
                    "seed_targets": f"{out_dir}/seed_targets.npz",
                    "contact_events": f"{out_dir}/contact_events.json",
                })
                write_json(f"{out_dir}/contact_events.json", contact_events)
            except BaseException as exc:  # noqa: BLE001
                summary["artifact_write_error"] = repr(exc)
                status = "FAILED"
                error = error or repr(exc)
                write_json(f"{out_dir}/summary.json", summary)
        else:
            write_json(f"{out_dir}/summary.json", summary)
        if runtime is not None:
            _close_runtime(runtime)
    return RunResult(
        status=status,
        run_directory=out_dir,
        executed_actions=executed,
        error=error,
        artifact_paths=artifact_paths,
    )
