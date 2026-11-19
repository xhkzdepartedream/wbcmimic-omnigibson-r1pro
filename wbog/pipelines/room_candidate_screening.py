"""房间级候选单会话批筛：一次建会话、一次源恢复，逐候选回载快照并走正式初态检查。

本模块只编排顺序与证据落盘：批次外层创建一次生产运行时并恢复一次源场景，每个候选
回载同一份源片段首帧快照、走一步源刷新、复核恢复质量，再调用任务初始化器与正式
初态检查。初态拒绝是有效判定并继续下一候选；快照、后端或基线校验异常时保存已完成
报告后停止本批。模块不包含任务专名，也不导入具体任务实现。
"""
from __future__ import annotations

import time
from dataclasses import asdict
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from wbog.contracts.task_hooks import InitializationRequest
from wbog.storage.json_files import write_json

#: 位姿/关节回读与首个基线比较的默认容差，沿用生成链路源刷新校验口径。
SOURCE_BASE_TOLERANCE_M = 0.02
SOURCE_JOINT_TOLERANCE_RAD = 0.03
BASELINE_DRIFT_TOLERANCE = 0.002


@dataclass(frozen=True)
class ScreeningCandidate:
    """一个待筛查的初态请求。

    属性:
      · candidate_id: 产物目录名与汇总用的稳定标识。
      · request: 已校验的初始化请求，直接交给任务初始化器。
    失败行为:
      · 本类型不做校验，正常构造不抛异常。
    """

    candidate_id: str
    request: InitializationRequest


@dataclass(frozen=True)
class RoomScreeningRequest:
    """一次单会话批筛的完整配置。

    属性:
      · seed: 已解析种子清单，提供 episode 与实例号。
      · task: 已解析任务清单视图，提供角色与初始化参数。
      · source_run_directory: 已完成的源回放产物目录。
      · segment: 源片段区间，end 不含。
      · candidates: 按顺序执行的初态请求。
      · output_directory: 本批输出目录。
      · environment_config: 交给会话工厂的完整环境配置。
      · components: 已装配的任务组件。
      · tolerance: 源刷新与基线漂移的可覆盖容差。
    """

    seed: Any
    task: Any
    source_run_directory: str
    segment: tuple[int, int]
    candidates: tuple[ScreeningCandidate, ...]
    output_directory: str
    environment_config: Mapping[str, object]
    components: Any
    tolerance: Mapping[str, float] = ()


def _default_runtime_factory(**kwargs):
    """创建生产运行时。

    输入:
      · kwargs: 交给 ``create_production_runtime`` 的环境配置与资产描述。
    输出:
      · 返回生产运行时。
    失败行为:
      · 会话创建失败时由工厂关闭已建会话并抛出。
    """
    from wbog.pipelines.runtime_factory import create_production_runtime

    return create_production_runtime(**kwargs)


def _default_source_restorer(runtime, seed, source_state):
    """在已创建会话上执行一次完整源场景恢复。

    输入:
      · runtime: 工厂创建的运行时。
      · seed: 种子清单。
      · source_state: 源首帧状态。
    输出:
      · 返回持有同一会话的新运行时。
    失败行为:
      · 恢复失败时异常原样抛出。
    """
    from wbog.pipelines.source_restore import restore_source_demonstration_initial_state

    return restore_source_demonstration_initial_state(runtime, seed, source_state)


def _default_source_reader(source_directory):
    """读取源归档的动作、目标、状态与逐帧底盘位姿。

    输入:
      · source_directory: 源回放目录。
    输出:
      · 返回 ``(actions, targets, states, source_base)``。
    失败行为:
      · 缺字段时抛 ``ValueError`` 或 ``OSError``。
    """
    from wbog.pipelines.trajectory_generation import _read_source_archive

    return _read_source_archive(source_directory)


def _default_snapshot_reader(source_directory, source_frame):
    """读取指定源帧的序列化场景快照。

    输入:
      · source_directory: 源回放目录。
      · source_frame: 源帧号。
    输出:
      · 返回一维序列化数组。
    失败行为:
      · 快照缺失或不唯一时抛 ``ValueError``。
    """
    from wbog.pipelines.trajectory_generation import _read_snapshot_at

    return _read_snapshot_at(source_directory, source_frame)


def _default_restore_snapshot(session, state, serialized=True):
    """在会话中回载序列化场景状态。

    输入:
      · session: 仿真会话。
      · state: 序列化状态。
      · serialized: 是否为序列化数组。
    输出:
      · 无返回值。
    失败行为:
      · 后端加载失败时异常原样抛出。
    """
    from wbog.sim.omnigibson_session import restore_simulation_snapshot

    return restore_simulation_snapshot(session, state, serialized=serialized)


def _default_step_action(session, action, n_steps=1):
    """执行一步环境动作以刷新空间状态缓存。

    输入:
      · session: 仿真会话。
      · action: 环境动作数组。
      · n_steps: 执行步数。
    输出:
      · 无返回值。
    失败行为:
      · 后端执行失败时异常原样抛出。
    """
    from wbog.sim.omnigibson_session import step_environment_action

    return step_environment_action(session, action, n_steps)


def _default_state_reader(robot):
    """读取机器人实测状态。

    输入:
      · robot: 机器人运行时。
    输出:
      · 返回 ``RobotState``。
    失败行为:
      · 读数失败时异常原样抛出。
    """
    from wbog.robots.r1pro_state import capture_robot_state

    return capture_robot_state(robot)


def _default_gripper_reader(actions, start_frame, robot, arms):
    """从源动作读取各臂夹爪指令。

    输入:
      · actions: 源动作数组。
      · start_frame: 源起点帧。
      · robot: 机器人运行时。
      · arms: 末端执行器臂编号序列。
    输出:
      · 返回臂编号到夹爪指令的映射。
    失败行为:
      · 动作缺字段时异常原样抛出。
    """
    from wbog.robots.r1pro_state import END_EFFECTOR_ARMS, finger_command_from_action

    arms = tuple(END_EFFECTOR_ARMS if arms is None else arms)
    return {
        arm: finger_command_from_action(np.asarray(actions[start_frame]), robot, arm)
        for arm in arms
    }


def _default_execute_plan(scene, robot, request, plan, initializer, bindings, baseline, grippers):
    """执行正式初态计划并返回检查报告。

    输入:
      · scene: 场景接口。
      · robot: 机器人运行时。
      · request: 初始化请求。
      · plan: 已计划改动。
      · initializer: 任务初始化器。
      · bindings: 实体绑定。
      · baseline: 实测基线。
      · grippers: 稳定期夹爪指令。
    输出:
      · 返回 ``InitializationReport``。
    失败行为:
      · 场景写入或检查失败时异常原样抛出。
    """
    from wbog.sim.initial_state_updates import execute_initial_state_plan

    return execute_initial_state_plan(
        scene, robot, request, plan, initializer, bindings, baseline, grippers
    )


def _default_archive_builder(report, plan, baseline, request, robot_baseline_pose=None):
    """按生成入口口径组装初态报告。

    输入:
      · report: 初态检查报告。
      · plan: 已执行计划。
      · baseline: 改动前基线。
      · request: 初始化请求。
      · robot_baseline_pose: 初始化前机器人根位姿。
    输出:
      · 返回可 JSON 序列化的字典。
    失败行为:
      · 字段缺失时抛 ``AttributeError``。
    """
    from wbog.pipelines.trajectory_generation import _initialization_archive

    return _initialization_archive(report, plan, baseline, request, robot_baseline_pose)


def _default_close_runtime(runtime):
    """关闭批筛持有的会话。

    输入:
      · runtime: 批筛运行时。
    输出:
      · 无返回值。
    失败行为:
      · 关闭失败时异常原样抛出。
    """
    from wbog.pipelines.trajectory_generation import _close_runtime

    return _close_runtime(runtime)


def _controlled_positions(source_state):
    """从 61 维源状态取 18 维受控关节位置。

    输入:
      · source_state: 源状态向量。
    输出:
      · 形状 (18,) 的浮点数组。
    失败行为:
      · 维度不足时抛 ``IndexError``。
    """
    values = np.asarray(source_state, dtype=np.float64)
    return np.concatenate([
        values[53:57], values[3:10], values[28:35],
    ])


def _safe_candidate_id(raw_id: str, used: set[str]) -> str:
    """把候选标识变成可安全落盘的唯一目录名。

    输入:
      · raw_id: 原始标识。
      · used: 已占用目录名集合。
    输出:
      · 返回唯一目录名。
    失败行为:
      · 原始标识为空时抛 ``ValueError``。
    """
    text = str(raw_id).strip()
    if not text:
        raise ValueError("候选标识不能为空")
    safe = "".join(char if char.isalnum() or char in "._-" else "_" for char in text)
    candidate = safe
    suffix = 2
    while candidate in used:
        candidate = f"{safe}__{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _state_signature(state, anchor):
    """把恢复后的锚点、底盘位姿与关节位置合成比较向量。

    输入:
      · state: 机器人实测状态。
      · anchor: 任务锚点世界位姿。
    输出:
      · 返回浮点数组与逐项字典。
    失败行为:
      · 位姿或关节形状不符时由 NumPy 抛 ``ValueError``。
    """
    anchor_xy = np.asarray(anchor, dtype=np.float64)[:3, 3]
    base_xy = np.asarray(state.base_pose_world, dtype=np.float64)[:3, 3]
    joints = np.asarray(state.controlled_joint_positions, dtype=np.float64).reshape(-1)
    vector = np.concatenate([anchor_xy, base_xy, joints])
    return vector, {
        "anchor_xyz_m": anchor_xy.tolist(),
        "base_xyz_m": base_xy.tolist(),
        "controlled_joint_positions_rad": joints.tolist(),
    }


def screen_room_candidates(request: RoomScreeningRequest, **dependencies):
    """在同一会话中逐候选筛查房间级初态，写出逐候选报告与批次汇总。

    算法与依据:
      · 只在批次外层创建一次会话并做一次完整源恢复；每个候选回载同一份源片段
        首帧快照、执行源上一条动作刷新，再走与生成入口相同的初态检查顺序。
      · 源刷新校验沿用生成入口的底盘位置与受控关节误差口径；首个候选的锚点、
        底盘与关节向量作为本批基线，后续候选逐项比较漂移。
      · 初态拒绝是有效判定，继续下一候选；任何其他异常写入错误报告后停止本批，
        未运行候选在汇总中标为 ``not_run``。
    输入:
      · request: 批筛请求，含有序候选与任务组件。
      · dependencies: 可注入的工厂、源读取、快照回载、刷新、执行与关闭函数。
    输出:
      · 返回包含 status、逐候选结果与阶段计时的字典。
    失败行为:
      · 批次级配置错误向外抛出；候选级异常写入报告后停止，不伪装成判定。
    """
    runtime_factory = dependencies.get("runtime_factory") or _default_runtime_factory
    source_restorer = dependencies.get("source_restorer") or _default_source_restorer
    source_reader = dependencies.get("source_reader") or _default_source_reader
    snapshot_reader = dependencies.get("snapshot_reader") or _default_snapshot_reader
    restore_snapshot = dependencies.get("restore_snapshot") or _default_restore_snapshot
    step_action = dependencies.get("step_action") or _default_step_action
    state_reader = dependencies.get("state_reader") or _default_state_reader
    gripper_reader = dependencies.get("gripper_reader") or _default_gripper_reader
    execute_plan = dependencies.get("execute_plan") or _default_execute_plan
    archive_builder = dependencies.get("archive_builder") or _default_archive_builder
    close_runtime = dependencies.get("close_runtime") or _default_close_runtime
    arms = dependencies.get("arms")

    tolerances = dict(request.tolerance or {})
    base_tol = float(tolerances.get("source_base_m", SOURCE_BASE_TOLERANCE_M))
    joint_tol = float(tolerances.get("source_joint_rad", SOURCE_JOINT_TOLERANCE_RAD))
    drift_tol = float(tolerances.get("baseline_drift", BASELINE_DRIFT_TOLERANCE))

    out_dir = Path(request.output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates_dir = out_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "config.json", dict(request.environment_config))
    write_json(out_dir / "screening_manifest.json", {
        "source": request.source_run_directory,
        "segment": list(request.segment),
        "candidate_ids": [candidate.candidate_id for candidate in request.candidates],
        "tolerance": {
            "source_base_m": base_tol,
            "source_joint_rad": joint_tol,
            "baseline_drift": drift_tol,
        },
    })

    started = time.monotonic()
    phase: dict[str, float] = {}
    results: list[dict[str, Any]] = []
    runtime = None
    first_signature = None
    closed = False
    status = "FAILED"
    stage = "prepare"

    summary = {
        "status": "RUNNING",
        "source": request.source_run_directory,
        "source_episode": int(getattr(request.seed, "episode", 0)),
        "source_instance": int(getattr(request.seed, "instance_id", 0)),
        "segment": list(request.segment),
        "session_create_count": 0,
        "source_restore_count": 0,
        "candidate_count": len(request.candidates),
        "adjudicated": 0,
        "formal_adjudicated": 0,
        "geometry_rejected": 0,
        "geometry_prefilter_enabled": False,
        "layout_prepared": False,
        "passed": 0,
        "rejected": 0,
        "errored": 0,
        "not_run": 0,
        "phase_wall_seconds": phase,
        "results": results,
        "closed": False,
        "close_started": False,
    }

    def save_summary():
        """落盘当前汇总，保证异常中断时已有结果可读。

        输入:
          · 无。
        输出:
          · 返回写入路径。
        失败行为:
          · 写盘失败时异常原样抛出。
        """
        return write_json(out_dir / "summary.json", summary)

    save_summary()
    try:
        stage = "session_create"
        t0 = time.monotonic()
        runtime = runtime_factory(
            environment_config=request.environment_config,
            asset_descriptions=tuple(getattr(request.task, "roles", {}).values()),
        )
        phase["session_create_s"] = time.monotonic() - t0
        summary["session_create_count"] = 1

        stage = "initial_source_restore"
        t0 = time.monotonic()
        actions, _targets, source_states, source_base = source_reader(
            request.source_run_directory
        )
        start_frame, end_frame = int(request.segment[0]), int(request.segment[1])
        if not 0 <= start_frame < end_frame <= min(len(actions), len(source_states)):
            raise ValueError("Invalid source segment")
        source_state = source_states[0]
        runtime = source_restorer(runtime, request.seed, source_state)
        task_runtime = request.components.runtime_factory(request.task)
        initializer = request.components.initializer_factory(request.task)
        bindings = task_runtime.bind_task_entities(runtime.scene, request.task)
        snapshot = snapshot_reader(request.source_run_directory, start_frame)
        phase["initial_source_restore_s"] = time.monotonic() - t0
        summary["source_restore_count"] = 1
        save_summary()

        layout_prepared = False
        if getattr(getattr(request.task, "initialization", None), "strategy_id", None) == "constrained_room_task_poses":
            # 二维足迹必须按候选真正使用的位形读取：先把场景恢复到片段起始快照并刷新一步，
            # 再读角色 AABB。否则机器人仍停在源演示第 0 帧的关节位形，手臂足迹会明显偏小。
            stage = "layout_state_restore"
            t0 = time.monotonic()
            restore_snapshot(runtime.session, snapshot, serialized=True)
            phase["layout_state_restore_s"] = time.monotonic() - t0
            t0 = time.monotonic()
            step_action(runtime.session, np.asarray(actions[max(0, start_frame - 1)]), 1)
            phase["layout_refresh_step_s"] = time.monotonic() - t0
            stage = "layout_preparation"
            prepare_layout = getattr(initializer, "prepare_layout_context", None)
            if prepare_layout is None:
                raise RuntimeError("当前初始化器没有二维布局准备能力")
            t0 = time.monotonic()
            layout_context = prepare_layout(runtime.scene, bindings)
            phase["layout_preparation_s"] = time.monotonic() - t0
            write_json(out_dir / "layout_context.json", asdict(layout_context))
            layout_prepared = True
        summary["layout_prepared"] = layout_prepared
        save_summary()

        prefilter = None
        if dependencies.get("enable_geometry_prefilter"):
            stage = "geometry_preparation"
            factory = getattr(request.components, "collision_prefilter_factory", None)
            if factory is None:
                raise RuntimeError("任务组件没有碰撞预筛工厂，不能启用几何预筛")
            t0 = time.monotonic()
            source_baseline = initializer.capture_initialization_baseline(runtime.scene, bindings)
            prefilter, geometry_metadata = factory(
                request.task, runtime.scene, source_baseline,
                dependencies.get("geometry_exclude_paths", ()),
            )
            phase["geometry_preparation_s"] = time.monotonic() - t0
            geometry_metadata = dict(geometry_metadata)
            snapshot_payload = geometry_metadata.pop("snapshot", None)
            if snapshot_payload is not None:
                write_json(out_dir / "geometry_snapshot.json", snapshot_payload)
            write_json(out_dir / "geometry_prefilter.json", geometry_metadata)
            summary["geometry_prefilter_enabled"] = True
            save_summary()

        used_ids: set[str] = set()
        for index, candidate in enumerate(request.candidates):
            candidate_id = _safe_candidate_id(candidate.candidate_id, used_ids)
            candidate_dir = candidates_dir / candidate_id
            candidate_dir.mkdir(parents=True, exist_ok=True)
            write_json(candidate_dir / "request.json", {
                "candidate_id": candidate.candidate_id,
                "strategy_id": candidate.request.strategy_id,
                "random_seed": candidate.request.random_seed,
                "parameters": dict(candidate.request.parameters),
            })
            record = {
                "index": index,
                "candidate_id": candidate.candidate_id,
                "directory": str(candidate_dir.relative_to(out_dir)),
                "status": "running",
            }
            results.append(record)
            candidate_start = time.monotonic()
            stage = "snapshot_restore"
            try:
                t0 = time.monotonic()
                restore_snapshot(runtime.session, snapshot, serialized=True)
                phase.setdefault("snapshot_restore_s", []).append(time.monotonic() - t0)

                stage = "source_refresh"
                t0 = time.monotonic()
                step_action(runtime.session, np.asarray(actions[max(0, start_frame - 1)]), 1)
                phase.setdefault("refresh_step_s", []).append(time.monotonic() - t0)

                stage = "restoration_check"
                state = state_reader(runtime.robot)
                base_error = float(np.linalg.norm(
                    np.asarray(state.base_pose_world, dtype=np.float64)[:3, 3]
                    - np.asarray(source_base[start_frame], dtype=np.float64)[:3, 3]
                ))
                joint_error = float(np.max(np.abs(
                    np.asarray(state.controlled_joint_positions, dtype=np.float64).reshape(-1)
                    - _controlled_positions(source_states[start_frame])
                )))
                anchor = np.asarray(
                    task_runtime.read_augmentation_anchor_world(runtime.scene, bindings),
                    dtype=np.float64,
                )
                signature, signature_detail = _state_signature(state, anchor)
                drift = None
                if first_signature is None:
                    first_signature = signature.copy()
                else:
                    if signature.shape != first_signature.shape:
                        raise RuntimeError("Source restoration signature shape drift")
                    drift = float(np.max(np.abs(signature - first_signature)))
                record["restoration_check"] = {
                    "base_error_m": base_error,
                    "joint_error_rad": joint_error,
                    "baseline_max_abs_drift": drift,
                    "tolerance": {
                        "source_base_m": base_tol,
                        "source_joint_rad": joint_tol,
                        "baseline_drift": drift_tol,
                    },
                    **signature_detail,
                }
                if base_error > base_tol or joint_error > joint_tol:
                    raise RuntimeError("Snapshot restoration mismatch")
                if drift is not None and drift > drift_tol:
                    raise RuntimeError("Source restoration drift against batch baseline")

                stage = "initialization"
                init_start = time.monotonic()
                grippers = gripper_reader(actions, start_frame, runtime.robot, arms)
                baseline = initializer.capture_initialization_baseline(runtime.scene, bindings)
                seed = candidate.request.random_seed
                generator = np.random.default_rng(0 if seed is None else seed)
                t0 = time.monotonic()
                plan = initializer.plan_initial_state_updates(
                    baseline, candidate.request, generator
                )
                phase.setdefault("sampling_s", []).append(time.monotonic() - t0)
                if prefilter is not None:
                    stage = "geometry_prefilter"
                    t0 = time.monotonic()
                    verdict = prefilter(plan)
                    phase.setdefault("geometry_prefilter_s", []).append(time.monotonic() - t0)
                    record["geometry_prefilter"] = verdict.to_dict()
                    if verdict.reject:
                        artifact = {
                            "geometry_prefilter": verdict.to_dict(),
                            "formal_adjudicated": False,
                            "candidate_id": candidate.candidate_id,
                            "valid": False,
                            "reason": "NEW_EXTERNAL_OVERLAP",
                            "note": "几何确定新增重叠；未落位、未稳定、未执行正式初态检查",
                        }
                        write_json(candidate_dir / "initialization.json", artifact)
                        record["status"] = "geometry_rejected"
                        record["reason"] = "NEW_EXTERNAL_OVERLAP"
                        summary["geometry_rejected"] += 1
                        continue
                    stage = "initialization"

                report = execute_plan(
                    runtime.scene, runtime.robot, candidate.request, plan, initializer,
                    bindings, baseline, grippers,
                )
                artifact = archive_builder(
                    report, plan, baseline, candidate.request,
                    np.asarray(state.base_pose_world, dtype=np.float64),
                )
                artifact["screening"] = {
                    "candidate_id": candidate.candidate_id,
                    "candidate_index": index,
                    "restoration_check": record["restoration_check"],
                    "initialization_wall_s": time.monotonic() - init_start,
                }
                write_json(candidate_dir / "initialization.json", artifact)
                record["status"] = "adjudicated"
                record["valid"] = bool(report.valid)
                record["reason"] = report.reason
                summary["adjudicated"] += 1
                summary["formal_adjudicated"] += 1
                if report.valid:
                    summary["passed"] += 1
                else:
                    summary["rejected"] += 1
            except Exception as exc:  # noqa: BLE001
                record["status"] = "errored"
                record["stage"] = stage
                record["error"] = repr(exc)
                record["traceback"] = traceback.format_exc()
                write_json(candidate_dir / "error.json", record)
                summary["errored"] += 1
                save_summary()
                status = "FAILED"
                break
            finally:
                record["wall_seconds"] = time.monotonic() - candidate_start
                save_summary()

        done = ("adjudicated", "geometry_rejected")
        if all(entry["status"] in done for entry in results) and results:
            status = "COMPLETED"
        remaining = len(request.candidates) - len(results)
        if remaining > 0:
            for index in range(len(results), len(request.candidates)):
                results.append({
                    "index": index,
                    "candidate_id": request.candidates[index].candidate_id,
                    "status": "not_run",
                })
            summary["not_run"] = remaining
        finished = summary["adjudicated"]
        status = "COMPLETED" if finished == len(request.candidates) else "FAILED"
    except BaseException as exc:  # noqa: BLE001
        summary["batch_error"] = repr(exc)
        summary["failed_stage"] = stage
        summary["traceback"] = traceback.format_exc()
        status = "FAILED"
    finally:
        if runtime is not None:
            # 先落盘最终判定，再关闭会话：Kit 的 shutdown 会终止进程，
            # 关闭后写盘可能无法执行，不能让摘要停在 RUNNING。
            summary["status"] = status
            phase["total_wall_s"] = time.monotonic() - started
            summary["close_started"] = True
            save_summary()
            try:
                close_runtime(runtime)
                closed = True
            except BaseException as exc:  # noqa: BLE001
                summary["close_error"] = repr(exc)
        summary["closed"] = closed
        summary["status"] = status
        phase["total_wall_s"] = time.monotonic() - started
        save_summary()
    return summary
