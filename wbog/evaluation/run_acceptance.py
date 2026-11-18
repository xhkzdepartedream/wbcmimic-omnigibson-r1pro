"""执行、结构、任务与独立回放的综合验收。

两部分：``combine_run_acceptance`` 是纯合并，只接收已算好的证据；``finalize_run_acceptance``
读文件、调用任务判定器、把结果写到调用者指定的运行目录。

通用层负责执行完成、动作数一致、回放确实来自本次生成、结构合格、初始化合法、任务判定通过
与独立回放证据；任务层提供子任务成功、协同规则与机构状态误差。通用层不写 ``drawer``、
``closed``、关节第 0 项或 R05 阈值。

依赖方向：只依赖标准库、NumPy 与契约类型；不导入 OmniGibson、具体任务或 CLI。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np

from wbog.contracts.trajectory_records import IntegrityReport, TrajectoryFormatError
from wbog.evaluation.trajectory_integrity import load_trace_arrays

#: 摘要里表示"动作都跑完了"的状态。``COMPLETED`` 只表示执行完成，不含质量结论；
#: ``PASS`` 与 ``ACCEPTANCE_FAILED`` 是旧版合并流程写下的历史值。
EXECUTED_STATUSES = ("COMPLETED", "PASS", "ACCEPTANCE_FAILED")

#: 回放末点跟踪误差的默认上限：底盘位置 2 cm、朝向 3°、机构关节 1 cm。
DEFAULT_TRACKING_LIMITS = {
    "max_base_position_error_m": 0.02,
    "max_base_orientation_error_rad": 0.05235987755982989,
    "max_progress_joint_error": 0.01,
}


def _tracking_passed(samples, limits: Mapping[str, float]) -> bool:
    """判断回放抽样末点是否仍在跟踪容差内。

    输入:
      · samples: 回放摘要里的 ``samples`` 列表，每项含底盘位置、朝向与通用推进量误差。
      · limits: 三项上限的映射。
    输出:
      · 全部上限满足时返回 True；没有样本时返回 False。
    失败行为:
      · 样本缺少必需键时抛 KeyError，由调用方决定是否视为格式错误。
    """
    if not samples:
        return False
    last = samples[-1]
    return bool(
        last["base_position_error_m"] <= limits["max_base_position_error_m"]
        and last["base_orientation_error_rad"] <= limits["max_base_orientation_error_rad"]
        and last["progress_joint_max_error"] <= limits["max_progress_joint_error"]
    )


def initialization_changes_world_pose(initialization: Mapping[str, object]) -> bool:
    """比较初始化计划与源初态，识别实体或机器人根位姿的刚体变化。

    输入:
      · initialization: 初始化存档，包含同名实体的源位姿与计划位姿，也可包含机器人单独的源位姿与计划位姿。
    输出:
      · 至少一个已配对的根位姿变化时返回 True，矩阵元素比较的绝对容差为 1e-8。
    失败行为:
      · 未存档源位姿的历史配对不作为位姿变化证据，位姿数组无法比较时由 NumPy 抛出异常。
    """
    baseline = initialization.get("baseline_root_poses_world") or {}
    plan = initialization.get("planned_root_poses_world") or {}
    pose_pairs = [(baseline[name], planned) for name, planned in plan.items() if name in baseline]
    reference_robot = initialization.get("baseline_robot_root_pose_world")
    planned_robot = initialization.get("planned_robot_root_pose_world")
    if reference_robot is not None and planned_robot is not None:
        pose_pairs.append((reference_robot, planned_robot))
    return any(not np.allclose(before, after, atol=1e-8, rtol=0.0) for before, after in pose_pairs)


def combine_run_acceptance(
    execution_evidence: Mapping[str, object],
    integrity_report,
    generated_task_report,
    replay_evidence: Mapping[str, object],
    replay_task_report,
    initialization_report: Mapping[str, object],
    acceptance_policy: Mapping[str, object] | None = None,
) -> Mapping[str, object]:
    """把通用证据与任务结论合并成一份总判定。

    输入:
      · execution_evidence: 生成侧执行证据，含 ``stage``、``translation``、
        ``completed_waypoints``、``source_waypoints``、``status``、``error``、``executed_actions``。
      · integrity_report: 通用结构检查结果。
      · execution_evidence 中的可选键 ``planned_pose_changed`` 补充独立的位姿初始化证据。
      · generated_task_report: 生成轨迹的任务判定。
      · replay_evidence: 回放侧证据，含 ``input_matches_generation``、``status``、
        ``exit_code``、``executed_actions``、``samples``。
      · replay_task_report: 回放轨迹的任务判定。
      · initialization_report: 初始化报告，至少含 ``valid``。
      · acceptance_policy: 可选策略，``tracking_limits`` 覆盖默认三项上限。
    输出:
      · 返回含 ``overall``、``checks`` 与证据字段的字典；通用字段名与旧输出一致。
    失败行为:
      · 必需键缺失时抛 KeyError；本函数不写文件。
    """
    policy = dict(acceptance_policy or {})
    limits = dict(DEFAULT_TRACKING_LIMITS)
    limits.update(policy.get("tracking_limits") or {})

    checks = {
        "nonidentity_generation": bool(
            execution_evidence["stage"] == "WBC_AUGMENTATION"
            and (any(execution_evidence["translation"]) or execution_evidence.get("planned_pose_changed", False))
        ),
        "valid_initial_placement": bool(initialization_report["valid"]),
        "all_waypoints_executed": bool(
            execution_evidence["completed_waypoints"] == execution_evidence["source_waypoints"]
        ),
        "generation_status": bool(
            execution_evidence["status"] in EXECUTED_STATUSES
            and not execution_evidence.get("error")
        ),
        "structure_and_action_mapping": bool(integrity_report.passed),
        "subtask_closed": bool(generated_task_report.subtask_success),
        "strict_contact_coordination": bool(generated_task_report.passed),
        "independent_action_replay": bool(
            replay_evidence["input_matches_generation"]
            and replay_evidence["status"] in ("COMPLETED", "PASS")
            and replay_evidence["exit_code"] == 0
            and replay_evidence["executed_actions"] == execution_evidence["executed_actions"]
        ),
        "independent_replay_coordination": bool(
            replay_task_report.passed and replay_task_report.subtask_success
        ),
        "independent_replay_tracking": _tracking_passed(
            replay_evidence.get("samples") or [], limits
        ),
    }
    overall = "PASS" if all(checks.values()) else "FAIL"
    return {
        "checks": checks,
        "overall": overall,
        "generated_actions": int(execution_evidence["executed_actions"]),
        "actual_states": int(execution_evidence["executed_actions"]) + 1,
        "strictly_accepted_nonidentity_trajectories": 1 if all(checks.values()) else 0,
    }


def finalize_run_acceptance(
    generation_directory,
    replay_directory,
    task_evaluator,
    artifact_layout,
    acceptance_policy: Mapping[str, object] | None = None,
) -> Mapping[str, object]:
    """读取一个生成运行与其独立回放，写出最终验收报告。

    输入:
      · generation_directory: 生成运行目录。
      · replay_directory: 独立回放目录。
      · task_evaluator: 提供 ``assess_task_trajectory`` 的任务判定器。
      · artifact_layout: 该任务的存档布局。
      · acceptance_policy: 可选策略，含 ``acceptance_config``、``replay_config``、
        ``tracking_limits``。
    输出:
      · 返回写入 ``acceptance.json`` 的字典；同时按旧行为重写两边的
        ``contact_assessment.json``。
    失败行为:
      · 必需文件缺失或字段不符时抛 ``TrajectoryFormatError``；任务判定器抛出的错误原样上抛。
    """
    policy = dict(acceptance_policy or {})
    generation = Path(generation_directory)
    replay = Path(replay_directory)

    generation_summary = _read_json(generation / "summary.json")
    replay_summary = _read_json(replay / "summary.json")
    placement = _read_json(generation / "initial_geometry.json")
    generation_exit = _read_int(generation / "exit_code")
    replay_exit = _read_int(replay / "exit_code")

    acceptance_config = dict(policy.get("acceptance_config") or {})
    replay_config = dict(policy.get("replay_config") or {})

    generation_arrays = load_trace_arrays(generation)
    replay_arrays = load_trace_arrays(replay)
    generation_trace = artifact_layout.decode_task_trace(generation_arrays, "generation")
    replay_trace = artifact_layout.decode_task_trace(replay_arrays, "replay")

    generated_task_report = task_evaluator.assess_task_trajectory(generation_trace, acceptance_config)
    replay_task_report = task_evaluator.assess_task_trajectory(replay_trace, acceptance_config)

    # 结构证据来自已保存的验证结果：重算完整性是 validate_trajectory 的职责，
    # 终审只消费它的结论，避免对历史运行重复要求 seed_targets 与动作侧字段。
    validation = _read_json(generation / "artifact_validation.json")
    integrity = IntegrityReport(
        checks=validation, passed=bool(validation.get("structure_and_mapping_passed"))
    )

    initialization_path = generation / "initialization.json"
    initialization = _read_json(initialization_path) if initialization_path.is_file() else {}
    execution_evidence = {
        "stage": generation_summary["stage"],
        "planned_pose_changed": initialization_changes_world_pose(initialization),
        "translation": generation_summary["translation"],
        "completed_waypoints": generation_summary["completed_waypoints"],
        "source_waypoints": generation_summary["source_waypoints"],
        "status": generation_summary["status"],
        "error": generation_summary.get("error"),
        "executed_actions": generation_summary["executed_actions"],
    }
    replay_evidence = {
        "input_matches_generation": bool(
            Path(replay_summary["input"]).resolve() == generation.resolve()
        ),
        "status": replay_summary["status"],
        "exit_code": replay_exit,
        "executed_actions": replay_summary["executed_actions"],
        "samples": artifact_layout.normalize_replay_samples(replay_summary.get("samples")),
    }
    merged = combine_run_acceptance(
        execution_evidence,
        integrity,
        generated_task_report,
        replay_evidence,
        replay_task_report,
        {"valid": bool(placement["valid"])},
        dict(policy, tracking_limits=replay_config or None) if replay_config else policy,
    )

    task_payload = dict(artifact_layout.encode_task_assessment(generated_task_report))
    result = {
        "assessment_criterion": task_payload.get("assessment_criterion"),
        "recorded_generation_status": generation_summary["status"],
        "recorded_generation_exit_code": generation_exit,
        "overall": merged["overall"],
        "checks": merged["checks"],
        "scope": {
            "subtask": str(policy.get("subtask") or generation_summary.get("scope") or "unknown"),
            "source_episode": generation_summary["source_episode"],
            "source_frames": [
                generation_summary["source_start_frame"],
                generation_summary["source_end_frame"],
            ],
            "object_translation_world_m": generation_summary["translation"],
        },
        "generation": str(generation),
        "replay": str(replay),
        "generated_actions": merged["generated_actions"],
        "actual_states": merged["actual_states"],
        "accepted_contact_interval": task_payload.get("accepted_interval"),
        "whole_behavior_task_success": False,
        "strictly_accepted_nonidentity_trajectories": merged[
            "strictly_accepted_nonidentity_trajectories"
        ],
    }
    if execution_evidence["planned_pose_changed"]:
        result["scope"]["initialization_strategy"] = initialization.get("strategy_id")
        result["scope"]["initialization_random_seed"] = initialization.get("random_seed")
        if "source_object_world" in placement and "target_object_world" in placement:
            source_pose = np.asarray(placement["source_object_world"])
            target_pose = np.asarray(placement["target_object_world"])
            result["scope"]["realized_anchor_translation_world_m"] = (target_pose[:3, 3] - source_pose[:3, 3]).tolist()
    attempts_file = generation / "experiment_attempts.json"
    if attempts_file.is_file():
        attempts = _read_json(attempts_file)
        result["generation_attempts"] = len(attempts)
        result["attempt_summary"] = attempts

    (generation / "contact_assessment.json").write_text(
        json.dumps(task_payload, indent=2), encoding="utf-8"
    )
    replay_payload = dict(artifact_layout.encode_task_assessment(replay_task_report))
    (replay / "contact_assessment.json").write_text(
        json.dumps(replay_payload, indent=2), encoding="utf-8"
    )
    (generation / "acceptance.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _read_json(path: Path):
    """读取一个 JSON 文件。

    输入:
      · path: 文件路径。
    输出:
      · 返回解析后的对象。
    失败行为:
      · 文件不存在或 JSON 非法时抛 ``TrajectoryFormatError``。
    """
    if not path.is_file():
        raise TrajectoryFormatError(f"缺少文件: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TrajectoryFormatError(f"JSON 非法: {path}") from exc


def _read_int(path: Path) -> int:
    """读取一个整数文本文件。

    输入:
      · path: 文件路径。
    输出:
      · 返回整数。
    失败行为:
      · 文件不存在或内容不是整数时抛 ``TrajectoryFormatError``。
    """
    if not path.is_file():
        raise TrajectoryFormatError(f"缺少文件: {path}")
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except ValueError as exc:
        raise TrajectoryFormatError(f"不是整数: {path}") from exc
