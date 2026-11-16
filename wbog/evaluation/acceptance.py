"""离线评估：接触指标计算与综合验收判定。

两部分各管一段：

* ``assess_run`` 从已保存的实际运动里算接触跟随指标。它只读 ``trajectory.npz``、
  ``sim_states.npz`` 与摘要里的子任务谓词，不改任何文件，也不重新执行动作。
* ``finalize`` 把生成摘要、结构检查、离线接触结论和独立回放拼成一个总判定，
  写进生成目录的 ``acceptance.json``。它检查的是"这段轨迹是否成立"，不是完整
  BEHAVIOR 长任务是否成功——后者始终为 false。

判据标识 ``r05_contact_following_v1`` 与各项阈值属于机器字段，保持原样。
"""
import json
from pathlib import Path

import numpy as np

from wbog.contact_metrics import push_metrics

# 生成与回放摘要里算"动作都跑完了"的状态。COMPLETED 只表示执行完成，不含质量结论；
# PASS 是旧版合并流程里执行与检查一起通过时写的值。
EXECUTED_STATUSES = ("COMPLETED", "PASS", "ACCEPTANCE_FAILED")


def assess_run(run):
    """从已保存的实际运动算一次接触评估，不修改任何文件。

    控制周期优先读轨迹里的 ``time`` 数组，缺失时按 30 Hz 处理；子任务是否闭合
    取摘要里的 ``closed_predicate``（旧版为 ``subtask_closed``），再与几何结论相与。
    """
    run = Path(run)
    summary = json.loads((run / "summary.json").read_text())
    with np.load(run / "trajectory.npz") as records:
        dt = float(np.median(np.diff(records["time"]))) if "time" in records.files else 1 / 30
        result = push_metrics(records, dt)
    observed_closed = summary.get("closed_predicate", summary.get("subtask_closed", False))
    result["subtask_closed"] = bool(observed_closed and result["closed"])
    result["recorded_execution_status"] = summary["status"]
    return result


def finalize(generation, replay):
    """把生成、结构检查、接触结论与独立回放合成一个总判定。

    返回写入 ``acceptance.json`` 的那份字典。``independent_action_replay`` 要求回放
    摘要记录的输入正是本次生成目录、动作数与生成一致、且回放进程退出码为 0，避免
    拿别的运行冒充独立回放。
    """
    generation, replay = Path(generation), Path(replay)
    g = json.loads((generation / "summary.json").read_text())
    v = json.loads((generation / "artifact_validation.json").read_text())
    m = assess_run(generation)
    (generation / "contact_assessment.json").write_text(json.dumps(m, indent=2))
    replay_metrics = assess_run(replay)
    (replay / "contact_assessment.json").write_text(json.dumps(replay_metrics, indent=2))
    r = json.loads((replay / "summary.json").read_text())
    placement = json.loads((generation / "initial_geometry.json").read_text())
    replay_exit = int((replay / "exit_code").read_text().strip())

    checks = dict(
        nonidentity_generation=g["stage"] == "WBC_AUGMENTATION" and any(g["translation"]),
        valid_initial_placement=placement["valid"],
        all_waypoints_executed=g["completed_waypoints"] == g["source_waypoints"],
        generation_status=g["status"] in EXECUTED_STATUSES and not g.get("error"),
        structure_and_action_mapping=v["structure_and_mapping_passed"],
        subtask_closed=m["subtask_closed"],
        strict_contact_coordination=m["passed"],
        independent_action_replay=(Path(r["input"]).resolve() == generation.resolve()
                                  and r["status"] in ("COMPLETED", "PASS")
                                  and replay_exit == 0
                                  and r["executed_actions"] == g["executed_actions"]),
        independent_replay_coordination=replay_metrics["passed"] and replay_metrics["subtask_closed"],
        # 回放抽样的末点仍要与生成轨迹贴合：底盘 2 cm、姿态 3°、抽屉关节 1 cm。
        independent_replay_tracking=bool(r.get("samples")) and
            r["samples"][-1]["base_position_error_m"] <= .02 and
            r["samples"][-1]["base_orientation_error_rad"] <= 0.05235987755982989 and
            r["samples"][-1]["cabinet_joint_max_error_m"] <= .01,
    )
    exit_path = generation / "exit_code"
    result = dict(
        assessment_criterion=m.get("assessment_criterion", "legacy_joint_motion_gate"),
        recorded_generation_status=g["status"],
        recorded_generation_exit_code=(int(exit_path.read_text()) if exit_path.exists() else None),
        overall="PASS" if all(checks.values()) else "FAIL",
        checks=checks,
        scope=dict(subtask="close_drawer", source_episode=g["source_episode"],
                   source_frames=[g["source_start_frame"], g["source_end_frame"]],
                   object_translation_world_m=g["translation"]),
        generation=str(generation), replay=str(replay),
        generated_actions=g["executed_actions"], actual_states=g["executed_actions"] + 1,
        accepted_contact_interval=m["accepted_interval"], whole_behavior_task_success=False,
        strictly_accepted_nonidentity_trajectories=1 if all(checks.values()) else 0,
    )
    attempts_file = generation / "experiment_attempts.json"
    if attempts_file.exists():
        attempts = json.loads(attempts_file.read_text())
        result["generation_attempts"] = len(attempts)
        result["attempt_summary"] = attempts
    (generation / "acceptance.json").write_text(json.dumps(result, indent=2))
    return result
