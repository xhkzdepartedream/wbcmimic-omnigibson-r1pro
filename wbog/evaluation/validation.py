"""轨迹结构与动作映射校验：只读已保存的数组，不启动仿真。

检查五类内容：

* 长度：N 个动作配 N+1 个实际状态，动作侧与状态侧字段各自完整。
* 数值：所有数组有限，控制周期恒为 1/30 s。
* 源帧：``source_frame`` 单调不减、每步最多进一，且覆盖起点到终点的每个整数帧。
* 变换：保存的目标序列与种子文件里按源帧切片的结果一致；物体相对位姿在增广前后
  保持一致（位移 1e-8 m、角度 1e-6 rad 量级）。
* 映射：关节动作等于上一状态实测关节角加角速度乘控制周期，底盘动作等于速度除以
  官方归一化上限 ``[.75, .75, 1.]``。

检查完把结论写成 ``artifact_validation.json``，并同时写出本轮的判据阈值
``acceptance.yaml`` 与一个中间态 ``acceptance.json``（``overall=INCOMPLETE``、
``independent_replay=PENDING``）。中间态表示"最终验收还没跑"，不是失败。
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from wbog.evaluation.acceptance import assess_run

# 状态侧字段必须各有 N+1 项，动作侧各有 N 项。
STATE_FIELDS = ("base", "q", "eef", "eef_relative", "cabinet_q", "joint_positions",
                "drawer_pose", "cabinet_pose", "contact", "time")
ACTION_FIELDS = ("targets", "u", "source_frame")

ACCEPTANCE_YAML = '''scope: close_drawer_subtask
assessment_criterion: r05_contact_following_v1
continuous_contact_s: 1.0
base_net_m: 0.05
drawer_progress_m: 0.05
hand_to_moving_drawer_drift_m: 0.02
simultaneous_window_s: 0.1
simultaneous_duration_s: 0.5
simultaneous_base_step_m: 0.001
simultaneous_drawer_step_m: 0.001
final_drawer_q_m: 0.01
whole_behavior_task_success_required: false
    '''


def validate_run(run):
    """校验一个已保存的运行，写三份判定文件，返回检查字典。

    ``structure_and_mapping_passed`` 是结构侧的总结论；接触结论来自
    ``assess_run``，两者分开记录，互不覆盖。
    """
    run = Path(run)
    d = np.load(run / "trajectory.npz")
    seed = np.load(run / "seed_targets.npz")
    s = json.loads((run / "summary.json").read_text())
    n = len(d["actions"])
    checks = {}
    checks["action_count"] = n
    checks["complete_state_lengths"] = all(len(d[k]) == n + 1 for k in STATE_FIELDS)
    checks["complete_action_lengths"] = all(len(d[k]) == n for k in ACTION_FIELDS)
    checks["all_numeric_finite"] = all(np.isfinite(d[k]).all() for k in d.files)
    checks["time_step_error_s"] = float(np.max(np.abs(np.diff(d["time"]) - 1 / 30)))

    f = d["source_frame"]
    start = s["source_start_frame"]
    checks["source_frames_in_order"] = bool(np.all(np.diff(f) >= 0) and np.all(np.diff(f) <= 1))
    checks["all_source_waypoints_visited"] = bool(
        np.array_equal(np.unique(f), np.arange(start, s["source_end_frame"])))
    checks["saved_target_sequence_error"] = float(
        np.max(np.abs(d["targets"] - seed["transformed_targets"][f - start])))

    # 物体坐标系下的相对位姿在增广前后必须一致：这是增广只换基座、不动物体的直接证据。
    source_relative = np.linalg.solve(seed["source_object_world"], seed["source_targets"])
    new_relative = np.linalg.solve(seed["target_object_world"], seed["transformed_targets"])
    checks["object_relative_position_error_m"] = float(np.max(np.linalg.norm(
        source_relative[..., :3, 3] - new_relative[..., :3, 3], axis=-1)))
    r = np.swapaxes(source_relative[..., :3, :3], -1, -2) @ new_relative[..., :3, :3]
    checks["object_relative_angle_error_rad"] = float(
        np.max(Rotation.from_matrix(r.reshape(-1, 3, 3)).magnitude()))

    # 动作是"上一状态的实测量 + 本步控制量"，两条映射各自核对。
    q_command = np.c_[d["actions"][:, 3:7], d["actions"][:, 7:14], d["actions"][:, 15:22]]
    checks["joint_action_mapping_error_rad"] = float(np.max(np.abs(
        q_command - (d["q"][:-1] + d["u"][:, 3:] / 30))))
    checks["base_action_mapping_error"] = float(np.max(np.abs(
        d["actions"][:, :3] - d["u"][:, :3] / [.75, .75, 1.])))
    checks["target_vs_actual_eef_rms_m"] = [
        float(np.sqrt(np.mean(np.linalg.norm(
            d["targets"][:, j, :3, 3] - d["eef"][1:, j, :3, 3], axis=1) ** 2)))
        for j in range(2)]

    metrics = assess_run(run)
    (run / "contact_assessment.json").write_text(json.dumps(metrics, indent=2))
    checks["subtask_closed"] = metrics["subtask_closed"]
    checks["assessment_criterion"] = metrics["assessment_criterion"]
    checks["contact_assessment"] = metrics
    checks["strict_contact_coordination"] = metrics["passed"]
    checks["structure_and_mapping_passed"] = bool(
        n > 0 and checks["complete_state_lengths"] and checks["complete_action_lengths"]
        and checks["all_numeric_finite"] and checks["time_step_error_s"] < 1e-8
        and checks["source_frames_in_order"] and checks["all_source_waypoints_visited"]
        and checks["saved_target_sequence_error"] < 1e-10
        and checks["object_relative_position_error_m"] <= 1e-8
        and checks["object_relative_angle_error_rad"] <= 1e-6
        and checks["joint_action_mapping_error_rad"] < 1e-9
        and checks["base_action_mapping_error"] < 1e-9)

    (run / "artifact_validation.json").write_text(json.dumps(checks, indent=2))
    (run / "acceptance.yaml").write_text(ACCEPTANCE_YAML)
    (run / "acceptance.json").write_text(json.dumps(dict(
        artifact=checks["structure_and_mapping_passed"],
        subtask_closed=checks["subtask_closed"],
        strict_contact=checks["strict_contact_coordination"],
        independent_replay="PENDING", overall="INCOMPLETE"), indent=2))
    return checks
