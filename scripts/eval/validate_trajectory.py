"""轨迹结构与动作映射校验入口：只读已保存数组，不启动仿真。

用法：``python -m scripts.eval.validate_trajectory outputs/runs/<生成运行>``。
检查 N/N+1 长度、源帧覆盖、目标序列一致、物体相对位姿不变以及关节与底盘的动作映射，
然后把结论写进 ``artifact_validation.json``、``acceptance.yaml`` 与一个等待最终验收的
``acceptance.json``。原轨迹与原摘要不变。

注意：这一步会把 ``acceptance.json`` 覆盖成 ``overall=INCOMPLETE`` /
``independent_replay=PENDING``，表示最终验收尚未运行；已通过验收的运行要重新跑
``finalize_acceptance`` 才能恢复 PASS，不能拿这个中间态当结论。
"""
import argparse
import json
import sys
from pathlib import Path

from wbog.config.task_manifest import load_task_manifest
from wbog.evaluation.trajectory_integrity import (
    check_trajectory_integrity,
    load_seed_targets,
    load_trace_arrays,
)
from wbog.tasks.task_registry import load_task_components

DEFAULT_TASK_CONFIG = Path("configs/tasks/close_drawer_r05.yaml")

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


def main():
    """解析参数、跑结构检查与任务判定并写三份判定文件。

    输入:
      · 无外部输入；参数来自命令行。
    输出:
      · 打印检查字典，返回 0。
    失败行为:
      · 产物缺失或字段不符时由底层抛错，进程以非零码退出。
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--task-config", type=Path, default=DEFAULT_TASK_CONFIG)
    a = p.parse_args()

    manifest = load_task_manifest(a.task_config)
    components = load_task_components(manifest)
    arrays = load_trace_arrays(a.run)
    seed_targets = load_seed_targets(a.run)
    summary = json.loads((a.run / "summary.json").read_text(encoding="utf-8"))

    integrity = check_trajectory_integrity(
        arrays,
        seed_targets,
        {"control_dt_s": 1.0 / 30.0},
        components.artifact_layout,
        run_summary=summary,
        run_kind="generation",
    )
    trace = components.artifact_layout.decode_task_trace(arrays, "generation")
    assessment = components.evaluator.assess_task_trajectory(
        trace, dict(manifest.acceptance_config)
    )
    encoded = dict(components.artifact_layout.encode_task_assessment(assessment))

    checks = dict(integrity.checks)
    checks["subtask_closed"] = bool(assessment.subtask_success)
    checks["assessment_criterion"] = assessment.criterion_id
    checks["contact_assessment"] = encoded
    checks["strict_contact_coordination"] = bool(assessment.passed)
    checks["structure_and_mapping_passed"] = bool(integrity.passed)

    (a.run / "artifact_validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    (a.run / "acceptance.yaml").write_text(ACCEPTANCE_YAML, encoding="utf-8")
    (a.run / "acceptance.json").write_text(json.dumps(dict(
        artifact=checks["structure_and_mapping_passed"],
        subtask_closed=checks["subtask_closed"],
        strict_contact=checks["strict_contact_coordination"],
        independent_replay="PENDING", overall="INCOMPLETE"), indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
