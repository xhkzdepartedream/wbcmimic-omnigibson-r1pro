"""离线接触评估入口：读已保存的关抽屉轨迹，算接触跟随，不加载仿真。

用法：``python -m scripts.eval.assess_contact outputs/runs/<name>``。
读 ``trajectory.npz`` 与 ``summary.json``，只写 ``contact_assessment.json``（或用
``--output`` 另指一处）；原轨迹、原摘要与退出码都不动。
退出码 0 表示接触跟随与子任务闭合都通过，1 表示不通过。
这些数值判据是 R05 的工程筛查，不是它的任务定义。
"""
import argparse
import json
import sys
from pathlib import Path

from wbog.config.task_manifest import load_task_manifest
from wbog.evaluation.trajectory_integrity import load_trace_arrays
from wbog.tasks.task_registry import load_task_components

DEFAULT_TASK_CONFIG = Path("configs/tasks/close_drawer_r05.yaml")

# 这些文件是执行记录本身，评估结果不能写到同名文件上。
PROTECTED_OUTPUTS = {
    "summary.json", "exit_code", "trajectory.npz", "actual_trajectory.npz",
    "sim_states.npz", "scene_states.npz", "contact_events.json",
    "contact_metrics.json", "seed_targets.npz", "config.json", "wbc_config.json",
}


def main():
    """解析参数、算一次接触评估并打印摘要。

    输入:
      · 无外部输入；参数来自命令行。
    输出:
      · 写 ``contact_assessment.json``，打印关键字段，返回 0 表示接触跟随与子任务闭合都通过。
    失败行为:
      · 输出路径与会话记录同名时由 argparse 报错；轨迹缺字段时由底层抛错。
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--task-config", type=Path, default=DEFAULT_TASK_CONFIG)
    a = p.parse_args()
    output = a.output or a.run / "contact_assessment.json"
    if output.resolve().parent == a.run.resolve() and output.name in PROTECTED_OUTPUTS:
        p.error("Assessment output must be separate from recorded execution data")
    manifest = load_task_manifest(a.task_config)
    components = load_task_components(manifest)
    arrays = load_trace_arrays(a.run)
    trace = components.artifact_layout.decode_task_trace(arrays, "generation")
    assessment = components.evaluator.assess_task_trajectory(
        trace, dict(manifest.acceptance_config)
    )
    result = dict(components.artifact_layout.encode_task_assessment(assessment))
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(dict(
        output=str(output),
        assessment_criterion=result["assessment_criterion"],
        assessment_profile=result["assessment_profile"],
        thresholds=result["thresholds"],
        contact_following=result["passed"],
        subtask_closed=result["subtask_closed"],
        accepted_interval=result["accepted_interval"]), indent=2))
    return 0 if result["passed"] and result["subtask_closed"] else 1


if __name__ == "__main__":
    sys.exit(main())
