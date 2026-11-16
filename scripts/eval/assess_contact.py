"""离线接触评估入口：读已保存的关抽屉轨迹，算接触跟随，不加载仿真。

用法：``python -m scripts.eval.assess_contact outputs/runs/<name>``。
读 ``trajectory.npz`` 与 ``summary.json``，只写 ``contact_assessment.json``（或用
``--output`` 另指一处）；原轨迹、原摘要与退出码都不动。
退出码 0 表示接触跟随与子任务闭合都通过，1 表示不通过。
这些数值判据是 R05 的工程筛查，不是它的任务定义。
"""
import argparse
import json
from pathlib import Path
import sys

from wbog.evaluation.acceptance import assess_run

# 这些文件是执行记录本身，评估结果不能写到同名文件上。
PROTECTED_OUTPUTS = {
    "summary.json", "exit_code", "trajectory.npz", "actual_trajectory.npz",
    "sim_states.npz", "scene_states.npz", "contact_events.json",
    "contact_metrics.json", "seed_targets.npz", "config.json", "wbc_config.json",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    output = a.output or a.run / "contact_assessment.json"
    if output.resolve().parent == a.run.resolve() and output.name in PROTECTED_OUTPUTS:
        p.error("Assessment output must be separate from recorded execution data")
    result = assess_run(a.run)
    output.write_text(json.dumps(result, indent=2))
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
