"""最终验收入口：把生成、结构检查、任务结论与独立回放合成一个总判定。

用法：

    python -m scripts.eval.finalize_acceptance \
        --generation outputs/runs/<生成运行> --replay outputs/runs/<回放运行>

结果写进生成目录的 ``acceptance.json``；退出码 0 表示总体 PASS，1 表示 FAIL。
判定细则在 ``wbog.evaluation.run_acceptance``。这一步会重算并覆写两边的
``contact_assessment.json``，因此会在结构与接触检查之后运行。
"""
import argparse
import json
import sys
from pathlib import Path

from wbog.config.task_manifest import load_task_manifest
from wbog.evaluation.run_acceptance import finalize_run_acceptance
from wbog.tasks.task_registry import load_task_components

DEFAULT_TASK_CONFIG = Path("configs/tasks/close_drawer_r05.yaml")


def main():
    """解析参数、跑综合验收并打印结果。

    输入:
      · 无外部输入；参数来自命令行。
    输出:
      · 打印验收字典，返回 0 表示 PASS、1 表示 FAIL。
    失败行为:
      · 配置或产物缺失时由底层抛错，进程以非零码退出。
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generation", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--task-config", type=Path, default=DEFAULT_TASK_CONFIG)
    a = p.parse_args()
    manifest = load_task_manifest(a.task_config)
    components = load_task_components(manifest)
    policy = {
        "acceptance_config": dict(manifest.acceptance_config),
        "replay_config": dict(manifest.replay_config),
        "tracking_limits": dict(manifest.replay_config),
        "subtask": manifest.task_parameters.get("subtask"),
    }
    result = finalize_run_acceptance(
        a.generation, a.replay, components.evaluator, components.artifact_layout, policy
    )
    print(json.dumps(result, indent=2))
    return 0 if result["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
