"""跨任务离线评估入口：按任务注册表分派给具体任务的评估器。

本入口只读磁盘上的运行目录，不启动仿真，也不含任何单任务参数或实体名；任务专属
评估参数写在 ``--`` 之后原样转发。退出码按任务判定结果给出：``passed=True`` 返回 0，
``passed=False`` 返回 1，参数或任务选择错误返回 2，便于批处理脚本直接串联。

用法示例::

    python -m scripts.eval.assess_run --list-tasks
    python -m scripts.eval.assess_run --task <task_id> <run_dir>
    python -m scripts.eval.assess_run --task <task_id> <run_dir> --out /tmp/assess.json
    python -m scripts.eval.assess_run --task <task_id> <run_dir> -- <任务专属参数...>
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from wbog.tasks.task_registry import (
    UnknownTaskCliError,
    registered_assess_tasks,
    task_assess_entry,
)


def build_parser() -> argparse.ArgumentParser:
    """构造离线评估入口的参数解析器。

    输出: 返回配置好注册表选项与输出选项的 ``ArgumentParser``。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    parser = argparse.ArgumentParser(
        description="跨任务离线评估入口（按任务注册表分派，任务参数走 -- 透传）")
    parser.add_argument("--list-tasks", action="store_true",
                        help="打印支持离线评估的已注册任务并退出")
    parser.add_argument("--task", default=None, help="任务标识；见 --list-tasks")
    parser.add_argument("run_dir", nargs="?", default=None, help="待评估运行目录")
    parser.add_argument("--out", default=None,
                        help="评估结果 JSON 路径；缺省由任务评估器决定")
    return parser


def _strip_separator(extra: Sequence[str]) -> list[str]:
    """去掉 ``parse_known_args`` 留在余参首位的字面 ``--``。

    算法与依据:
      · argparse 把首个 ``--`` 之后的参数全部当作位置参数，因此余参可能以 ``--`` 开头；
        原样拼给下游 ``parse_args`` 会让下游把后面的选项误判为位置参数并报错。
    输入: extra: ``parse_known_args`` 返回的余参序列。
    输出: 去掉首个 ``--`` 后的新列表，不修改输入。
    """
    forwarded = list(extra)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    return forwarded


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：分派离线评估、打印摘要并按判定结果给退出码。

    输入: argv: 参数列表；None 时读 ``sys.argv``。
    输出: ``passed`` 为真返回 0，为假返回 1。
    失败行为:
      · 缺 ``--task``/``run_dir`` 时由 argparse 以退出码 2 报错；
      · 任务未登记时打印已登记任务并返回 2。
    """
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.list_tasks:
        print("\n".join(registered_assess_tasks()))
        return 0
    if not args.task or args.run_dir is None:
        parser.error("需要 --task <task_id> 与 run_dir；用 --list-tasks 查看已注册任务")
    try:
        entry = task_assess_entry(args.task)
    except UnknownTaskCliError as exc:
        print(f"assess_run: {exc}", file=sys.stderr)
        return 2
    forwarded = _strip_separator(extra)
    if args.out is not None:
        forwarded += ["--out", str(args.out)]
    outcome = entry(args.run_dir, forwarded)
    summary = {
        "task": args.task,
        "run_dir": args.run_dir,
        "out": outcome.out_path,
        "passed": outcome.passed,
        "assessment": dict(outcome.payload),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if outcome.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
