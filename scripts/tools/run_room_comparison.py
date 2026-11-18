"""房间级等预算对照 runner：按采样/排序两套请求顺序驱动生成阶段。

本脚本只构造并可选执行 launch_generation 子进程命令；默认 --dry-run 只打印命令，
不启动仿真。每次调用都用同一个 --source 源快照恢复，因此每候选从同一基线开始，
候选位姿与种子已固定，唯一差别是尝试顺序。真实仿真、GPU 时段与验收由调用方负责。
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any


def load_json(path: Path) -> Any:
    """读取 JSON 文件。

    输入:
      · path: 文件路径。
    输出:
      · 解析后的对象。
    失败行为:
      · 文件缺失或非法时由 json.load 抛出 OSError／JSONDecodeError。
    """
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def ordered_requests(request_dir: Path, order: list[str]) -> list[Path]:
    """按给定候选顺序解析请求文件路径。

    输入:
      · request_dir: 请求文件所在目录。
      · order: 候选 ID 顺序。
    输出:
      · 请求文件路径列表；缺文件时抛 FileNotFoundError。
    失败行为:
      · 任一候选请求文件缺失时抛 FileNotFoundError。
    """
    paths = [request_dir / f"{candidate_id}.json" for candidate_id in order]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少请求文件: " + ", ".join(missing))
    return paths


def build_command(
    python: str,
    launcher: Path,
    source: Path,
    task_config: Path | None,
    request: Path,
    out: Path,
    extra: list[str],
) -> list[str]:
    """构造一次生成的 launch_generation 命令。

    输入:
      · python: Python 解释器路径。
      · launcher: launch_generation.py 路径。
      · source: 源快照路径，所有候选共用。
      · task_config: 任务配置路径，可空。
      · request: 本候选的初始化请求路径。
      · out: 本候选产物目录。
      · extra: 追加到命令末尾的额外参数。
    输出:
      · 命令参数列表。
    失败行为:
      · 无。
    """
    command = [
        python, str(launcher), "--name", out.name, "--source", str(source),
        "--initialization-request", str(request), "--out", str(out), *extra,
    ]
    if task_config is not None:
        command.extend(["--task-config", str(task_config)])
    return command


def run_order(label: str, requests: list[Path], command_for, dry_run: bool) -> list[dict[str, Any]]:
    """按顺序执行或打印一个顺序下的所有候选。

    输入:
      · label: 顺序标签，用于产物目录命名。
      · requests: 请求文件路径列表。
      · command_for: ``(request) -> (command, out_path)`` 的回调。
      · dry_run: 为真时只构造命令不启动仿真。
    输出:
      · 每候选的记录：候选 ID、命令、退出码（dry-run 时为 None）。
    失败行为:
      · 执行模式下子进程失败不中断，记录其退出码，供汇总脚本统计。
    """
    records: list[dict[str, Any]] = []
    for index, request in enumerate(requests):
        command, out_path = command_for(request)
        exit_code: int | None = None
        if not dry_run:
            result = subprocess.run(command, check=False)
            exit_code = result.returncode
        records.append({
            "order": label,
            "attempt": index,
            "candidate_id": request.stem,
            "request": str(request),
            "out": str(out_path),
            "command": shlex.join(command),
            "exit_code": exit_code,
        })
    return records


def main() -> None:
    """命令行入口：读排序报告与两套请求目录，执行或打印等预算对照。

    输入:
      · 由 argparse 提供；关键参数为 --rank-report、--source、--run-root。
    输出:
      · 写 run_manifest.json；dry-run 时 stdout 打印全部命令。
    失败行为:
      · 请求文件缺失时抛 FileNotFoundError。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank-report", type=Path, required=True,
                        help="rank_room_candidates.py 产出的 ranked_report.json 或 summary.json")
    parser.add_argument("--source", type=Path, required=True, help="所有候选共用的源快照")
    parser.add_argument("--sampled-requests", type=Path, required=True)
    parser.add_argument("--ranked-requests", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--task-config", type=Path, default=None)
    parser.add_argument("--launcher", type=Path,
                        default=Path("scripts/tools/launch_generation.py"))
    parser.add_argument("--python", default="python")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不启动仿真")
    parser.add_argument("--extra", nargs="*", default=[], help="追加到 launch_generation 的参数")
    args = parser.parse_args()

    summary = load_json(args.rank_report)
    sampled_order = summary["sampled_order"]
    ranked_order = summary["ranked_order"]
    args.run_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for label, order, request_dir in (
        ("sampled", sampled_order, args.sampled_requests),
        ("ranked", ranked_order, args.ranked_requests),
    ):
        request_paths = ordered_requests(request_dir, order)
        run_dir = args.run_root / label

        def command_for(request: Path, run_dir: Path = run_dir):
            """为单个候选构造命令与产物目录。

            输入:
              · request: 候选请求路径。
              · run_dir: 本顺序的产物根目录。
            输出:
              · 返回 (命令列表, 产物路径)。
            失败行为:
              · 无。
            """
            out = run_dir / request.stem
            command = build_command(
                args.python, args.launcher, args.source, args.task_config,
                request, out, args.extra,
            )
            return command, out

        records.extend(run_order(label, request_paths, command_for, args.dry_run))

    manifest = args.run_root / "run_manifest.json"
    manifest.write_text(json.dumps({
        "source": str(args.source),
        "dry_run": args.dry_run,
        "equal_budget": len(sampled_order) == len(ranked_order),
        "sampled_order": sampled_order,
        "ranked_order": ranked_order,
        "runs": records,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("manifest:", manifest)
    if args.dry_run:
        for record in records:
            print(record["command"])


if __name__ == "__main__":
    main()
