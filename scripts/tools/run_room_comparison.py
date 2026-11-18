"""房间级等预算对照 runner：按采样/排序两套请求顺序驱动正式 worker。

默认只预览命令（--dry-run 是默认行为），加 --execute 才真正启动仿真。
每个候选串行执行 生成 → 独立回放 → 两份离线接触评估 → 综合验收，
直接调用 ``python -m scripts.pipeline.*`` 与 ``scripts.eval.*`` 正式模块入口，
不经旧启动器；每次生成都用同一个 --source 快照恢复，从同一基线开始，
候选位姿与种子已在请求里固定，唯一差别是尝试顺序。

每臂可用 --prefix-budget 限制尝试的候选数（如各 8 / 各 32）；全跑两臂的最终成功
总数不能检验排序是否改善，必须比较相同预算下的前缀。所有子进程前台执行并带 timeout。
进度实时写入 <run-root>/run_status.jsonl；单个候选失败不掩盖其他样本结果。
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

STAGES = ("generate", "replay", "assess_generation", "assess_replay", "finalize")
WORKER_GENERATE = "scripts.pipeline.generate_trajectory"
WORKER_REPLAY = "scripts.pipeline.replay_trajectory"
EVAL_ASSESS = "scripts.eval.assess_contact"
EVAL_FINALIZE = "scripts.eval.finalize_acceptance"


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


def candidate_summary(path: Path) -> dict[str, Any]:
    """读取排序摘要，容忍旧版只含 ranked_report 的布局。

    输入:
      · path: summary.json 或等价摘要路径。
    输出:
      · 含 sampled_order 与 ranked_order 的字典。
    失败行为:
      · 缺键时抛 KeyError。
    """
    data = load_json(path)
    if "sampled_order" not in data or "ranked_order" not in data:
        raise KeyError(f"排序摘要缺少顺序字段: {path}")
    return data


def ordered_requests(request_dir: Path, order: list[str]) -> list[Path]:
    """按给定候选顺序解析请求文件路径。

    输入:
      · request_dir: 请求文件所在目录。
      · order: 候选 ID 顺序。
    输出:
      · 请求文件路径列表；缺文件时抛 FileNotFoundError。
    失败行为:
      · 任一候选请求文件缺失时抛 FileNotFoundError，列出全部缺失项。
    """
    paths = [request_dir / f"{candidate_id}.json" for candidate_id in order]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少请求文件: " + ", ".join(missing))
    return paths


def build_stage_commands(
    python: str,
    source: Path,
    task_config: Path,
    request: Path,
    gen_dir: Path,
    replay_dir: Path,
    timeout_s: int,
) -> dict[str, list[str]]:
    """构造一个候选的全部阶段命令。

    输入:
      · python: Python 解释器路径。
      · source: 所有候选共用的源快照。
      · task_config: 任务清单路径。
      · request: 本候选的初始化请求。
      · gen_dir: 生成产物目录。
      · replay_dir: 独立回放产物目录。
      · timeout_s: 生成与回放的子进程超时上限，单位秒。
    输出:
      · 阶段名到命令参数列表的映射。
    失败行为:
      · 无。
    """
    prefixed = lambda module, tail: [
        "timeout", str(timeout_s), python, "-u", "-m", module, *tail,
    ]
    return {
        "generate": prefixed(WORKER_GENERATE, [
            "--out", str(gen_dir), "--source", str(source),
            "--initialization-request", str(request), "--task-config", str(task_config),
        ]),
        "replay": prefixed(WORKER_REPLAY, [
            "--input", str(gen_dir), "--out", str(replay_dir),
            "--task-config", str(task_config),
        ]),
        "assess_generation": [python, "-m", EVAL_ASSESS, str(gen_dir),
                              "--task-config", str(task_config)],
        "assess_replay": [python, "-m", EVAL_ASSESS, str(replay_dir),
                          "--task-config", str(task_config)],
        "finalize": [python, "-m", EVAL_FINALIZE, "--generation", str(gen_dir),
                     "--replay", str(replay_dir), "--task-config", str(task_config)],
    }


def default_stage_runner(command: list[str]) -> tuple[int, float]:
    """前台执行一个阶段命令并返回退出码与耗时。

    输入:
      · command: 命令参数列表。
    输出:
      · 返回 (退出码, 墙钟秒数)。
    失败行为:
      · 命令不存在时返回 (127, 0)，不向上抛出，便于汇总其他样本。
    """
    started = time.monotonic()
    try:
        result = subprocess.run(command, check=False)
        return result.returncode, time.monotonic() - started
    except OSError:
        return 127, time.monotonic() - started


def _initialization_outcome(gen_dir: Path) -> tuple[bool, bool]:
    """检查生成目录的初始化结果。

    输入:
      · gen_dir: 生成产物目录。
    输出:
      · 返回 (是否有初始化裁决, 裁决是否有效)。
    失败行为:
      · 无；缺文件按无裁决处理。
    """
    path = gen_dir / "initialization.json"
    if not path.is_file():
        return False, False
    data = load_json(path)
    return True, bool(data.get("valid"))


def _generation_completed(gen_dir: Path) -> bool:
    """检查生成摘要是否为 COMPLETED。

    输入:
      · gen_dir: 生成产物目录。
    输出:
      · 是否完成。
    失败行为:
      · 无；缺文件按未完成处理。
    """
    path = gen_dir / "summary.json"
    if not path.is_file():
        return False
    return load_json(path).get("status") == "COMPLETED"


def _replay_completed(replay_dir: Path) -> bool:
    """检查独立回放摘要是否为 COMPLETED。

    输入:
      · replay_dir: 回放产物目录。
    输出:
      · 是否完成。
    失败行为:
      · 无；缺文件按未完成处理。
    """
    path = replay_dir / "summary.json"
    if not path.is_file():
        return False
    return load_json(path).get("status") == "COMPLETED"


def run_candidate(
    label: str,
    attempt: int,
    request: Path,
    commands: dict[str, list[str]],
    gen_dir: Path,
    replay_dir: Path,
    dry_run: bool,
    stage_runner: Callable[[list[str]], tuple[int, float]],
    progress: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    """执行或预览一个候选的完整链，单阶段失败不中断其他样本。

    输入:
      · label: 顺序标签。
      · attempt: 尝试序号。
      · request: 请求文件路径。
      · commands: 阶段命令映射。
      · gen_dir、replay_dir: 产物目录。
      · dry_run: 为真时只构造命令不执行。
      · stage_runner: ``(command) -> (exit_code, elapsed)`` 的可注入执行器。
      · progress: 进度记录回调。
    输出:
      · 候选记录，含每阶段退出码与耗时、初始化/生成/回放状态。
    失败行为:
      · 阶段执行异常被捕获计入 failed，不向上抛出。
    """
    record: dict[str, Any] = {
        "order": label,
        "attempt": attempt,
        "candidate_id": request.stem,
        "request": str(request),
        "generation_dir": str(gen_dir),
        "replay_dir": str(replay_dir),
        "stages": {},
    }

    def emit(stage: str, status: str, exit_code: int | None, elapsed: float | None) -> None:
        """记录一条阶段进度。

        输入:
          · stage、status、exit_code、elapsed: 阶段状态字段。
        输出:
          · 无。
        失败行为:
          · 无。
        """
        progress({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "order": label,
                  "candidate_id": request.stem, "stage": stage, "status": status,
                  "exit_code": exit_code, "elapsed_s": elapsed})
        record["stages"][stage] = {
            "status": status, "exit_code": exit_code,
            "elapsed_s": round(elapsed, 3) if elapsed is not None else None,
            "command": shlex.join(commands[stage]),
        }

    if dry_run:
        for stage in STAGES:
            emit(stage, "preview", None, None)
        record["initialization_adjudicated"] = False
        record["initialization_valid"] = None
        record["generation_completed"] = False
        record["replay_completed"] = False
        return record

    gen_dir.mkdir(parents=True, exist_ok=True)
    for stage in STAGES:
        if stage in ("replay", "assess_replay", "finalize"):
            adjudicated, valid = _initialization_outcome(gen_dir)
            if not adjudicated:
                emit(stage, "skipped_no_initialization", None, None)
                continue
            if not valid:
                emit(stage, "skipped_initialization_rejected", None, None)
                continue
        if stage == "finalize" and not _replay_completed(replay_dir):
            emit(stage, "skipped_no_replay", None, None)
            continue
        if stage in ("assess_generation", "assess_replay", "finalize") and stage != "finalize":
            target = gen_dir if stage == "assess_generation" else replay_dir
            summary_path = target / "summary.json"
            if not summary_path.is_file():
                emit(stage, "skipped_no_run", None, None)
                continue
        try:
            code, elapsed = stage_runner(commands[stage])
            emit(stage, "completed" if code == 0 else "failed", code, elapsed)
        except Exception as exc:  # 单样本异常不影响其他候选
            emit(stage, "failed", -1, None)
            record["stages"][stage]["error"] = repr(exc)

    adjudicated, valid = _initialization_outcome(gen_dir)
    record["initialization_adjudicated"] = adjudicated
    record["initialization_valid"] = valid if adjudicated else None
    record["generation_completed"] = _generation_completed(gen_dir)
    record["replay_completed"] = _replay_completed(replay_dir)
    return record


def main() -> None:
    """命令行入口：读排序摘要与两套请求目录，预览或执行等预算对照。

    输入:
      · 由 argparse 提供；--execute 才真正启动仿真，否则只预览。
    输出:
      · 写 run_manifest.json 与 run_status.jsonl；stdout 打印预算与进度摘要。
    失败行为:
      · 请求文件缺失、排序摘要缺字段或 run_root 非空时报错退出。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank-report", type=Path, required=True,
                        help="rank_room_candidates.py 产出的 summary.json")
    parser.add_argument("--source", type=Path, required=True, help="所有候选共用的源快照")
    parser.add_argument("--task-config", type=Path, required=True, help="任务清单路径")
    parser.add_argument("--sampled-requests", type=Path, required=True)
    parser.add_argument("--ranked-requests", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--prefix-budget", type=int, default=None,
                        help="每臂只跑前 N 个候选；不填则跑满整池")
    parser.add_argument("--worker-timeout", type=int, default=1800, help="生成/回放子进程超时秒数")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--execute", action="store_true",
                        help="真正启动仿真；缺省只预览命令，不触碰 GPU")
    args = parser.parse_args()

    if args.prefix_budget is not None and args.prefix_budget < 1:
        parser.error("--prefix-budget must be >= 1")
    if args.worker_timeout < 1:
        parser.error("--worker-timeout must be >= 1")

    summary = candidate_summary(args.rank_report)
    sampled_order = summary["sampled_order"]
    ranked_order = summary["ranked_order"]
    budget = args.prefix_budget if args.prefix_budget is not None else len(sampled_order)

    if args.execute and args.run_root.exists() and any(args.run_root.iterdir()):
        parser.error(f"run-root 非空，拒绝复用或覆盖: {args.run_root}")
    args.run_root.mkdir(parents=True, exist_ok=True)
    status_path = args.run_root / "run_status.jsonl"
    status_path.touch()

    def progress(entry: dict[str, Any]) -> None:
        """把一条阶段进度追加到状态文件。

        输入:
          · entry: 进度字典。
        输出:
          · 无。
        失败行为:
          · 无。
        """
        with status_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    records: list[dict[str, Any]] = []
    arms: dict[str, dict[str, Any]] = {}
    for label, order, request_dir in (
        ("sampled", sampled_order, args.sampled_requests),
        ("ranked", ranked_order, args.ranked_requests),
    ):
        selected = order[:budget]
        request_paths = ordered_requests(request_dir, selected)
        arm = {
            "full_order": order,
            "selected_order": selected,
            "excluded_by_budget": order[budget:],
            "prefix_budget": budget,
            "runs": [],
        }
        arms[label] = arm
        for attempt, request in enumerate(request_paths):
            gen_dir = args.run_root / label / request.stem / "generation"
            replay_dir = args.run_root / label / request.stem / "replay"
            commands = build_stage_commands(
                args.python, args.source, args.task_config, request,
                gen_dir, replay_dir, args.worker_timeout,
            )
            try:
                record = run_candidate(
                    label, attempt, request, commands, gen_dir, replay_dir,
                    not args.execute, default_stage_runner, progress,
                )
            except Exception as exc:  # 单个候选的准备失败不影响其他候选
                # 记录失败候选并继续下一候选，不中断整臂。
                record = {
                    "arm": label, "attempt": attempt, "candidate_id": request.stem,
                    "stages": {stage: {"status": "failed", "exit_code": -1,
                                        "elapsed_s": None, "error": repr(exc)}
                                for stage in STAGES},
                    "initialization_adjudicated": False,
                    "initialization_valid": None,
                    "generation_completed": False,
                    "replay_completed": False,
                }
                progress({"arm": label, "candidate_id": request.stem,
                          "stage": "prepare", "status": "failed", "error": repr(exc)})
            arm["runs"].append(record)
            records.append(record)
            print(f"[{label} {attempt + 1}/{len(request_paths)}] "
                  f"{request.stem}: " + ", ".join(
                      f"{stage}={info['status']}" for stage, info in record["stages"].items()
                  ), flush=True)

    manifest = {
        "run_root": str(args.run_root),
        "source": str(args.source),
        "task_config": str(args.task_config),
        "dry_run": not args.execute,
        "prefix_budget": budget,
        "candidate_pool_sha256": summary.get("candidate_pool_sha256"),
        "poses_by_id": summary.get("poses_by_id", {}),
        "arms": arms,
        "run_count": len(records),
    }
    (args.run_root / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("mode:", "PREVIEW (no GPU)" if not args.execute else "EXECUTE")
    print("manifest:", args.run_root / "run_manifest.json")
    print("progress:", status_path)


if __name__ == "__main__":
    main()
