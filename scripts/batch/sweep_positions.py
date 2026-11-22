#!/usr/bin/env python3
"""位置扫描入口：解析参数、按顺序驱动 ``wbog.flows.batch.position_sweep`` 的状态机。

``--rebuild`` 只重读磁盘上已有的文件，不启动任何阶段、不重写任何运行目录，
用于在整理或迁移之后核对保留结果仍然自洽。``--retained-seed`` 必须与它搭配，
单独给出时在写任何文件之前就拒绝，避免把新实验误写到保留区。

退出码：全部点正常判定为 0；遇到基础设施故障或拒绝复用未核实的运行时为 1，
并把该结论写进批次的 ``exit_code``，不静默当成位置结果。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from wbog.flows.batch.position_sweep import (
    INFRASTRUCTURE_PREFIX,
    load_json,
    rebuild_rows,
    rel,
    scan_one,
    write_outputs,
)
from wbog.data.config.project_paths import RUNS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--sweep-root", type=Path, default=None)
    ap.add_argument("--runs-root", type=Path, default=None,
                    help="override outputs/runs (isolated tests only)")
    ap.add_argument("--only", nargs="*", default=None, help="limit to these tags")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, touch nothing")
    ap.add_argument("--rebuild", action="store_true",
                    help="re-read existing files only; start no stage and rewrite no run")
    ap.add_argument("--retained-seed", default=None,
                    help="read the promoted layout outputs/retained/<seed>/<tag>/...")
    ap.add_argument("--outputs-root", type=Path, default=None)
    args = ap.parse_args()
    if args.retained_seed and not args.rebuild:
        ap.error("--retained-seed requires --rebuild; new experiments use outputs/runs")

    cfg = load_json(args.config)
    if not cfg or "points" not in cfg:
        sys.exit(f"Invalid config: {args.config}")
    sweep_root = args.sweep_root or (RUNS / cfg["sweep_id"])
    runs_root = args.runs_root or RUNS
    points = sorted(cfg["points"], key=lambda p: p["order"])
    if args.only:
        points = [p for p in points if p["tag"] in set(args.only)]

    if args.dry_run:
        for p in points:
            print(p["order"], p["tag"], p["translation"], p["condition"])
        return 0

    sweep_root.mkdir(parents=True, exist_ok=True)
    (sweep_root / "config_snapshot.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    log_path = sweep_root / "batch.log"
    started = time.strftime("%Y-%m-%dT%H:%M:%S")

    if args.rebuild:
        rows = rebuild_rows(cfg, runs_root, sweep_root,
                            retained_seed=args.retained_seed,
                            outputs_root=args.outputs_root)
        counts = write_outputs(sweep_root, cfg, rows, started, log_path, rebuild=True)
        print(json.dumps({"mode": "rebuild", "counts": counts,
                          "sweep_root": rel(sweep_root)}, indent=2), flush=True)
        return 0

    (sweep_root / "batch.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    deadline = time.monotonic() + cfg["timeouts"]["batch_s"]

    rows, by_order = [], {}
    batch_failure = ""
    for point in points:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n=== point {point['order']} {point['tag']} {point['translation']}\n")
        row = scan_one(point, cfg, runs_root, log_path, deadline, by_order, sweep_root,
                       retained_seed=args.retained_seed, outputs_root=args.outputs_root)
        rows.append(row)
        by_order[point["order"]] = row
        # 遇到基础设施故障或拒绝复用已有运行时立即停：两者都不能被当成位置结论。
        if row["outcome"].startswith(INFRASTRUCTURE_PREFIX) or \
                row["outcome"] in ("REFUSED_INCOMPLETE", "REFUSED_UNVERIFIED", "BATCH_TIMEOUT"):
            batch_failure = row["outcome"]
            break
        write_outputs(sweep_root, cfg, rows, started, log_path)

    counts = write_outputs(sweep_root, cfg, rows, started, log_path)
    (sweep_root / "exit_code").write_text(("1" if batch_failure else "0") + "\n", encoding="utf-8")
    print(json.dumps({"counts": counts, "batch_failure": batch_failure,
                      "sweep_root": rel(sweep_root)}, indent=2), flush=True)
    return 1 if batch_failure else 0


if __name__ == "__main__":
    sys.exit(main())
