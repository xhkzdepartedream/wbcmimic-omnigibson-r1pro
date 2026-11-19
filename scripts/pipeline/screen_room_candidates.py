#!/usr/bin/env python3
"""房间级候选单会话批筛的薄 CLI：只装配请求、调用编排并返回退出码。

输入是一批明确的初态请求（显式种子或请求目录），执行顺序、快照回载、正式初态
检查和证据落盘全部在 ``wbog.pipelines.room_candidate_screening``。本入口不创建
仿真、不解释任务专有字段，也不判定候选质量。
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import sys
from pathlib import Path

from scripts.pipeline import _setup
from wbog.config.initialization_request import load_initialization_request
from wbog.config.project_paths import RUN_SOURCE_REPLAY
from wbog.config.seed_manifest import DEFAULT_SEED_EPISODE
from wbog.contracts.task_hooks import InitializationRequest
from wbog.pipelines.room_candidate_screening import ScreeningCandidate, RoomScreeningRequest, screen_room_candidates


def _candidates_from_seeds(seeds, strategy):
    """按种子列表构造初态请求。

    输入:
      · seeds: 非负整数种子序列，顺序即筛查顺序。
      · strategy: 初始化策略标识；None 时由任务清单给出。
    输出:
      · 返回 ``ScreeningCandidate`` 元组。
    失败行为:
      · 种子为负时抛 ``ValueError``。
    """
    candidates = []
    for seed in seeds:
        if int(seed) < 0:
            raise ValueError("随机种子不能为负")
        candidates.append(ScreeningCandidate(
            candidate_id=str(int(seed)),
            request=InitializationRequest(
                strategy_id=strategy, parameters={}, random_seed=int(seed)
            ),
        ))
    return tuple(candidates)


def _candidates_from_directory(directory, strategy):
    """读取目录内所有初始化请求 JSON，按文件名排序。

    输入:
      · directory: 请求目录。
      · strategy: 初始化策略覆盖值；None 时保留每个请求文件里的策略。
    输出:
      · 返回 ``ScreeningCandidate`` 元组。
    失败行为:
      · 目录不存在、无 JSON 文件或请求非法时抛 ``OSError``/``ValueError``。
    """
    path = Path(directory)
    if not path.is_dir():
        raise ValueError(f"请求目录不存在: {directory}")
    files = sorted(path.glob("*.json"))
    if not files:
        raise ValueError(f"请求目录没有 JSON 文件: {directory}")
    candidates = []
    for file in files:
        request = load_initialization_request(file)
        if strategy is not None:
                        request = replace(request, strategy_id=strategy)
        candidates.append(ScreeningCandidate(
            candidate_id=file.stem, request=request
        ))
    return tuple(candidates)


def main(argv=None):
    """解析参数、装配批筛请求并打印汇总。

    输入:
      · argv: 可选参数序列；None 时从 ``sys.argv`` 读取。
    输出:
      · 返回退出码：全部候选完成判定为 0，其余为 1。
    失败行为:
      · 参数非法时由 argparse 退出；批次级异常由编排写入摘要并返回 1。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RUN_SOURCE_REPLAY)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task-config", type=Path, default=None)
    parser.add_argument("--start-frame", type=int, required=True)
    parser.add_argument("--end-frame", type=int, required=True)
    parser.add_argument("--episode", type=int, default=None)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--strategy", type=str, default=None,
                        help="覆盖请求的初始化策略；缺省时种子模式用任务清单策略")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="随机种子列表，顺序即筛查顺序")
    parser.add_argument("--initialization-requests", type=Path, default=None,
                        help="初始化请求目录，按 JSON 文件名排序")
    parser.add_argument("--tolerance", type=Path, default=None,
                        help="可选容差覆盖 JSON：source_base_m/source_joint_rad/baseline_drift")
    args = parser.parse_args(argv)

    if (args.seeds is None) == (args.initialization_requests is None):
        parser.error("--seeds 与 --initialization-requests 必须且只能选一个")
    if args.out.exists():
        parser.error(f"输出目录已存在: {args.out}")

    seed, _source_config, source_summary = _setup.load_source_seed(
        args.source, args.episode or DEFAULT_SEED_EPISODE
    )
    segment = _setup.segment_from_source(source_summary, args.start_frame, args.end_frame)
    task, components = _setup.load_task_components(seed, args.task_config)
    strategy = args.strategy or task.initialization.strategy_id
    if args.seeds is not None:
        candidates = _candidates_from_seeds(args.seeds, strategy)
    else:
        candidates = _candidates_from_directory(args.initialization_requests, args.strategy)
    if not candidates:
        parser.error("没有可筛查的候选")

    tolerance = {}
    if args.tolerance is not None:
        payload = json.loads(args.tolerance.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not all(
            isinstance(key, str) and isinstance(value, (int, float))
            for key, value in payload.items()
        ):
            parser.error("--tolerance 必须是数值字典 JSON")
        tolerance = {key: float(value) for key, value in payload.items()}

    request = RoomScreeningRequest(
        seed=seed,
        task=task,
        source_run_directory=str(args.source),
        segment=segment,
        candidates=candidates,
        output_directory=str(args.out),
        environment_config=_setup.environment_config(seed, args.resolution),
        components=components,
        tolerance=tolerance,
    )
    summary = screen_room_candidates(request)
    print("SCREEN_SUMMARY", json.dumps(summary, ensure_ascii=False, default=str), flush=True)
    return 0 if summary.get("status") == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
