#!/usr/bin/env python3
"""在一个指定的、已复原的关抽屉场景里跑 WBCMimic 目标重放。

目标是源示范里关节位置指令的正运动学结果，绝不拿源观测位姿当目标。入口只做参数解析与
装配，执行顺序、求解与记录都在 ``wbog.pipelines.trajectory_generation``。本入口保存 N 个
动作与 N+1 个实际状态，含接触事件与可回放的序列化仿真状态。``COMPLETED`` 只表示所有目标
都执行完、记录已落盘，不含质量结论。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from scripts.pipeline import _setup
from wbog.config.initialization_request import load_initialization_request
from wbog.config.project_paths import RUN_SOURCE_REPLAY
from wbog.config.seed_manifest import DEFAULT_SEED_EPISODE
from wbog.contracts.task_hooks import InitializationRequest
from wbog.pipelines.requests import GenerationRequest
from wbog.pipelines.runtime_factory import create_production_runtime
from wbog.pipelines.trajectory_generation import generate_augmented_trajectory


def main():
    """解析参数、装配请求并执行一次生成。

    输入:
      · 命令行参数，沿用旧入口名称与默认值。
    输出:
      · 返回进程退出码：``COMPLETED`` 为 0，其余为 1。
    失败行为:
      · 参数非法时由 argparse 退出；执行异常由流程记录到摘要并返回 1。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RUN_SOURCE_REPLAY)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=4451)
    parser.add_argument("--end-frame", type=int, default=4919)
    parser.add_argument("--slack-weight-cap", type=float, default=1000.0)
    parser.add_argument("--waypoint-position-tolerance", type=float, default=0.010,
                        help="Actual EEF position error allowed before advancing, in metres")
    parser.add_argument("--translation", type=float, nargs=3, default=None,
                        help="旧入口的世界平移，单位 m；与 --initialization-request 互斥")
    parser.add_argument("--initialization-request", type=Path, default=None,
                        help="初始化请求 JSON；缺省时沿用任务清单里的策略")
    parser.add_argument("--task-config", type=Path, default=None,
                        help="任务清单路径；缺省时用种子清单里的配置")
    parser.add_argument("--episode", type=int, default=None,
                        help="源 episode 编号；缺省时从源摘要读取")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--no-frames", action="store_true", help="不写进度图")
    parser.add_argument("--geometry-snapshot-out", type=Path, default=None,
                        help="在任务基线处导出 rank CLI 可直接消费的几何快照 JSON")
    parser.add_argument("--geometry-exclude-paths", type=Path, default=None,
                        help="刚体路径列表 JSON，导出快照时排除（如场景支撑面）")
    args = parser.parse_args()

    if not np.isfinite(args.waypoint_position_tolerance) or args.waypoint_position_tolerance <= 0:
        parser.error("waypoint-position-tolerance must be finite and positive")
    if args.translation is not None and args.initialization_request is not None:
        parser.error("--translation 与 --initialization-request 不能同时给出")
    args.out.mkdir(parents=True, exist_ok=True)

    seed, _source_config, source_summary = _setup.load_source_seed(
        args.source, args.episode or DEFAULT_SEED_EPISODE
    )
    segment = _setup.segment_from_source(source_summary, args.start_frame, args.end_frame)
    task, components = _setup.load_task_components(seed, args.task_config)
    parameters = dict(task.initialization.parameters or {})
    if args.initialization_request is not None:
        request_payload = load_initialization_request(args.initialization_request)
        initialization_request = InitializationRequest(
            strategy_id=request_payload.strategy_id,
            parameters=dict(request_payload.parameters),
            random_seed=request_payload.random_seed,
        )
    else:
        parameters["translation_world_m"] = [
            float(value) for value in (args.translation or [0.0, 0.0, 0.0])
        ]
        initialization_request = InitializationRequest(
            strategy_id=task.initialization.strategy_id,
            parameters=parameters,
            random_seed=None,
        )
    excluded = ()
    if args.geometry_exclude_paths is not None:
        excluded_payload = json.loads(args.geometry_exclude_paths.read_text(encoding="utf-8"))
        if not isinstance(excluded_payload, list) or not all(
            isinstance(item, str) for item in excluded_payload
        ):
            parser.error("--geometry-exclude-paths 必须是字符串列表 JSON")
        excluded = tuple(excluded_payload)
    request = GenerationRequest(
        seed=seed,
        task=task,
        source_run_directory=str(args.source),
        segment=segment,
        initialization_request=initialization_request,
        output_directory=str(args.out),
        environment_config=_setup.environment_config(seed, args.resolution),
        components=components,
        waypoint_config={
            "slack_weight_cap": float(args.slack_weight_cap),
            "waypoint_position_tolerance": float(args.waypoint_position_tolerance),
        },
        save_frames=not args.no_frames,
        geometry_snapshot_out=(str(args.geometry_snapshot_out)
                               if args.geometry_snapshot_out is not None else None),
        geometry_exclude_paths=excluded,
    )
    result = generate_augmented_trajectory(request, create_production_runtime)
    summary = json.loads((args.out / "summary.json").read_text())
    print("GEN_FINISH", json.dumps(summary), flush=True)
    return 0 if result.status == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
