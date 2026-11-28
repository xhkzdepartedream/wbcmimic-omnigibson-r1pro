#!/usr/bin/env python3
"""执行指定的源示范动作，并保留世界目标与接触状态。

只在 robotnet 上跑，入口是 ``scripts.tools.launch_source_replay``。这一步验证源示范能否被
复原，不是增广。截断的关抽屉前缀不等于完整任务成功。产物是 N 个动作与 N+1 个实际状态；
执行过程中不拿源观测把机器人瞬移过去。
"""
import argparse
import json
import sys
from pathlib import Path

from scripts.pipeline import _setup
from wbog.data.config.seed_manifest import load_seed_manifest
from wbog.flows.pipelines.requests import SourceReplayRequest
from wbog.flows.pipelines.runtime_factory import create_production_runtime
from wbog.flows.pipelines.source_replay import replay_source_demonstration


def main():
    """解析参数、装配请求并执行一次源回放。

    输入: 命令行参数：``--out``、``--episode``、``--steps``、``--snapshot-start``、``--resolution``。
    输出: 返回进程退出码：源前缀或整段跑完为 0，其余为 1。
    失败行为:
      · 参数非法时由 argparse 退出；执行异常由流程记录到摘要并返回 1。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episode", type=int, choices=[543, 577], default=543)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--snapshot-start", type=int, default=4400)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--no-frames", action="store_true", help="不写进度图")
    args = parser.parse_args()
    if args.steps <= 0 or args.snapshot_start < 1 or args.resolution <= 0:
        parser.error("steps and resolution must be positive; snapshot-start must be >= 1")
    args.out.mkdir(parents=True, exist_ok=True)

    seed = load_seed_manifest(args.episode)
    task, components = _setup.load_task_components(seed)
    from wbog.data.storage.behavior_r1pro_demonstrations import load_behavior_demonstration_arrays

    actions, _states = load_behavior_demonstration_arrays(seed)
    length = min(args.steps, len(actions))
    if length <= 0:
        raise ValueError("Invalid replay length")
    request = SourceReplayRequest(
        seed=seed,
        task=task,
        segment=(0, length),
        output_directory=str(args.out),
        environment_config=_setup.environment_config(seed, args.resolution),
        components=components,
        snapshot_start=int(args.snapshot_start),
        save_frames=not args.no_frames,
    )
    result = replay_source_demonstration(request, create_production_runtime)
    summary = json.loads((args.out / "summary.json").read_text())
    print("REPLAY_FINISH", json.dumps(summary), flush=True)
    return 0 if result.status == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
