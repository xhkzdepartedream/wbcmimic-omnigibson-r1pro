#!/usr/bin/env python3
"""独立复原保存的初始仿真状态，再把这串动作重放一遍。

不用 QP、不用源示范，也不在每一步之间重置状态。回放结束后抽 5 个时间点，连同终点一起
比较底盘位姿、关节角与抽屉关节相对保存轨迹的误差；环境配置直接复用生成运行写出的
``config.json``，只追加一台斜侧相机用于出视频。
"""
import argparse
import json
import sys
from pathlib import Path

from scripts.pipeline import _setup
from wbog.data.config.seed_manifest import load_seed_manifest
from wbog.flows.pipelines.action_replay import replay_saved_environment_actions
from wbog.flows.pipelines.requests import ActionReplayRequest
from wbog.flows.pipelines.runtime_factory import create_production_runtime
from wbog.data.storage.json_files import read_json


def main():
    """解析参数、装配请求并执行一次独立动作回放。

    输入: 命令行参数：``--input``、``--out``、``--task-config``、``--frame-stride``、 ``--video-width``、``--video-height``。
    输出: 返回进程退出码：``COMPLETED`` 为 0，其余为 1。
    失败行为:
      · 参数非法时由 argparse 退出；执行异常由流程记录到摘要并返回 1。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frame-stride", type=int, default=1,
                        help="Save one real image every N control steps (30/N fps)")
    parser.add_argument("--video-width", type=int, default=1024)
    parser.add_argument("--video-height", type=int, default=768)
    parser.add_argument("--task-config", type=Path, default=None,
                        help="任务清单路径；缺省时沿用种子清单里的配置")
    args = parser.parse_args()
    if args.frame_stride < 1 or min(args.video_width, args.video_height) < 16:
        parser.error("Frame stride must be positive and image dimensions at least 16")
    args.out.mkdir(parents=True, exist_ok=True)

    context = read_json(str(args.input / "run_context.json"))
    seed_id = str(context.get("seed_id") or "")
    episode = int("".join(ch for ch in seed_id if ch.isdigit()) or 543)
    seed = load_seed_manifest(episode)
    task, components = _setup.load_task_components(seed, args.task_config)
    environment_config = read_json(str(args.input / "config.json"))
    request = ActionReplayRequest(
        seed=seed,
        task=task,
        generation_directory=str(args.input),
        output_directory=str(args.out),
        environment_config=environment_config,
        components=components,
        frame_stride=int(args.frame_stride),
        video_width=int(args.video_width),
        video_height=int(args.video_height),
    )
    result = replay_saved_environment_actions(request, create_production_runtime)
    summary = json.loads((args.out / "summary.json").read_text())
    print("REPLAY_FINISH", json.dumps(summary), flush=True)
    return 0 if result.status == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
