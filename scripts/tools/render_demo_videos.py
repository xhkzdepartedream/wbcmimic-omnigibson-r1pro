"""极简审阅视频导出入口：从 ``sim_states.npz`` 管道直出清晰 MP4 与抽检拼图。

本工具专为「给人或 Agent 看演示视频」设计，与 VLA 训练数据导出解耦：
  · 默认即可产出清晰视频（左后上方 ``base``、640×480、``stride=3`` / 10 fps）；
  · 零写 HDF5、零全帧囤内存；推流完毕自动在输出目录生成首/中/尾抽检拼图 ``preview_grid.png``；
  · 自动从运行目录摘要发现 ``recording`` 与 ``task``，默认跳过已存在的非空 MP4。

常用命令：
  1. 导出整批左后上方视频：
     ``python -m scripts.tools.render_demo_videos <run_root> --out <mp4_dir>``
  2. 点名若干条，同会话同时出第三人称与头腕并排：
     ``python -m scripts.tools.render_demo_videos <run_root> --out <mp4_dir> \\``
     ``    --episodes rand_06,rand_07 --views base,head+right_wrist``
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from scripts.tools import rerender_export_dataset as engine

DEFAULT_DEMO_VIEWS = "base"
DEFAULT_DEMO_SIZE = "640x480"
DEFAULT_DEMO_STRIDE = 3
DEMO_PREVIEW_FILENAME = "preview_grid.png"
MAX_PREVIEW_EPISODES = 6


def build_parser() -> argparse.ArgumentParser:
    """构造极简审阅视频命令行解析器。"""
    parser = argparse.ArgumentParser(
        prog="render_demo_videos",
        description="从 sim_states.npz 快速导出 MP4 和首/中/尾拼图（默认 640x480, 10fps）。"
                    "默认自动加速，独立导出时可设 WBOG_FAST_L3=0 对照旧路径。")
    parser.add_argument("run_root", help="运行根目录；其下含 sim_states.npz 的子目录为候选轨迹")
    parser.add_argument("--out", required=True, help="输出目录（自动写 MP4、preview_grid.png、export_manifest.json）")
    parser.add_argument("--views", default=DEFAULT_DEMO_VIEWS,
                        help="逗号分隔每条输出视频；用 + 横向并排拼成一条 MP4（默认 base；如 base,head+right_wrist）")
    parser.add_argument("--episodes", default="",
                        help="逗号分隔精确点名轨迹；任一名字不存在立即报错")
    parser.add_argument("--only", default="",
                        help="逗号分隔筛选条件（可选 grasp/passed/visible；默认空输出全部）")
    parser.add_argument("--size", default=DEFAULT_DEMO_SIZE,
                        help="单视角分辨率 WxH（默认 640x480）")
    parser.add_argument("--stride", type=int, default=DEFAULT_DEMO_STRIDE,
                        help="每 stride 帧渲染一帧（默认 3，对应原速 10 fps）")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的 MP4；默认自动跳过已有非空 MP4")
    parser.add_argument("--recording", default="",
                        help="可选：仅当运行目录缺少摘要 JSON 时覆盖 L3 录制路径")
    parser.add_argument("--task", default="",
                        help="可选：仅当无法从摘要/录制自动识别时覆盖任务标识")
    parser.add_argument("--dry-run", action="store_true",
                        help="离线校验参数、自动发现录制/任务并输出计划与预计耗时，不导入仿真依赖")
    return parser


def parse_size(text: str) -> tuple[int, int]:
    """解析 ``WxH`` 分辨率串（如 ``640x480``）。"""
    raw = str(text or "").strip().lower()
    if "x" not in raw:
        raise ValueError(f"--size 需为 WxH 格式（如 640x480），收到 {text!r}")
    left, right = raw.split("x", 1)
    try:
        width, height = int(left.strip()), int(right.strip())
    except ValueError as error:
        raise ValueError(f"--size 宽高必须为整数，收到 {text!r}") from error
    if width <= 0 or height <= 0:
        raise ValueError(f"--size 宽高必须为正整数，收到 {text!r}")
    return width, height


def parse_video_streams(text: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """把 ``base,head+right_wrist`` 解析为输出流列表 ``[(后缀, (视角,...)), ...]``。

    输入: text: 逗号分隔各条输出 MP4，``+`` 连接同一条视频内的并排视角。
    输出: 去重保序的 ``(stream_suffix, tuple_of_views)`` 元组。
    失败行为: 空串、空视角项、流内重复视角或含未知视角时抛 ``ValueError``。
    """
    streams: list[tuple[str, tuple[str, ...]]] = []
    seen_suffixes: set[str] = set()
    all_views: list[str] = []
    for chunk in str(text or "").split(","):
        spec = chunk.strip()
        if not spec:
            continue
        parts = [item.strip() for item in spec.split("+")]
        if any(not item for item in parts):
            raise ValueError(f"--views 语法非法（存在空视角项）: {text!r}")
        if len(set(parts)) != len(parts):
            raise ValueError(f"单条并排视频中不能重复同一视角: {spec!r}")
        suffix = "_".join(parts)
        if suffix in seen_suffixes:
            continue
        seen_suffixes.add(suffix)
        streams.append((suffix, tuple(parts)))
        for view in parts:
            if view not in all_views:
                all_views.append(view)
    if not streams:
        raise ValueError("--views 至少需要一个视角")
    engine.split_follow_and_robot_views(all_views)
    return tuple(streams)


def unique_views_from_streams(streams: Sequence[tuple[str, tuple[str, ...]]]) -> tuple[str, ...]:
    """提取全部视频流所需的唯一基础视角元组（保序）。"""
    ordered: list[str] = []
    for _suffix, views in streams:
        for view in views:
            if view not in ordered:
                ordered.append(view)
    return tuple(ordered)


def expected_mp4_paths(
    out_dir: Path,
    tag: str,
    streams: Sequence[tuple[str, tuple[str, ...]]],
) -> list[Path]:
    """返回单条轨迹应产出的全部 MP4 路径。"""
    return [out_dir / f"{tag}_{suffix}.mp4" for suffix, _views in streams]


def discover_completed_video_tags(
    out_dir: Path,
    tags: Sequence[str],
    streams: Sequence[tuple[str, tuple[str, ...]]],
) -> set[str]:
    """找出输出目录里全部目标 MP4 均已存在且非空的轨迹标签。"""
    if not out_dir.is_dir():
        return set()
    done: set[str] = set()
    for tag in tags:
        paths = expected_mp4_paths(out_dir, tag, streams)
        if paths and all(path.is_file() and path.stat().st_size > 0 for path in paths):
            done.add(tag)
    return done


def save_preview_grid(
    samples: Sequence[tuple[str, Sequence[np.ndarray]]],
    out_png: Path,
) -> dict[str, Any]:
    """把各轨首/中/尾抽样帧拼成一张离线目视验真拼图（行=轨迹，列=首/中/尾）。"""
    if not samples:
        raise ValueError("没有可拼图的抽样帧")
    from PIL import Image

    rows = list(samples)[:MAX_PREVIEW_EPISODES]
    cols = max(len(frames) for _tag, frames in rows)
    first = next(frame for _tag, frames in rows for frame in frames)
    tile_h, tile_w = int(first.shape[0]), int(first.shape[1])
    canvas = np.zeros((tile_h * len(rows), tile_w * cols, 3), dtype=np.uint8)
    for row_idx, (_tag, frames) in enumerate(rows):
        for col_idx, frame in enumerate(frames):
            tile = np.asarray(frame, dtype=np.uint8)
            if tile.shape[:2] != (tile_h, tile_w):
                tile = np.asarray(Image.fromarray(tile).resize((tile_w, tile_h), Image.NEAREST))
            top = row_idx * tile_h
            left = col_idx * tile_w
            canvas[top:top + tile_h, left:left + tile_w] = tile[:tile_h, :tile_w]
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_png)
    return {
        "path": str(out_png),
        "episodes": [tag for tag, _frames in rows],
        "rows": len(rows),
        "columns": cols,
        "tile_hw": [tile_h, tile_w],
        "size": [tile_w * cols, tile_h * len(rows)],
    }


def plan_demo_videos(args: argparse.Namespace) -> dict[str, Any]:
    """离线校验全部参数、自动发现录制/任务并输出导出计划与耗时预估。"""
    from wbog.data.storage.vla_dataset_export import validate_render_budget

    width, height = parse_size(args.size)
    streams = parse_video_streams(args.views)
    views = unique_views_from_streams(streams)
    only_filters = engine.parse_only_filters(args.only)
    episodes = engine.parse_episode_filter(args.episodes)
    meta = engine.resolve_recording_and_task(
        args.run_root, recording=args.recording, task=args.task)
    run_root = Path(args.run_root)
    run_dirs = engine.discover_run_dirs(run_root)
    candidates = [engine.read_candidate(item) for item in run_dirs]
    out_dir = Path(args.out)
    completed = (
        set() if args.overwrite
        else discover_completed_video_tags(out_dir, [item["tag"] for item in candidates], streams)
    )
    selected, skipped = engine.filter_candidates(
        candidates, only_filters=only_filters, episodes=episodes,
        completed_tags=completed, resume=not args.overwrite)
    object_count, count_source = engine.scene_object_count_hint(run_root, run_dirs)
    budget = validate_render_budget(
        scene_object_count=object_count, views=list(views), modalities=["rgb"],
        width=width, height=height)
    budget["scene_object_count_source"] = count_source
    stride = max(1, int(args.stride))
    fps = round(30.0 / stride, 3)
    selected_plan = [
        {"tag": item["tag"], "dir": item["dir"], "frames": item["frames"],
         "export_frames": len(range(0, item["frames"], stride)),
         "outputs": [str(path) for path in expected_mp4_paths(out_dir, item["tag"], streams)]}
        for item in selected
    ]
    total_frames = sum(item["export_frames"] for item in selected_plan)
    return {
        "dry_run": True,
        "run_root": str(run_root),
        "out_dir": str(out_dir),
        "recording": meta["recording"],
        "task": meta["task"],
        "metadata_source": meta["metadata_source"],
        "views": list(views),
        "streams": [{"suffix": suffix, "views": list(stream_views)} for suffix, stream_views in streams],
        "width": width,
        "height": height,
        "stride": stride,
        "fps": fps,
        "overwrite": bool(args.overwrite),
        "discovered": len(candidates),
        "selected": selected_plan,
        "skipped": skipped,
        "budget": budget,
        "estimate": engine.estimate_render_seconds(
            total_frames, n_views=len(views), width=width, height=height),
    }


def render_demo_videos(
    args: argparse.Namespace,
    plan: dict[str, Any],
    *, existing_session: Any = None,
) -> dict[str, Any]:
    """在单次仿真会话中流式直出全部 MP4 并自动生成首/中/尾抽检拼图。"""
    from wbog.data.media.rgb_video_export import PipeVideoWriter, hstack_rgb_frames

    width, height = int(plan["width"]), int(plan["height"])
    stride = int(plan["stride"])
    fps = float(plan["fps"])
    streams = tuple((item["suffix"], tuple(item["views"])) for item in plan["streams"])
    views = unique_views_from_streams(streams)
    out_dir = Path(plan["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / engine.MANIFEST_FILENAME
    manifest: dict[str, Any] = {
        "out_dir": str(out_dir),
        "recording": plan["recording"],
        "task": plan["task"],
        "views": list(views),
        "streams": list(plan["streams"]),
        "width": width,
        "height": height,
        "stride": stride,
        "fps": fps,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dry_run": False,
        "episodes": [],
        "failed": [],
        "skipped": list(plan["skipped"]),
    }
    preview_samples: list[tuple[str, list[np.ndarray]]] = []

    @contextmanager
    def _consumer(
        item: dict[str, Any],
        _episode_views: list[str],
        _arrays: dict[str, Any],
        indices: list[int],
    ):
        tag = item["tag"]
        writers: list[tuple[str, tuple[str, ...], Any]] = []
        closed = False
        try:
            for suffix, stream_views in streams:
                writers.append((
                    suffix,
                    stream_views,
                    PipeVideoWriter(
                        out_dir / f"{tag}_{suffix}.mp4",
                        width * len(stream_views), height, fps),
                ))
            sample_positions = {0, len(indices) // 2, max(0, len(indices) - 1)}
            captured_samples: list[np.ndarray] = []

            def _on_frame(position: int, frames: dict[str, np.ndarray]) -> None:
                for stream_index, (_suffix, stream_views, writer) in enumerate(writers):
                    frame = (frames[stream_views[0]] if len(stream_views) == 1
                             else hstack_rgb_frames([frames[name] for name in stream_views]))
                    writer.write(frame)
                    if (stream_index == 0 and len(preview_samples) < MAX_PREVIEW_EPISODES
                            and position in sample_positions):
                        captured_samples.append(frame.copy())

            def _on_finish(stats: dict[str, Any]) -> dict[str, Any]:
                nonlocal closed
                close_errors: list[str] = []
                mp4_files: list[str] = []
                for suffix, _stream_views, writer in writers:
                    mp4_files.append(str(writer.output))
                    try:
                        writer.close()
                    except Exception as error:  # noqa: BLE001
                        close_errors.append(f"{suffix}: {type(error).__name__}: {error}")
                closed = True
                if captured_samples:
                    preview_samples.append((tag, captured_samples))
                stats["mp4_files"] = mp4_files
                stats["mp4_error"] = "; ".join(close_errors)
                return stats

            yield _on_frame, _on_finish
        finally:
            if not closed:
                for _suffix, _stream_views, writer in writers:
                    try:
                        writer.close()
                    except Exception:  # noqa: BLE001 - 异常退出时尽力回收 ffmpeg 子进程
                        pass

    def _after(final_manifest: dict[str, Any]) -> None:
        if preview_samples:
            try:
                final_manifest["preview"] = save_preview_grid(
                    preview_samples, out_dir / DEMO_PREVIEW_FILENAME)
            except Exception as error:  # noqa: BLE001
                final_manifest["preview_error"] = f"{type(error).__name__}: {error}"

    return engine.run_rerender_session(
        recording=plan["recording"],
        task_id=plan["task"],
        run_root=plan["run_root"],
        views=views,
        width=width,
        height=height,
        stride=stride,
        selected=plan["selected"],
        manifest=manifest,
        manifest_path=manifest_path,
        resolve_episode_views=lambda _item: list(views),
        episode_consumer=_consumer,
        after_session=_after,
        video_only=True,
        existing_session=existing_session,
    )


def main(argv: Sequence[str] | None = None, existing_session: Any = None) -> int:
    """入口：``--dry-run`` 输出计划与耗时预估，否则直出 MP4 与抽检拼图。"""
    if existing_session is None:
        engine.ensure_headless_env()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.stride < 1:
        parser.error("--stride 必须 >= 1")
    try:
        plan = plan_demo_videos(args)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    if not plan["selected"]:
        if existing_session is not None:
            raise RuntimeError("本次任务未生成可供回放的 sim_states.npz")
        print(json.dumps({"dry_run": False, "selected": [], "skipped": plan["skipped"]},
                         ensure_ascii=False, indent=2))
        return 0
    manifest = render_demo_videos(args, plan, existing_session=existing_session)
    print(json.dumps({
        "out_dir": manifest["out_dir"],
        "fast_video": manifest["fast_video"],
        "episodes": len(manifest["episodes"]),
        "failed": len(manifest["failed"]),
        "preview": (manifest.get("preview") or {}).get("path", ""),
        "manifest": str(Path(manifest["out_dir"]) / engine.MANIFEST_FILENAME),
    }, ensure_ascii=False, indent=2))
    if existing_session is not None and (
            manifest["failed"] or any(row.get("mp4_error") for row in manifest["episodes"])):
        return 1
    return 0 if manifest["episodes"] else 1


if __name__ == "__main__":
    sys.exit(main())
