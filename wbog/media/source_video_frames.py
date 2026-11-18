"""源视频帧解码。

本模块承接旧 ``scene_restore.source_frame``：那个名字暗示"场景恢复"，实际语义是从
zed 视频中 seek 到 episode 起始秒并解码第一帧可解码帧。新名字明确它是视频解码。
OpenCV 在函数内 import，保证 ``--help`` 与离线测试不加载它；本模块不创建仿真环境。
默认视频与起始秒不硬编码在 Python 里，由调用方从 ``SeedManifest`` 显式传入。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def decode_source_video_frame(
    video: str | Path | None = None,
    episode_start_s: float | None = None,
    seed: Any = None,
) -> tuple[Any, float, float]:
    """解码源 episode 在视频起始处的第一帧。

    输入:
      · video: 视频文件路径；None 时从 ``seed.video`` 取。
      · episode_start_s: 起始秒；None 时从 ``seed.video_start_s`` 取。
      · seed: ``SeedManifest``，提供默认视频与起始秒。
    输出:
      · 返回 ``(rgb, frame_number, timestamp_ms)``，rgb 为 uint8 的 HxWx3 数组。
    失败行为:
      · 未给出 video/起始秒且无 seed、视频打不开或指定时刻无法解码时抛
        ``RuntimeError``（参数缺失时抛 ``ValueError``）。
    """
    import cv2

    if video is None or episode_start_s is None:
        if seed is None:
            raise ValueError("必须提供 video 与 episode_start_s 或 seed")
        if video is None:
            video = seed.video
        if episode_start_s is None:
            episode_start_s = seed.video_start_s
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source video: {video}")
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(episode_start_s) * 1000.0)
        ok, bgr = cap.read()
        frame_number = cap.get(cv2.CAP_PROP_POS_FRAMES) - 1
        timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
    finally:
        cap.release()
    if not ok:
        raise RuntimeError(f"Cannot decode source frame at {episode_start_s}s")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb, frame_number, timestamp_ms


def decode_source_video_frame_for_episode(
    episode: int, project_root: str | None = None
) -> tuple[Any, float, float]:
    """按 episode 从种子清单取默认视频与起始秒并解码。

    输入:
      · episode: episode 编号。
      · project_root: 工程根；None 时使用默认工程根。
    输出:
      · 返回 ``(rgb, frame_number, timestamp_ms)``。
    失败行为:
      · 清单非法或视频解码失败时抛 ``SeedManifestError`` 或 ``RuntimeError``。
    """
    from wbog.config.seed_manifest import load_seed_manifest

    seed = load_seed_manifest(episode, project_root=project_root)
    return decode_source_video_frame(seed=seed)
