"""源回放共用的源帧解码。

``run_source_replay.py`` 只需要退役调试脚本 ``run_restore_ep543.py`` 里的
``source_frame()``，那个一次性的渲染/比对主程序已经删除。解码语义没有变化：
seek 到所记录 episode 在 zed 视频中的起始偏移，然后取第一帧可解码的帧。
"""
import cv2

from .project_paths import EP543_ZED_RGB as VIDEO
from .project_paths import SOURCE_EPISODE_START_S as EPISODE_START_S


def source_frame(video=VIDEO, episode_start_s=EPISODE_START_S):
    """返回源 episode 起始处的 (rgb, 帧号, 时间戳毫秒)。"""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source video: {video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, episode_start_s * 1000.0)
    ok, bgr = cap.read()
    frame_number = cap.get(cv2.CAP_PROP_POS_FRAMES) - 1
    timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot decode source frame at {episode_start_s}s")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), frame_number, timestamp_ms
