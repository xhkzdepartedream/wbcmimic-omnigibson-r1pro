"""源示范视频按时间戳取帧：给首帧对照图提供参考画面。

只做解码，不参与仿真，也不解释任务。``cv2`` 在函数内导入，``--help`` 与离线测试不加载。
"""
from __future__ import annotations


def read_source_frame(video: str, episode_start_s: float):
    """解码源视频在给定起始秒的第一帧。

    输入:
      · video: 源 zed 视频路径。
      · episode_start_s: 该 episode 在视频中的起始秒。
    输出:
      · 返回 ``(rgb, frame_number, timestamp_ms)``：RGB 图像、帧号与毫秒时间戳。
    失败行为:
      · 视频打不开或该时间戳无法解码时抛 ``RuntimeError``。
    """
    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"无法打开源视频: {video}")
    capture.set(cv2.CAP_PROP_POS_MSEC, float(episode_start_s) * 1000.0)
    ok, bgr = capture.read()
    frame_number = capture.get(cv2.CAP_PROP_POS_FRAMES) - 1
    timestamp_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
    capture.release()
    if not ok:
        raise RuntimeError(f"无法解码 {episode_start_s}s 处的源帧")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), frame_number, timestamp_ms
