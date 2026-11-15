"""Source-frame decoding shared by the source replay.

``run_source_replay.py`` only ever consumed ``source_frame()`` from the retired
debugging script ``run_restore_ep543.py``; the one-off render/compare main program
is gone. The decoding semantics are unchanged: seek to the recorded episode start
offset of the zed video and take the first decodable frame.
"""
import cv2

from .project_paths import EP543_ZED_RGB as VIDEO
from .project_paths import SOURCE_EPISODE_START_S as EPISODE_START_S


def source_frame(video=VIDEO, episode_start_s=EPISODE_START_S):
    """Return (rgb, frame_number, timestamp_ms) at the source episode start."""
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
