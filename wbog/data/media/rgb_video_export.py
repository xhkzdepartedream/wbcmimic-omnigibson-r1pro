"""RGB 单帧保存与视频导出命令构造。

本模块承接旧 ``util.save_rgb`` 与旧 ``scripts/tools/export_video.py`` 的命令构造部分：
``save_rgb_frame`` 保存单帧；``build_rgb_video_export_command`` 只构造把抓到的帧按
记录节奏编码成视频的 ffmpeg 参数列表，ffmpeg 执行仍留在 CLI。输入帧模式默认按首帧
文件名的补零位数推导，避免 ``save_camera_frames`` 的 ``%05d.png`` 与实际模式不符。
重量级依赖（PIL）在函数内 import，本模块不创建仿真环境、不执行命令。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence


def save_rgb_frame(path: str | Path, rgb: Any) -> Path:
    """把一帧 RGB 图像写成图片文件。

    输入:
      · path: 目标图片路径。
      · rgb: HxWx3 图像，uint8 或浮点值；浮点值按旧语义缩放到 0-255。
    输出: 返回写入的文件路径。
    失败行为: 图像尺寸非法或写入失败时向上抛出 ``ValueError`` 或 ``OSError``。
    """
    import numpy as np
    from PIL import Image

    array = np.asarray(rgb)
    if array.dtype != np.uint8:
        array = (
            np.clip(array, 0.0, 1.0) * 255.0
            if array.max() <= 1.001
            else array
        )
        array = array.astype(np.uint8)
    Image.fromarray(array).save(path)
    return Path(path)


def save_camera_frames(
    run_dir: str | Path,
    step: int,
    cameras: Mapping[str, Any],
) -> list[str]:
    """把每个外部相机的当前 RGB 帧存到 ``<run_dir>/frames/<camera>/<step>.png``。

    输入:
      · run_dir: 运行目录。
      · step: 已执行步数，用作文件名。
      · cameras: 相机名到传感器的映射，传感器需提供 ``get_obs()``。
    输出: 返回取帧错误列表；全部成功时为空。
    失败行为: 单相机失败只记录错误，不中断其它相机。
    """
    import numpy as np

    errors = []
    for cam_name, camera in cameras.items():
        try:
            observation, _ = camera.get_obs()
            rgb = observation.get("rgb") if observation else None
            if rgb is None:
                rgb = next(iter(observation.values())) if observation else None
            if rgb is None:
                errors.append(f"step {step} {cam_name}: empty obs")
                continue
            array = np.asarray(rgb)
            if array.ndim == 4:
                array = array[0]
            if array.ndim == 3 and array.shape[-1] == 4:
                array = array[..., :3]
            path = Path(run_dir) / "frames" / cam_name / f"{step:05d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_rgb_frame(path, array)
        except Exception as exc:  # noqa: BLE001 - 取帧失败必须可见
            errors.append(f"step {step} {cam_name}: {exc!r}")
    return errors


def frame_pattern_for_first_file(path: str | Path) -> str:
    """按首帧文件名的数字部分推导 ffmpeg 的输入帧模式。

    算法与依据:
      · ffmpeg 的 image2 解复用器要求输入模式本身就带补零位数，位数写错会把
        ``00012.png`` 解析成第 12 帧以外的文件名，故位数必须与实际文件名一致。
    输入: path: 首帧图片路径。
    输出: 返回 ``%0<N>d.png``；文件名主干不是纯数字时回退 ``%08d.png``。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    stem = Path(path).stem
    digits = len(stem) if stem.isdigit() else 0
    return f"%0{digits}d.png" if digits else "%08d.png"


def build_rgb_video_export_command(
    image_files: Sequence[str | Path],
    output: str | Path,
    fps: float,
    capture: Mapping[str, object] | None = None,
    input_pattern: str | None = None,
) -> list[str]:
    """构造 ffmpeg 视频编码命令参数列表。

    输入:
      · image_files: 按状态帧序排列的图片路径序列。
      · output: 输出视频路径。
      · fps: 编码帧率；大于 0。
      · capture: 可选采集元数据，含 ``control_dt`` 与 ``frame_stride``。
      · input_pattern: 可选输入帧模式；缺省按 ``image_files[0]`` 的补零位数推导。
    输出: 返回可直接交给 ffmpeg 的参数列表，帧文件按序号拼接。
    失败行为: ``image_files`` 为空、fps 非正或 capture 元数据字段非法时抛 ``ValueError``。
    """
    files = [Path(path) for path in image_files]
    if not files:
        raise ValueError("至少需要一帧图像")
    if not fps > 0:
        raise ValueError("fps must be positive")
    if capture is not None:
        dt = float(capture.get("control_dt", 0.0))
        stride = int(capture.get("frame_stride", 0))
        if dt <= 0 or stride <= 0:
            raise ValueError("Invalid capture cadence")
        expected_fps = 1.0 / (dt * stride)
        if abs(expected_fps - fps) > 1e-9:
            raise ValueError("fps 与 capture 元数据不一致")
    command = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        input_pattern or frame_pattern_for_first_file(files[0]),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output),
    ]
    return command


def describe_frame_pattern(directory: str | Path) -> str:
    """返回按序号命名的帧文件 glob 模式。

    输入: directory: 帧目录。
    输出: 返回 ``<directory>/*.png`` 形式的字符串。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    return str(Path(directory) / "*.png")


def encode_fps_from_capture(capture: Mapping[str, object]) -> float:
    """从采集元数据计算编码帧率。

    输入: capture: 含 ``control_dt`` 与 ``frame_stride`` 的映射。
    输出: 返回 ``1 / (control_dt * frame_stride)``。
    失败行为: 字段缺失、非正或不可转换时抛 ``ValueError``。
    """
    try:
        dt = float(capture["control_dt"])
        stride = int(capture["frame_stride"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("capture 缺少 control_dt 或 frame_stride") from exc
    if dt <= 0 or stride <= 0:
        raise ValueError("Invalid capture cadence")
    return 1.0 / (dt * stride)
