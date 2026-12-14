"""RGB 单帧保存与视频导出命令构造。

``sanitize_rgb_frame`` 是全仓唯一的 ``(H,W,3) uint8`` 帧清洗实现，
``wbog/data/storage/vla_dataset_export.py`` 只从本模块导入它。
本模块承接旧 ``util.save_rgb`` 与旧 ``scripts/tools/export_video.py`` 的命令构造部分：
``save_rgb_frame`` 保存单帧；``build_rgb_video_export_command`` 只构造把抓到的帧按
记录节奏编码成视频的 ffmpeg 参数列表，ffmpeg 执行仍留在 CLI。输入帧模式默认按首帧
文件名的补零位数推导，避免 ``save_camera_frames`` 的 ``%05d.png`` 与实际模式不符。
重量级依赖（PIL）在函数内 import，本模块不创建仿真环境、不执行命令。
"""
from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


def sanitize_rgb_frame(
    raw_frame: Any,
    *,
    expected_hw: tuple[int, int] | None = None,
) -> Any:
    """把一帧原始观测清洗成 ``(H, W, 3) uint8`` 的标准 RGB 图（全仓唯一实现）。

    算法与依据:
      · 观测可能带批次维 ``(1, H, W, 3)``、可能是 torch 张量、可能是 ``(H, W, 4)`` 的 RGBA；
      · Alpha 通道一律剥离（落盘只存 RGB，不做透明度混合）；
      · 浮点帧按值域判定：最大值 <= 1.001 视为 ``[0, 1]`` 归一化 float，乘 255 后转 uint8；
      · 指定 ``expected_hw=(H, W)`` 时做硬校验，防止宽高写反时把竖屏帧静默落盘。
    输入: raw_frame: ``np.ndarray``/torch 张量，形状 ``(H, W, C)`` 或 ``(1, H, W, C)``；
        expected_hw: 可选的期望 ``(height, width)``。
    输出: 连续内存的 ``(H, W, 3) uint8`` 数组（新副本）。
    失败行为: 维度不在 2..4、通道数不在 1/3/4、尺寸非正或与 ``expected_hw`` 不符时抛 ``ValueError``。
    """
    import numpy as np

    array = raw_frame.detach().cpu().numpy() if hasattr(raw_frame, "detach") else np.asarray(raw_frame)
    while array.ndim > 3:
        array = array[0]
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    if array.ndim != 3:
        raise ValueError(f"帧维度必须是 2 或 3（去掉批次维后），收到 {array.shape}")
    height, width, channels = array.shape
    if height <= 0 or width <= 0:
        raise ValueError(f"帧尺寸必须为正，收到 {array.shape}")
    if expected_hw is not None:
        exp_h, exp_w = int(expected_hw[0]), int(expected_hw[1])
        if (height, width) != (exp_h, exp_w):
            raise ValueError(
                f"帧尺寸不符：期望 (H, W)=({exp_h}, {exp_w})，实得 ({height}, {width})"
            )
    if channels == 1:
        array = np.repeat(array, 3, axis=-1)
    elif channels == 4:
        array = array[..., :3]
    elif channels != 3:
        raise ValueError(f"帧通道数必须是 1/3/4，收到 {channels}")
    if array.dtype != np.uint8:
        array = np.nan_to_num(array)
        if np.issubdtype(array.dtype, np.floating) and array.max() <= 1.001:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def save_rgb_frame(path: str | Path, rgb: Any) -> Path:
    """把一帧 RGB 图像写成图片文件。

    输入:
      · path: 目标图片路径。
      · rgb: HxWx3 图像，uint8 或浮点值；清洗与缩放统一交给 ``sanitize_rgb_frame``。
    输出: 返回写入的文件路径。
    失败行为: 图像尺寸非法或写入失败时向上抛出 ``ValueError`` 或 ``OSError``。
    """
    from PIL import Image

    Image.fromarray(sanitize_rgb_frame(rgb)).save(path, compress_level=1)
    return Path(path)


def _camera_rgb_frame(camera: Any) -> Any:
    """从相机 ``get_obs()`` 中取出可直接保存的 HxWx3 uint8 RGB 数组。"""
    observation, _ = camera.get_obs()
    rgb = observation.get("rgb") if observation else None
    if rgb is None:
        rgb = next(iter(observation.values())) if observation else None
    if rgb is None:
        raise ValueError("empty obs")
    return sanitize_rgb_frame(rgb)


def _write_camera_frames(
    run_dir: str | Path,
    step: int,
    cameras: Mapping[str, Any],
    write: Callable[[Path, Any], None],
) -> list[str]:
    """逐机位取帧并交给 ``write`` 落盘（同步写盘与异步队列共用本内核）。

    输入: run_dir: 运行目录；step: 已执行步数（文件名）；cameras: 机位名到传感器映射；
        write: 接收 ``(path, array)`` 的落盘动作，抛异常即记为该机位失败。
    输出: 失败描述列表，全部成功时为空。
    失败行为: 单个机位取帧或落盘失败只记录错误，不中断其它机位。
    """
    errors: list[str] = []
    for cam_name, camera in cameras.items():
        try:
            array = _camera_rgb_frame(camera)
        except Exception as exc:  # noqa: BLE001 - 取帧失败必须可见
            errors.append(f"step {step} {cam_name}: {exc!r}")
            continue
        path = Path(run_dir) / "frames" / cam_name / f"{step:05d}.png"
        try:
            write(path, array)
        except Exception as exc:  # noqa: BLE001 - 落盘失败必须可见
            errors.append(f"step {step} {cam_name}: {exc!r}")
    return errors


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
    def write(path: Path, array: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        save_rgb_frame(path, array)

    return _write_camera_frames(run_dir, step, cameras, write)


class AsyncFrameWriter:
    """有界队列的异步写帧器：主线程只在提交时拷出 RGB 快照。

    算法与依据:
      · ``get_obs()`` 与主循环同步、PIL 压缩与 FUSE 写盘移到后台线程；
        队列满时由提交线程做同样的写盘，避免主线程无界堆积内存。
    输入: queue_size: 有界队列容量，至少为 1。
    输出: 通过 ``enqueue`` 提交、``flush`` 等待排空并回抛写盘异常。
    失败行为: 后台写盘异常会保存在实例中，下次 ``enqueue`` 或 ``flush`` 时抛出。
    """

    def __init__(self, queue_size: int = 32) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be >= 1")
        self._queue: queue.Queue[tuple[str, Any] | None] = queue.Queue(maxsize=queue_size)
        self._error: BaseException | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._worker, name="rgb-async-writer", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        """消费队列并写盘；首个异常记为实例错误后继续排空到停止哨兵。"""
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                if self._error is not None:
                    # 已有写盘错误时仍消费完队列，避免 flush 的 join 死锁。
                    continue
                path, array = item
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                save_rgb_frame(path, array)
            except BaseException as exc:  # noqa: BLE001 - 后台异常必须回抛
                if self._error is None:
                    self._error = exc
            finally:
                self._queue.task_done()

    def enqueue(self, path: str | Path, rgb: Any) -> None:
        """把一帧的 RGB 快照提交到写盘队列。

        失败行为: 已有后台写盘异常或入队阻塞期间发生异常时直接抛出。
        """
        if self._error is not None:
            raise self._error
        try:
            self._queue.put((str(path), np_copy(rgb)), timeout=30.0)
        except BaseException:
            if self._error is not None:
                raise self._error
            raise

    def flush(self) -> None:
        """等待队列排空、结束后台线程并把首个写盘异常回抛；可重复调用。"""
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._thread.join(timeout=30.0)
            if self._thread.is_alive():
                raise RuntimeError("RGB async writer flush timed out")
        if self._error is not None:
            raise self._error


def np_copy(rgb: Any) -> Any:
    """把输入数组拷成独立 ndarray，避免相机 buffer 被复用后内容变化。"""
    import numpy as np

    return np.asarray(rgb).copy()


def save_camera_frames_async(
    run_dir: str | Path,
    step: int,
    cameras: Mapping[str, Any],
    writer: AsyncFrameWriter | None = None,
) -> list[str]:
    """与 ``save_camera_frames`` 同语义，但把写盘提交给 ``writer``。

    输入: writer 为后台写盘线程；缺省 ``None`` 时退化为同步写盘（便于离线与单测）。
    失败行为: 取帧失败记录到错误列表；后台写盘失败由 ``writer.flush()`` 回抛。
    """
    if writer is None:
        return save_camera_frames(run_dir, step, cameras)
    return _write_camera_frames(run_dir, step, cameras, writer.enqueue)


class AsyncFrameSink:
    """帧写入端：把「取帧 + PNG 编码 + 异步写盘」收成 ``submit``/``finish`` 两个动作。

    执行内核只依赖这两个动作，不必知道 PNG 编码、队列与后台线程的存在。
    输入: frame_fn 为取帧落盘函数（缺省 ``save_camera_frames_async``），queue_size 为队列容量。
    输出: ``submit`` 返回本步的取帧错误列表；``finish`` 排空队列并回抛后台写盘异常。
    失败行为: 后台写盘异常在 ``submit``/``finish`` 时抛出（与 ``AsyncFrameWriter`` 同语义）。
    """

    def __init__(
        self,
        frame_fn: Callable[..., list[str]] | None = None,
        *,
        queue_size: int = 32,
    ) -> None:
        self._frame_fn = frame_fn or save_camera_frames_async
        self._writer = AsyncFrameWriter(queue_size=queue_size)

    def submit(self, run_dir: str | Path, step: int, cameras: Mapping[str, Any]) -> list[str]:
        """为一步提交全部机位的帧，返回取帧侧的失败描述。"""
        return list(self._frame_fn(run_dir, step, cameras, self._writer))

    def finish(self) -> None:
        """等待队列排空；后台写盘异常在此回抛。"""
        self._writer.flush()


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


def build_pipe_video_command(
    output: str | Path,
    width: int,
    height: int,
    fps: float,
    *,
    crf: int = 23,
) -> list[str]:
    """构造「从 stdin 收原始 rgb24 帧直出 MP4」的 ffmpeg 参数列表。

    输入:
      · output: 输出视频路径。
      · width/height: 单帧像素宽高，必须为正。
      · fps: 编码帧率，必须为正。
      · crf: libx264 质量参数（0-51，越小越清晰）。
    输出: 可直接交给 ``subprocess.Popen`` 的参数列表（输入为 ``pipe:0``）。
    失败行为: 宽高或 fps 非正、crf 越界时抛 ``ValueError``。
    """
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError("width/height must be positive")
    if not float(fps) > 0:
        raise ValueError("fps must be positive")
    if not 0 <= int(crf) <= 51:
        raise ValueError("crf must be within 0..51")
    return [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{int(width)}x{int(height)}",
        "-r",
        str(float(fps)),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(int(crf)),
        str(output),
    ]


def hstack_rgb_frames(frames: Sequence[Any]) -> Any:
    """把同高的多视角帧按给定顺序水平拼成一张更宽的帧。

    输入: frames: 至少一帧，形状 ``(H, W, 3)``（可与 RGBA/浮点混用，由 ``sanitize_rgb_frame`` 清洗）。
    输出: ``(H, sum(W), 3) uint8`` 新数组。
    失败行为: 空序列或高度不一致时抛 ``ValueError``。
    """
    import numpy as np

    cleaned = [sanitize_rgb_frame(item) for item in frames]
    if not cleaned:
        raise ValueError("至少需要一帧")
    heights = {item.shape[0] for item in cleaned}
    if len(heights) > 1:
        raise ValueError(f"并排拼接要求高度一致，收到 {sorted(heights)}")
    return np.concatenate(cleaned, axis=1)


class PipeVideoWriter:
    """把内存帧直接灌进 ffmpeg 的管道编码器（不经 PNG 落盘与二次解码）。

    算法与依据:
      · 旧链路是「HDF5/PNG 落盘 → ffmpeg 读盘编码」，多一次写盘与解码；
      · 本类在渲染循环里逐帧 ``write``，ffmpeg 在后台线程消费 stdin，主循环不再等待编码。
    输入: output/width/height/fps/crf 见 ``build_pipe_video_command``。
    输出: 上下文管理器；``close`` 后可用 ``frames`` 统计帧数、``returncode`` 查 ffmpeg 退出码。
    失败行为: 构造失败、单帧尺寸不符、ffmpeg 非零退出时抛 ``RuntimeError``/``ValueError``。
    """

    def __init__(
        self,
        output: str | Path,
        width: int,
        height: int,
        fps: float,
        *,
        crf: int = 23,
    ) -> None:
        import subprocess

        self.output = Path(output)
        self.width = int(width)
        self.height = int(height)
        self.frames = 0
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self._command = build_pipe_video_command(self.output, self.width, self.height, fps, crf=crf)
        self._process = subprocess.Popen(self._command, stdin=subprocess.PIPE,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self._closed = False

    @property
    def command(self) -> list[str]:
        """返回本写入器使用的 ffmpeg 参数列表（便于测试与日志）。"""
        return list(self._command)

    def write(self, frame: Any) -> None:
        """清洗并写入一帧；尺寸必须与构造参数一致。"""
        if self._closed:
            raise RuntimeError("PipeVideoWriter 已关闭")
        cleaned = sanitize_rgb_frame(frame)
        if cleaned.shape[0] != self.height or cleaned.shape[1] != self.width:
            raise ValueError(
                f"帧尺寸不符：期望 ({self.height}, {self.width})，实得 {cleaned.shape[:2]}")
        assert self._process.stdin is not None
        self._process.stdin.write(memoryview(cleaned).cast("B"))
        self.frames += 1

    def close(self) -> None:
        """关闭 stdin 并等待 ffmpeg 退出；非零退出码抛 ``RuntimeError``。"""
        if self._closed:
            return
        self._closed = True
        if self._process.stdin is not None:
            self._process.stdin.close()
        stderr = b""
        if self._process.stderr is not None:
            stderr = self._process.stderr.read() or b""
        code = self._process.wait()
        if code != 0:
            raise RuntimeError(
                f"ffmpeg 退出码 {code}：{stderr.decode(errors='replace')[:400]}")

    def __enter__(self) -> "PipeVideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
            return
        if not self._closed:
            self._closed = True
            if self._process.stdin is not None:
                self._process.stdin.close()
            self._process.wait()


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
