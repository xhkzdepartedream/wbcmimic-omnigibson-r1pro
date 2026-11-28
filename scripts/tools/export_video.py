"""任务无关的满帧 MP4 导出入口：发现帧目录、调用 ffmpeg 编码并打印校验摘要。

本入口只做三件事：按运行目录布局找到某个相机的 PNG 帧序列、复用
``wbog/data/media/rgb_video_export.py`` 构造 ffmpeg 命令、编码后计算 md5 与帧数摘要。
它不读 ``trajectory.npz``、不画信息栏、不依赖 PIL/imageio，也不含任何任务专属实体名，
因此对 PnP、关抽屉与后续任务一视同仁。

用法示例::

    python -m scripts.tools.export_video outputs/runs/<run>              # 单相机自动识别
    python -m scripts.tools.export_video outputs/runs/<run> --camera world
    python -m scripts.tools.export_video outputs/runs/<run>/frames/base --out /tmp/a.mp4

帧率取值顺序: ``--fps`` > ``camera.json`` 的 ``encode_fps`` >
``video_capture.json`` 的 ``control_dt`` 与 ``frame_stride`` > 30.0。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from wbog.data.media.rgb_video_export import (
    build_rgb_video_export_command,
    encode_fps_from_capture,
    frame_pattern_for_first_file,
)

DEFAULT_FPS = 30.0


class ExportVideoError(RuntimeError):
    """帧目录、帧序列或输出路径不满足导出条件时抛出。"""


def numbered_frames(frames_dir: Path) -> list[Path]:
    """返回帧目录内按序号排列的 PNG 列表，并校验序号连续。

    输入: frames_dir: 只含序号命名 PNG 的目录。
    输出: 返回按帧号升序的路径列表。
    失败行为: 目录不存在、没有 PNG、存在非纯数字文件名或序号不连续时抛 ``ExportVideoError``。
    """
    if not frames_dir.is_dir():
        raise ExportVideoError(f"帧目录不存在: {frames_dir}")
    files = sorted(frames_dir.glob("*.png"))
    if not files:
        raise ExportVideoError(f"帧目录内没有 PNG: {frames_dir}")
    indices = []
    for path in files:
        if not path.stem.isdigit():
            raise ExportVideoError(f"帧文件名不是纯数字，无法按序号编码: {path.name}")
        indices.append(int(path.stem))
    expected = list(range(indices[0], indices[0] + len(indices)))
    if indices != expected:
        raise ExportVideoError(f"帧序号不连续: {indices[:8]}...（共 {len(indices)} 帧）")
    return files


def discover_cameras(run_root: Path) -> dict[str, Path]:
    """列出 ``<run_root>/frames/`` 下各相机帧目录。

    输入: run_root: 含 ``frames/`` 子目录的运行目录。
    输出: 返回相机名到帧目录的映射；无 ``frames/`` 时返回空字典。
    失败行为: ``frames/`` 存在但为空目录时抛 ``ExportVideoError``。
    """
    frames_root = run_root / "frames"
    if not frames_root.is_dir():
        return {}
    cameras = {
        child.name: child for child in sorted(frames_root.iterdir())
        if child.is_dir() and any(child.glob("*.png"))
    }
    if not cameras:
        raise ExportVideoError(f"{frames_root} 下没有含 PNG 的相机子目录")
    return cameras


def resolve_frame_source(source: Path, camera: str | None) -> tuple[Path, str | None]:
    """把用户给的路径解析成唯一的帧目录。

    输入:
      · source: 运行目录（含 ``frames/<camera>/``）或直接是 PNG 帧目录。
      · camera: 可选相机名；多相机时必须给出。
    输出: 返回 (帧目录, 相机名)；直接传帧目录且未指定相机时相机名为 None。
    失败行为:
      · 路径不存在、既不是运行目录也不是帧目录、多相机未指定 ``--camera``、
        指定的相机不存在或目录内没有帧时抛 ``ExportVideoError``。
    """
    if not source.exists():
        raise ExportVideoError(f"输入路径不存在: {source}")
    cameras = discover_cameras(source)
    if not cameras:
        return source, None
    if camera is not None:
        if camera not in cameras:
            raise ExportVideoError(
                f"运行目录没有相机 {camera!r}；可选: {sorted(cameras)}")
        return cameras[camera], camera
    if len(cameras) == 1:
        name = next(iter(cameras))
        return cameras[name], name
    raise ExportVideoError(
        f"运行目录含多个相机 {sorted(cameras)}，请用 --camera 指定其一")


def resolve_fps(frames_dir: Path, explicit: float | None) -> float:
    """按显式参数、camera.json、video_capture.json、默认值的顺序确定编码帧率。

    输入: frames_dir: 帧目录；explicit: 可选显式帧率。
    输出: 返回大于 0 的编码帧率。
    失败行为: 元数据存在但字段非法、或显式帧率非正时抛 ``ExportVideoError``。
    """
    if explicit is not None:
        if not explicit > 0:
            raise ExportVideoError(f"--fps 必须为正: {explicit}")
        return float(explicit)
    for directory in (frames_dir, frames_dir.parent, frames_dir.parent.parent):
        camera_json = directory / "camera.json"
        if camera_json.is_file():
            payload = json.loads(camera_json.read_text(encoding="utf-8"))
            value = payload.get("encode_fps") if isinstance(payload, dict) else None
            if value is not None:
                try:
                    fps = float(value)
                except (TypeError, ValueError) as exc:
                    raise ExportVideoError(f"{camera_json} 的 encode_fps 非法") from exc
                if fps > 0:
                    return fps
                raise ExportVideoError(f"{camera_json} 的 encode_fps 非正: {fps}")
        capture_json = directory / "video_capture.json"
        if capture_json.is_file():
            payload = json.loads(capture_json.read_text(encoding="utf-8"))
            try:
                return encode_fps_from_capture(payload)
            except ValueError as exc:
                raise ExportVideoError(f"{capture_json} 的采集节奏非法: {exc}") from exc
    return DEFAULT_FPS


def file_md5(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """计算文件 md5 十六进制串。

    输入: path: 目标文件；chunk_bytes: 每次读取字节数。
    输出: 返回 32 位十六进制 md5。
    失败行为: 文件不可读时抛 ``OSError``。
    """
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_output(frames_dir: Path, camera: str | None) -> Path:
    """给出缺省输出路径：运行目录布局写 ``<run>/rollout.mp4``，直接传帧目录写其父目录。

    多相机时各相机共用 ``rollout.mp4``，第二个相机导出会因覆盖保护报错，
    需要显式 ``--out`` 或 ``--overwrite``，避免两份视频静默互相覆盖。

    输入: frames_dir: 帧目录；camera: 相机名或 None。
    输出: 返回 MP4 路径。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    if camera is None:
        return frames_dir.parent / "rollout.mp4"
    if frames_dir.parent.name == "frames":
        return frames_dir.parent.parent / "rollout.mp4"
    return frames_dir / "rollout.mp4"


def export_video(
    source: str | Path,
    *,
    camera: str | None = None,
    out: str | Path | None = None,
    fps: float | None = None,
    overwrite: bool = False,
    runner=subprocess.run,
) -> dict[str, object]:
    """把某相机帧序列编码成 MP4，并返回校验摘要。

    过程:
      · 帧模式先拼成帧目录下的绝对路径再交给 ffmpeg，因为 ffmpeg 按进程工作目录解析
        相对模式，而调用方的 cwd 不是帧目录。
    输入:
      · source: 运行目录或 PNG 帧目录。
      · camera: 可选相机名；多相机时必需。
      · out: 输出 MP4 路径；缺省按 ``default_output`` 推导。
      · fps: 可选显式帧率。
      · overwrite: 为真才允许覆盖已有输出。
      · runner: ffmpeg 执行函数，测试用替身注入。
    输出: 返回含 ``path`` / ``camera`` / ``frames_dir`` / ``frame_count`` / ``fps`` /
      ``md5`` / ``bytes`` / ``command`` 的摘要字典。
    失败行为:
      · 帧目录或帧序列非法抛 ``ExportVideoError``；输出已存在且未允许覆盖抛 ``ExportVideoError``；
        ffmpeg 非零退出抛 ``ExportVideoError``。
    """
    frames_dir, resolved_camera = resolve_frame_source(Path(source), camera)
    files = numbered_frames(frames_dir)
    output = Path(out) if out is not None else default_output(frames_dir, resolved_camera)
    if output.exists() and not overwrite:
        raise ExportVideoError(f"输出已存在，加 --overwrite 才覆盖: {output}")
    encode_fps = resolve_fps(frames_dir, fps)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = build_rgb_video_export_command(
        files, output, encode_fps,
        input_pattern=str(frames_dir / frame_pattern_for_first_file(files[0])),
    )
    completed = runner(command, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = (completed.stderr or "").strip().splitlines()[-3:]
        raise ExportVideoError(f"ffmpeg 失败（退出码 {completed.returncode}）: {detail}")
    if not output.is_file():
        raise ExportVideoError(f"ffmpeg 未生成输出文件: {output}")
    return {
        "path": str(output),
        "camera": resolved_camera,
        "frames_dir": str(frames_dir),
        "frame_count": len(files),
        "fps": encode_fps,
        "md5": file_md5(output),
        "bytes": output.stat().st_size,
        "command": command,
    }


def build_parser() -> argparse.ArgumentParser:
    """构造命令行解析器。

    输出: 返回配置好位置参数与选项的 ``ArgumentParser``。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    parser = argparse.ArgumentParser(
        description="任务无关的满帧 MP4 导出（帧目录自动发现 + md5 摘要）")
    parser.add_argument("source", type=Path,
                        help="运行目录（含 frames/<camera>/）或 PNG 帧目录")
    parser.add_argument("--camera", default=None, help="相机名；多相机运行必需")
    parser.add_argument("--out", default=None, help="输出 MP4 路径；缺省写运行目录")
    parser.add_argument("--fps", type=float, default=None,
                        help="编码帧率；缺省读 camera.json / video_capture.json，再缺省 30")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已有输出")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：导出视频并打印 JSON 摘要。

    输入: argv: 参数列表；None 时读 ``sys.argv``。
    输出: 成功返回 0。
    失败行为: 导出失败时把 ``ExportVideoError`` 信息写到 stderr 并返回 2。
    """
    args = build_parser().parse_args(argv)
    try:
        summary = export_video(
            args.source, camera=args.camera, out=args.out,
            fps=args.fps, overwrite=args.overwrite)
    except ExportVideoError as exc:
        print(f"export_video: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
