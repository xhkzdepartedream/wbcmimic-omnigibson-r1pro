"""任务无关的运行结果汇总、关键帧提取、按需视频导出与单包归档工具。

链路位置：位于 `scripts/tools/` 跨任务通用层，不含任何单任务实体名，只读取标准运行目录里的
`comparison.json` / `record.json` / `posture.json` / `frames/<camera>/`，统一输出扁平的
`report_summary.json`、Markdown 汇总表，并可按需串联 `scripts.tools.export_video` 与 `.tar.gz` 打包，
避免每次实验手写零碎收尾脚本与多轮远端拷贝。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from scripts.tools.export_video import ExportVideoError, export_video, resolve_frame_source
from wbog.evaluation.contact_semantics import classify_run_verdict


def _read_json(path: Path) -> dict[str, Any] | None:
    """安全读取 JSON 文件，不存在或内容非字典时返回 None。"""
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def _group_p2p_sum(posture: Mapping[str, Any] | None, group_name: str) -> float | None:
    """从 `posture.json` 指定分组求和各关节峰峰值（rad），缺失返回 None。"""
    if not posture:
        return None
    group = ((posture.get("groups") or {}).get(group_name) or {}).get("joints")
    if not isinstance(group, Mapping) or not group:
        return None
    total = 0.0
    for joint_stats in group.values():
        if isinstance(joint_stats, Mapping) and joint_stats.get("peak_to_peak") is not None:
            total += float(joint_stats["peak_to_peak"])
    return round(total, 4)


def _discover_run_entries(run_root: Path) -> list[tuple[str, Path, dict[str, Any] | None]]:
    """发现单个运行目录或其下全部子运行目录，返回 `(tag, subdir, comparison_record)` 列表。

    算法与依据:
      · 若 `run_root` 下存在 `comparison.json`，按其中 `baseline_wbc` 与 `candidates` 顺序收集子目录；
      · 否则若 `run_root` 自身含 `posture.json`/`record.json`/`trajectory.npz`，按单运行处理；
      · 否则扫描一层子目录中含标准产物文件的目录并按名称排序。
    """
    comparison = _read_json(run_root / "comparison.json")
    entries: list[tuple[str, Path, dict[str, Any] | None]] = []
    if comparison is not None:
        baseline_wbc = comparison.get("baseline_wbc")
        baseline_dir = run_root / "baseline_wbc"
        if isinstance(baseline_wbc, Mapping) and baseline_dir.is_dir():
            entries.append(("baseline_wbc", baseline_dir, {"status": "BASELINE", "wbc": dict(baseline_wbc)}))
        for item in comparison.get("candidates") or []:
            if not isinstance(item, Mapping):
                continue
            tag = str(item.get("tag") or "").strip()
            if not tag:
                continue
            cand_dir = run_root / tag
            if cand_dir.is_dir():
                entries.append((tag, cand_dir, dict(item)))
        if entries:
            return entries

    markers = ("posture.json", "record.json", "trajectory.npz")
    if any((run_root / name).is_file() for name in markers):
        return [(run_root.name, run_root, None)]

    for child in sorted(run_root.iterdir()):
        if child.is_dir() and any((child / name).is_file() for name in markers):
            entries.append((child.name, child, None))
    return entries


def _classify_row(row: Mapping[str, Any], *, error_threshold_m: float, tilt_threshold_deg: float) -> str:
    """按统一门槛将单条运行归类为 `passed` / `boundary` / `failed`。

    裁决规则统一放在 ``wbog.evaluation.contact_semantics.classify_run_verdict``，
    本函数只做转发，保证汇总与离线碰撞裁判不再各判各的。
    """
    return classify_run_verdict(
        row, error_threshold_m=error_threshold_m, tilt_threshold_deg=tilt_threshold_deg)


def _read_collision_verdict(run_dir: Path) -> tuple[bool | None, str | None]:
    """读取同目录可选的碰撞评估 JSON，返回（是否通过, 首次判撞原因）。

    输入: run_dir: 运行子目录。
    输出: (``collision_passed``, ``collision_first_reason``)；文件缺失或字段不全时对应值为 None。
    失败行为: 文件不可解析时按缺失处理，不中断汇总。
    """
    try:
        payload = _read_json(run_dir / "collision_assessment.json")
    except (OSError, ValueError):
        return None, None
    if not isinstance(payload, Mapping):
        return None, None
    passed = payload.get("passed")
    passed = passed if isinstance(passed, bool) else None
    first = payload.get("first_collision")
    reason = first.get("reason") if isinstance(first, Mapping) else None
    return passed, (None if reason is None else str(reason))


def _read_visibility_verdict(run_dir: Path) -> tuple[bool | None, float | None]:
    """读取同目录可选的可见性评估 JSON，返回（是否通过, 三视角联合在框率）。

    输入: run_dir: 运行子目录。
    输出: (``visibility_passed``, ``visibility_any_view_ratio``)；文件缺失或字段不全时对应值为 None。
    失败行为: 文件不可解析时按缺失处理，不中断汇总。
    """
    try:
        payload = _read_json(run_dir / "visibility_assessment.json")
    except (OSError, ValueError):
        return None, None
    if not isinstance(payload, Mapping):
        return None, None
    passed = payload.get("passed")
    passed = passed if isinstance(passed, bool) else None
    raw_ratio = payload.get("any_view_frame_ratio")
    ratio = None if raw_ratio is None else round(float(raw_ratio), 4)
    return passed, ratio


def summarize_single_run(
    tag: str,
    run_dir: Path,
    comparison_item: Mapping[str, Any] | None = None,
    *,
    error_threshold_m: float = 0.05,
    tilt_threshold_deg: float = 15.0,
) -> dict[str, Any]:
    """汇总单个运行子目录的关键控制、精度与姿态字段为扁平字典。"""
    record = _read_json(run_dir / "record.json") or (dict(comparison_item) if comparison_item else {})
    posture = _read_json(run_dir / "posture.json")
    wbc = record.get("wbc") if isinstance(record.get("wbc"), Mapping) else record

    chest_pitch = posture.get("chest_pitch_deg") if isinstance(posture, Mapping) else None
    base_stats = posture.get("base") if isinstance(posture, Mapping) else None
    waist_joints = ((posture.get("groups") or {}).get("waist") or {}).get("joints") if isinstance(posture, Mapping) else None
    t2_stats = waist_joints.get("torso_joint2") if isinstance(waist_joints, Mapping) else None
    collision_passed, collision_first_reason = _read_collision_verdict(run_dir)
    visibility_passed, visibility_any_view_ratio = _read_visibility_verdict(run_dir)

    row: dict[str, Any] = {
        "tag": tag,
        "run_dir": str(run_dir),
        "status": record.get("status") or ("BASELINE" if tag == "baseline_wbc" else "EXECUTED"),
        "initial_state_legal": record.get("initial_state_legal"),
        "executed_actions": wbc.get("executed_actions"),
        "planned_actions": wbc.get("planned_actions"),
        "failure": wbc.get("failure"),
        "grasp_step": wbc.get("grasp_step"),
        "release_step": wbc.get("release_step"),
        "grasp_triggered": wbc.get("grasp_triggered"),
        "held_at_end": wbc.get("held_at_end"),
        "object_displacement_m": wbc.get("object_displacement_m"),
        "final_error_vs_goal_m": record.get("final_error_vs_goal_m"),
        "max_left_position_error_m": wbc.get("max_left_position_error_m"),
        "max_right_position_error_m": wbc.get("max_right_position_error_m"),
        "base_obstacle_active_steps": wbc.get("base_obstacle_active_steps"),
        "chest_pitch_deg": chest_pitch,
        "base_tilt_max_deg": (None if not isinstance(base_stats, Mapping) else base_stats.get("tilt_max_deg")),
        "t2_min_deg": (None if not isinstance(t2_stats, Mapping) or t2_stats.get("min") is None
                       else round(math.degrees(float(t2_stats["min"])), 2)),
        "p2p_waist": _group_p2p_sum(posture, "waist"),
        "p2p_arm_left": _group_p2p_sum(posture, "arm_left"),
        "p2p_arm_right": _group_p2p_sum(posture, "arm_right"),
        "collision_passed": collision_passed,
        "collision_first_reason": collision_first_reason,
        "visibility_passed": visibility_passed,
        "visibility_any_view_ratio": visibility_any_view_ratio,
    }
    row["verdict"] = _classify_row(
        row, error_threshold_m=error_threshold_m, tilt_threshold_deg=tilt_threshold_deg)
    return row


def select_video_tags(rows: Sequence[Mapping[str, Any]], mode: str, max_success_videos: int) -> list[str]:
    """按导出模式（none/failed/representative/all）选出需导出 MP4 的运行 tag 列表。"""
    if mode == "none":
        return []
    if mode == "all":
        return [str(r["tag"]) for r in rows]
    flagged = [str(r["tag"]) for r in rows if r.get("verdict") in ("failed", "boundary")]
    if mode == "failed":
        return flagged
    if mode == "representative":
        passing = [str(r["tag"]) for r in rows if r.get("verdict") == "passed"]
        limit = max(0, int(max_success_videos))
        if limit == 0 or not passing:
            return flagged
        if len(passing) <= limit:
            chosen_pass = passing
        else:
            step = (len(passing) - 1) / max(1, limit - 1)
            indices = sorted({round(i * step) for i in range(limit)})
            chosen_pass = [passing[i] for i in indices]
        return flagged + chosen_pass
    raise ValueError(f"Unknown video export mode: {mode!r}")


def format_markdown_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """把汇总行格式化为紧凑的 GitHub 风格 Markdown 表格。"""
    show_vis = any(row.get("visibility_any_view_ratio") is not None for row in rows)
    headers = [
        "tag", "verdict", "steps", "grasp/release", "obj_disp(m)",
        "goal_err(cm)", "pitch min/max/end(°)", "tilt(°)", "p2p W/L/R",
    ]
    if show_vis:
        headers.append("vis(%)")
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        grasp = "-" if row.get("grasp_step") is None else str(row["grasp_step"])
        release = "-" if row.get("release_step") is None else str(row["release_step"])
        disp = "-" if row.get("object_displacement_m") is None else f"{float(row['object_displacement_m']):.3f}"
        err = "-" if row.get("final_error_vs_goal_m") is None else f"{float(row['final_error_vs_goal_m']) * 100:.2f}"
        pitch = row.get("chest_pitch_deg")
        if isinstance(pitch, Mapping) and all(pitch.get(k) is not None for k in ("min", "max", "end")):
            pitch_txt = f"{float(pitch['min']):.1f}/{float(pitch['max']):.1f}/{float(pitch['end']):.1f}"
        else:
            pitch_txt = "-"
        tilt = "-" if row.get("base_tilt_max_deg") is None else f"{float(row['base_tilt_max_deg']):.2f}"
        p2p = "/".join(
            "-" if row.get(k) is None else f"{float(row[k]):.2f}"
            for k in ("p2p_waist", "p2p_arm_left", "p2p_arm_right")
        )
        steps = "-" if row.get("executed_actions") is None else str(row["executed_actions"])
        cols = [str(row["tag"]), str(row["verdict"]), steps, f"{grasp}/{release}",
                disp, err, pitch_txt, tilt, p2p]
        if show_vis:
            vis = row.get("visibility_any_view_ratio")
            cols.append("-" if vis is None else f"{float(vis) * 100:.1f}")
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines)


def _copy_keyframes(run_dir: Path, tag: str, frame_indices: Sequence[int], out_dir: Path,
                    camera: str | None) -> list[str]:
    """从运行目录的相机帧中复制指定序号的关键帧 PNG 到目标目录。"""
    if not frame_indices:
        return []
    try:
        frames_dir, _ = resolve_frame_source(run_dir, camera)
    except ExportVideoError:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for index in frame_indices:
        candidates = [frames_dir / f"{index:05d}.png", frames_dir / f"{index:04d}.png", frames_dir / f"{index}.png"]
        src = next((p for p in candidates if p.is_file()), None)
        if src is None:
            continue
        dst = out_dir / f"{tag}_s{index:05d}.png"
        shutil.copy2(src, dst)
        copied.append(str(dst))
    return copied


def _file_md5(path: Path) -> str:
    """计算文件 32 位 md5 摘要。"""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_run(
    run_root: str | Path,
    *,
    out_json: str | Path | None = None,
    keyframes: Sequence[int] = (),
    export_videos: str = "none",
    max_success_videos: int = 2,
    camera: str | None = None,
    bundle_path: str | Path | None = None,
    error_threshold_m: float = 0.05,
    tilt_threshold_deg: float = 15.0,
    video_exporter=export_video,
) -> dict[str, Any]:
    """汇总运行目录、按需提取关键帧/导出视频并可选打成单个 `.tar.gz` 传输包。"""
    root = Path(run_root)
    if not root.is_dir():
        raise FileNotFoundError(f"运行目录不存在: {root}")
    entries = _discover_run_entries(root)
    if not entries:
        raise ValueError(f"运行目录内未发现标准产物（comparison.json / record.json / posture.json）: {root}")

    rows = [
        summarize_single_run(
            tag, subdir, comp_item,
            error_threshold_m=error_threshold_m, tilt_threshold_deg=tilt_threshold_deg,
        )
        for tag, subdir, comp_item in entries
    ]
    dir_by_tag = {tag: subdir for tag, subdir, _ in entries}
    counts = {
        key: sum(1 for r in rows if r["verdict"] == key)
        for key in ("passed", "boundary", "failed")
    }

    artifacts_dir = root / "summary_artifacts"
    keyframe_files: list[str] = []
    if keyframes:
        for tag, subdir, _ in entries:
            keyframe_files.extend(_copy_keyframes(subdir, tag, keyframes, artifacts_dir / "keyframes", camera))

    video_records: list[dict[str, Any]] = []
    chosen_tags = select_video_tags(rows, export_videos, max_success_videos)
    for tag in chosen_tags:
        out_mp4 = artifacts_dir / "videos" / f"{tag}.mp4"
        try:
            info = video_exporter(dir_by_tag[tag], camera=camera, out=out_mp4, overwrite=True)
            video_records.append({"tag": tag, **info})
        except ExportVideoError as exc:
            video_records.append({"tag": tag, "error": str(exc)})

    summary_path = Path(out_json) if out_json is not None else (root / "report_summary.json")
    payload: dict[str, Any] = {
        "run_root": str(root.resolve()),
        "counts": counts,
        "rows": rows,
        "keyframes": keyframe_files,
        "videos": video_records,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if bundle_path is not None:
        tar_dst = Path(bundle_path)
        tar_dst.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_dst, "w:gz") as tar:
            tar.add(summary_path, arcname="report_summary.json")
            for kf in keyframe_files:
                kf_path = Path(kf)
                if kf_path.is_file():
                    tar.add(kf_path, arcname=f"keyframes/{kf_path.name}")
            for rec in video_records:
                vp = rec.get("path")
                if vp and Path(str(vp)).is_file():
                    tar.add(str(vp), arcname=f"videos/{Path(str(vp)).name}")
        payload["bundle"] = {
            "path": str(tar_dst.resolve()),
            "bytes": tar_dst.stat().st_size,
            "md5": _file_md5(tar_dst),
        }
        summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(description="任务无关的运行汇总、关键帧提取、按需导视频与单包打包")
    parser.add_argument("run_dir", type=Path, help="单个运行目录或含多候选子目录的父运行目录")
    parser.add_argument("--out-json", type=Path, default=None, help="report_summary.json 输出路径；缺省写 run_dir")
    parser.add_argument("--keyframes", default="", help="逗号分隔的抽帧序号（如 328,662,784）；空串跳过")
    parser.add_argument("--export-videos", choices=("none", "failed", "representative", "all"), default="none",
                        help="视频导出策略：none / failed / representative（失败全导+成功抽样）/ all")
    parser.add_argument("--max-success-videos", type=int, default=2,
                        help="representative 模式下最多导出的成功样片数（默认 2）")
    parser.add_argument("--camera", default=None, help="多相机运行时指定相机名")
    parser.add_argument("--bundle", type=Path, default=None,
                        help="可选 .tar.gz 打包输出路径（把汇总 JSON、关键帧与导出的 MP4 打成单包便于一次传回）")
    parser.add_argument("--error-threshold", type=float, default=0.05, help="终态目标误差边界阈值（m，默认 0.05）")
    parser.add_argument("--tilt-threshold", type=float, default=15.0, help="底盘倾角失败红线（度，默认 15.0）")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：汇总运行目录并打印 Markdown 表与摘要路径。"""
    args = build_parser().parse_args(argv)
    kf_list = [int(item.strip()) for item in args.keyframes.split(",") if item.strip()]
    try:
        payload = summarize_run(
            args.run_dir,
            out_json=args.out_json,
            keyframes=kf_list,
            export_videos=args.export_videos,
            max_success_videos=args.max_success_videos,
            camera=args.camera,
            bundle_path=args.bundle,
            error_threshold_m=args.error_threshold,
            tilt_threshold_deg=args.tilt_threshold,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"summarize_run: {exc}", file=sys.stderr)
        return 2
    print(format_markdown_table(payload["rows"]))
    print(json.dumps({
        "counts": payload["counts"],
        "keyframes": len(payload["keyframes"]),
        "videos": len(payload["videos"]),
        "bundle": payload.get("bundle"),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
