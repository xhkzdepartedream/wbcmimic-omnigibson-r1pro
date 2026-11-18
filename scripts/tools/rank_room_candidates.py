"""房间级候选排序与等预算对照请求生成入口。

本脚本只读几何快照 JSON 与候选池 JSON，不导入 OmniGibson 或 torch，可离线运行。
它按几何风险给位姿已固定的候选排序，并生成采样顺序与排序顺序两套初态请求文件；
两套请求使用完全相同的候选池、种子与物理参数，只有尝试顺序不同，供主 Agent 用
现有 launch_generation 逐候选跑等预算对照。真实几何快照的导出由调用方负责。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from wbog.geometry.candidate_ranking import rank_fixed_candidates


def load_json(path: Path) -> Any:
    """读取 JSON 文件。

    输入:
      · path: JSON 文件路径。
    输出:
      · 返回解析后的对象。
    失败行为:
      · 文件缺失或内容非法时由 ``json.load`` 抛出 OSError／JSONDecodeError。
    """
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def build_candidate_entries(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把候选池条目规范化成排序器输入。

    输入:
      · candidates: 候选列表，每项含 candidate_id、random_seed、object_xy_world_m、
        object_yaw_world_rad、robot_xy_world_m、robot_yaw_world_rad；机器人位姿可缺省，
        缺省时沿用源位姿（用 group_source_poses 的第二组）。
    输出:
      · 含 group_xy_world 与 group_yaw_world 的候选列表。
    失败行为:
      · 候选缺字段时抛 ``ValueError``。
    """
    entries: list[dict[str, Any]] = []
    for index, candidate in enumerate(candidates):
        object_xy = candidate.get("object_xy_world_m")
        robot_xy = candidate.get("robot_xy_world_m")
        if object_xy is None or len(object_xy) != 2:
            raise ValueError(f"候选 {index} 缺 object_xy_world_m")
        entries.append({
            "candidate_id": str(candidate.get("candidate_id", index)),
            "random_seed": candidate.get("random_seed"),
            "group_xy_world": [list(object_xy), list(robot_xy) if robot_xy else None],
            "group_yaw_world": [
                float(candidate.get("object_yaw_world_rad", 0.0)),
                float(candidate.get("robot_yaw_world_rad", 0.0)),
            ],
        })
    return entries


def fill_default_robot_poses(
    entries: list[dict[str, Any]], source_poses: list[np.ndarray]
) -> None:
    """对未给机器人世界 xy 的候选，用源位姿 xy 补齐。

    输入:
      · entries: 候选条目列表，原地修改。
      · source_poses: 两组源世界位姿。
    输出:
      · 无；原地填充 group_xy_world 的机器人项。
    失败行为:
      · 源位姿缺第二组时抛 ``ValueError``。
    """
    if len(source_poses) < 2:
        raise ValueError("缺少机器人源位姿")
    robot_xy = [float(source_poses[1][0, 3]), float(source_poses[1][1, 3])]
    for entry in entries:
        if entry["group_xy_world"][1] is None:
            entry["group_xy_world"][1] = list(robot_xy)


def make_request(
    candidate: dict[str, Any],
    rank: int,
    order_label: str,
    base_parameters: dict[str, Any],
) -> dict[str, Any]:
    """生成一个 ranked_room_task_poses 策略的初态请求。

    输入:
      · candidate: 排序后的候选条目。
      · rank: 尝试序号。
      · order_label: 顺序标签（sampled 或 ranked）。
      · base_parameters: 基础参数（settle_steps、min_source_distance_m 等）。
    输出:
      · 可作为 --initialization-request 的请求字典。
    失败行为:
      · 机器人位姿缺失时抛 ``ValueError``。
    """
    robot_xy = candidate["group_xy_world"][1]
    if robot_xy is None:
        raise ValueError("候选缺机器人世界 xy")
    parameters = dict(base_parameters)
    parameters.update({
        "candidate_id": candidate["candidate_id"],
        "candidate_object_xy_world_m": candidate["group_xy_world"][0],
        "candidate_object_yaw_world_rad": candidate["group_yaw_world"][0],
        "candidate_robot_xy_world_m": robot_xy,
        "candidate_robot_yaw_world_rad": candidate["group_yaw_world"][1],
        "candidate_score": candidate.get("score", 0.0),
        "candidate_rank": int(rank),
        "candidate_order": order_label,
    })
    return {
        "strategy_id": "ranked_room_task_poses",
        "random_seed": candidate.get("random_seed"),
        "parameters": parameters,
    }


def main() -> None:
    """命令行入口：读快照与候选池，写排序报告与两套请求文件。

    输入:
      · 由 argparse 提供；关键参数为 --geometry-snapshot、--candidates、--out-dir、
        --clearance、--tie-break-seed。
    输出:
      · 写 ranked_report.json、requests/sampled/<id>.json、requests/ranked/<id>.json
        与 summary.json；stdout 打印排序顺序与产物路径。
    失败行为:
      · 输入缺失、格式非法或排序失败时抛异常并以非零码退出。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-snapshot", type=Path, required=True,
                        help="几何快照 JSON：group_boxes/static_boxes/group_source_poses")
    parser.add_argument("--candidates", type=Path, required=True, help="候选池 JSON")
    parser.add_argument("--out-dir", type=Path, required=True, help="产物目录")
    parser.add_argument("--clearance", type=float, default=0.05, help="期望净空 m")
    parser.add_argument("--tie-break-seed", type=int, default=0, help="并列打破种子")
    parser.add_argument("--settle-steps", type=int, default=60, help="写入位姿后的 settle 步数")
    parser.add_argument("--min-source-distance", type=float, default=0.3,
                        help="源间距最小阈值 m")
    args = parser.parse_args()

    snapshot = load_json(args.geometry_snapshot)
    raw_candidates = load_json(args.candidates)
    group_boxes = [np.asarray(box, dtype=np.float64) for box in snapshot["group_boxes"]]
    static_boxes = np.asarray(snapshot["static_boxes"], dtype=np.float64)
    source_poses = [np.asarray(p, dtype=np.float64) for p in snapshot["group_source_poses"]]

    entries = build_candidate_entries(raw_candidates)
    fill_default_robot_poses(entries, source_poses)
    ranked = rank_fixed_candidates(
        entries, group_boxes, source_poses, static_boxes,
        clearance_m=args.clearance, tie_break_seed=args.tie_break_seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ranked_report.json").write_text(
        json.dumps(ranked, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    base_parameters = {
        "settle_steps": args.settle_steps,
        "min_source_distance_m": args.min_source_distance,
    }
    sampled_dir = args.out_dir / "requests" / "sampled"
    ranked_dir = args.out_dir / "requests" / "ranked"
    sampled_dir.mkdir(parents=True, exist_ok=True)
    ranked_dir.mkdir(parents=True, exist_ok=True)
    sampled_entries = list(entries)  # 采样顺序即候选池原始顺序，不按 id 重排
    for label, sequence, directory in (
        ("sampled", sampled_entries, sampled_dir),
        ("ranked", ranked["candidates"], ranked_dir),
    ):
        for rank, candidate in enumerate(sequence):
            request = make_request(candidate, rank, label, base_parameters)
            (directory / f"{candidate['candidate_id']}.json").write_text(
                json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    summary = {
        "candidate_count": len(entries),
        "sampled_order": [c["candidate_id"] for c in sampled_entries],
        "ranked_order": ranked["ranked_order"],
        "original_order": ranked["original_order"],
        "clearance_m": args.clearance,
        "geometry_snapshot": str(args.geometry_snapshot),
        "candidate_pool": str(args.candidates),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("sampled order:", summary["sampled_order"])
    print("ranked order:", summary["ranked_order"])
    print("artifacts:", args.out_dir)


if __name__ == "__main__":
    main()
