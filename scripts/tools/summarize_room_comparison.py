"""房间级等预算对照汇总：从两套运行的产物统计合法初态与验收分层计数。

本脚本只读产物 JSON 与排序报告，不导入 OmniGibson，可离线运行。它按 candidate_id
关联采样顺序与排序顺序两套运行，分别统计 PhysX 尝试数、合法初态、生成完成、回放完成、
R05/综合验收通过，以及每个合法初态的筛查耗时、拒绝阶段与原因。所有计数来自实际产物，
不推断、不外推；缺失的产物按未尝试/未完成计数并单独标注。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

STAGE_INIT = "initialization"
STAGE_GENERATION = "generation"
STAGE_REPLAY = "replay"
STAGE_ACCEPTANCE = "acceptance"


def load_json(path: Path) -> Any:
    """读取 JSON 文件；不存在时返回 None。

    输入:
      · path: JSON 文件路径。
    输出:
      · 返回解析对象，文件或目录不存在时返回 None。
    失败行为:
      · 文件存在但内容非法时由 ``json.load`` 抛出 JSONDecodeError。
    """
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def candidate_meta(initialization: dict[str, Any] | None) -> dict[str, Any]:
    """从 initialization.json 提取候选追溯元数据。

    输入:
      · initialization: initialization.json 内容或 None。
    输出:
      · 含 candidate_id、seed、score、rank、order 的字典；无元数据时字段为 None。
    失败行为:
      · 无；输入结构异常时逐项安全读取。
    """
    if not initialization:
        return {"candidate_id": None, "random_seed": None, "score": None,
                "rank": None, "order": None}
    ranked = (initialization.get("sampled_offsets") or {}).get("ranked_candidate") or {}
    return {
        "candidate_id": ranked.get("candidate_id"),
        "random_seed": initialization.get("random_seed") or ranked.get("candidate_seed"),
        "score": ranked.get("candidate_score"),
        "rank": ranked.get("candidate_rank"),
        "order": ranked.get("candidate_order"),
    }


def inspect_run(run_dir: Path) -> dict[str, Any]:
    """检查单个候选的一次运行，返回分层状态与耗时。

    输入:
      · run_dir: 含 generation/ 与 replay/ 子目录的候选运行目录。
    输出:
      · 字典含 initialization/generation/replay/acceptance 各阶段状态、拒绝原因、耗时与元数据。
    失败行为:
      · JSON 内容非法时抛 JSONDecodeError。
    """
    init = load_json(run_dir / STAGE_INIT / "initialization.json")
    gen = load_json(run_dir / STAGE_GENERATION / "summary.json")
    replay = load_json(run_dir / STAGE_REPLAY / "summary.json")
    acceptance = load_json(run_dir / STAGE_GENERATION / "acceptance.json")
    result = {
        **candidate_meta(init),
        "initialization_valid": bool(init.get("valid")) if init else False,
        "rejection_stage": init.get("failure_stage") if init else "missing_initialization",
        "rejection_reason": init.get("reason") if init else "missing_initialization",
        "settle_steps_executed": init.get("settle_steps_executed") if init else None,
        "generation_completed": (
            (acceptance or {}).get("recorded_generation_status") == "COMPLETED"
        ),
        "generation_wall_seconds": gen.get("wall_seconds") if gen else None,
        "replay_completed": bool(replay) and replay.get("status") == "COMPLETED",
        "replay_wall_seconds": replay.get("wall_seconds") if replay else None,
        "acceptance_overall": acceptance.get("overall") if acceptance else None,
        "r05_passed": bool(acceptance) and acceptance.get("overall") == "PASS",
    }
    return result


def summarize(order: list[str], run_root: Path) -> dict[str, Any]:
    """汇总一个顺序下的所有候选运行。

    输入:
      · order: 候选 ID 顺序列表。
      · run_root: 该顺序的运行根目录。
    输出:
      · 含尝试数、各阶段通过数、合法初态筛查耗时与逐候选明细的字典。
    失败行为:
      · 无；缺产物时按未完成计数。
    """
    details = []
    for candidate_id in order:
        detail = inspect_run(run_root / candidate_id)
        detail["candidate_id_in_order"] = candidate_id
        details.append(detail)
    valid = [d for d in details if d["initialization_valid"]]
    screen_times = [d["generation_wall_seconds"] for d in valid
                    if d["generation_wall_seconds"] is not None]
    return {
        "attempted_physx": len(details),
        "valid_initial_states": len(valid),
        "generation_completed": sum(1 for d in details if d["generation_completed"]),
        "replay_completed": sum(1 for d in details if d["replay_completed"]),
        "r05_passed": sum(1 for d in details if d["r05_passed"]),
        "acceptance_overall_counts": _count(d["acceptance_overall"] for d in details),
        "screening_wall_seconds": {
            "count": len(screen_times),
            "mean": sum(screen_times) / len(screen_times) if screen_times else None,
        },
        "rejection_reasons": _count(d["rejection_reason"] for d in details
                                    if not d["initialization_valid"]),
        "details": details,
    }


def _count(values) -> dict[str, int]:
    """统计可哈希值的出现次数。

    输入:
      · values: 可迭代的值。
    输出:
      · 值转字符串后的计数字典。
    失败行为:
      · 无。
    """
    result: dict[str, int] = {}
    for value in values:
        key = str(value)
        result[key] = result.get(key, 0) + 1
    return result


def main() -> None:
    """命令行入口：读排序报告与两套运行目录，写对照汇总 JSON。

    输入:
      · 由 argparse 提供：--comparison-config 指向含 sampled_root/ranked_root/order 的 JSON。
    输出:
      · 写 comparison_summary.json 并打印关键计数。
    失败行为:
      · 配置或运行目录缺失时按未完成计数，不中断。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    config = load_json(args.comparison_config)
    if config is None:
        raise FileNotFoundError(args.comparison_config)
    result = {
        "sampled": summarize(config["sampled_order"], Path(config["sampled_root"])),
        "ranked": summarize(config["ranked_order"], Path(config["ranked_root"])),
        "candidate_count": len(config["sampled_order"]),
        "equal_budget": len(config["sampled_order"]) == len(config["ranked_order"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("sampled:", {k: result["sampled"][k] for k in
                       ("attempted_physx", "valid_initial_states", "generation_completed",
                        "replay_completed", "r05_passed")})
    print("ranked:", {k: result["ranked"][k] for k in
                      ("attempted_physx", "valid_initial_states", "generation_completed",
                       "replay_completed", "r05_passed")})
    print("equal_budget:", result["equal_budget"], "->", args.out)


if __name__ == "__main__":
    main()
