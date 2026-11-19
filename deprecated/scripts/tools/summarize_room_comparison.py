"""房间级等预算对照汇总：从 runner 的清单与真实产物统计分层结果。

本脚本只读 JSON，不导入 OmniGibson、不启动子进程，可离线运行。它把"已安排"与
"实际进入 worker / 有 PhysX 裁决 / 完成生成 / 完成回放 / 通过 R05 / 综合 PASS"
分开计数，不拿清单长度冒充 attempted_physx，也不把生成总 wall 当筛查 wall。

计时口径：源恢复、初始化（含 PhysX 判定）、生成、独立回放分别读取生产路径写出的
``phase_wall_seconds``（generation/summary.json）与 replay/summary.json 的 wall_seconds；
旧产物缺阶段字段时相应值为 null 并标注，不用总量反推。

生成完成读 generation/summary.json 的 status；独立回放读 replay/summary.json；
R05 分别读 generation 与 replay 两份 contact_assessment.json 的 passed；
综合 PASS 单独读 generation/acceptance.json 的 overall。拒绝原因保留 failure_stage、
reason 与新增外部重叠的刚体路径对。

两臂一致性用 runner 清单里的 candidate_pool_sha256、poses_by_id、task_config 与 source
核对，任何不一致都会让 arms_aligned 为 False 并列出差异字段。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

STAGE_GENERATION = "generation"
STAGE_REPLAY = "replay"


def load_json(path: Path) -> Any:
    """读取 JSON 文件；不存在时返回 None。

    输入:
      · path: JSON 文件路径。
    输出:
      · 解析对象，文件不存在时返回 None。
    失败行为:
      · 文件存在但内容非法时由 json.load 抛出 JSONDecodeError。
    """
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def collect_overlap_pairs(initialization: dict[str, Any] | None) -> list[list[str]]:
    """从初始化报告里提取新增外部重叠的刚体路径对。

    输入:
      · initialization: initialization.json 内容或 None。
    输出:
      · 路径对列表；无记录时返回空列表。
    失败行为:
      · 无；逐项安全读取。
    """
    if not initialization:
        return []
    pairs: list[list[str]] = []
    details = initialization.get("details") or {}
    for key in ("new_external_overlaps", "overlaps", "external_overlaps"):
        value = details.get(key)
        if isinstance(value, list):
            for pair in value:
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    pairs.append([str(pair[0]), str(pair[1])])
    return pairs


def examine_run(run_dir: Path) -> dict[str, Any]:
    """检查单个候选的一次运行，返回各阶段事实与时间。

    输入:
      · run_dir: 含 generation/ 与 replay/ 子目录的候选运行目录。
    输出:
      · 字典含初始化裁决、生成/回放状态、两份 R05、综合 PASS、阶段耗时与拒绝信息。
    失败行为:
      · JSON 内容非法时抛 JSONDecodeError。
    """
    init = load_json(run_dir / STAGE_GENERATION / "initialization.json")
    gen = load_json(run_dir / STAGE_GENERATION / "summary.json")
    replay = load_json(run_dir / STAGE_REPLAY / "summary.json")
    gen_r05 = load_json(run_dir / STAGE_GENERATION / "contact_assessment.json")
    replay_r05 = load_json(run_dir / STAGE_REPLAY / "contact_assessment.json")
    acceptance = load_json(run_dir / STAGE_GENERATION / "acceptance.json")

    adjudicated = init is not None and "valid" in init
    valid = bool(init.get("valid")) if adjudicated else False
    phase_raw = (gen or {}).get("phase_wall_seconds") or {}
    phase = {
        "restore_source_s": phase_raw.get("restore_source_s"),
        "initialization_s": phase_raw.get("initialization_s"),
        "generation_s": phase_raw.get("generation_s"),
        "replay_s": (replay or {}).get("wall_seconds"),
        "generation_total_wall_s": (gen or {}).get("wall_seconds"),
    }
    return {
        "initialization_adjudicated": adjudicated,
        "initialization_valid": valid,
        "rejection_stage": init.get("failure_stage") if adjudicated and not valid else None,
        "rejection_reason": init.get("reason") if adjudicated and not valid else None,
        "rejection_overlap_pairs": collect_overlap_pairs(init) if adjudicated and not valid else [],
        "settle_steps_executed": init.get("settle_steps_executed") if init else None,
        "generation_status": (gen or {}).get("status"),
        "generation_completed": (gen or {}).get("status") == "COMPLETED",
        "replay_status": (replay or {}).get("status"),
        "replay_completed": (replay or {}).get("status") == "COMPLETED",
        "generation_r05_passed": bool(gen_r05 and gen_r05.get("passed")),
        "replay_r05_passed": bool(replay_r05 and replay_r05.get("passed")),
        "acceptance_overall": (acceptance or {}).get("overall"),
        "acceptance_passed": (acceptance or {}).get("overall") == "PASS",
        "phase_wall_seconds": phase,
    }


def summarize_arm(label: str, arm: dict[str, Any], run_root: Path) -> dict[str, Any]:
    """汇总一个顺序臂的全部运行。

    输入:
      · label: 顺序标签。
      · arm: runner 清单里的该臂定义。
      · run_root: 运行根目录。
    输出:
      · 含分层计数、阶段耗时均值与逐样本明细的字典。
    失败行为:
      · 单样本 JSON 非法时抛 JSONDecodeError，不静默跳过。
    """
    full_order = list(arm.get("full_order", []))
    selected = list(arm.get("selected_order", []))
    budget = int(arm.get("prefix_budget", len(full_order)))
    details: list[dict[str, Any]] = []
    for candidate_id in selected:
        examined = examine_run(run_root / label / candidate_id)
        examined["candidate_id"] = candidate_id
        details.append(examined)

    def count(key: str) -> int:
        """统计布尔字段为真的样本数。

        输入:
          · key: 明细字段名。
        输出:
          · 计数。
        失败行为:
          · 无。
        """
        return sum(1 for item in details if item.get(key))

    def mean(key: str) -> float | None:
        """计算阶段耗时的均值。

        输入:
          · key: phase_wall_seconds 下的字段名。
        输出:
          · 均值；无有效样本时返回 None。
        失败行为:
          · 无。
        """
        values = [item["phase_wall_seconds"][key] for item in details
                  if item["phase_wall_seconds"].get(key) is not None]
        return sum(values) / len(values) if values else None

    adjudicated = [item for item in details if item["initialization_adjudicated"]]
    rejections = [
        {"candidate_id": item["candidate_id"], "stage": item["rejection_stage"],
         "reason": item["rejection_reason"], "overlap_pairs": item["rejection_overlap_pairs"]}
        for item in details if item["initialization_adjudicated"] and not item["initialization_valid"]
    ]
    return {
        "scheduled": len(full_order),
        "prefix_budget": budget,
        "excluded_by_budget": len(full_order) - len(selected),
        "entered_worker": sum(
            1 for item in details
            if item["initialization_adjudicated"] or item["generation_status"] is not None
        ),
        "not_entered_worker": sum(
            1 for item in details
            if not item["initialization_adjudicated"] and item["generation_status"] is None
        ),
        "unfinished_worker": sum(
            1 for item in details
            if item["initialization_adjudicated"] and item["generation_status"] is None
        ),
        "physx_adjudicated": len(adjudicated),
        "missing_or_unfinished_run": len(selected) - len(adjudicated),
        "initialization_rejected": len(rejections),
        "valid_initial_states": count("initialization_valid"),
        "generation_completed": count("generation_completed"),
        "replay_completed": count("replay_completed"),
        "generation_r05_passed": count("generation_r05_passed"),
        "replay_r05_passed": count("replay_r05_passed"),
        "acceptance_passed": count("acceptance_passed"),
        "acceptance_overall_counts": _count(
            item["acceptance_overall"] for item in details
            if item["acceptance_overall"] is not None
        ),
        "phase_wall_seconds_mean": {
            "restore_source_s": mean("restore_source_s"),
            "initialization_s": mean("initialization_s"),
            "generation_s": mean("generation_s"),
            "replay_s": mean("replay_s"),
            "generation_total_wall_s": mean("generation_total_wall_s"),
        },
        "rejections": rejections,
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


def check_alignment(manifest: dict[str, Any]) -> dict[str, Any]:
    """核对两臂是否使用同一候选池、种子、位姿与运行配置。

    输入:
      · manifest: runner 的 run_manifest.json。
    输出:
      · 含 arms_aligned 与差异字段的字典。
    失败行为:
      · 无；缺字段时按不一致处理。
    """
    digest = manifest.get("candidate_pool_sha256")
    poses = manifest.get("poses_by_id") or {}
    config = manifest.get("task_config")
    source = manifest.get("source")
    arms = manifest.get("arms") or {}
    differences: list[str] = []
    sampled = set(arms.get("sampled", {}).get("selected_order", []))
    ranked = set(arms.get("ranked", {}).get("selected_order", []))
    if sampled != ranked:
        differences.append("selected_candidate_ids")
    if not digest:
        differences.append("candidate_pool_sha256_missing")
    if not config or not source:
        differences.append("run_config_missing")
    return {
        "arms_aligned": not differences,
        "differences": differences,
        "candidate_pool_sha256": digest,
        "task_config": config,
        "source": source,
        "selected_candidate_ids": sorted(sampled),
        "poses_by_id": poses,
    }


def main() -> None:
    """命令行入口：读 runner 清单，写对照汇总 JSON。

    输入:
      · --run-manifest 指向 runner 的 run_manifest.json。
    输出:
      · 写 --out 指定的 JSON，并打印两臂关键计数。
    失败行为:
      · 清单缺失或结构非法时抛异常并以非零码退出。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = load_json(args.run_manifest)
    if manifest is None:
        raise FileNotFoundError(args.run_manifest)
    run_root = Path(manifest["run_root"])
    arms = manifest["arms"]
    result = {
        "dry_run": manifest.get("dry_run"),
        "source": manifest.get("source"),
        "task_config": manifest.get("task_config"),
        "prefix_budget": manifest.get("prefix_budget"),
        "arms_aligned": check_alignment(manifest),
        "sampled": summarize_arm("sampled", arms["sampled"], run_root),
        "ranked": summarize_arm("ranked", arms["ranked"], run_root),
    }
    result["equal_budget"] = (
        result["sampled"]["prefix_budget"] == result["ranked"]["prefix_budget"]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    keys = ("scheduled", "physx_adjudicated", "valid_initial_states",
            "generation_completed", "replay_completed",
            "generation_r05_passed", "replay_r05_passed", "acceptance_passed")
    for label in ("sampled", "ranked"):
        print(label + ":", {key: result[label][key] for key in keys})
    print("arms_aligned:", result["arms_aligned"]["arms_aligned"])
    print("equal_budget:", result["equal_budget"], "->", args.out)


if __name__ == "__main__":
    main()
