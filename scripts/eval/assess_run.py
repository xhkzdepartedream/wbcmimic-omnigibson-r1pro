"""跨任务离线评估入口：按任务注册表分派给具体任务的评估器，并可选串联三视角可见性门禁。

本入口只读磁盘上的运行目录，不启动仿真，也不含任何单任务参数或实体名；任务专属
评估参数写在 ``--`` 之后原样转发。退出码按判定结果给出：``passed=True`` 返回 0，
``passed=False`` 返回 1，参数或任务选择错误返回 2，便于批处理脚本直接串联。

用法示例::

    python -m scripts.eval.assess_run --list-tasks
    python -m scripts.eval.assess_run --task <task_id> <run_dir>
    python -m scripts.eval.assess_run --task <task_id> <run_dir> --out /tmp/assess.json
    python -m scripts.eval.assess_run --task <task_id> <run_dir> --visibility --urdf /path/to/r1pro.urdf
    python -m scripts.eval.assess_run --task <task_id> <run_dir> -- <任务专属参数...>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from wbog.data.storage.json_files import write_json
from wbog.evaluation.visibility import assess_run_visibility
from wbog.tasks.task_registry import (
    UnknownTaskCliError,
    registered_assess_tasks,
    task_assess_entry,
)


def build_parser() -> argparse.ArgumentParser:
    """构造离线评估入口的参数解析器。

    输出: 返回配置好注册表选项、输出选项与可选可见性门禁选项的 ``ArgumentParser``。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    parser = argparse.ArgumentParser(
        description="跨任务离线评估入口（按任务注册表分派，任务参数走 -- 透传）")
    parser.add_argument("--list-tasks", action="store_true",
                        help="打印支持离线评估的已注册任务并退出")
    parser.add_argument("--task", default=None, help="任务标识；见 --list-tasks")
    parser.add_argument("run_dir", nargs="?", default=None, help="待评估运行目录")
    parser.add_argument("--out", default=None,
                        help="评估结果 JSON 路径；缺省由任务评估器决定")
    parser.add_argument("--visibility", action="store_true",
                        help="额外运行纯 CPU 三视角视锥可见性门禁并联合判定 passed；默认关闭")
    parser.add_argument("--urdf", default=None,
                        help="可见性门禁所用的 R1Pro URDF 路径；缺省按环境变量与平台路径自动探测")
    parser.add_argument("--target-half-extents", default=None,
                        help="目标半尺寸 hx,hy,hz（米，逗号分隔）；给定后按 center ∪ 8 角点正式口径判定")
    parser.add_argument("--min-any-view-ratio", type=float, default=0.5,
                        help="三视角联合在框率通过线（默认 0.5）")
    parser.add_argument("--visibility-out", default=None,
                        help="可见性评估结果 JSON 路径；缺省写 <run_dir>/visibility_assessment.json")
    return parser


def _parse_half_extents(raw: str | None) -> tuple[float, float, float] | None:
    """解析逗号分隔的三维半尺寸字符串。"""
    if raw is None or not str(raw).strip():
        return None
    parts = [item.strip() for item in str(raw).split(",") if item.strip()]
    if len(parts) != 3:
        raise ValueError(f"--target-half-extents 需为 3 个逗号分隔数值，实际 {raw!r}")
    values = tuple(float(item) for item in parts)
    if any(val < 0.0 for val in values):
        raise ValueError(f"--target-half-extents 不能为负，实际 {values!r}")
    return values


def _resolve_default_urdf(explicit_urdf: str | None) -> str:
    """定位 R1Pro URDF 路径：显式参数 > WBOG_R1PRO_URDF > BEHAVIOR 资产目录探测。"""
    if explicit_urdf:
        path = Path(explicit_urdf).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"指定的 URDF 文件不存在: {path}")
        return str(path)
    env_urdf = os.environ.get("WBOG_R1PRO_URDF")
    if env_urdf and Path(env_urdf).is_file():
        return env_urdf
    candidates: list[Path] = []
    from wbog.runtime.sim.environment import behavior_learning_root

    learning_root = behavior_learning_root()
    if learning_root:
        behavior_root = Path(learning_root).resolve().parents[2]
        candidates.append(behavior_root)
    env_root = os.environ.get("BEHAVIOR_1K_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    for root in candidates:
        for rel in (
            "datasets/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf",
            "datasets/og_dataset/robots/r1pro/urdf/r1pro.urdf",
            "OmniGibson/omnigibson/data/og_dataset/robots/r1pro/urdf/r1pro.urdf",
        ):
            probe = root / rel
            if probe.is_file():
                return str(probe)
    raise FileNotFoundError("未能自动找到 R1Pro URDF，请通过 --urdf 显式指定")


def _default_pose_provider(urdf_path: str | None) -> Callable[[Any, Any], dict[str, Any]]:
    """按 URDF 构造纯 CPU 三视角外参计算回调。"""
    resolved = _resolve_default_urdf(urdf_path)
    from wbog.runtime.robots.r1pro_kinematics import R1ProKinematicModel
    from wbog.runtime.sim.camera_specs import compute_r1pro_triview_poses_offline

    model = R1ProKinematicModel(resolved)
    return lambda base_poses, q21: compute_r1pro_triview_poses_offline(model, base_poses, q21)


def _strip_separator(extra: Sequence[str]) -> list[str]:
    """去掉 ``parse_known_args`` 留在余参首位的字面 ``--``。

    算法与依据:
      · argparse 把首个 ``--`` 之后的参数全部当作位置参数，因此余参可能以 ``--`` 开头；
        原样拼给下游 ``parse_args`` 会让下游把后面的选项误判为位置参数并报错。
    输入: extra: ``parse_known_args`` 返回的余参序列。
    输出: 去掉首个 ``--`` 后的新列表，不修改输入。
    """
    forwarded = list(extra)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    return forwarded


def main(argv: Sequence[str] | None = None, *,
         pose_provider: Callable[[Any, Any], dict[str, Any]] | None = None) -> int:
    """命令行入口：分派离线评估、按需串联三视角可见性门禁并按判定结果给退出码。

    输入:
      · argv: 参数列表；None 时读 ``sys.argv``。
      · pose_provider: 可选外参计算回调，仅用于离线单测注入，缺省按 URDF 构造。
    输出: 联合判定 ``passed`` 为真返回 0，为假返回 1。
    失败行为:
      · 缺 ``--task``/``run_dir`` 时由 argparse 以退出码 2 报错；
      · 任务未登记或可见性参数/文件缺失时打印错误并返回 2。
    """
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.list_tasks:
        print("\n".join(registered_assess_tasks()))
        return 0
    if not args.task or args.run_dir is None:
        parser.error("需要 --task <task_id> 与 run_dir；用 --list-tasks 查看已注册任务")
    try:
        entry = task_assess_entry(args.task)
    except UnknownTaskCliError as exc:
        print(f"assess_run: {exc}", file=sys.stderr)
        return 2
    forwarded = _strip_separator(extra)
    if args.out is not None:
        forwarded += ["--out", str(args.out)]
    outcome = entry(args.run_dir, forwarded)
    overall_passed = bool(outcome.passed)
    summary: dict[str, Any] = {
        "task": args.task,
        "run_dir": args.run_dir,
        "out": outcome.out_path,
        "passed": overall_passed,
        "assessment": dict(outcome.payload),
    }
    if args.visibility:
        try:
            half_extents = _parse_half_extents(args.target_half_extents)
            provider = pose_provider or _default_pose_provider(args.urdf)
            vis_report = assess_run_visibility(
                args.run_dir,
                pose_provider=provider,
                target_half_extents=half_extents,
                min_any_view_ratio=float(args.min_any_view_ratio),
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"assess_run: 可见性评估失败: {exc}", file=sys.stderr)
            return 2
        vis_out = args.visibility_out or str(Path(args.run_dir) / "visibility_assessment.json")
        write_json(vis_out, vis_report)
        overall_passed = bool(outcome.passed and vis_report["passed"])
        summary["passed"] = overall_passed
        summary["visibility_out"] = vis_out
        summary["visibility"] = vis_report
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
