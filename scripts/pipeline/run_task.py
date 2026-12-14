"""跨任务通用执行入口：解析通用参数并按任务注册表分派给具体任务 runner。

本入口只放跨任务通用的控制、求解器、避障与录帧参数，不含任何单任务参数或实体名；
任务专属参数写在 ``--`` 之后原样转发。除 ``--base-radius`` 外，所有 QP 相关选项的缺省值都是
``None``：缺省一律不转发，由任务层取 ``--qp-preset`` 预设或 ``WholeBodyQpConfig`` 默认值。
如此可避免“CLI 默认值静默覆盖预设”。

用法示例::

    python -m scripts.pipeline.run_task --list-tasks
    python -m scripts.pipeline.run_task --task <task_id> --out outputs/runs/<name>
    python -m scripts.pipeline.run_task --task <task_id> --out <dir> --qp-preset pink_t11
    python -m scripts.pipeline.run_task --task <task_id> --out <dir> -- <任务专属参数...>
    python -m scripts.pipeline.run_task --task <task_id> --lock-base --avoid-base-obstacles

``--qp-preset`` 支持 ``legacy`` / ``daqp`` / ``pink_t11``；显式传的其它 QP 选项会叠加在预设之上。

``--`` 之后的参数原样交给任务执行入口，因此新增任务选项无需改动本文件。
"""
from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path
from typing import Sequence

from wbog.tasks.task_registry import (
    UnknownTaskCliError,
    add_shared_execution_arguments,
    registered_run_tasks,
    shared_execution_arguments,
    strip_passthrough_separator,
    task_run_entry,
)


def build_parser() -> argparse.ArgumentParser:
    """构造通用执行入口的参数解析器。

    输出: 返回配置好跨任务通用参数与注册表选项的 ``ArgumentParser``。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    parser = argparse.ArgumentParser(
        description="跨任务通用执行入口（按任务注册表分派，任务参数走 -- 透传）")
    parser.add_argument("--list-tasks", action="store_true",
                        help="打印支持执行的已注册任务并退出")
    parser.add_argument("--task", default=None, help="任务标识；见 --list-tasks")
    parser.add_argument("--out", default=None, help="运行目录；缺省由任务自身决定")
    parser.add_argument("--demo-out", help="L3 自动启用适用的仿真与解码加速，记录状态并在原场景导出 base MP4。须指定新的 --out 和视频目录")
    parser.add_argument("--qp-config", default=None,
                        help="速度 QP 覆盖 YAML 路径（支持 preset/overrides/frozen）；缺省不传")
    parser.add_argument("--qp-preset", default=None,
                        help="QP 配置预设：legacy / daqp / pink_t11；缺省用任务默认配置")
    parser.add_argument("--qp-backend", default=None,
                        help="QP 求解后端；缺省不传，用预设或 SolverConfig 默认（daqp）")
    parser.add_argument("--manipulability-weight", type=float, default=None,
                        help="可操作度梯度项缩放；缺省不传，用预设或 WholeBodyQpConfig 默认")
    parser.add_argument("--base-weight-cap", type=float, default=None,
                        help="底盘权重乘子上限；缺省不传，用预设或 WholeBodyQpConfig 默认")
    parser.add_argument("--base-weight", type=float, default=None,
                        help="底盘速度正则权重；缺省不传，用预设或 WholeBodyQpConfig 默认")
    parser.add_argument("--waist-weight", type=float, default=None,
                        help="腰部独立速度正则权重；缺省不传，用预设或 WholeBodyQpConfig 默认")
    parser.add_argument("--cap-base-linear", type=float, default=None,
                        help="底盘线速度上限 m/s；缺省不传，用预设或任务自身基线")
    add_shared_execution_arguments(parser)
    parser.add_argument("--camera", default=None,
                        help="取帧相机名；缺省由任务决定默认机位")
    parser.add_argument("--task-config", default=None,
                        help="任务 YAML 路径；优先通过配置文件加载任务默认参数与机位")
    parser.add_argument("--replay-from", default=None,
                        help="从已有运行目录继承已验证参数，仅覆写指定选项")
    parser.add_argument("--require-cache-hit", action="store_true",
                        help="要求前摇缓存必须命中，未命中在启动仿真前立即报错退出")
    parser.add_argument("--source-cache-dir", default=None,
                        help="前摇缓存根目录；命中时跳过前缀恢复与源路径回放，缺省不缓存")
    parser.add_argument("--batch-manifest", default=None,
                        help="批清单 YAML/JSON；同一场景多组配置共享一次冷启动")
    return parser


def build_task_arguments(args: argparse.Namespace) -> list[str]:
    """把已解析的通用参数翻译成任务 runner 的 argv。

    算法与依据:
      · 只有“必须显式传达”的选项才总是转发：``--out`` 与 ``--base-radius``（避障几何，
        无预设语义）。
      · 缺省为 ``None`` 的选项（``--qp-preset``、``--qp-backend``、``--manipulability-weight``、
        ``--base-weight-cap``、``--base-weight``、``--waist-weight``、``--cap-base-linear``、
        ``--camera``）一律不转发：转发就会用本入口的缺省覆盖任务层预设。
    输入: args: ``build_parser`` 的解析结果。
    输出: 返回待拼接透传参数之前的 argv 前缀列表。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    argv: list[str] = []
    if args.out is not None:
        argv += ["--out", str(args.out)]
    for name in ("qp_config", "qp_preset", "qp_backend", "manipulability_weight", "base_weight_cap",
                 "base_weight", "waist_weight", "cap_base_linear", "camera",
                 "task_config", "replay_from",
                 "source_cache_dir", "batch_manifest"):
        value = getattr(args, name)
        if value is not None:
            argv += [f"--{name.replace('_', '-')}", str(value)]
    if getattr(args, "require_cache_hit", False):
        argv.append("--require-cache-hit")
    # 执行开关一律由 task_registry.SHARED_EXECUTION_OPTIONS 驱动，避免三处重复声明。
    argv += shared_execution_arguments(args)
    return argv


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：解析通用参数、拼接透传参数并按任务分派。

    输入: argv: 参数列表；None 时读 ``sys.argv``。
    输出: 返回任务 runner 的退出码。
    失败行为:
      · 既没给 ``--task`` 也没给 ``--list-tasks`` 时由 argparse 以退出码 2 报错；
      · 任务未登记时打印已登记任务并返回 2。
    """
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if args.list_tasks:
        print("\n".join(registered_run_tasks()))
        return 0
    if not args.task:
        parser.error("需要 --task <task_id>；用 --list-tasks 查看已注册任务")
    try:
        entry = task_run_entry(args.task)
    except UnknownTaskCliError as exc:
        print(f"run_task: {exc}", file=sys.stderr)
        return 2
    forwarded = strip_passthrough_separator(extra)
    if args.demo_out is None:
        return int(entry(build_task_arguments(args) + forwarded))

    from scripts.tools import render_demo_videos as demo
    from wbog.runtime.sim.environment import L3_REVIEW

    if args.task not in registered_run_tasks(l3_only=True):
        parser.error("--demo-out 需要使用 L3 单会话的任务")
    if not args.out or not args.demo_out or Path(args.out).resolve() == Path(args.demo_out).resolve():
        parser.error("请分别指定不同的 --out 和 --demo-out 目录")
    if args.camera not in (None, "none") or args.save_all_frames:
        parser.error("--demo-out 不能与执行相机或 --save-all-frames 同用")
    if any(arg.split("=", 1)[0] in {"--out", "--camera", "--resume", "--save-all-frames"}
           for arg in forwarded):
        parser.error("--demo-out 不支持续跑或在 -- 后覆盖输出目录和相机参数")
    for directory in (Path(args.out), Path(args.demo_out)):
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            parser.error(f"同会话出片需要新目录或空目录：{directory}")
    args.record_sim_states = True
    spec = demo.engine.resolve_follow_camera_spec(
        demo.DEFAULT_DEMO_VIEWS, *demo.parse_size(demo.DEFAULT_DEMO_SIZE))
    render = partial(demo.main, [args.out, "--out", args.demo_out, "--task", args.task])
    token = L3_REVIEW.set((spec, render))
    try:
        return int(entry(build_task_arguments(args) + forwarded))
    finally:
        L3_REVIEW.reset(token)


if __name__ == "__main__":
    raise SystemExit(main())
