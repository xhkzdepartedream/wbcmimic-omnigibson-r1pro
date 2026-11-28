"""跨任务通用执行入口：解析通用参数并按任务注册表分派给具体任务 runner。

本入口只放跨任务通用的控制、求解器、避障与录帧参数，不含任何单任务参数或实体名；
任务专属参数写在 ``--`` 之后原样转发。默认值与 ``WholeBodyQpConfig`` / ``SolverConfig``
的已验证默认值一致；唯一例外是 ``--cap-base-linear``：缺省不传，由任务沿用自身基线，
避免用一个任务的线速上限静默覆盖另一个任务。

用法示例::

    python -m scripts.pipeline.run_task --list-tasks
    python -m scripts.pipeline.run_task --task <task_id> --out outputs/runs/<name>
    python -m scripts.pipeline.run_task --task <task_id> --out <dir> -- <任务专属参数...>
    python -m scripts.pipeline.run_task --task <task_id> --lock-base --avoid-base-obstacles

``--`` 之后的参数原样交给任务执行入口，因此新增任务选项无需改动本文件。
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from wbog.tasks.task_registry import (
    UnknownTaskCliError,
    registered_run_tasks,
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
    parser.add_argument("--qp-backend", default="osqp",
                        help="QP 求解后端；默认 osqp（与 SolverConfig 默认一致）")
    parser.add_argument("--manipulability-weight", type=float, default=1.0,
                        help="可操作度梯度项缩放；默认 1.0（与 WholeBodyQpConfig 默认一致）")
    parser.add_argument("--base-weight-cap", type=float, default=1000.0,
                        help="底盘权重乘子上限；默认 1000.0（与 WholeBodyQpConfig 默认一致）")
    parser.add_argument("--base-weight", type=float, default=0.01,
                        help="底盘速度正则权重；默认 0.01（即 y_weight 默认值）")
    parser.add_argument("--waist-weight", type=float, default=None,
                        help="腰部独立速度正则权重；缺省沿用任务基线")
    parser.add_argument("--cap-base-linear", type=float, default=None,
                        help="底盘线速度上限 m/s；缺省不传，由任务沿用自身基线")
    parser.add_argument("--approach-replay", action="store_true",
                        help="按下发帧重放接近段，不做单目标伺服；默认关闭")
    parser.add_argument("--avoid-base-obstacles", action="store_true",
                        help="开启底盘二维避障半空间约束；默认关闭")
    parser.add_argument("--base-radius", type=float, default=0.40,
                        help="底盘避障半径（米）；默认 0.40")
    parser.add_argument("--no-track-left", action="store_true",
                        help="左手不作为 QP 跟踪约束")
    parser.add_argument("--no-track-right", action="store_true",
                        help="右手不作为 QP 跟踪约束")
    parser.add_argument("--lock-base", action="store_true",
                        help="底盘三轴速度锁死为 0，仅求解手臂")
    parser.add_argument("--camera", default=None,
                        help="取帧相机名；缺省由任务决定默认机位")
    parser.add_argument("--save-all-frames", action="store_true",
                        help="每步保存外部相机帧，便于导出连续视频")
    return parser


def build_task_arguments(args: argparse.Namespace) -> list[str]:
    """把已解析的通用参数翻译成任务 runner 的 argv。

    算法与依据:
      · 只有“必须显式传达”的选项才总是转发：缺省值本身就等于 ``WholeBodyQpConfig``
        的已验证默认值，转发与不转发等价，转发出来便于运行日志复盘。
      · 缺省为 ``None`` 的选项（``--waist-weight``、``--cap-base-linear``、``--camera``）
        一律不转发，避免用本入口的缺省覆盖任务自身基线。
    输入: args: ``build_parser`` 的解析结果。
    输出: 返回待拼接透传参数之前的 argv 前缀列表。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    argv: list[str] = []
    if args.out is not None:
        argv += ["--out", str(args.out)]
    argv += [
        "--qp-backend", str(args.qp_backend),
        "--manipulability-weight", str(args.manipulability_weight),
        "--base-weight-cap", str(args.base_weight_cap),
        "--base-weight", str(args.base_weight),
        "--base-radius", str(args.base_radius),
    ]
    for name in ("waist_weight", "cap_base_linear", "camera"):
        value = getattr(args, name)
        if value is not None:
            argv += [f"--{name.replace('_', '-')}", str(value)]
    for name in ("approach_replay", "avoid_base_obstacles", "no_track_left",
                 "no_track_right", "lock_base", "save_all_frames"):
        if getattr(args, name):
            argv.append(f"--{name.replace('_', '-')}")
    return argv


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
    return int(entry(build_task_arguments(args) + _strip_separator(extra)))


if __name__ == "__main__":
    raise SystemExit(main())
