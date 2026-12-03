"""任务注册器：命令行适配器表，不使用动态导入字符串。

本模块只维护 ``task_id`` 到一对命令行适配器的映射（执行与离线评估），供
``scripts/pipeline/run_task.py`` 与 ``scripts/eval/assess_run.py`` 通过 ``--task <task_id>`` 分派；
适配器签名固定，通用入口只负责解析跨任务参数并拼接转发，不出现任何单任务参数或实体名。

任务类型到组件工厂的查表与插件装配已随关抽屉纵切归档（见
``deprecated/legacy_close_drawer_pipeline_20261127/``）；当前任务入口一律经本模块的适配器表登记，
导入本模块不会加载仿真依赖。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence


@dataclass(frozen=True)
class AssessmentOutcome:
    """任务离线评估器的返回物：判定载荷、落盘路径与是否通过。"""

    payload: Mapping[str, Any]
    out_path: str | None
    passed: bool


TaskRunEntry = Callable[[Sequence[str]], int]
TaskAssessEntry = Callable[[str, Sequence[str]], AssessmentOutcome]


class UnknownTaskCliError(RuntimeError):
    """任务没有登记命令行适配器时抛出。

    触发条件是 ``task_id`` 不在对应适配器表中；调用方应报配置错误并列出已注册任务，
    不要猜测一个最像的任务。
    """


_TASK_RUN_ENTRIES: dict[str, TaskRunEntry] = {}
_TASK_ASSESS_ENTRIES: dict[str, TaskAssessEntry] = {}


def register_task_cli(
    task_id: str,
    *,
    run: TaskRunEntry | None = None,
    assess: TaskAssessEntry | None = None,
) -> None:
    """登记一个任务的命令行执行与离线评估适配器。

    输入:
      · task_id: 任务标识，与 ``--task`` 取值一致。
      · run: 执行适配器，签名为 ``run(argv) -> 退出码``；argv 为通用参数与 ``--`` 透传参数拼接。
      · assess: 评估适配器，签名为 ``assess(run_dir, argv) -> AssessmentOutcome``。
    失败行为:
      · task_id 为空、两个适配器都未给、适配器不可调用或重复登记同一任务时抛 ``ValueError``。
    """
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id 必须是非空字符串")
    if run is None and assess is None:
        raise ValueError("run 与 assess 至少要给一个")
    for label, entry in (("run", run), ("assess", assess)):
        if entry is not None and not callable(entry):
            raise ValueError(f"{label} 适配器必须可调用")
    if run is not None and task_id in _TASK_RUN_ENTRIES:
        raise ValueError(f"任务执行入口已登记: {task_id}")
    if assess is not None and task_id in _TASK_ASSESS_ENTRIES:
        raise ValueError(f"任务评估入口已登记: {task_id}")
    if run is not None:
        _TASK_RUN_ENTRIES[task_id] = run
    if assess is not None:
        _TASK_ASSESS_ENTRIES[task_id] = assess


def registered_run_tasks() -> tuple[str, ...]:
    """列出已登记执行入口的任务标识。

    输出: 返回按名称排序的任务标识元组。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    return tuple(sorted(_TASK_RUN_ENTRIES))


def registered_assess_tasks() -> tuple[str, ...]:
    """列出已登记离线评估入口的任务标识。

    输出: 返回按名称排序的任务标识元组。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    return tuple(sorted(_TASK_ASSESS_ENTRIES))


def task_run_entry(task_id: str) -> TaskRunEntry:
    """按任务标识取出执行适配器。

    输入: task_id: 任务标识。
    输出: 返回该任务的执行适配器。
    失败行为: 未登记时抛 ``UnknownTaskCliError`` 并列出已登记任务。
    """
    entry = _TASK_RUN_ENTRIES.get(task_id)
    if entry is None:
        raise UnknownTaskCliError(
            f"未登记执行入口的任务: {task_id}；已登记: {registered_run_tasks()}")
    return entry


def task_assess_entry(task_id: str) -> TaskAssessEntry:
    """按任务标识取出离线评估适配器。

    输入: task_id: 任务标识。
    输出: 返回该任务的评估适配器。
    失败行为: 未登记时抛 ``UnknownTaskCliError`` 并列出已登记任务。
    """
    entry = _TASK_ASSESS_ENTRIES.get(task_id)
    if entry is None:
        raise UnknownTaskCliError(
            f"未登记评估入口的任务: {task_id}；已登记: {registered_assess_tasks()}")
    return entry


def _pnp_lunchbox_run_entry(argv: Sequence[str]) -> int:
    """延迟导入并执行 PnP 增广入口。

    输入: argv: 通用参数与透传参数拼接出的命令行参数。
    输出: 执行完成返回 0。
    失败行为: 任务入口自身抛出的参数错误或仿真错误原样上抛。
    """
    from wbog.tasks.pnp_lunchbox.execution.run_augmented import main as run_main

    return int(run_main(argv) or 0)


def _pnp_lunchbox_assess_entry(run_dir: str, argv: Sequence[str]) -> AssessmentOutcome:
    """延迟导入并执行 PnP 离线碰撞判定。

    输入: run_dir: 待评估运行目录；argv: 评估器透传参数（如 ``--geom``）。
    输出: 返回含判定载荷、落盘路径与是否通过的 ``AssessmentOutcome``。
    失败行为: 几何缺失或参数非法时由评估器抛 ``ValueError`` / ``OSError``。
    """
    from wbog.tasks.pnp_lunchbox.assessment.collision import assess_with_overrides

    return assess_with_overrides(run_dir, argv)


register_task_cli(
    "pnp_lunchbox",
    run=_pnp_lunchbox_run_entry,
    assess=_pnp_lunchbox_assess_entry,
)
