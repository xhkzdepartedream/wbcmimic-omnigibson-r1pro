"""任务注册器：显式工厂表与命令行适配器表，不使用动态导入字符串。

本模块是任务类型到组件工厂的唯一选择表。``load_task_components`` 按 ``task_type`` 查表并调用
对应工厂；工厂负责校验该任务支持的初始化策略与参数，未实现时在创建任何仿真对象之前抛出
``UnsupportedInitializationStrategy``。

同一任务还能登记一对命令行适配器（执行与离线评估），供 ``scripts/pipeline/run_task.py`` 与
``scripts/eval/assess_run.py`` 通过 ``--task <task_id>`` 分派；适配器签名固定，
通用入口只负责解析跨任务参数并拼接转发，不出现任何单任务参数或实体名。

依赖方向：只依赖 ``contracts``；具体任务实现经延迟导入引入，避免导入本模块时加载仿真依赖。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from wbog.core.contracts.task_configuration import TaskManifestView
from wbog.core.contracts.task_hooks import TaskComponents


class UnknownTaskTypeError(RuntimeError):
    """任务类型不在注册表中时抛出。

    触发条件是 ``task_type`` 没有对应的工厂。调用方应把它当作配置错误处理，不要回退到
    "猜一个最像的任务"。
    """


TaskBuilder = Callable[[TaskManifestView], TaskComponents]

_TASK_BUILDERS: dict[str, TaskBuilder] = {}


def register_task_components(task_type: str, builder: TaskBuilder) -> None:
    """把一个任务类型的工厂登记到注册表。

    输入:
      · task_type: 任务类型标识，必须与 YAML 的 ``task_type`` 一致。
      · builder: 接收已校验任务配置、返回 ``TaskComponents`` 的工厂。
    失败行为:
      · task_type 为空或 builder 不可调用时抛 ValueError；重复注册同一类型也抛 ValueError，
        避免后注册者悄悄覆盖先注册者。
    """
    if not isinstance(task_type, str) or not task_type:
        raise ValueError("task_type 必须是非空字符串")
    if not callable(builder):
        raise ValueError("builder 必须可调用")
    if task_type in _TASK_BUILDERS:
        raise ValueError(f"任务类型已注册: {task_type}")
    _TASK_BUILDERS[task_type] = builder


def registered_task_types() -> tuple[str, ...]:
    """列出当前已注册的任务类型。

    输出: 返回按名称排序的任务类型元组。
    失败行为: 本方法不做 I/O，正常路径不抛异常。
    """
    return tuple(sorted(_TASK_BUILDERS))


def load_task_components(task_manifest: TaskManifestView) -> TaskComponents:
    """按任务配置装配 `TaskComponents`。

    输入: task_manifest: 已校验的任务配置视图，只需要 ``task_type`` 用于查表。
    输出: 返回该任务装配出的 ``TaskComponents``；其中的工厂仍是延迟调用，本函数不创建仿真对象。
    失败行为:
      · 任务类型未注册时抛 ``UnknownTaskTypeError``；工厂自身抛出的配置错误或
        ``UnsupportedInitializationStrategy`` 原样上抛。
    """
    builder = _TASK_BUILDERS.get(task_manifest.task_type)
    if builder is None:
        raise UnknownTaskTypeError(
            f"未注册的任务类型: {task_manifest.task_type}；已注册: {registered_task_types()}"
        )
    return builder(task_manifest)


def _close_drawer_builder(task_manifest: TaskManifestView) -> TaskComponents:
    """延迟导入并装配关抽屉任务组件。

    输入: task_manifest: 已校验的任务配置视图。
    输出: 返回 ``wbog.tasks.close_drawer.build_close_drawer_components`` 的结果。
    失败行为: 任务实现缺失或配置不受支持时，由被调用方抛出的异常原样上抛。
    """
    from wbog.tasks.close_drawer import build_close_drawer_components

    return build_close_drawer_components(task_manifest)


register_task_components("close_drawer_contact_following", _close_drawer_builder)


def _default_table() -> Mapping[str, TaskBuilder]:
    """返回当前注册表的只读快照，供诊断与测试使用。

    输出: 返回任务类型到工厂的映射副本。
    失败行为: 本方法不做 I/O，正常路径不抛异常。
    """
    return dict(_TASK_BUILDERS)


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
