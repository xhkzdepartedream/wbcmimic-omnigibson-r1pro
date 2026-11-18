"""任务注册器：显式工厂表，不使用动态导入字符串。

本模块是任务类型到组件工厂的唯一选择表。``load_task_components`` 按 ``task_type`` 查表并调用
对应工厂；工厂负责校验该任务支持的初始化策略与参数，未实现时在创建任何仿真对象之前抛出
``UnsupportedInitializationStrategy``。

依赖方向：只依赖 ``contracts``；具体任务实现经延迟导入引入，避免导入本模块时加载仿真依赖。
"""
from __future__ import annotations

from typing import Callable, Mapping

from wbog.contracts.task_configuration import TaskManifestView
from wbog.contracts.task_hooks import TaskComponents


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
    输出:
      · 无返回值。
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

    输入:
      · 无外部输入。
    输出:
      · 返回按名称排序的任务类型元组。
    失败行为:
      · 本方法不做 I/O，正常路径不抛异常。
    """
    return tuple(sorted(_TASK_BUILDERS))


def load_task_components(task_manifest: TaskManifestView) -> TaskComponents:
    """按任务配置装配 `TaskComponents`。

    输入:
      · task_manifest: 已校验的任务配置视图，只需要 ``task_type`` 用于查表。
    输出:
      · 返回该任务装配出的 ``TaskComponents``；其中的工厂仍是延迟调用，本函数不创建仿真对象。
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

    输入:
      · task_manifest: 已校验的任务配置视图。
    输出:
      · 返回 ``wbog.tasks.close_drawer.build_close_drawer_components`` 的结果。
    失败行为:
      · 任务实现缺失或配置不受支持时，由被调用方抛出的异常原样上抛。
    """
    from wbog.tasks.close_drawer import build_close_drawer_components

    return build_close_drawer_components(task_manifest)


register_task_components("close_drawer_contact_following", _close_drawer_builder)


def _default_table() -> Mapping[str, TaskBuilder]:
    """返回当前注册表的只读快照，供诊断与测试使用。

    输入:
      · 无外部输入。
    输出:
      · 返回任务类型到工厂的映射副本。
    失败行为:
      · 本方法不做 I/O，正常路径不抛异常。
    """
    return dict(_TASK_BUILDERS)
