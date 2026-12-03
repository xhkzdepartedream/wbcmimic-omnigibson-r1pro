"""R05 关抽屉任务组件：运行时、初态器、离线判定器与存档布局。

本包只装配任务组件，不创建仿真对象、不导入 OmniGibson 或 torch。
``build_close_drawer_components`` 是延迟工厂：返回的 ``runtime_factory`` 与
``initializer_factory`` 只在被调用时才构造实例，供副手在 ``task_registry`` 注册。
"""
from __future__ import annotations

from typing import Callable

from wbog.core.contracts.task_configuration import TaskManifestView
from wbog.core.contracts.task_hooks import (
    TaskComponents,
    TaskInitializer,
    TaskRuntime,
    validate_initialization_strategy,
)
from wbog.core.contracts.trajectory_records import TaskArtifactLayout

from .initialization import CloseDrawerInitializer
from .scene_binding import CloseDrawerArtifactLayout, CloseDrawerRuntime
from .trajectory_assessment import CloseDrawerEvaluator


def build_close_drawer_components(
    task_manifest: TaskManifestView,
) -> TaskComponents:
    """装配关抽屉任务的四件套，实例延迟创建。

    输入: task_manifest: 已校验的任务配置清单。
    输出: 返回 ``TaskComponents``：两个延迟工厂、一个离线判定器与一个存档布局。
    失败行为: 策略未实现时在装配阶段立即抛 ``UnsupportedInitializationStrategy``，
    早于任何仿真对象创建；清单其它字段仍由工厂在调用时校验。
    """
    validate_initialization_strategy(task_manifest.initialization.strategy_id)

    def runtime_factory(manifest: TaskManifestView) -> TaskRuntime:
        """延迟创建场景运行时。

        输入: manifest: 已校验任务配置。
        输出: 返回 ``CloseDrawerRuntime`` 实例。
        失败行为: 本工厂不启动仿真，正常路径不抛异常。
        """
        return CloseDrawerRuntime()

    def initializer_factory(manifest: TaskManifestView) -> TaskInitializer:
        """延迟创建初态改动器。

        输入: manifest: 已校验任务配置。
        输出: 返回持有该清单参数的 ``CloseDrawerInitializer`` 实例。
        失败行为: 本工厂不启动仿真，正常路径不抛异常。
        """
        return CloseDrawerInitializer(manifest)

    artifact_layout = CloseDrawerArtifactLayout()
    return TaskComponents(
        runtime_factory=runtime_factory,
        initializer_factory=initializer_factory,
        evaluator=CloseDrawerEvaluator(),
        artifact_layout=artifact_layout,
    )


__all__ = [
    "CloseDrawerRuntime",
    "CloseDrawerInitializer",
    "CloseDrawerEvaluator",
    "CloseDrawerArtifactLayout",
    "build_close_drawer_components",
]
