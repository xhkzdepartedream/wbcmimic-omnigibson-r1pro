"""R05 关抽屉任务组件：运行时、初态器、离线判定器与存档布局。

本包只装配任务组件，不创建仿真对象、不导入 OmniGibson 或 torch。
``build_close_drawer_components`` 是延迟工厂：返回的 ``runtime_factory`` 与
``initializer_factory`` 只在被调用时才构造实例，供副手在 ``task_registry`` 注册。
"""
from __future__ import annotations

from typing import Callable

from wbog.contracts.task_configuration import TaskManifestView
from wbog.contracts.task_hooks import TaskComponents, TaskInitializer, TaskRuntime
from wbog.contracts.trajectory_records import TaskArtifactLayout

from .initialization import CloseDrawerInitializer
from .scene_binding import CloseDrawerArtifactLayout, CloseDrawerRuntime
from .trajectory_assessment import CloseDrawerEvaluator


def build_close_drawer_components(
    task_manifest: TaskManifestView,
) -> TaskComponents:
    """装配关抽屉任务的四件套，实例延迟创建。

    输入:
      · task_manifest: 已校验的任务配置清单。
    输出:
      · 返回 ``TaskComponents``：两个延迟工厂、一个离线判定器与一个存档布局。
    失败行为:
      · 清单为 None 或缺少必要字段时由工厂在调用时抛出，装配阶段不创建仿真对象。
    """
    def runtime_factory(manifest: TaskManifestView) -> TaskRuntime:
        """延迟创建场景运行时。

        输入:
          · manifest: 已校验任务配置。
        输出:
          · 返回 ``CloseDrawerRuntime`` 实例。
        失败行为:
          · 本工厂不启动仿真，正常路径不抛异常。
        """
        return CloseDrawerRuntime()

    def initializer_factory(manifest: TaskManifestView) -> TaskInitializer:
        """延迟创建初态改动器。

        输入:
          · manifest: 已校验任务配置。
        输出:
          · 返回持有该清单参数的 ``CloseDrawerInitializer`` 实例。
        失败行为:
          · 本工厂不启动仿真，正常路径不抛异常。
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
