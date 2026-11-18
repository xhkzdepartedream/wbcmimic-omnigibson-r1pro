"""任务实现包：把冻结契约落到具体任务。

本包只暴露任务工厂，不在导入时创建仿真对象、不导入 OmniGibson/torch、
不读取任务专名到通用层。副手的 ``task_registry`` 通过工厂注册任务组件。
"""
from __future__ import annotations

from wbog.tasks.close_drawer import build_close_drawer_components

__all__ = ["build_close_drawer_components"]
