"""任务实现包：把冻结契约落到具体任务。

本包只暴露任务实现，不在导入时创建仿真对象、不导入 OmniGibson/torch、
不读取任务专名到通用层。任务的命令行入口经 ``task_registry`` 的适配器表登记。

关抽屉任务（``close_drawer``）及其工厂装配已整体归档，见
``deprecated/legacy_close_drawer_pipeline_20261127/``。
"""
from __future__ import annotations
