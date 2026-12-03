"""PnP 任务内部的共享小工具：NumPy 转换、双臂固定顺序与接触映射转发。

NumPy 转换与目标堆叠复用通用层实现（``wbog.runtime.sim.trajectory_source``），
link→物体映射复用通用接触采样层（``wbog.runtime.sim.contact_sampling``），
本模块只保证既有任务内导入路径不变。
"""
from __future__ import annotations

from wbog.runtime.sim.contact_sampling import link_object_map, object_for_prim
from wbog.runtime.sim.trajectory_source import ARMS, _arm_targets, _numpy

__all__ = [
    "ARMS",
    "_arm_targets",
    "_numpy",
    "link_object_map",
    "object_for_prim",
]
