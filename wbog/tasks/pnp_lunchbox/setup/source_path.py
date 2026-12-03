"""PnP 源动作回放解码：转发通用实现并保留既有公开名。

通用逻辑（阶段检测、抓取边沿、逐帧解码、npz 往返）已下沉到 ``wbog.runtime.sim.trajectory_source``，
本模块只做名字转发，``PnpSourcePath`` 与通用 ``DecodedSourcePath`` 是同一个类，
既有导入路径与字段集合保持不变。
"""
from __future__ import annotations

from wbog.runtime.sim.trajectory_source import (
    ARMS,
    DecodedSourcePath,
    GraspEdgeTracker,
    detect_phase_steps,
    load_source_path_npz,
    record_source_path,
    record_source_path_from_hdf5_states,
    save_source_path_npz,
)

PnpSourcePath = DecodedSourcePath
"""PnP 任务沿用的源路径类型名，与 ``DecodedSourcePath`` 完全等价。"""

__all__ = [
    "ARMS",
    "DecodedSourcePath",
    "GraspEdgeTracker",
    "PnpSourcePath",
    "detect_phase_steps",
    "load_source_path_npz",
    "record_source_path",
    "record_source_path_from_hdf5_states",
    "save_source_path_npz",
]
