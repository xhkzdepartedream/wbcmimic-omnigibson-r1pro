"""PnP 源数据阶段检测：转发通用层实现。

实现已下沉到 ``wbog.runtime.sim.trajectory_source.detect_phase_steps``（纯 NumPy，无任务实体名），
本模块只保留既有导入路径。
"""
from __future__ import annotations

from wbog.runtime.sim.trajectory_source import detect_phase_steps

__all__ = ["detect_phase_steps"]
