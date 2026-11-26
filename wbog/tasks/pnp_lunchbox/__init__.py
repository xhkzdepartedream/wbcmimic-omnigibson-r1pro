"""BEHAVIOR task-0012 午餐盒 PnP 台面初态增广的任务级实现。

本包只承载该任务专属的阶段检测、源目标解码、候选初态与 QP 编排；
通用生成 pipeline 不导入本包，具体对象名来自 CLI 默认值与任务配置。
"""
from __future__ import annotations

from .execution.controller import build_delta_profile, run_controller_trajectory
from .execution.orchestration import run_pnp_augmentation
from .setup.phases import detect_phase_steps
from .setup.source_path import PnpSourcePath, record_source_path

__all__ = [
    "PnpSourcePath",
    "build_delta_profile",
    "detect_phase_steps",
    "record_source_path",
    "run_controller_trajectory",
    "run_pnp_augmentation",
]
