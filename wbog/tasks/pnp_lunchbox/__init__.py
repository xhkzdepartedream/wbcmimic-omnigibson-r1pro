"""BEHAVIOR task-0012 午餐盒 PnP 台面初态增广的任务级实现。

本包平铺承载该任务专属的候选筛查、初态沉降、D(k) 剖面、QP 编排与碰撞裁判；
包本身不做 re-export，调用方一律直连具体模块（例如
``wbog.tasks.pnp_lunchbox.orchestration`` 或 ``wbog.runtime.sim.trajectory_source``），
通用生成 pipeline 不导入本包，具体对象名来自 CLI 默认值与任务配置。
"""
from __future__ import annotations
