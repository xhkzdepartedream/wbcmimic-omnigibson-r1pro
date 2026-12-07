"""BEHAVIOR task-0012 午餐盒 PnP 台面初态增广的任务级实现。

本包平铺承载该任务专属的候选筛查、初态沉降、D(k) 剖面、QP 编排与碰撞裁判；
包级只放三处都需要的任务身份常量，其余符号一律不做 re-export，调用方直连具体模块
（例如 ``wbog.tasks.pnp_lunchbox.orchestration`` 或 ``wbog.runtime.sim.trajectory_source``），
通用生成 pipeline 不导入本包。
"""
from __future__ import annotations

OBJECT_NAME = "club_sandwich_209"
"""被搬运物（三明治）的实体名：CLI 默认值、几何回退键名与碰撞裁判默认目标共用这一处。"""
BOX_NAME = "packing_box_210"
"""放置容器（开口盒）的实体名：CLI 默认值、几何回退键名与碰撞裁判默认支撑盒共用这一处。"""
BOARD_NAME = "chopping_board_211"
"""源初态砧板的实体名：仅作 CLI 默认值，碰撞裁判不使用。"""
