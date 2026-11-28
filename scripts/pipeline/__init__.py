"""生成与回放执行入口：会启动 OmniGibson、逐步执行动作并写运行目录。

阶段 1 归档后本包只保留骨架，生成与回放模块在第一代 close_drawer 实现里，
存于 ``deprecated/legacy_close_drawer_pipeline_20261127/scripts/pipeline/``；
阶段 2 按新分层（``wbog.flows`` 废除、入口只做参数与编排）在此重建。
重建时沿用旧约定：运行目录由启动器原子预留，N 个动作配 N+1 个实际状态，
求解或超时失败也把已执行的部分落盘；质量判定放在 ``wbog.evaluation``。
"""
