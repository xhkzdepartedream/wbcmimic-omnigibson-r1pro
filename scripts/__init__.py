"""命令入口包。统一用 ``python -m scripts.<子包>.<模块>`` 从工程根调用。

子包按职责划分，互不重叠：

* ``pipeline/``：会启动仿真、执行动作并落盘的生成与回放入口。
* ``eval/``：只读已保存轨迹的离线检查与验收，不启动仿真。
* ``tools/``：视频导出等执行外围工具。

第一代 close_drawer 旧入口（``batch/``、``checks/``、启动器与扫描脚本）已于 2026-11-27
归档到 ``deprecated/legacy_close_drawer_pipeline_20261127/``，此处只保留包骨架。
"""
