"""离线检查与验收入口：只读磁盘上的轨迹、摘要和判定文件，不启动仿真。

当前只有 ``assess_run.py``（按 ``--task`` 经 ``wbog.tasks.task_registry`` 分派任务评估器）。
第一代旧流水线的检查与验收脚本已归档到
``deprecated/legacy_close_drawer_pipeline_20261127/scripts/eval/``，新任务接入时在注册表登记
评估适配器，不改本包。
"""
