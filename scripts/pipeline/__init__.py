"""生成与回放执行入口：会启动 OmniGibson、逐步执行动作并写运行目录。

当前只有 ``run_task.py``（按 ``--task`` 经 ``wbog.tasks.task_registry`` 分派任务执行入口，
通用参数在前、任务专属参数走 ``--`` 透传）。第一代旧流水线的生成与回放模块已归档到
``deprecated/legacy_close_drawer_pipeline_20261127/scripts/pipeline/``。
运行目录仍由任务自身原子预占，N 个动作配 N+1 个实际状态，质量判定放在 ``wbog.evaluation``。
"""
