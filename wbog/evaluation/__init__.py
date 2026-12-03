"""库内的离线评估层：接触语义与任务判定编码。

这一层不启动仿真、不调用 QP，只读运行目录里已经落盘的数组和判定文件。
命令行入口（``scripts.eval``）只负责参数解析和退出码，判定规则放在这里，
便于测试直接 import 而不必启动子进程。

轨迹校验与综合验收（``trajectory_integrity`` / ``run_acceptance``）已随关抽屉纵切归档，
见 ``deprecated/legacy_close_drawer_pipeline_20261127/``。
"""
