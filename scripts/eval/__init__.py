"""离线检查与验收入口：只读磁盘上的轨迹、摘要和判定文件，不启动仿真。

阶段 1 归档后本包只保留骨架，第一代实现见
``deprecated/legacy_close_drawer_pipeline_20261127/scripts/eval/``。
重建时沿用旧约束：不修改原轨迹、原摘要和原退出码；检查结果写到各自的 JSON 文件，
验收结论写到 ``acceptance.json``。
"""
