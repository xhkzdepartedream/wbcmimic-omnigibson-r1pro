"""执行外围工具：视频导出等不决定科学结论的辅助入口。

当前只有 ``export_video.py``：任务无关地发现 ``<run>/frames/<camera>/`` 帧序列，复用
``wbog/data/media/rgb_video_export.py`` 构造 ffmpeg 命令，并打印含 md5 与帧数的 JSON 摘要。
启动器、运行目录预留与子进程调度属于第一代旧流水线实现，已归档到
``deprecated/legacy_close_drawer_pipeline_20261127/scripts/tools/``。
"""
