"""轨迹数组、HDF5 示教与 JSON 证据的存取包。

本包只做结构化数据的读写与编码，不创建仿真环境、不导入 ``wbog.runtime.sim`` 或具体任务，
也不在导入时触发 I/O。

场景快照、源视频、轨迹数组记录器与 R1Pro 示教清单已随关抽屉纵切归档，
见 ``deprecated/legacy_close_drawer_pipeline_20261127/``。
"""
