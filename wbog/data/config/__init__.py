"""配置装配包：工程路径、批任务清单与 QP 配置读取。

本包把工程基础设施路径与批任务清单从 Python 常量迁移到 YAML，并读取已冻结的 QP 配置，
只声明从哪里读取、如何校验，不创建仿真环境、不导入重量级依赖、不在导入时读取文件。

种子清单与任务清单（``seed_manifest`` / ``task_manifest`` / ``initialization_request``）
已随关抽屉纵切归档，见 ``deprecated/legacy_close_drawer_pipeline_20261127/``。
"""
