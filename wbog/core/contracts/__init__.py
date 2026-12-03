"""wbog 的接口契约层。

本包只放类型与 Protocol：机器人状态、任务样本与任务判定、轨迹记录与存档布局。它不导入 OmniGibson、torch、OSQP、任何具体任务实现或 CLI，也不在导入时创建环境、装载资产或构建求解器。

上层按依赖方向使用本包：``runtime/`` 实现机器人状态与步进，``tasks/`` 实现存档布局，``data/storage/`` 实现记录与加载；``evaluation/`` 与 ``scripts/`` 只依赖这里声明的类型。

任务配置视图、任务组件钩子与场景实体绑定已随关抽屉纵切归档，见 ``deprecated/legacy_close_drawer_pipeline_20261127/``。
"""
