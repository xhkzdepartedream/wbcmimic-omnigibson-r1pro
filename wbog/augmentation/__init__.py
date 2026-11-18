"""增广层包：物体相对末端目标的世界系变换。

本包提供以物体位姿差搬运末端目标序列的纯函数，只依赖 NumPy，不导入仿真后端、
不触发计算或 I/O。

过渡别名：``scripts/pipeline/generate_trajectory.py`` 仍从 ``wbog.augmentation`` 顶层导入
``transform_eef_targets``。第二轮把该脚本迁进 ``wbog/pipelines/`` 并改用新符号后，删除下面
这一行别名。别名只指向新实现，不 import 旧 ``wbog/augmentation.py``。
"""
from wbog.augmentation.end_effector_targets import transform_end_effector_targets as transform_eef_targets  # noqa: F401
