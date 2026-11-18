"""旧 ``wbog.robot_model`` 的兼容转发：关节常量与运动学模型都来自 ``wbog.robots``。

只为保留区历史证据脚本保留旧导入路径；新代码直接用 ``wbog.robots.r1pro_kinematics``。
"""
from wbog.robots.r1pro_kinematics import (  # noqa: F401
    ARM_JOINT_NAMES,
    BASE_JOINT_NAMES,
    Q21_NAMES,
    TRUNK_JOINT_NAMES,
    R1ProKinematicModel as R1ProModel,
)
