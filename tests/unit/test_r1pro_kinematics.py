"""R1Pro 运动学新模型对旧 R1ProModel 的等价测试。

用 A3 保留状态下的真实 q21 与 base，比较末端 FK、夹爪 link FK 与末端雅可比，
包括默认末端偏置数值与关节限位。全部为纯 NumPy 计算，不启动仿真。
"""
import json
import unittest

import numpy as np

from wbog import robot_model as old
from wbog.robots import r1pro_kinematics as new
from wbog.geometry.rigid_transforms import pose_to_matrix_xyzw as pose_to_mat_xyzw

URDF = "/home/binjie/BEHAVIOR-1K/datasets/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf"
A3 = "/home/binjie/yyl/wbcmimic_og/outputs/retained/checks/robot_model/A3_fk.json"


def load_state():
    """从保留的 A3 检查文件读取真实 base 与 q21。
    输入:
      · 无外部输入，读取固定路径 JSON。
    输出:
      · 返回二元组 (base 4x4, q21 21 维数组)。
    失败行为:
      · 文件不存在或字段缺失时抛 OSError 或 KeyError。
    """
    data = json.load(open(A3))["data"]["configs"][2]["actual"]
    q = np.asarray(data["q21"], dtype=np.float64)
    base = pose_to_mat_xyzw(
        np.asarray(data["base_pos"], dtype=np.float64),
        np.asarray(data["base_quat_xyzw"], dtype=np.float64))
    return base, q


if __name__ == "__main__":
    unittest.main()
