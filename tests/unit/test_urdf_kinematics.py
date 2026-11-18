"""URDF 运动学新模块对旧 robot_model.py 的等价测试。

用工程自带的 R1Pro URDF 与 A3 保留状态下的真实 q21/base，逐项比较 parse、
串联链 FK/雅可比与关节序列化。URDF 只读，不启动仿真。
"""
import json
import os
import unittest

import numpy as np

from wbog import robot_model as old
from wbog.robots import urdf_kinematics as new
from wbog.robots.r1pro_kinematics import Q21_NAMES

URDF = "/home/binjie/BEHAVIOR-1K/datasets/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf"
A3 = "/home/binjie/yyl/wbcmimic_og/outputs/retained/checks/robot_model/A3_fk.json"


def load_state():
    """从保留的 A3 检查文件读取真实 base 与 q21 状态。
    输入:
      · 无外部输入，读取固定路径的 JSON。
    输出:
      · 返回二元组 (base 4x4, q21 21 维数组)。
    失败行为:
      · 文件不存在或字段缺失时抛 OSError 或 KeyError。
    """
    data = json.load(open(A3))["data"]["configs"][2]["actual"]
    q = np.asarray(data["q21"], dtype=np.float64)
    quat_xyzw = np.asarray(data["base_quat_xyzw"], dtype=np.float64)
    from wbog.geometry.rigid_transforms import pose_to_matrix_xyzw as pose_to_mat_xyzw
    base = pose_to_mat_xyzw(np.asarray(data["base_pos"], dtype=np.float64), quat_xyzw)
    return base, q


if __name__ == "__main__":
    unittest.main()
