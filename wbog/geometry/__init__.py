"""几何层包：纯数学与运动学接口。

本包只承载不依赖仿真后端的位姿数学与 URDF / R1Pro 运动学模型；不导入
omnigibson、torch 或 osqp，也不触发任何计算或 I/O。
"""
