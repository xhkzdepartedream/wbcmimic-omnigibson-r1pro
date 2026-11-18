"""旧 ``wbog.wbc_qp`` 的兼容转发：QP 实现只在 ``wbog.control`` 一处。

只为保留区历史证据脚本保留旧导入路径；不在此复制求解器或误差公式。
"""
from wbog.control.whole_body_velocity_qp import (  # noqa: F401
    WholeBodyQpConfig as WbcConfig,
    build_whole_body_velocity_problem as build_problem,
    compute_manipulability_gradient as manipulability_gradient,
    end_effector_pose_error as actual_error,
    end_effector_pose_error as pose_error,
    solve_velocity_qp as solve_problem,
    solve_whole_body_velocity as solve_wbc,
)
