"""PnP 午餐盒执行外壳的兼容入口：实现已全部下沉到通用层。

链路位置：``build_delta_profile`` / ``build_candidate_targets`` 落在
``wbog.core.geometry.end_effector_targets``，``build_qp_bundle`` 落在
``wbog.data.config.qp_config_loader``，``QpRequest`` / ``run_controller_trajectory`` 落在
``wbog.runtime.sim.trajectory_stepper``。

本模块只保留任务侧的 ``build_qp_config``（历史回落装配入口），并把上述符号原样重导出，
使既有 ``from wbog.tasks.pnp_lunchbox.controller import ...`` 调用逐位不变；新增代码应直接
从通用层导入，勿再从这里取通用能力。
"""
from __future__ import annotations

from typing import Any, Mapping

from wbog.core.control.qp_config import WholeBodyQpConfig
from wbog.core.geometry.end_effector_targets import (
    build_candidate_targets,
    build_delta_profile,
)
from wbog.data.config.qp_config_loader import build_qp_bundle
from wbog.runtime.sim.trajectory_stepper import (
    DEFAULT_POSITION_TOL_M,
    DEFAULT_ROTATION_TOL_RAD,
    QpRequest,
    run_controller_trajectory,
    write_posture_artifacts,
)

POSITION_TOL_M = DEFAULT_POSITION_TOL_M
ROTATION_TOL_RAD = DEFAULT_ROTATION_TOL_RAD


def build_qp_config(control_dt: float = 1.0 / 30.0, *, qp_config_path: str | None = None,
                    qp_preset: str | None = None, qp_overrides: Mapping[str, Any] | None = None,
                    cap_base_linear: float | None = None, base_weight: float | None = None,
                    base_weight_cap: float | None = None, waist_weight: float | None = None,
                    manipulability_weight: float | None = None, qp_backend: str | None = None,
                    track_left: bool = True, track_right: bool = True,
                    lock_base: bool = False) -> WholeBodyQpConfig:
    """按预设、YAML 与显式覆盖构造速度 QP 配置，未传的项不覆盖预设。

    输入: control_dt 为控制周期；其余参数为任务层可覆盖的 QP 字段，None 表示“用 YAML/预设/默认”。
    输出: 新的 WholeBodyQpConfig，不修改任何全局状态。
    失败行为: 预设名未知、YAML 非法或覆盖后数值非法时抛 ValueError / FileNotFoundError。
    """
    return build_qp_bundle(
        control_dt,
        qp_config_path=qp_config_path,
        qp_preset=qp_preset,
        qp_overrides=qp_overrides,
        cap_base_linear=cap_base_linear,
        base_weight=base_weight,
        base_weight_cap=base_weight_cap,
        waist_weight=waist_weight,
        manipulability_weight=manipulability_weight,
        qp_backend=qp_backend,
        track_left=track_left,
        track_right=track_right,
        lock_base=lock_base,
    ).config


__all__ = [
    "POSITION_TOL_M",
    "ROTATION_TOL_RAD",
    "QpRequest",
    "build_candidate_targets",
    "build_delta_profile",
    "build_qp_bundle",
    "build_qp_config",
    "run_controller_trajectory",
    "write_posture_artifacts",
]
