"""速度级全身 QP 的求解后端封装、分发注册表与残差校验求解循环。

链路位置：本模块只消费已组装好的凸 QP 问题字典（`diag/c/A/lo/hi/E/desired/solver`），负责调用 OSQP 或可选 DAQP（需把项目 `.deps` 加入 `PYTHONPATH`），统一状态字符串并做等式与边界残差检验。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from .qp_config import WholeBodyQpConfig


def shared_osqp_backend(problem: dict[str, Any]) -> tuple[str, np.ndarray | None, int]:
    """用 OSQP（ADMM 一阶法）求解一个已组装好的速度 QP 问题。

    输入: problem: 问题字典，其 `solver` 键提供 `eps_abs/eps_rel/max_iter/polishing/check_termination`。
    输出: 三元组 `(status 字符串, x 解向量, iterations 迭代次数)`。
    失败行为: 未安装 osqp 或 setup/solve 抛异常时向上抛出，由 `solve_velocity_qp` 转成 `ERROR` 状态。
    """
    # osqp 延迟到真正求解时导入（与 daqp 一致）：纯数据层与离线单测无需安装求解器即可导入本模块。
    import osqp

    solver = osqp.OSQP()
    settings = problem["solver"]
    solver.setup(
        P=sp.diags(problem['diag'], format='csc'),
        q=problem['c'],
        A=sp.csc_matrix(problem['A']),
        l=problem['lo'],
        u=problem['hi'],
        verbose=False,
        eps_abs=settings["eps_abs"],
        eps_rel=settings["eps_rel"],
        max_iter=settings["max_iter"],
        polishing=settings["polishing"],
        check_termination=settings["check_termination"],
    )
    result = solver.solve(raise_error=False)
    return result.info.status, result.x, result.info.iter


def _daqp_status(flag: int) -> str:
    """把 DAQP 的整数 exitflag 映射成与 OSQP 同构的状态字符串。

    输入: flag: DAQP 官方退出码（1=OPTIMAL、-1=INFEASIBLE、-2=CYCLE、-3=UNBOUNDED、-4=ITERLIMIT、-5=NONCONVEX、-6=OVERDEFINED、2=SOFT_OPTIMAL）。
    输出: 1 映射为 `'solved'`，不可行类映射为含 `'infeasible'` 的字符串，未知退出码返回 `'daqp_exitflag_<n>'`。
    """
    mapping = {
        1: "solved",
        -1: "primal_infeasible",
        -3: "dual_infeasible",
        -2: "daqp_cycling",
        -4: "daqp_iterlimit",
        -5: "daqp_nonconvex",
        -6: "daqp_overdefined",
        2: "daqp_soft_optimal",
    }
    return mapping.get(flag, f"daqp_exitflag_{flag}")


def shared_daqp_backend(problem: dict[str, Any]) -> tuple[str, np.ndarray | None, int]:
    """用 DAQP（活动集法）求解同一个已组装好的速度 QP 问题。

    算法与依据:
      · DAQP 求解 `min 0.5 x'Hx + f'x s.t. blower <= A x <= bupper`，按行通过 `sense` 声明约束类型。
      · 等式行（`lo == hi` 且有限）标为 `sense=5`；其余双边/单边行标为 `sense=0` 让有限一侧自动生效（`bupper=+inf` 时不可标等式，否则返回 NaN）。
    输入: problem: 问题字典，其 `solver` 键提供 `eps_abs/eps_rel/max_iter` 作为 `primal_tol/dual_tol/iter_limit`。
    输出: 与 OSQP 后端同构的三元组 `(status 字符串, x 解向量, iterations 迭代次数)`。
    失败行为: 未安装 `daqp` 或求解抛异常时向上抛出，由 `solve_velocity_qp` 转成 `ERROR` 状态。
    """
    import daqp

    settings = problem["solver"]
    lo = np.asarray(problem["lo"], dtype=float)
    hi = np.asarray(problem["hi"], dtype=float)
    A = np.ascontiguousarray(np.asarray(problem["A"], dtype=float))
    H = np.diag(np.asarray(problem["diag"], dtype=float))
    f = np.ascontiguousarray(np.asarray(problem["c"], dtype=float))
    sense = np.where(np.isfinite(lo) & np.isfinite(hi) & (lo == hi), 5, 0).astype(np.int32)
    x, _, flag, info = daqp.solve(
        H, f, A, hi, lo, sense,
        primal_tol=float(settings["eps_abs"]),
        dual_tol=float(settings["eps_rel"]),
        iter_limit=int(settings["max_iter"]),
    )
    return _daqp_status(int(flag)), (None if x is None else np.asarray(x, dtype=float)), int(info.get("iterations", 0))


# 后端名到求解函数的映射；默认仍是 osqp，daqp 需显式选择且需把 .deps 加入 PYTHONPATH。
QP_BACKENDS = {"osqp": shared_osqp_backend, "daqp": shared_daqp_backend}


def resolve_qp_backend(name: str):
    """按后端名取出共享求解函数。

    输入: name: 后端名称，支持 `'osqp'` 与 `'daqp'`（大小写不敏感）。
    输出: 形如 `(status, x, iters)` 的求解函数。
    失败行为: 未知后端名抛 `ValueError`，并列出全部可用名称。
    """
    key = str(name).lower()
    if key not in QP_BACKENDS:
        raise ValueError(f"Unknown QP backend {name!r}; available: {sorted(QP_BACKENDS)}")
    return QP_BACKENDS[key]


def solve_velocity_qp(problem: dict[str, Any], cfg: WholeBodyQpConfig,
                      backend: Any = None) -> dict[str, Any]:
    """求解已组装的速度 QP，带有限重试与等式/边界残差校验。

    输入:
      · problem: `build_whole_body_velocity_problem` 返回的问题字典。
      · cfg: 含 `max_solver_calls` 的配置。
      · backend: 显式求解函数；为 `None` 时按 `problem['solver']['backend']` 分发。
    输出:
      · 成功时返回 `status='SOLVED'` 且 `u` 为前 21 维速度（m/s 与 rad/s）；
      · 失败时返回 `ERROR` / `NUMERICAL_FAILURE` / `INFEASIBLE` / `NOT_SOLVED` 且 `u=None`。
    失败行为: 未知后端或后端异常立刻返回 `ERROR`；重试耗尽后按末次状态返回 `INFEASIBLE` 或 `NOT_SOLVED`。
    """
    if backend is None:
        try:
            backend = resolve_qp_backend(problem["solver"]["backend"])
        except Exception as exc:
            return dict(status='ERROR', solver_calls=0, message=repr(exc), u=None)
    for call in range(1, cfg.max_solver_calls + 1):
        try:
            status, x, iters = backend(problem)
        except Exception as exc:
            return dict(status='ERROR', solver_calls=call, message=repr(exc), u=None)
        if status.lower() == 'solved' and x is not None and np.isfinite(x).all():
            activity = problem['A'] @ x
            viol = float(max(0, np.max(problem['lo'] - activity), np.max(activity - problem['hi'])))
            eq = float(np.max(np.abs(problem['E'] @ x - problem['desired'])))
            if eq > 1e-5 or viol > 1e-6:
                return dict(status='NUMERICAL_FAILURE', u=None, solver_calls=call, eq_residual=eq, bound_violation=viol)
            return dict(
                status='SOLVED', u=x[:21], slack=x[21:], solver_calls=call,
                eq_residual=eq, bound_violation=viol, iterations=int(iters),
                et=problem['et'], gain=problem['gain'], k=problem['k'],
            )
    return dict(
        status='INFEASIBLE' if 'infeasible' in status.lower() else 'NOT_SOLVED',
        u=None, solver_calls=call, message=status,
    )
