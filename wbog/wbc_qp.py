"""WBCMimic whole-body QP, re-implemented for R1Pro / OmniGibson.

Source of the method: ByteDance-Seed/manip-as-in-sim-suite, commit 757b2ea,
`wbcmimic/source/isaaclab_mimic/isaaclab_mimic/utils/robots/wbc_controller_dual.py`
(`DualArmWbcController.step_robot`, lines 90-304). Mapping of every term is recorded in
`B1_qp_mapping.md` and in `acceptance.yaml`.

Deliberate differences from the author file (all recorded, none of them removes a cost term):
  * kinematic model: own URDF chain on R1Pro instead of `roboticstoolbox.Robot.URDF` on X7_2.urdf;
  * `p_servo` / `tr2delta` re-implemented with the spatialmath first-order convention
    (t = R0^T (p1-p0), r = 0.5 * vex(R0^T R1 - R1^T R0)); rtb's optional norm clip is not applied
    (the author does not pass `limit`, and under this round's velocity caps the equality target is
    saturated by the bounds either way);
  * `joint_velocity_damper` re-implemented with the same piecewise formula;
  * the position limits `qlim` are NOT used as velocity bounds (author bug); real velocity limits
    intersected with this round's speed caps are used instead;
  * retry counter increments (author bug: `tried_times` never increments) and the budget is 2
    solver calls per step;
  * a failed solve returns a failure status; the caller must not integrate or advance the waypoint.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence

import numpy as np

from .robot_model import Q21_NAMES as Q21_NAMES_REF

try:  # scipy is present in the BEHAVIOR conda env
    import scipy.sparse as sp
except Exception:  # pragma: no cover
    sp = None


STATUS_SOLVED = "SOLVED"
STATUS_INFEASIBLE = "INFEASIBLE"
STATUS_ERROR = "ERROR"


@dataclasses.dataclass
class WbcConfig:
    dt: float = 1.0 / 30.0
    # cost (author values)
    y_weight: float = 0.01
    slack_weight_cap: float = 10.0
    yaw_extra_weight: float = 200.0
    gain_near: float = 7.0
    gain_far: float = 3.0
    gain_split_et: float = 0.1
    angular_scale: float = 1.3
    base_face_gain: float = 0.5
    use_manipulability: bool = True
    # limits
    ps: float = 0.01
    pi: float = 0.9
    slack_bound: float = 1.0e6
    max_solver_calls: int = 2
    # this round's conservative speed caps (acceptance.yaml / task handoff)
    cap_base_linear: float = 0.10
    cap_base_yaw: float = 0.20
    cap_joint_revolute: float = 0.30
    cap_joint_prismatic: float = 0.05
    # acceptance
    pos_threshold_m: float = 0.010
    rot_threshold_rad: float = np.deg2rad(3.0)
    hold_time_s: float = 0.5
    et_threshold: float = 0.02


@dataclasses.dataclass
class SolveResult:
    status: str
    qd: Optional[np.ndarray]
    et: float
    solver_calls: int
    slack_norm: float = 0.0
    eq_residual_max: float = 0.0
    bound_violation_max: float = 0.0
    message: str = ""
    detail: Dict = dataclasses.field(default_factory=dict)


# --------------------------------------------------------------------------- small math
def _vex_skew(S):
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def tr2delta(Te, Tep):
    """Differential motion from Te to Tep, expressed in the Te frame.

    spatialmath convention: t = R0^T (p1 - p0), r = 0.5 * vex(R0^T R1 - R1^T R0)
    """
    R0 = Te[:3, :3]
    R1 = Tep[:3, :3]
    t = R0.T @ (Tep[:3, 3] - Te[:3, 3])
    R = R0.T @ R1
    r = 0.5 * _vex_skew(R - R.T)
    return np.r_[t, r]


def p_servo(Te, Tep, gain):
    return gain * tr2delta(Te, Tep)


def joint_velocity_damper(q, qmin, qmax, ps, pi):
    """Same piecewise form as roboticstoolbox' joint_velocity_damper (velocity damper on limits)."""
    n = len(q)
    Ain = np.zeros((n, n))
    bin_ = np.zeros(n)
    for i in range(n):
        if not np.isfinite(qmin[i]) or not np.isfinite(qmax[i]):
            continue
        if q[i] - qmin[i] <= pi:
            Ain[i, i] = -1.0
            bin_[i] = (q[i] - qmin[i] - ps) / (pi - ps)
        elif qmax[i] - q[i] <= pi:
            Ain[i, i] = 1.0
            bin_[i] = (qmax[i] - q[i] - ps) / (pi - ps)
    return Ain, bin_


def manipulability_gradient(model, base_pose, q21, arm, cols, eps=1e-5):
    """d sqrt(det(J J^T)) / dq for one arm subchain (columns @cols of the 21-vector).

    Numerical central difference, matching the intent of roboticstoolbox' `jacobm`
    (rtb is not installed on the target machine; the definition is recorded in B1).
    """

    def w_of(qv):
        J = model.jacobian_eef(base_pose, qv)[arm][:, cols]
        JJt = J @ J.T
        det = np.linalg.det(JJt)
        return float(np.sqrt(max(det, 1e-12)))

    grad = np.zeros(len(cols))
    for k, col in enumerate(cols):
        qp_ = np.array(q21, dtype=np.float64, copy=True)
        qm_ = np.array(q21, dtype=np.float64, copy=True)
        qp_[col] += eps
        qm_[col] -= eps
        grad[k] = (w_of(qp_) - w_of(qm_)) / (2 * eps)
    return grad


def velocity_bounds(model, cfg, q21):
    """Real velocity limits intersected with this round's conservative caps."""
    lower, upper, vel = model.joint_limits()
    cap = np.full(len(q21), cfg.cap_joint_revolute)
    cap[0] = cfg.cap_base_linear
    cap[1] = cfg.cap_base_linear
    cap[2] = cfg.cap_base_yaw
    for i, name in enumerate(Q21_NAMES_REF[3:], start=3):
        if model.joints[name].type == "prismatic":
            cap[i] = cfg.cap_joint_prismatic
    lim = np.where(vel > 0, np.minimum(vel, cap), cap)
    return -lim, lim, vel


# --------------------------------------------------------------------------- solver
def _osqp_solve(P, q, Ain, bin_, Aeq, beq, lb, ub, nvars):
    if sp is None:
        raise RuntimeError("scipy.sparse is required for the OSQP backend")
    import osqp

    rows_A = []
    rows_l = []
    rows_u = []
    if Ain is not None and Ain.size:
        rows_A.append(Ain)
        rows_l.append(np.full(Ain.shape[0], -np.inf))
        rows_u.append(bin_)
    if Aeq is not None and Aeq.size:
        rows_A.append(Aeq)
        rows_l.append(beq)
        rows_u.append(beq)
    rows_A.append(np.eye(nvars))
    rows_l.append(lb)
    rows_u.append(ub)
    A = sp.csc_matrix(np.vstack(rows_A))
    l = np.concatenate(rows_l)
    u = np.concatenate(rows_u)
    Pcsc = sp.csc_matrix(sp.diags(P))
    qv = np.asarray(q, dtype=np.float64)
    solver = osqp.OSQP()
    solver.setup(
        P=Pcsc,
        q=qv,
        A=A,
        l=l,
        u=u,
        verbose=False,
        eps_abs=1e-9,
        eps_rel=1e-9,
        max_iter=20000,
        polish=True,
    )
    res = solver.solve()
    x = getattr(res, "x", None)
    status = None
    info = getattr(res, "info", None)
    if info is not None:
        status = getattr(info, "status", None)
        status_val = getattr(info, "status_val", None)
        if status is None and status_val is not None:
            status = {1: "solved", 2: "solved inaccurate"}.get(int(status_val), str(status_val))
    elif isinstance(res, tuple):  # osqp < 1.0
        x = res[0]
        status = res[5]
    ok = x is not None and status is not None and str(status).lower().startswith("solved")
    return (np.asarray(x, dtype=np.float64) if ok else None), str(status), {}


def solve_wbc(model, cfg, base_pose, q21, goals, mode="dual", freeze_upper=False, extra_meta=None):
    """One joint velocity solve.

    goals: dict arm -> 4x4 world target pose. mode: "dual" or "single" (one goal only).
    freeze_upper: bound trunk + both arms velocities to zero (base-only test, C3).
    """
    ees = list(goals.keys())
    n_j = len(q21)
    n_slack = 6 * len(ees)
    total = n_j + n_slack

    fk = model.fk(base_pose, q21)
    J = model.jacobian_eef(base_pose, q21)

    et = 0.0
    for ee in ees:
        eTep = np.linalg.inv(fk[ee]) @ goals[ee]
        et += float(np.sum(np.abs(eTep[:3, -1])))
    et /= len(ees)

    et_safe = max(et, 1e-3)
    k = min(1.0 / (et_safe**4), cfg.slack_weight_cap)

    Q = np.ones(total)
    Q[:n_j] *= cfg.y_weight
    Q[0:3] *= k
    for i in range(len(ees)):
        s = n_j + i * 6
        Q[s : s + 6] = k
    Q[2] *= cfg.yaw_extra_weight

    Aeq = np.zeros((6 * len(ees), total))
    beq = np.zeros(6 * len(ees))
    for i, ee in enumerate(ees):
        gain = cfg.gain_near if et < cfg.gain_split_et else cfg.gain_far
        v = p_servo(fk[ee], goals[ee], gain)
        v[3:] *= cfg.angular_scale
        Aeq[i * 6 : (i + 1) * 6, :n_j] = J[ee]
        s = n_j + i * 6
        Aeq[i * 6 : (i + 1) * 6, s : s + 6] = np.eye(6)
        beq[i * 6 : (i + 1) * 6] = v

    # joint limit velocity damper
    lower, upper, _ = model.joint_limits()
    Ain_d, bin_d = joint_velocity_damper(q21, lower, upper, cfg.ps, cfg.pi)
    Ain = np.zeros((n_j + n_slack, total))
    bin_ = np.zeros(n_j + n_slack)
    Ain[:n_j, :n_j] = Ain_d
    bin_[:n_j] = bin_d

    # linear cost: manipulability + base facing
    c = np.zeros(total)
    if cfg.use_manipulability:
        for ee in ees:
            cols = model.arm_cols[ee]
            grad = manipulability_gradient(model, base_pose, q21, ee, cols)
            c[cols] += -grad
    thetas = []
    for ee in ees:
        bTe = np.linalg.inv(base_pose) @ fk[ee]
        thetas.append(np.arctan2(bTe[1, 3], bTe[0, 3]))
    c[2] = -cfg.base_face_gain * float(np.mean(thetas))

    vlow, vhigh, raw_vel = velocity_bounds(model, cfg, q21)
    lb = np.r_[vlow, -cfg.slack_bound * np.ones(n_slack)]
    ub = np.r_[vhigh, cfg.slack_bound * np.ones(n_slack)]
    applied = {"freeze_upper": False, "idle_arm_zero": None}
    if freeze_upper:
        for col in model.trunk_cols + model.arm_cols["left"] + model.arm_cols["right"]:
            lb[col] = 0.0
            ub[col] = 0.0
        applied["freeze_upper"] = True
    if mode == "single":
        busy = set(ees)
        for arm in ("left", "right"):
            if arm not in busy:
                for col in model.arm_cols[arm]:
                    lb[col] = 0.0
                    ub[col] = 0.0
                applied["idle_arm_zero"] = arm

    calls = 0
    ps_tmp = cfg.ps
    x = None
    status = None
    while calls < cfg.max_solver_calls:
        calls += 1
        try:
            x, status, _ = _osqp_solve(np.asarray(Q), c, Ain, bin_, Aeq, beq, lb, ub, total)
        except Exception as exc:  # solver backend failure
            return SolveResult(
                STATUS_ERROR,
                None,
                et,
                calls,
                message=f"solver exception: {exc!r}",
                detail={"mode": mode, "ees": ees, "et": et},
            )
        if x is not None:
            break
        ps_tmp *= 0.1
        Ain_d, bin_d = joint_velocity_damper(q21, lower, upper, ps_tmp, cfg.pi)
        Ain[:n_j, :n_j] = Ain_d
        bin_[:n_j] = bin_d

    if x is None:
        return SolveResult(
            STATUS_INFEASIBLE,
            None,
            et,
            calls,
            message=f"qp status={status}",
            detail={"mode": mode, "ees": ees, "et": et, "status": status},
        )

    qd = x[:n_j]
    slack = x[n_j:]
    eq_res = float(np.max(np.abs(Aeq @ x - beq)))
    bound_viol = float(np.max(np.abs(x - np.clip(x, lb, ub))))
    detail = {
        "mode": mode,
        "ees": ees,
        "et": et,
        "k_slack_weight": k,
        "gain": cfg.gain_near if et < cfg.gain_split_et else cfg.gain_far,
        "Q_diag_head": Q[:6].tolist(),
        "velocity_bounds_lo": vlow.tolist(),
        "velocity_bounds_hi": vhigh.tolist(),
        "model_velocity_limits": raw_vel.tolist(),
        "applied": applied,
        "slack": slack.tolist(),
        "ps_used": ps_tmp,
        "solver_status": status,
        "extra": extra_meta or {},
    }
    return SolveResult(
        STATUS_SOLVED,
        qd,
        et,
        calls,
        slack_norm=float(np.linalg.norm(slack)),
        eq_residual_max=eq_res,
        bound_violation_max=bound_viol,
        message="ok",
        detail=detail,
    )
