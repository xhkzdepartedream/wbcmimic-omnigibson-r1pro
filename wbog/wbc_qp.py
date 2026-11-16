"""适配到 R1Pro 的 WBCMimic 速度 QP，使用实际状态反馈。

方法来源（Apache-2.0，ByteDance 2025）：manip-as-in-sim-suite@757b2ea,
wbcmimic/.../utils/robots/wbc_controller_dual.py::step_robot。
RPY 伺服遵循 Robotics Toolbox 的 p_servo(method="rpy")。
OSQP 只是同一个凸 QP 的另一个后端（取代 ProxQP）。参见 B1_qp_mapping.md。

在链路中的位置：``build_problem`` 由实际底盘位姿 base、21 维实测状态 q 与左右末端
目标 goals 组装二次规划；决策变量为 21 个速度加每个目标 6 个松弛，共
nv = 21 + 6*|goals|。``solve_wbc`` 求解后返回 status、u（前 21 维速度，m/s 与 rad/s）
与求解统计。目标位姿均为世界坐标系，误差在目标坐标系下以位置 + RPY 表达。
"""
from dataclasses import dataclass, asdict
import numpy as np
import scipy.sparse as sp
from scipy.spatial.transform import Rotation
import osqp

@dataclass
class WbcConfig:
    dt: float = 1/30
    y_weight: float = .01
    slack_weight_cap: float = 10.
    yaw_extra_weight: float = 200.
    gain_near: float = 7.
    gain_far: float = 3.
    gain_split_et: float = .1
    angular_scale: float = 1.3
    base_face_gain: float = .5
    ps: float = .01
    pi: float = .9
    slack_bound: float = 1e6
    max_solver_calls: int = 2
    cap_base_linear: float = .10
    cap_base_yaw: float = .20
    cap_joint_revolute: float = .30
    cap_joint_prismatic: float = .05


def pose_error(T, target):
    rel = np.linalg.solve(T, target)
    return np.r_[rel[:3, 3], Rotation.from_matrix(rel[:3,:3]).as_euler('xyz')]


def actual_error(T, target):
    return float(np.linalg.norm(target[:3,3]-T[:3,3])), float(
        Rotation.from_matrix(T[:3,:3].T @ target[:3,:3]).magnitude())


def manipulability_gradient(model, base, q, arm):
    # 原作者的子链 jacobm 不含三个虚拟底盘轴；躯干由两侧共用。
    cols = model.trunk_cols + model.arm_cols[arm]
    grad = np.zeros(21)
    for j in cols:
        vals=[]
        for sign in (1., -1.):
            qq=q.copy(); qq[j]+=sign*1e-5
            J=model.jacobian_eef(base, qq)[arm][:,cols]
            vals.append(float(np.prod(np.linalg.svd(J, compute_uv=False))))
        grad[j]=(vals[0]-vals[1])/2e-5
    return grad


def build_problem(model, cfg, base, q, goals, frozen=()):
    q=np.asarray(q,dtype=float)
    if q.shape!=(21,) or not goals or set(goals)-{'left','right'}:
        raise ValueError('Expected 21 actual state variables and left/right goals')
    poses=model.fk(base,q); jac=model.jacobian_eef(base,q)
    et=float(np.mean([np.abs(np.linalg.solve(poses[a],T)[:3,3]).sum()
                      for a,T in goals.items()]))
    k=min(max(et,1e-3)**-4,cfg.slack_weight_cap)
    nv=21+6*len(goals)
    diag=np.r_[np.full(21,cfg.y_weight),np.full(nv-21,k)]
    diag[:3]*=k; diag[2]*=cfg.yaw_extra_weight
    c=np.zeros(nv)
    for a in goals: c[:21]-=manipulability_gradient(model,base,q,a)
    c[2]=-cfg.base_face_gain*np.mean([np.arctan2(*np.linalg.solve(base,poses[a])[:2,3][::-1]) for a in goals])
    E=np.zeros((nv-21,nv)); desired=[]
    gain=cfg.gain_near if et<cfg.gain_split_et else cfg.gain_far
    for i,(a,T) in enumerate(goals.items()):
        E[6*i:6*i+6,:21]=jac[a]
        E[6*i:6*i+6,21+6*i:21+6*i+6]=np.eye(6)
        v=gain*pose_error(poses[a],T); v[3:]*=cfg.angular_scale
        desired.extend(v)
    desired=np.asarray(desired)
    qmin,qmax,urdf_speed=model.joint_limits()
    cap=np.r_[cfg.cap_base_linear,cfg.cap_base_linear,cfg.cap_base_yaw,
              [min(cfg.cap_joint_prismatic if model.joints[n].type=='prismatic' else cfg.cap_joint_revolute,
                   model.joints[n].velocity) for n in model.col_index if model.col_index[n]>=3]]
    if not np.all(cap>0): raise ValueError('Missing positive URDF velocity limits')
    # 硬性速度上下界，同时保证一个控制步内的位置可达性。
    vlo=np.maximum(-cap,(qmin-q)/cfg.dt)
    vhi=np.minimum(cap,(qmax-q)/cfg.dt)
    bound_lo=np.r_[vlo,np.full(nv-21,-cfg.slack_bound)]
    bound_hi=np.r_[vhi,np.full(nv-21,cfg.slack_bound)]
    rows=[E,np.eye(nv)]; lows=[desired,bound_lo]; highs=[desired,bound_hi]
    for j in range(3,21):
        for direction,distance in ((-1.,q[j]-qmin[j]),(1.,qmax[j]-q[j])):
            if distance<=cfg.pi:
                row=np.zeros((1,nv)); row[0,j]=direction
                rows.append(row); lows.append(np.array([-np.inf])); highs.append(np.array([(distance-cfg.ps)/(cfg.pi-cfg.ps)]))
    frozen=sorted(set(frozen))
    if frozen:
        rows.append(np.eye(nv)[frozen]); lows.append(np.zeros(len(frozen))); highs.append(np.zeros(len(frozen)))
    A=np.vstack(rows); lo=np.concatenate(lows); hi=np.concatenate(highs)
    if not all(np.isfinite(v).all() for v in (diag,c,E,desired,base,q)):
        raise ValueError('Non-finite input/matrix')
    return dict(diag=diag,c=c,A=A,lo=lo,hi=hi,E=E,desired=desired,
                velocity_lo=vlo,velocity_hi=vhi,cap=cap,et=et,k=k,gain=gain,
                frozen=frozen,nv=nv,goals=list(goals))


def osqp_backend(problem):
    solver=osqp.OSQP()
    solver.setup(P=sp.diags(problem['diag'],format='csc'),q=problem['c'],
                 A=sp.csc_matrix(problem['A']),l=problem['lo'],u=problem['hi'],
                 verbose=False,eps_abs=1e-8,eps_rel=1e-8,max_iter=20000,
                 polishing=True,check_termination=10)
    result=solver.solve(raise_error=False)
    return result.info.status, result.x, result.info.iter


def solve_problem(problem,cfg,backend=osqp_backend):
    for call in range(1,cfg.max_solver_calls+1):
        try:
            status,x,iters=backend(problem)
        except Exception as exc:
            return dict(status='ERROR',solver_calls=call,message=repr(exc),u=None)
        if status.lower()=='solved' and x is not None and np.isfinite(x).all():
            activity=problem['A']@x
            viol=float(max(0,np.max(problem['lo']-activity),np.max(activity-problem['hi'])))
            eq=float(np.max(np.abs(problem['E']@x-problem['desired'])))
            if eq>1e-5 or viol>1e-6:
                return dict(status='NUMERICAL_FAILURE',u=None,solver_calls=call,eq_residual=eq,bound_violation=viol)
            return dict(status='SOLVED',u=x[:21],slack=x[21:],solver_calls=call,
                        eq_residual=eq,bound_violation=viol,iterations=int(iters),
                        et=problem['et'],gain=problem['gain'],k=problem['k'])
    return dict(status='INFEASIBLE' if 'infeasible' in status.lower() else 'NOT_SOLVED',
                u=None,solver_calls=call,message=status)


def solve_wbc(model,cfg,base,q,goals,frozen=(),backend=osqp_backend):
    try: problem=build_problem(model,cfg,base,q,goals,frozen)
    except Exception as exc: return dict(status='INPUT_ERROR',u=None,solver_calls=0,message=repr(exc))
    return solve_problem(problem,cfg,backend)
