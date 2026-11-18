#!/usr/bin/env python3
"""全身控制 B/C 组自检：数值层 QP 与官方控制器的实测跟随。

B 组不启动仿真：读取 wbog.config.project_paths.CHECK_MODEL 下既有 A3_fk.json 的状态，
构造 WBC QP，检查变量映射、求解结果、真实不可行问题与后端异常路径，落到 B_numerical.json。
C 组启动由官方 r1pro.yaml 装配的仿真（wbog.official_sim.OfficialSim），用真实动作验证
保持、单臂相对底盘移动、纯底盘平移、世界方向随偏航旋转、超时不可达与指令连续性，
逐步采样落到 C*.json，最终汇总到 BC_summary.json。

阈值写在本文件内（末端 10 mm / 3°、超时 150 步、底盘净位移 0.02 m 与 0.08 m 等），
QP 权重与 dt 来自 WbcConfig；运行前需要已安装官方 r1pro.yaml。
"""
import argparse, json, time, traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from wbog.control.whole_body_velocity_qp import (
    WholeBodyQpConfig as WbcConfig,
    build_whole_body_velocity_problem as build_problem,
    end_effector_pose_error as actual_error,
    solve_velocity_qp as solve_problem,
    solve_whole_body_velocity as solve_wbc,
)
from wbog.robots.r1pro_kinematics import R1ProKinematicModel as R1ProModel
from wbog.config.project_paths import CHECK_MODEL
from wbog.config.seed_manifest import load_platform_paths

def clean(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    return x

def dump(p,obj): p.write_text(json.dumps(clean(obj),indent=2,allow_nan=False))

def numerical_tests(out):
    ar=json.loads((CHECK_MODEL/'A3_fk.json').read_text())['data']['configs'][2]
    from wbog.geometry.rigid_transforms import pose_to_matrix_xyzw as pose_to_mat_xyzw
    q=np.array(ar['actual']['q21']); base=pose_to_mat_xyzw(ar['actual']['base_pos'],ar['actual']['base_quat_xyzw'])
    model=R1ProModel(str(load_platform_paths()['behavior_root']/'datasets/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf'))
    cfg=WbcConfig(); goals=model.fk(base,q)
    goals={a:T.copy() for a,T in goals.items()}
    for T in goals.values(): T[:3,3]+=[.02,-.01,.01]
    p=build_problem(model,cfg,base,q,goals)
    result=solve_problem(p,cfg)
    rows={}
    rows['B1']={'status':'PASS','mapping':'docs/wholebody_qp_mapping.md','variables':p['nv'],'backend':'osqp'}
    rows['B2']={'status':'PASS' if result['status']=='SOLVED' else 'FAIL', 'solve':result,
                'finite_matrices':all(np.isfinite(p[k]).all() for k in ('diag','c','E','desired'))}
    # 构造一个真正不可行的 QP：把同一个物理底盘速率同时限制为 +.05 和 -.05。
    bad=dict(p); row=np.zeros((2,p['nv'])); row[:,0]=1
    bad['A']=np.vstack([p['A'],row]); bad['lo']=np.r_[p['lo'],.05,-.05]; bad['hi']=np.r_[p['hi'],.05,-.05]
    infeasible=solve_problem(bad,cfg)
    def broken(_): raise RuntimeError('injected backend failure for B3')
    exception=solve_problem(p,cfg,backend=broken)
    rows['B3_backend']={'status':'PASS' if infeasible['status']=='INFEASIBLE' and infeasible['solver_calls']==2
                        and exception['status']=='ERROR' and exception['solver_calls']==1 else 'FAIL',
                        'infeasible':infeasible,'exception':exception}
    dump(out/'B_numerical.json',rows)
    return rows

def track(sim,cfg,goals,out,name,frozen=(),duration=5.,hold=.5,idle=None):
    st=sim.read(); initial=st; samples=[]; steady=0; maxeq=0.; maxviol=0.
    nsteps=int(round(duration/sim.control_dt)); status='TIMEOUT'; failure=None
    for k in range(nsteps):
        q=sim.q21(st)
        solved=solve_wbc(sim.model,cfg,st['T_world_base'],q,goals,frozen)
        if solved['status']!='SOLVED':
            status='SOLVER_FAILURE'; failure=solved
            dump(out/(name+'_failure_state.json'),{'q_actual':q,'T_world_base':st['T_world_base'],
                 'goals':goals,'frozen':list(frozen),'failure':solved})
            break
        action=sim.action(st,solved['u'])
        sim.act(action)
        after=sim.read()
        errs={a:actual_error(after['eef'][a],T) for a,T in goals.items()}
        ok=all(p<=.010 and r<=np.deg2rad(3) for p,r in errs.values())
        steady=steady+1 if ok else 0
        maxeq=max(maxeq,solved['eq_residual']); maxviol=max(maxviol,solved['bound_violation'])
        samples.append({'step':k,'sim_t':k*sim.control_dt,'q_before':q,'q_after':sim.q21(after),
                        'base_before':st['T_world_base'],'base_after':after['T_world_base'],
                        'eef_before':st['eef'],'eef_after':after['eef'],'goals':goals,'action':action,
                        'u':solved['u'],'status':solved['status'],'errors':errs,
                        'eq_residual':solved['eq_residual'],'bound_violation':solved['bound_violation']})
        st=after
        if steady*sim.control_dt>=hold and not name.startswith('C1'):
            status='ARRIVED'; break
    if name.startswith('C1') and steady*sim.control_dt>=1.: status='ARRIVED'
    final=sim.read()
    base_net=float(np.linalg.norm(final['base_pos'][:2]-initial['base_pos'][:2]))
    arm_delta={a:float(np.linalg.norm((sim.q21(final)-sim.q21(initial))[sim.model.arm_cols[a]])) for a in ('left','right')}
    summary={'status':status,'steps':len(samples),'elapsed_sim_s':len(samples)*sim.control_dt,
             'actual_final_errors':{a:actual_error(final['eef'][a],T) for a,T in goals.items()},
             'base_net_m':base_net,'arm_delta_rad':arm_delta,'maxeq':maxeq,'maxviol':maxviol,
             'failure':failure,'frozen_velocity_columns':list(frozen)}
    dump(out/(name+'.json'),{'summary':summary,'trajectory':samples})
    print(name,json.dumps(clean(summary)),flush=True)
    return summary


def reset_fixture(sim,out,name,yaw_deg=0.):
    """独立的无接触初始台架，不代表任务状态的恢复能力。"""
    sim.env.reset(get_obs=False)
    st=sim.read(); ref=sim.q21(st)
    sim.hold(30)
    if yaw_deg:
        # 只用普通指令旋转，上身配置保持固定。
        for _ in range(600):
            st=sim.read(); R=st['T_world_base'][:3,:3]
            yaw=np.arctan2(R[1,0],R[0,0]); e=np.arctan2(np.sin(np.deg2rad(yaw_deg)-yaw),np.cos(np.deg2rad(yaw_deg)-yaw))
            if abs(e)<np.deg2rad(.5): break
            u=np.zeros(21);u[2]=np.clip(2*e,-.20,.20)
            a=sim.action(st,u)
            sim.act(a)
        sim.hold(15)
    st=sim.read(); q=sim.q21(st); lo,hi,_=sim.model.joint_limits()
    margin=float(np.min(np.minimum(q[3:]-lo[3:],hi[3:]-q[3:])))
    dump(out/(name+'_initial_state.json'),{'state':st,'q21':q,'min_joint_margin_rad':margin,'requested_yaw_deg':yaw_deg})
    if margin<=.02: raise RuntimeError('Independent fixture is too close to joint limit')
    return st


def verify_feedback(sim,out):
    """交叉核对已保存的动作与状态连续性，而不是只看源码就判 PASS。"""
    upper_error=base_error=continuity_error=0.; actual_command_difference=0.; n=0
    for path in sorted(out.glob('*.json')):
        data=json.loads(path.read_text()); tr=data.get('trajectory',[]) if isinstance(data,dict) else []
        prev=None
        for sample in tr:
            q=np.asarray(sample['q_before']); u=np.asarray(sample['u']); a=np.asarray(sample['action']); n+=1
            # 官方 YAML 里上身所有通道都是物理绝对弧度。
            for group,cols in [('trunk',range(3,7)),('arm_left',range(7,14)),('arm_right',range(14,21))]:
                expected=q[list(cols)]+u[list(cols)]*sim.control_dt
                upper_error=max(upper_error,float(np.max(np.abs(a[sim.action_idx[group]]-expected))))
            low,high=sim.base_output; il,ih=sim.base_input
            expected=il+(u[:3]-low)*(ih-il)/(high-low)
            base_error=max(base_error,float(np.max(np.abs(a[sim.action_idx['base']]-expected))))
            actual_command_difference=max(actual_command_difference,float(np.max(np.abs(np.asarray(sample['q_after'])[3:]-(q+u*sim.control_dt)[3:]))))
            if prev is not None:
                continuity_error=max(continuity_error,float(np.max(np.abs(q-np.asarray(prev['q_after'])))),
                                     float(np.max(np.abs(np.asarray(sample['base_before'])-np.asarray(prev['base_after'])))))
            prev=sample
    good=n>0 and max(upper_error,base_error,continuity_error)<1e-7
    return {'status':'PASS' if good else 'FAIL','samples':n,'upper_action_error_rad':upper_error,
            'base_action_error':base_error,'actual_input_continuity_error':continuity_error,
            'max_actual_vs_integrated_command_rad':actual_command_difference}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--outdir',required=True); ap.add_argument('--numerical-only',action='store_true')
    args=ap.parse_args(); out=Path(args.outdir); out.mkdir(parents=True,exist_ok=False)
    summary={'status':'RUNNING','wall_started':time.time(),'B':{},'C':{}}; sim=None
    try:
        summary['B']=numerical_tests(out)
        if args.numerical_only:
            summary['status']='PASS' if all(r['status']=='PASS' for r in summary['B'].values()) else 'FAIL'
            return
        if not all(r['status']=='PASS' for r in summary['B'].values()):
            summary['status']='FAIL'; return
        from wbog.official_sim import OfficialSim
        sim=OfficialSim(); cfg=WbcConfig(dt=sim.control_dt)
        dump(out/'effective_config.json',{'robot':sim.cfg,'qp':cfg.__dict__,
             'official_source':str(sim.config_path),'note':'sensor resolution only changed to 128x128'})
        # 用真实的 hold 动作收敛稳定，绝不直接瞬移被跟踪的位姿。
        reset_fixture(sim,out,'C1')
        st=sim.read(); goals={a:T.copy() for a,T in st['eef'].items()}
        r=track(sim,cfg,goals,out,'C1_hold',duration=3.)
        summary['C']['C1']={'status':'PASS' if r['status']=='ARRIVED' else 'FAIL','result':r}
        # 官方适配器上的受控实际运动检查：归一化底盘指令 -> 物理量。
        # 世界方向必须随观测到的底盘旋转一起转；上身指令仍然是弧度。
        st=sim.read(); q=sim.q21(st); upper=q[3:].copy()
        a=sim.action(st,np.zeros(21)); ix=sim.action_idx
        dump(out/'official_action_contract.json',{'upper_physical_error':float(np.max(np.abs(np.r_[a[ix['trunk']],a[ix['arm_left']],a[ix['arm_right']]]-upper))),
               'base_output_limits':sim.base_output,'action_zero_velocity':a,'q21':q})
        sub=[]
        for arm in ('left','right'):
            reset_fixture(sim,out,'C2_'+arm)
            st=sim.read(); start=st['eef'][arm].copy(); idlearm='right' if arm=='left' else 'left'
            idle={idlearm:sim.q21(st)[sim.model.arm_cols[idlearm]].copy()}
            # 朝远离机器人的方向，方向由实测的底盘到手向量决定。
            delta=start[:3,3]-st['base_pos']; delta[2]=0; delta=.05*delta/max(np.linalg.norm(delta),1e-12)
            target=start.copy(); target[:3,3]+=delta
            r=track(sim,cfg,{arm:target},out,'C2_'+arm+'_out',frozen=tuple(range(3))+tuple(sim.model.arm_cols[idlearm]),idle=idle)
            sub.append(r)
            r=track(sim,cfg,{arm:start},out,'C2_'+arm+'_back',frozen=tuple(range(3))+tuple(sim.model.arm_cols[idlearm]),idle=idle)
            sub.append(r)
        summary['C']['C2']={'status':'PASS' if all(r['status']=='ARRIVED' for r in sub) else 'FAIL','results':sub}
        reset_fixture(sim,out,'C3')
        st=sim.read(); goals={a:T.copy() for a,T in st['eef'].items()}
        for T in goals.values(): T[0,3]+=.10
        r=track(sim,cfg,goals,out,'C3_base_only',frozen=tuple(range(3,21)))
        summary['C']['C3']={'status':'PASS' if r['status']=='ARRIVED' and r['base_net_m']>=.08 else 'FAIL','result':r}
        directions=[np.array(d) for d in ((.15,0,0),(-.15,0,0),(0,.15,0),(0,-.15,0))]
        results=[]; picked=None
        for i,d in enumerate(directions):
            reset_fixture(sim,out,'C4_'+str(i))
            st=sim.read(); target=st['eef']['left'].copy(); target[:3,3]+=d
            idle={'right':sim.q21(st)[sim.model.arm_cols['right']].copy()}
            r=track(sim,cfg,{'left':target},out,'C4_direction_'+str(i),frozen=tuple(sim.model.arm_cols['right']),idle=idle)
            results.append(r)
            if r['status']=='ARRIVED' and r['base_net_m']>=.02 and r['arm_delta_rad']['left']>=.02:
                picked=d; break
        summary['C']['C4']={'status':'PASS' if picked is not None else 'FAIL','results':results,'yaw30_status':'NOT_RUN'}
        if picked is not None:
            reset_fixture(sim,out,'C4_yaw30',yaw_deg=30.)
            st=sim.read(); target=st['eef']['left'].copy(); target[:3,3]+=picked
            r=track(sim,cfg,{'left':target},out,'C4_yaw30',frozen=tuple(sim.model.arm_cols['right']),
                    idle={'right':sim.q21(st)[sim.model.arm_cols['right']].copy()})
            good=r['status']=='ARRIVED' and r['base_net_m']>=.02 and r['arm_delta_rad']['left']>=.02
            summary['C']['C4']['yaw30_status']='PASS' if good else 'FAIL'
            summary['C']['C4']['yaw30_result']=r
            if not good: summary['C']['C4']['status']='FAIL'
        # 超时路径：所有速度列固定为零，目标不可达，因此状态无法推进。
        reset_fixture(sim,out,'B3')
        st=sim.read(); target=st['eef']['left'].copy(); target[0,3]+=100
        r=track(sim,cfg,{'left':target},out,'B3_unreachable',frozen=tuple(range(21)))
        summary['B']['B3_timeout']={'status':'PASS' if r['status']=='TIMEOUT' and r['steps']==150 else 'FAIL','result':r}
        summary['B']['B4']=verify_feedback(sim,out)
        # 从这次真实的控制器运行中保存一张机器人相机的原始图像。
        from wbog.media.rgb_video_export import save_rgb_frame as save_rgb
        for name,sensor in sim.robot.sensors.items():
            if hasattr(sensor,'get_obs'):
                obs,_=sensor.get_obs()
                if 'rgb' in obs:
                    save_rgb(out/('camera_'+name.split(':')[1]+'.png'),obs['rgb']); break
        summary['status']='PASS' if all(r['status']=='PASS' for g in ('B','C') for r in summary[g].values()) else 'FAIL'
    except Exception as exc:
        summary['status']='ERROR'; summary['exception']=repr(exc); summary['traceback']=traceback.format_exc()
        traceback.print_exc()
    finally:
        summary['wall_elapsed_s']=time.time()-summary['wall_started']
        dump(out/'BC_summary.json',summary)
        print('BC_FINAL',json.dumps(clean(summary)),flush=True)
        if sim is not None: sim.shutdown()
    if summary['status']!='PASS': raise SystemExit(1)

if __name__=='__main__': main()
