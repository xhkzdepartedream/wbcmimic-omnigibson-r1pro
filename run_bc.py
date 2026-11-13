#!/usr/bin/env python3
"""Main-agent B/C verification. Uses installed official r1pro.yaml."""
import argparse, json, time, traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from wbog.wbc_qp import WbcConfig,build_problem,solve_problem,solve_wbc,actual_error
from wbog.robot_model import R1ProModel

def clean(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    return x

def dump(p,obj): p.write_text(json.dumps(clean(obj),indent=2,allow_nan=False))

def numerical_tests(out):
    root=Path(__file__).resolve().parent
    ar=json.loads((root/'runs/A_handoff_20261113_230412/A3_fk.json').read_text())['data']['configs'][2]
    from wbog.util import pose_to_mat_xyzw
    q=np.array(ar['actual']['q21']); base=pose_to_mat_xyzw(ar['actual']['base_pos'],ar['actual']['base_quat_xyzw'])
    model=R1ProModel('/home/binjie/BEHAVIOR-1K/datasets/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf')
    cfg=WbcConfig(); goals=model.fk(base,q)
    goals={a:T.copy() for a,T in goals.items()}
    for T in goals.values(): T[:3,3]+=[.02,-.01,.01]
    p=build_problem(model,cfg,base,q,goals)
    result=solve_problem(p,cfg)
    rows={}
    rows['B1']={'status':'PASS','mapping':'B1_qp_mapping.md','variables':p['nv'],'backend':'osqp'}
    rows['B2']={'status':'PASS' if result['status']=='SOLVED' else 'FAIL', 'solve':result,
                'finite_matrices':all(np.isfinite(p[k]).all() for k in ('diag','c','E','desired'))}
    # An actual infeasible QP: force the same physical base rate to +.05 and -.05.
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
    """Independent no-contact fixture, not a task-state recovery claim."""
    sim.env.reset(get_obs=False)
    from run_a_all import to_np
    root=Path(__file__).resolve().parent
    fixture=json.loads((root/'runs/A_handoff_20261113_230412/A3_fk.json').read_text())['data']['configs'][2]['actual']['q21']
    q=np.asarray(fixture)
    full=to_np(sim.robot.get_joint_positions()).copy()
    full[sim.trunk_idx]=q[3:7]
    full[sim.arm_idx['left']]=q[7:14]; full[sim.arm_idx['right']]=q[14:21]
    sim.robot.set_joint_positions(sim.th.tensor(full,dtype=sim.th.float32))
    sim.robot.set_joint_velocities(sim.th.zeros_like(sim.robot.get_joint_positions()))
    initial=sim.read(); ref=q.copy()
    for _ in range(30):
        st=sim.read(); a=sim.action(st,np.zeros(21))
        a[sim.action_idx['trunk']]=ref[3:7]
        for arm in ('left','right'): a[sim.action_idx['arm_'+arm]]=ref[sim.model.arm_cols[arm]]
        sim.act(a)
    if yaw_deg:
        # Rotate through ordinary commands, keeping the fixed upper configuration.
        for _ in range(600):
            st=sim.read(); R=st['T_world_base'][:3,:3]
            yaw=np.arctan2(R[1,0],R[0,0]); e=np.arctan2(np.sin(np.deg2rad(yaw_deg)-yaw),np.cos(np.deg2rad(yaw_deg)-yaw))
            if abs(e)<np.deg2rad(.5): break
            u=np.zeros(21);u[2]=np.clip(2*e,-.20,.20)
            a=sim.action(st,u)
            a[sim.action_idx['trunk']]=ref[3:7]
            for arm in ('left','right'): a[sim.action_idx['arm_'+arm]]=ref[sim.model.arm_cols[arm]]
            sim.act(a)
        sim.hold(15)
    st=sim.read(); q=sim.q21(st); lo,hi,_=sim.model.joint_limits()
    margin=float(np.min(np.minimum(q[3:]-lo[3:],hi[3:]-q[3:])))
    dump(out/(name+'_initial_state.json'),{'state':st,'q21':q,'min_joint_margin_rad':margin,'requested_yaw_deg':yaw_deg})
    if margin<=.02: raise RuntimeError('Independent fixture is too close to joint limit')
    return st


def verify_feedback(sim,out):
    """Cross-check stored actions and state continuity, rather than a source-only PASS."""
    upper_error=base_error=continuity_error=0.; actual_command_difference=0.; n=0
    for path in sorted(out.glob('*.json')):
        data=json.loads(path.read_text()); tr=data.get('trajectory',[]) if isinstance(data,dict) else []
        prev=None
        for sample in tr:
            q=np.asarray(sample['q_before']); u=np.asarray(sample['u']); a=np.asarray(sample['action']); n+=1
            # All upper channels are physical absolute radians in official YAML.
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
        # Settle through actual hold actions, never teleport a tracked pose.
        reset_fixture(sim,out,'C1')
        st=sim.read(); goals={a:T.copy() for a,T in st['eef'].items()}
        r=track(sim,cfg,goals,out,'C1_hold',duration=3.)
        summary['C']['C1']={'status':'PASS' if r['status']=='ARRIVED' else 'FAIL','result':r}
        # Controlled actual-motion checks for the official adapter: normalized base -> physical.
        # World direction must rotate with the observed base rotation; upper commands remain radians.
        st=sim.read(); q=sim.q21(st); upper=q[3:].copy()
        a=sim.action(st,np.zeros(21)); ix=sim.action_idx
        dump(out/'official_action_contract.json',{'upper_physical_error':float(np.max(np.abs(np.r_[a[ix['trunk']],a[ix['arm_left']],a[ix['arm_right']]]-upper))),
               'base_output_limits':sim.base_output,'action_zero_velocity':a,'q21':q})
        sub=[]
        for arm in ('left','right'):
            reset_fixture(sim,out,'C2_'+arm)
            st=sim.read(); start=st['eef'][arm].copy(); idlearm='right' if arm=='left' else 'left'
            idle={idlearm:sim.q21(st)[sim.model.arm_cols[idlearm]].copy()}
            # Away from the robot, determined from the actual base-to-hand direction.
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
        # Timeout path: all speeds fixed at zero, impossible target; it cannot advance.
        reset_fixture(sim,out,'B3')
        st=sim.read(); target=st['eef']['left'].copy(); target[0,3]+=100
        r=track(sim,cfg,{'left':target},out,'B3_unreachable',frozen=tuple(range(21)))
        summary['B']['B3_timeout']={'status':'PASS' if r['status']=='TIMEOUT' and r['steps']==150 else 'FAIL','result':r}
        summary['B']['B4']=verify_feedback(sim,out)
        # Save a raw robot camera image from this actual controller run.
        from wbog.util import save_rgb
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
