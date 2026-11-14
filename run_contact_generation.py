#!/usr/bin/env python3
"""Run WBCMimic target replay in ep543's restored close-drawer scene.

Use the saved source command-FK targets, never source observed poses as targets.
Run identity first. This entry always saves N actions with N+1 actual states,
physical drawer-link contacts and serialized simulator states for replay.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import traceback
import numpy as np
from wbog.seed_scene import ROOT, array, episode543, restore
from wbog.augmentation import transform_eef_targets
from wbog.wbc_qp import WbcConfig, solve_wbc, actual_error
from wbog.contact_metrics import push_metrics


def clean(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    if isinstance(v, dict): return {k:clean(x) for k,x in v.items()}
    if isinstance(v, (tuple,list)): return [clean(x) for x in v]
    return v


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=ROOT/'runs/E_ep543_source_20261114_root01')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--start-frame',type=int,default=4451)
    ap.add_argument('--end-frame',type=int,default=4919)
    ap.add_argument('--slack-weight-cap',type=float,default=1000.)
    ap.add_argument('--translation',type=float,nargs=3,default=[0.,0.,0.])
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'frames').mkdir()
    cfg=json.loads((args.source/'config.json').read_text())
    source_summary=json.loads((args.source/'summary.json').read_text())
    if source_summary['status']!='SOURCE_PREFIX_EXECUTED' or source_summary['completed_actions']<args.end_frame:
        raise RuntimeError('A completed source execution is required')
    source=np.load(args.source/'trajectory.npz')
    snapshots=np.load(args.source/'scene_states.npz')
    frames=snapshots['frame']
    matches=np.flatnonzero(frames==args.start_frame)
    if len(matches)!=1: raise ValueError('The exact source start snapshot is missing')
    source_actions,initial_source_states=episode543()
    source_targets=source['command_eef_world'][args.start_frame:args.end_frame]
    if len(source_targets)!=args.end_frame-args.start_frame or not np.isfinite(source_targets).all():
        raise ValueError('Bad source target range')
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    result=dict(stage='WBC_AUGMENTATION' if np.linalg.norm(args.translation)>0 else 'WBC_IDENTITY',
                translation=args.translation,status='RUNNING',source=str(args.source),source_episode=543,
                source_start_frame=args.start_frame,source_end_frame=args.end_frame,
                target_semantics='FK of source joint-position command at measured source base',
                source_waypoints=len(source_targets),completed_waypoints=0,whole_task_success=False,
                scope='complete close-drawer subtask, not the complete BEHAVIOR episode')
    records=[];actions=[];goals_log=[];velocities=[];source_frames=[];states=[];events=[]
    env=None; started=time.monotonic(); final_info=None

    def flush():
        if records:
            fields={k:np.stack([r[k] for r in records]) for k in records[0]}
            np.savez_compressed(args.out/'trajectory.npz',**fields,actions=np.asarray(actions),
                                targets=np.asarray(goals_log),u=np.asarray(velocities),
                                source_frame=np.asarray(source_frames),time=np.arange(len(records))/30)
            np.savez_compressed(args.out/'sim_states.npz',states=np.stack(states))
        (args.out/'contact_events.json').write_text(json.dumps(events))
        result['executed_actions']=len(actions)
        result['wall_seconds']=time.monotonic()-started
        (args.out/'summary.json').write_text(json.dumps(clean(result),indent=2))

    try:
        import torch
        import omnigibson as og
        from omnigibson.macros import gm
        from wbog.behavior_sim import BehaviorSim
        from omnigibson.object_states import Open
        gm.USE_GPU_DYNAMICS=False
        print('GEN creating_environment',flush=True)
        env=og.Environment(configs=cfg)
        robot,idx,cabinet,tro=restore(env,initial_source_states[0])
        og.sim.load_state(torch.tensor(snapshots['states'][int(matches[0])],dtype=torch.float32),serialized=True)
        adapter=BehaviorSim(env,cfg['robots'][0],cabinet)
        # A simulator step is necessary after load_state for OG spatial-state caches.
        # Use the source command from the immediately preceding control interval.
        env.step(torch.tensor(source_actions[args.start_frame-1],dtype=torch.float32))
        first=adapter.record()
        restored_error=dict(base_m=float(np.linalg.norm(first['base'][:3,3]-source['base'][args.start_frame,:3,3])),
                            joint_rad=float(np.max(np.abs(first['q']-source['q'][args.start_frame]))))
        result['restored_after_refresh_error']=restored_error
        # One refresh interval can move the robot. Reject gross state/layout mismatch.
        if restored_error['base_m']>.02 or restored_error['joint_rad']>.03:
            raise RuntimeError(f'Snapshot restoration mismatch: {restored_error}')
        old_object=first['cabinet_pose'].copy()
        new_object=old_object.copy()
        if np.linalg.norm(args.translation)>0:
            from wbog.initial_geometry import move_cabinet
            grippers={'left':float(source_actions[args.start_frame,14]),'right':float(source_actions[args.start_frame,22])}
            placement=move_cabinet(adapter,args.translation,grippers)
            (args.out/'initial_geometry.json').write_text(json.dumps(placement,indent=2))
            if not placement['valid']: raise RuntimeError(placement['reason'])
            new_object=np.asarray(placement['target_object_world'])
            first=adapter.record()
        transformed=np.stack([transform_eef_targets(source_targets[:,j],old_object,new_object) for j in range(2)],axis=1)
        np.savez_compressed(args.out/'seed_targets.npz',source_targets=source_targets,transformed_targets=transformed,
                            source_object_world=old_object,target_object_world=new_object)
        wcfg=WbcConfig(dt=adapter.control_dt,slack_weight_cap=args.slack_weight_cap)
        (args.out/'wbc_config.json').write_text(json.dumps(asdict(wcfg),indent=2))
        records.append(first);states.append(array(og.sim.dump_state(serialized=True)))
        events.append(dict(step=0,contacts=adapter.contact_pairs()))
        head=next(s for name,s in robot.sensors.items() if 'zed_link' in name)

        def image(step):
            from PIL import Image
            obs,_=head.get_obs()
            Image.fromarray(array(obs['rgb'])[...,:3].astype('uint8')).save(args.out/'frames'/f'{step:06d}.png')
        image(0)
        max_steps=int(min(600,max(60,3*len(source_targets)/30+30))*30)
        max_waypoint_steps=150
        max_eq=max_bound=0.
        for wi, pair in enumerate(transformed):
            target={arm:pair[j] for j,arm in enumerate(('left','right'))}
            sf=args.start_frame+wi
            grippers={'left':float(source_actions[sf,14]),'right':float(source_actions[sf,22])}
            for attempt in range(max_waypoint_steps):
                if len(actions)>=max_steps: raise RuntimeError('EPISODE_TIME_LIMIT')
                st=adapter.read()
                solution=solve_wbc(adapter.model,wcfg,st['T_world_base'],adapter.q21(st),target)
                if solution['status']!='SOLVED':
                    result['solver_failure']=clean(solution)
                    raise RuntimeError('SOLVER_'+solution['status'])
                action=adapter.action(st,solution['u'],grippers)
                _,_,terminated,truncated,infos=env.step(torch.tensor(action,dtype=torch.float32))
                final_info=infos[0]
                actions.append(action);velocities.append(solution['u']);goals_log.append(pair);source_frames.append(sf)
                current=adapter.record();records.append(current)
                states.append(array(og.sim.dump_state(serialized=True)))
                events.append(dict(step=len(actions),contacts=adapter.contact_pairs()))
                errs=[actual_error(current['eef'][j],pair[j]) for j in range(2)]
                max_eq=max(max_eq,solution['eq_residual']);max_bound=max(max_bound,solution['bound_violation'])
                if len(actions)%15==0: image(len(actions))
                if len(actions)%150==0:
                    print('GEN_PROGRESS',len(actions),'source_frame',sf,'cabinet_q',current['cabinet_q'].tolist(),
                          'errors',errs,flush=True)
                    result['completed_waypoints']=wi
                    flush()
                if bool(array(truncated).any()) or bool(array(terminated).any()):
                    raise RuntimeError('ENVIRONMENT_TERMINATED')
                if all(p<=.010 and r<=np.deg2rad(3.) for p,r in errs): break
            else:
                result['failed_waypoint']=dict(source_frame=sf,errors=errs)
                raise RuntimeError('WAYPOINT_TIME_LIMIT')
            result['completed_waypoints']=wi+1
        image(len(actions))
        fields={k:np.stack([r[k] for r in records]) for k in records[0]}
        metrics=push_metrics(fields,adapter.control_dt)
        (args.out/'contact_metrics.json').write_text(json.dumps(metrics,indent=2))
        closed_predicate = not bool(cabinet.states[Open].get_value())
        result['closed_predicate'] = closed_predicate
        result.update(status='PASS' if metrics['closed'] and closed_predicate and metrics['passed'] else 'ACCEPTANCE_FAILED',
                      subtask_closed=metrics['closed'],contact_coordination=metrics['passed'],
                      max_qp_equality_residual=max_eq,max_qp_bound_violation=max_bound,
                      final_task_info=str(final_info))
        print('GEN_FINISH',json.dumps(clean(result)),flush=True)
    except BaseException as exc:
        result.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        print(result['traceback'],flush=True)
    finally:
        if records and 'contact_metrics.json' not in [p.name for p in args.out.iterdir()]:
            fields={k:np.stack([r[k] for r in records]) for k in records[0]}
            (args.out/'contact_metrics.json').write_text(json.dumps(push_metrics(fields),indent=2))
        flush()
        if env is not None: og.shutdown()

if __name__=='__main__': main()
