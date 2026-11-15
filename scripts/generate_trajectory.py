#!/usr/bin/env python3
"""Run WBCMimic target replay in a selected restored close-drawer scene.

Use the saved source command-FK targets, never source observed poses as targets.
Run identity first. This entry always saves N actions with N+1 actual states,
physical drawer-link contacts and serialized simulator states for replay.
COMPLETED means all targets were executed and records saved, regardless of quality.
Assess the saved arrays separately with scripts.assess_contact / validate_trajectory.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import traceback
import numpy as np
from wbog.seed_scene import array, load_episode, source_episode, restore
from wbog.project_paths import RUN_SOURCE_REPLAY
from wbog.augmentation import transform_eef_targets
from wbog.wbc_qp import WbcConfig, solve_wbc, actual_error
from wbog.state_archive import save_states, state_at


def clean(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    if isinstance(v, dict): return {k:clean(x) for k,x in v.items()}
    if isinstance(v, (tuple,list)): return [clean(x) for x in v]
    return v


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=RUN_SOURCE_REPLAY)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--start-frame',type=int,default=4451)
    ap.add_argument('--end-frame',type=int,default=4919)
    ap.add_argument('--slack-weight-cap',type=float,default=1000.)
    ap.add_argument('--waypoint-position-tolerance',type=float,default=.010,
                    help='Actual EEF position error allowed before advancing, in metres')
    ap.add_argument('--translation',type=float,nargs=3,default=[0.,0.,0.])
    args=ap.parse_args()
    if not np.isfinite(args.waypoint_position_tolerance) or args.waypoint_position_tolerance<=0:
        ap.error('waypoint-position-tolerance must be finite and positive')
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'frames').mkdir(exist_ok=True)
    cfg=json.loads((args.source/'config.json').read_text())
    source_summary=json.loads((args.source/'summary.json').read_text())
    if (source_summary['status'] not in ('SOURCE_PREFIX_EXECUTED','SOURCE_EPISODE_EXECUTED')
            or source_summary['completed_actions']<args.end_frame):
        raise RuntimeError('A completed source execution is required')
    if not 1 <= args.start_frame < args.end_frame:
        raise ValueError('Source interval must satisfy 1 <= start < end')
    seed=source_episode(source_summary['episode'])
    if (cfg['task']['activity_instance_id'] != seed.instance_id
            or source_summary.get('instance_id',seed.instance_id) != seed.instance_id):
        raise ValueError('Source episode and scene instance do not match')
    source=np.load(args.source/'trajectory.npz')
    snapshots=np.load(args.source/'scene_states.npz')
    frames=snapshots['frame']
    matches=np.flatnonzero(frames==args.start_frame)
    if len(matches)!=1: raise ValueError('The exact source start snapshot is missing')
    source_actions,initial_source_states=load_episode(seed.episode)
    source_targets=source['command_eef_world'][args.start_frame:args.end_frame]
    if len(source_targets)!=args.end_frame-args.start_frame or not np.isfinite(source_targets).all():
        raise ValueError('Bad source target range')
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    result=dict(stage='WBC_AUGMENTATION' if np.linalg.norm(args.translation)>0 else 'WBC_IDENTITY',
                translation=args.translation,status='RUNNING',source=str(args.source.resolve()),source_episode=seed.episode,source_instance=seed.instance_id,
                source_start_frame=args.start_frame,source_end_frame=args.end_frame,
                target_semantics='FK of source joint-position command at measured source base',
                source_waypoints=len(source_targets),completed_waypoints=0,whole_task_success=False,
                waypoint_position_tolerance_m=args.waypoint_position_tolerance,
                scope='complete close-drawer subtask, not the complete BEHAVIOR episode')
    records=[];actions=[];goals_log=[];velocities=[];source_frames=[];states=[];events=[]
    env=None; started=time.monotonic(); final_info=None

    def flush():
        if records:
            fields={k:np.stack([r[k] for r in records]) for k in records[0]}
            np.savez_compressed(args.out/'trajectory.npz',**fields,actions=np.asarray(actions),
                                targets=np.asarray(goals_log),u=np.asarray(velocities),
                                source_frame=np.asarray(source_frames),time=np.arange(len(records))/30)
            save_states(args.out/'sim_states.npz',states)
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
        robot,idx,cabinet,tro=restore(env,initial_source_states[0],instance_id=seed.instance_id)
        og.sim.load_state(torch.tensor(state_at(snapshots,int(matches[0])),dtype=torch.float32),serialized=True)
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
                if all(p<=args.waypoint_position_tolerance and r<=np.deg2rad(3.) for p,r in errs): break
            else:
                result['failed_waypoint']=dict(source_frame=sf,errors=errs)
                raise RuntimeError('WAYPOINT_TIME_LIMIT')
            result['completed_waypoints']=wi+1
        image(len(actions))
        closed_predicate = not bool(cabinet.states[Open].get_value())
        result['closed_predicate'] = closed_predicate
        result.update(status='COMPLETED',
                      max_qp_equality_residual=max_eq,max_qp_bound_violation=max_bound,
                      final_task_info=str(final_info))
        print('GEN_FINISH',json.dumps(clean(result)),flush=True)
    except BaseException as exc:
        result.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        print(result['traceback'],flush=True)
    finally:
        flush()
        if env is not None: og.shutdown()

if __name__=='__main__': main()
