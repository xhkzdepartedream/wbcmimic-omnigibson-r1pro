#!/usr/bin/env python3
"""Independently restore a saved initial simulator state and re-execute its actions.

No QP, source demonstrations or per-step state resets are used. Five time
samples and the final drawer/base errors are compared with the saved rollout.
"""
import argparse
import json
from pathlib import Path
import time
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
from wbog.seed_scene import array
from wbog.state_archive import state_at, state_count


def validate_replay_input(original, saved_states):
    """Require N actions and N+1 actual robot and serialized scene states."""
    actions = original['actions']
    if state_count(saved_states) != len(actions) + 1 or len(original['q']) != len(actions) + 1:
        raise ValueError('Require N actions and N+1 saved states')
    return actions


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frame-stride',type=int,default=1,help='Save one real image every N control steps (30/N fps)')
    p.add_argument('--video-width',type=int,default=1024)
    p.add_argument('--video-height',type=int,default=768)
    args=p.parse_args()
    if args.frame_stride<1 or min(args.video_width,args.video_height)<16:
        p.error('Frame stride must be positive and image dimensions at least 16')
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'frames').mkdir(exist_ok=True)
    cfg=json.loads((args.input/'config.json').read_text())
    original=np.load(args.input/'trajectory.npz')
    saved_states=np.load(args.input/'sim_states.npz')
    actions=validate_replay_input(original,saved_states)
    # A separate camera makes the base, arms and drawer visible together.
    cabinet_pos=original['cabinet_pose'][0,:3,3]
    base_pos=original['base'][0,:3,3]
    away=base_pos-cabinet_pos;away[2]=0.;away/=np.linalg.norm(away)
    side=np.cross([0.,0.,1.],away)
    look=(base_pos+cabinet_pos)/2;look[2]=.65
    camera=look+1.5*away+1.7*side+[0.,0.,1.2]
    z=(camera-look)/np.linalg.norm(camera-look)
    x=np.cross([0.,0.,1.],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    cfg['env']['external_sensors']=[dict(sensor_type='VisionSensor',name='contact_review',
        position=camera.tolist(),orientation=Rotation.from_matrix(np.column_stack([x,y,z])).as_quat().tolist(),
        pose_frame='world',include_in_obs=False,modalities=['rgb'],
        sensor_kwargs=dict(image_height=args.video_height,image_width=args.video_width,horizontal_aperture=40.))]
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2))
    result=dict(stage='INDEPENDENT_ACTION_REPLAY',status='RUNNING',input=str(args.input.resolve()),
                executed_actions=0,whole_task_success=False)
    env=None;records=[];started=time.monotonic();final_info=None
    try:
        import torch
        import omnigibson as og
        from omnigibson.macros import gm
        from omnigibson.object_states import Open
        from wbog.behavior_sim import BehaviorSim
        gm.USE_GPU_DYNAMICS=False
        env=og.Environment(configs=cfg)
        robot=env.scene.robots[0]
        og.sim.stop();robot.base_footprint_link.mass=250.;og.sim.play()
        env.reset(get_obs=False)
        og.sim.load_state(torch.tensor(state_at(saved_states,0),dtype=torch.float32),serialized=True)
        og.sim.render()
        cabinet=env.task.object_scopes[0]['cabinet.n.01_1']
        adapter=BehaviorSim(env,cfg['robots'][0],cabinet)
        records.append(adapter.record())
        review=env._external_sensors[0]['contact_review']
        capture=dict(control_dt=adapter.control_dt,frame_stride=args.frame_stride,
                     fps=1/(adapter.control_dt*args.frame_stride),camera='external_oblique',
                     width=args.video_width,height=args.video_height)
        (args.out/'video_capture.json').write_text(json.dumps(capture,indent=2))
        def image(k):
            from PIL import Image
            obs,_=review.get_obs()
            Image.fromarray(array(obs['rgb'])[...,:3].astype('uint8')).save(args.out/'frames'/f'{k:06d}.png')
        image(0)
        for k,action in enumerate(actions):
            _,_,terminated,truncated,infos=env.step(torch.tensor(action,dtype=torch.float32))
            final_info=infos[0]
            records.append(adapter.record())
            result['executed_actions']=k+1
            if (k+1)%args.frame_stride==0 or k+1==len(actions): image(k+1)
            if (k+1)%150==0: print('REPLAY_PROGRESS',k+1,records[-1]['cabinet_q'].tolist(),flush=True)
            if bool(array(terminated).any()) or bool(array(truncated).any()):
                raise RuntimeError('ENVIRONMENT_TERMINATED')
        actual={k:np.stack([r[k] for r in records]) for k in records[0]}
        checks=[]
        for k in np.linspace(0,len(actions),5,dtype=int):
            angle=float(Rotation.from_matrix(original['base'][k,:3,:3].T@actual['base'][k,:3,:3]).magnitude())
            checks.append(dict(step=int(k),base_position_error_m=float(np.linalg.norm(
                actual['base'][k,:3,3]-original['base'][k,:3,3])),base_orientation_error_rad=angle,
                joint_max_error_rad=float(np.max(np.abs(actual['q'][k]-original['q'][k]))),
                cabinet_joint_max_error_m=float(np.max(np.abs(actual['cabinet_q'][k]-original['cabinet_q'][k])))))
        result.update(status='COMPLETED',samples=checks,
                      closed_predicate=not bool(cabinet.states[Open].get_value()),
                      final_task_info=str(final_info))
    except BaseException as exc:
        result.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        print(result['traceback'],flush=True)
    finally:
        if records:
            fields={k:np.stack([r[k] for r in records]) for k in records[0]}
            np.savez_compressed(args.out/'actual_trajectory.npz',**fields)
            np.savez_compressed(args.out/'trajectory.npz',**fields,actions=actions[:len(records)-1])
        result['wall_seconds']=time.monotonic()-started
        (args.out/'summary.json').write_text(json.dumps(result,indent=2))
        print('REPLAY_FINISH',json.dumps(result),flush=True)
        if env is not None:og.shutdown()

if __name__=='__main__':main()
