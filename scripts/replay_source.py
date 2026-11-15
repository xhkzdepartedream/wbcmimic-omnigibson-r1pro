#!/usr/bin/env python3
"""Execute selected source actions and preserve world targets / contact states.

Run on robotnet only, via launch_source_replay.py. This checks source recovery,
not augmentation. A truncated close-drawer prefix is not whole-task success.
The output has N actions and N+1 actual states. No source observation is used to
teleport the robot during execution.
"""
import argparse
import json
import time
import traceback
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from wbog.seed_scene import (array, configuration, load_episode, source_episode, restore, robot_record)
from wbog.robot_model import R1ProModel
from wbog.state_archive import save_states


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--episode', type=int, choices=[543, 577], default=543)
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--snapshot-start', type=int, default=4400)
    ap.add_argument('--resolution', type=int, default=256)
    args = ap.parse_args()
    if args.steps <= 0 or args.snapshot_start < 1 or args.resolution <= 0:
        ap.error('steps and resolution must be positive; snapshot-start must be >= 1')
    seed = source_episode(args.episode)
    args.out.mkdir(parents=True, exist_ok=True)
    frames = args.out / 'frames'
    frames.mkdir(exist_ok=True)
    actions, source = load_episode(seed.episode)
    n = min(args.steps, len(actions))
    if not 0 <= n <= len(actions):
        raise ValueError('Invalid replay length')
    cfg = configuration(args.resolution, instance_id=seed.instance_id)
    (args.out / 'config.json').write_text(json.dumps(cfg, indent=2))
    result = {'stage': 'SOURCE_REPLAY', 'episode': seed.episode, 'instance_id': seed.instance_id, 'requested_actions': n,
              'source_data': str(seed.data), 'source_video': str(seed.video),
              'source_video_start_s': seed.video_start_s, 'snapshot_start': args.snapshot_start,
              'total_source_actions': len(actions), 'completed_actions': 0, 'status': 'STARTING',
              'target_semantics': 'FK of source absolute joint-position command at actual replayed base pose',
              'whole_task_success': False, 'camera_head_aperture': 40., 'collection_base_mass_kg': 250.}
    env = None
    records, command_goals, snapshots, snapshot_frames, contact_events = [], [], [], [], []
    final_info = None
    start = time.monotonic()

    def write_summary():
        result['wall_seconds'] = time.monotonic() - start
        (args.out / 'summary.json').write_text(json.dumps(result, indent=2))

    def flush():
        result['completed_actions'] = max(0, len(records) - 1)
        if snapshots:
            lengths = [len(s) for s in snapshots]
            result['snapshot_state_length_range'] = [min(lengths), max(lengths)]
        write_summary()
        if records:
            arrays = {k: np.stack([s[k] for s in records]) for k in records[0]}
            np.savez_compressed(args.out / 'trajectory.npz', **arrays,
                                actions=actions[:len(command_goals)],
                                command_eef_world=np.asarray(command_goals),
                                source_observation=source[:len(records)])
        if snapshots:
            save_states(args.out / 'scene_states.npz', snapshots, frame=np.asarray(snapshot_frames))
        (args.out / 'contact_events.json').write_text(json.dumps(contact_events))
        write_summary()

    try:
        import torch
        import omnigibson as og
        from omnigibson.utils.usd_utils import RigidContactAPI
        from omnigibson.macros import gm
        gm.USE_GPU_DYNAMICS = False
        print('REPLAY_STEP creating_environment', flush=True)
        env = og.Environment(configs=cfg)
        robot, idx, cabinet, tro = restore(env, source[0], instance_id=seed.instance_id)
        model = R1ProModel(str(robot.urdf_path))
        np.savez_compressed(args.out / 'initial_sim_state.npz', state=array(og.sim.dump_state(serialized=True)))
        first = robot_record(robot, idx, cabinet)
        records.append(first)
        result['initial_actual_joint_max_error_rad'] = float(np.max(np.abs(
            first['q'] - np.r_[source[0,53:57],source[0,3:10],source[0,28:35]])))
        result['initial_relative_eef_error_m'] = [float(np.linalg.norm(first['eef_relative'][i,:3,3] -
                                                    source[0,s:s+3])) for i,s in enumerate([17,42])]
        hand_links = {side: {link for name,link in robot.links.items()
                             if name.startswith(side) and ('gripper' in name or 'eef' in name)}
                      for side in ['left','right']}
        for side, links in hand_links.items():
            if not links or RigidContactAPI.get_contact_row_indices(0, links).numel() == 0:
                raise RuntimeError(f'No contact sensor rows for {side} gripper')
        head = next(s for name,s in robot.sensors.items() if 'zed_link' in name)
        result['head_camera_actual'] = {'aperture': float(head.horizontal_aperture), 'focal_length': float(head.focal_length)}
        print('REPLAY_STEP restored', json.dumps(result), flush=True)

        def image(frame):
            obs,_ = head.get_obs()
            a = array(obs['rgb'])[...,:3].astype(np.uint8)
            Image.fromarray(a).save(frames / f'{frame:06d}.png')
            return a

        rgb = image(0)
        from wbog.scene_restore import source_frame as _source_frame
        src,src_frame,src_ms = _source_frame(video=seed.video, episode_start_s=seed.video_start_s)
        result['source_video_decoded_frame'] = src_frame
        result['source_video_decoded_ms'] = src_ms
        src_im = Image.fromarray(src).resize((512,512))
        sim_im = Image.fromarray(rgb).resize((512,512))
        panel = Image.new('RGB', (1024,540), 'white')
        panel.paste(src_im, (0,28)); panel.paste(sim_im, (512,28))
        d=ImageDraw.Draw(panel)
        d.text((10,6),f'Source ep{seed.episode} first frame',fill='black')
        d.text((522,6),'Restored; head aperture=40.0',fill='black')
        panel.save(args.out / 'first_frame_comparison.png')
        if result['initial_actual_joint_max_error_rad'] > .005 or max(result['initial_relative_eef_error_m']) > .01:
            raise RuntimeError('Initial source joint/eef state mismatch')
        write_summary()
        for i in range(n):
            st = records[-1]
            q21 = np.r_[np.zeros(3), actions[i,3:7], actions[i,7:14], actions[i,15:22]]
            fk = model.fk(st['base'], q21)
            command_goals.append(np.stack([fk['left'],fk['right']]))
            _,_,terminated,truncated,infos = env.step(torch.tensor(actions[i], dtype=torch.float32))
            final_info = infos[0]
            current = robot_record(robot,idx,cabinet)
            records.append(current)
            result['completed_actions'] = i+1
            if i+1 >= args.snapshot_start:
                snapshots.append(array(og.sim.dump_state(serialized=True)))
                snapshot_frames.append(i+1)
                events={side: {
                    'current_pairs': sorted(RigidContactAPI.get_contact_pairs(0, links, {cabinet}, current_only=True)),
                    'interval_pairs': sorted(RigidContactAPI.get_contact_pairs(0, links, {cabinet}, current_only=False))}
                    for side,links in hand_links.items()}
                contact_events.append({'frame':i+1,'contacts':events})
            if (i+1) % 150 == 0 or i+1 in (*seed.milestone_frames, n):
                image(i+1)
                errs=[float(np.linalg.norm(current['eef_relative'][j,:3,3]-source[min(i+1,len(source)-1),s:s+3]))
                      for j,s in enumerate([17,42])]
                print('REPLAY_PROGRESS', i+1, 'sim_s', (i+1)/30,
                      'cabinet_q', current['cabinet_q'].tolist(), 'source_eef_error_m', errs,flush=True)
                if i+1 <= 600 and max(errs) > .10:
                    raise RuntimeError(f'Source replay diverged within first 20 s: eef errors {errs}')
            if (i+1) % 500 == 0:
                flush()
            if bool(array(terminated).any()) or bool(array(truncated).any()):
                result['termination_info']=str(final_info)
                result['status']='SOURCE_TERMINATED'
                break
        else:
            result['status']='SOURCE_PREFIX_EXECUTED' if n<len(actions) else 'SOURCE_EPISODE_EXECUTED'
        result['final_cabinet_q']=records[-1]['cabinet_q'].tolist()
        result['source_observation_eef_rms_m']=[float(np.sqrt(np.mean([
            np.linalg.norm(s['eef_relative'][j,:3,3]-source[k,start_idx:start_idx+3])**2
            for k,s in enumerate(records[:len(source)])]))) for j,start_idx in enumerate([17,42])]
        result['final_task_info']=str(final_info)
        print('REPLAY_FINISH',json.dumps(result),flush=True)
    except BaseException as exc:
        result.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        print(result['traceback'],flush=True)
        raise
    finally:
        try:
            flush()
        except Exception as exc:
            result.update(status='FAILED', artifact_write_error=repr(exc),
                          artifact_write_traceback=traceback.format_exc())
            write_summary()
            raise
        finally:
            if env is not None:
                print('REPLAY_STEP shutdown',flush=True)
                og.shutdown()

if __name__=='__main__':
    main()
