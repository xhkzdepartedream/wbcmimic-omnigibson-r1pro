"""Check every saved action/state pair and rigid target transform, without simulation."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.assess_contact import assess_run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    a=p.parse_args()
    d=np.load(a.run/'trajectory.npz')
    seed=np.load(a.run/'seed_targets.npz')
    s=json.loads((a.run/'summary.json').read_text())
    n=len(d['actions'])
    checks={}
    checks['action_count']=n
    checks['complete_state_lengths']=all(len(d[k])==n+1 for k in
        ('base','q','eef','eef_relative','cabinet_q','joint_positions','drawer_pose','cabinet_pose','contact','time'))
    checks['complete_action_lengths']=all(len(d[k])==n for k in ('targets','u','source_frame'))
    checks['all_numeric_finite']=all(np.isfinite(d[k]).all() for k in d.files)
    checks['time_step_error_s']=float(np.max(np.abs(np.diff(d['time'])-1/30)))
    f=d['source_frame'];start=s['source_start_frame']
    checks['source_frames_in_order']=bool(np.all(np.diff(f)>=0) and np.all(np.diff(f)<=1))
    checks['all_source_waypoints_visited']=bool(np.array_equal(np.unique(f),np.arange(start,s['source_end_frame'])))
    checks['saved_target_sequence_error']=float(np.max(np.abs(d['targets']-seed['transformed_targets'][f-start])))
    source_relative=np.linalg.solve(seed['source_object_world'],seed['source_targets'])
    new_relative=np.linalg.solve(seed['target_object_world'],seed['transformed_targets'])
    checks['object_relative_position_error_m']=float(np.max(np.linalg.norm(source_relative[...,:3,3]-new_relative[...,:3,3],axis=-1)))
    r=np.swapaxes(source_relative[...,:3,:3],-1,-2)@new_relative[...,:3,:3]
    checks['object_relative_angle_error_rad']=float(np.max(Rotation.from_matrix(r.reshape(-1,3,3)).magnitude()))
    q_command=np.c_[d['actions'][:,3:7],d['actions'][:,7:14],d['actions'][:,15:22]]
    checks['joint_action_mapping_error_rad']=float(np.max(np.abs(q_command-(d['q'][:-1]+d['u'][:,3:]/30))))
    checks['base_action_mapping_error']=float(np.max(np.abs(d['actions'][:,:3]-d['u'][:,:3]/[.75,.75,1.])))
    checks['target_vs_actual_eef_rms_m']=[float(np.sqrt(np.mean(np.linalg.norm(d['targets'][:,j,:3,3]-d['eef'][1:,j,:3,3],axis=1)**2))) for j in range(2)]
    metrics=assess_run(a.run)
    (a.run/'contact_assessment.json').write_text(json.dumps(metrics,indent=2))
    checks['subtask_closed']=metrics['subtask_closed']
    checks['assessment_criterion']=metrics['assessment_criterion']
    checks['contact_assessment']=metrics
    checks['strict_contact_coordination']=metrics['passed']
    checks['structure_and_mapping_passed']=bool(n>0 and checks['complete_state_lengths'] and checks['complete_action_lengths']
        and checks['all_numeric_finite'] and checks['time_step_error_s']<1e-8 and checks['source_frames_in_order']
        and checks['all_source_waypoints_visited'] and checks['saved_target_sequence_error']<1e-10
        and checks['object_relative_position_error_m']<=1e-8 and checks['object_relative_angle_error_rad']<=1e-6
        and checks['joint_action_mapping_error_rad']<1e-9 and checks['base_action_mapping_error']<1e-9)
    (a.run/'artifact_validation.json').write_text(json.dumps(checks,indent=2))
    (a.run/'acceptance.yaml').write_text('''scope: close_drawer_subtask
assessment_criterion: r05_contact_following_v1
continuous_contact_s: 1.0
base_net_m: 0.05
drawer_progress_m: 0.05
hand_to_moving_drawer_drift_m: 0.02
simultaneous_window_s: 0.1
simultaneous_duration_s: 0.5
simultaneous_base_step_m: 0.001
simultaneous_drawer_step_m: 0.001
final_drawer_q_m: 0.01
whole_behavior_task_success_required: false
    ''')
    (a.run/'acceptance.json').write_text(json.dumps(dict(artifact=checks['structure_and_mapping_passed'],
        subtask_closed=checks['subtask_closed'],strict_contact=checks['strict_contact_coordination'],
        independent_replay='PENDING',overall='INCOMPLETE'),indent=2))
    print(json.dumps(checks,indent=2))


if __name__ == '__main__':
    main()
