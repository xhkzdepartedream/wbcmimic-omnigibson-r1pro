"""Combine generation, full-record checks and independent replay into one verdict."""
import argparse
import json
import sys
from pathlib import Path
from scripts.assess_contact import assess_run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generation',type=Path,required=True)
    p.add_argument('--replay',type=Path,required=True)
    a=p.parse_args()
    g=json.loads((a.generation/'summary.json').read_text())
    v=json.loads((a.generation/'artifact_validation.json').read_text())
    m=assess_run(a.generation)
    (a.generation/'contact_assessment.json').write_text(json.dumps(m,indent=2))
    replay_metrics=assess_run(a.replay)
    (a.replay/'contact_assessment.json').write_text(json.dumps(replay_metrics,indent=2))
    r=json.loads((a.replay/'summary.json').read_text())
    placement=json.loads((a.generation/'initial_geometry.json').read_text())
    replay_exit=int((a.replay/'exit_code').read_text().strip())
    checks=dict(nonidentity_generation=g['stage']=='WBC_AUGMENTATION' and any(g['translation']),
                valid_initial_placement=placement['valid'],
                all_waypoints_executed=g['completed_waypoints']==g['source_waypoints'],
                generation_status=g['status'] in ('COMPLETED','PASS','ACCEPTANCE_FAILED') and not g.get('error'),
                structure_and_action_mapping=v['structure_and_mapping_passed'],
                subtask_closed=m['subtask_closed'],
                strict_contact_coordination=m['passed'],
                independent_action_replay=Path(r['input']).resolve()==a.generation.resolve() and
                                         r['status'] in ('COMPLETED','PASS') and replay_exit==0 and
                                         r['executed_actions']==g['executed_actions'],
                independent_replay_coordination=replay_metrics['passed'] and replay_metrics['subtask_closed'],
                independent_replay_tracking=bool(r.get('samples')) and
                    r['samples'][-1]['base_position_error_m']<=.02 and
                    r['samples'][-1]['base_orientation_error_rad']<=0.05235987755982989 and
                    r['samples'][-1]['cabinet_joint_max_error_m']<=.01)
    result=dict(assessment_criterion=m.get('assessment_criterion','legacy_joint_motion_gate'),
                recorded_generation_status=g['status'],
                recorded_generation_exit_code=(int((a.generation/'exit_code').read_text()) if (a.generation/'exit_code').exists() else None),
                overall='PASS' if all(checks.values()) else 'FAIL',checks=checks,
                scope=dict(subtask='close_drawer',source_episode=g['source_episode'],
                           source_frames=[g['source_start_frame'],g['source_end_frame']],
                           object_translation_world_m=g['translation']),
                generation=str(a.generation),replay=str(a.replay),
                generated_actions=g['executed_actions'],actual_states=g['executed_actions']+1,
                accepted_contact_interval=m['accepted_interval'],whole_behavior_task_success=False,
                strictly_accepted_nonidentity_trajectories=1 if all(checks.values()) else 0)
    attempts_file=a.generation/'experiment_attempts.json'
    if attempts_file.exists():
        attempts=json.loads(attempts_file.read_text())
        result['generation_attempts']=len(attempts)
        result['attempt_summary']=attempts
    (a.generation/'acceptance.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    return 0 if result['overall']=='PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
