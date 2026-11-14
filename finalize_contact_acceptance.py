"""Combine generation, full-record checks and independent replay into one verdict."""
import argparse
import json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--generation',type=Path,required=True)
p.add_argument('--replay',type=Path,required=True)
a=p.parse_args()
g=json.loads((a.generation/'summary.json').read_text())
v=json.loads((a.generation/'artifact_validation.json').read_text())
m=json.loads((a.generation/'contact_metrics.json').read_text())
r=json.loads((a.replay/'summary.json').read_text())
placement=json.loads((a.generation/'initial_geometry.json').read_text())
replay_exit=int((a.replay.parent/(a.replay.name+'.exit')).read_text().strip())
checks=dict(nonidentity_generation=g['stage']=='WBC_AUGMENTATION' and any(g['translation']),
            valid_initial_placement=placement['valid'],
            all_waypoints_executed=g['completed_waypoints']==g['source_waypoints'],
            generation_status=g['status']=='PASS',
            structure_and_action_mapping=v['structure_and_mapping_passed'],
            subtask_closed=g['closed_predicate'] and m['closed'],
            strict_contact_coordination=m['passed'],
            independent_action_replay=Path(r['input']).resolve()==a.generation.resolve() and
                                     r['status']=='PASS' and replay_exit==0 and
                                     r['executed_actions']==g['executed_actions'],
            independent_replay_coordination=r.get('contact_coordination',False))
result=dict(overall='PASS' if all(checks.values()) else 'FAIL',checks=checks,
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
raise SystemExit(0 if result['overall']=='PASS' else 1)
