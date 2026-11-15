"""Assess saved close-drawer trajectories without loading a simulator.

Usage: python -m scripts.assess_contact outputs/runs/<name>
Reads trajectory.npz and summary.json. Writes only contact_assessment.json (or
--output); source arrays, execution summaries and exit codes stay unchanged.
Exit 0 means contact following and subtask closure pass; exit 1 means rejected.
The numeric checks are engineering screens for R05, not its task definition.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from wbog.contact_metrics import push_metrics


def assess_run(run):
    """Return an assessment from saved actual motion; do not mutate any files."""
    run = Path(run)
    summary = json.loads((run / 'summary.json').read_text())
    with np.load(run / 'trajectory.npz') as records:
        dt = float(np.median(np.diff(records['time']))) if 'time' in records.files else 1 / 30
        result = push_metrics(records, dt)
    observed_closed = summary.get('closed_predicate', summary.get('subtask_closed', False))
    result['subtask_closed'] = bool(observed_closed and result['closed'])
    result['recorded_execution_status'] = summary['status']
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    output = a.output or a.run / 'contact_assessment.json'
    protected = {'summary.json', 'exit_code', 'trajectory.npz', 'actual_trajectory.npz',
                 'sim_states.npz', 'scene_states.npz', 'contact_events.json',
                 'contact_metrics.json', 'seed_targets.npz', 'config.json', 'wbc_config.json'}
    if output.resolve().parent == a.run.resolve() and output.name in protected:
        p.error('Assessment output must be separate from recorded execution data')
    result = assess_run(a.run)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(output=str(output), assessment_criterion=result['assessment_criterion'],
                         assessment_profile=result['assessment_profile'], thresholds=result['thresholds'],
                         contact_following=result['passed'], subtask_closed=result['subtask_closed'],
                         accepted_interval=result['accepted_interval']), indent=2))
    return 0 if result['passed'] and result['subtask_closed'] else 1


if __name__ == '__main__':
    sys.exit(main())
