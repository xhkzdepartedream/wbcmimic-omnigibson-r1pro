#!/usr/bin/env python3
"""Launch a detached, bounded source replay and persist its PID, log and exit code.

Everything for one run lives in ``outputs/runs/<name>/``: config, stdout, launcher log,
PID and exit code. The run directory is reserved atomically by whichever process runs
first; the detached child inherits the reservation token. A later call with the same
name is refused and never overwrites existing files.
"""
import argparse
import json
import sys

from scripts import _common


def checked_source_rc(out, rc):
    """Kit can exit zero after a Python error; require a complete saved result."""
    if rc:
        return rc
    try:
        summary = json.loads((out / 'summary.json').read_text())
        complete = (summary['status'] in ('SOURCE_PREFIX_EXECUTED', 'SOURCE_EPISODE_EXECUTED')
                    and summary['completed_actions'] == summary['requested_actions']
                    and summary['requested_actions'] > 0)
    except (OSError, ValueError, KeyError, TypeError):
        complete = False
    if not complete:
        print(f'Source worker did not save a completed replay: {out}', file=sys.stderr)
        return 1
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True)
    p.add_argument('--episode',type=int,choices=[543,577],default=543)
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--snapshot-start',type=int,default=4400)
    p.add_argument('--resolution',type=int,default=256)
    p.add_argument('--detach',action='store_true',help='Start a separate session and return immediately')
    a=p.parse_args()
    if not a.name.replace('_','').isalnum():
        raise ValueError('Run name must be alphanumeric/underscore')
    if a.steps <= 0 or a.snapshot_start < 1 or a.resolution <= 0:
        p.error('steps and resolution must be positive; snapshot-start must be >= 1')
    replay_args=['--episode',str(a.episode),'--steps',str(a.steps),
                 '--snapshot-start',str(a.snapshot_start),'--resolution',str(a.resolution)]
    out,token=_common.reserve(a.name)
    pid=out/'launch.pid'
    exit_path=out/'exit_code'
    if a.detach:
        child=_common.launch_child('scripts.launch_source_replay',
            ['--name',a.name,*replay_args],out/'launcher.log',token)
        print(json.dumps({'launcher_pid':child.pid,'run':str(out),'log':str(out/'launch.log')}))
        return 0
    rc=_common.run_worker(_common.worker_spec('scripts.replay_source'),
        ['--out',str(out),*replay_args],out,token)
    rc=checked_source_rc(out,rc)
    exit_path.write_text(str(rc)+'\n')
    return rc


if __name__ == '__main__':
    sys.exit(main())
