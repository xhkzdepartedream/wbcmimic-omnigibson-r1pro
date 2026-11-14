#!/usr/bin/env python3
"""Start one bounded WBC contact-generation attempt and persist its real result.

Use --detach from SSH. All stdio is detached; a zero Python process status alone
is insufficient: the generated summary must also pass acceptance.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--name',required=True)
p.add_argument('--detach',action='store_true')
p.add_argument('--slack-weight-cap',type=float,default=1000.)
p.add_argument('--translation',type=float,nargs=3,default=[0.,0.,0.])
p.add_argument('--replay-input',type=Path)
a=p.parse_args()
if not a.name.replace('_','').isalnum(): raise ValueError('Invalid run name')
out=root/'runs'/a.name
pid_path=root/'runs'/f'{a.name}.pid'
exit_path=root/'runs'/f'{a.name}.exit'
if out.exists() or pid_path.exists(): raise RuntimeError('Run name already exists')
log=root/'logs'/f'{a.name}.log'
log.parent.mkdir(exist_ok=True)
if a.detach:
    with (root/'logs'/f'{a.name}_launcher.log').open('x') as f:
        child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--name',a.name,'--slack-weight-cap',str(a.slack_weight_cap),'--translation',*map(str,a.translation),
                                *(['--replay-input',str(a.replay_input)] if a.replay_input else [])],
                               cwd=root,start_new_session=True,stdin=subprocess.DEVNULL,
                               stdout=f,stderr=subprocess.STDOUT)
    print(json.dumps({'launcher_pid':child.pid,'run':str(out),'log':str(log)}))
    raise SystemExit(0)
env=os.environ.copy()
env.update(OMNIGIBSON_HEADLESS='True',OMNI_KIT_ACCEPT_EULA='YES',PYTHONUNBUFFERED='1',
           OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
entry=([str(root/'run_contact_replay.py'),'--input',str(a.replay_input),'--out',str(out)] if a.replay_input else
       [str(root/'run_contact_generation.py'),'--out',str(out),'--slack-weight-cap',str(a.slack_weight_cap),
        '--translation',*map(str,a.translation)])
with log.open('x') as f:
    proc=subprocess.Popen(['timeout','1800',sys.executable,'-u',*entry],cwd=root,env=env,stdin=subprocess.DEVNULL,
                          stdout=f,stderr=subprocess.STDOUT)
    pid_path.write_text(str(proc.pid)+'\n')
    rc=proc.wait()
summary_path=out/'summary.json'
summary=json.loads(summary_path.read_text()) if summary_path.exists() else {}
rc=rc if rc else (0 if summary.get('status')=='PASS' else 1)
exit_path.write_text(str(rc)+'\n')
sys.exit(rc)
