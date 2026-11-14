#!/usr/bin/env python3
"""Launch a bounded source replay from tmux and persist its PID, log and exit code."""
import argparse
import os
import json
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--name',required=True)
p.add_argument('--steps',type=int,default=5000)
p.add_argument('--detach',action='store_true',help='Start a separate session and return immediately')
a=p.parse_args()
if not a.name.replace('_','').isalnum():
    raise ValueError('Run name must be alphanumeric/underscore')
out=root/'runs'/a.name
pid=root/'runs'/f'{a.name}.pid'
exit_path=root/'runs'/f'{a.name}.exit'
if out.exists() or pid.exists():
    raise RuntimeError('Run already exists; choose a new name')
if a.detach:
    launcher_log=root/'logs'/f'{a.name}_launcher.log'
    launcher_log.parent.mkdir(exist_ok=True)
    with launcher_log.open('x') as f:
        child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--name',a.name,
                                '--steps',str(a.steps)],cwd=root,start_new_session=True,
                               stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
    print(json.dumps({'launcher_pid':child.pid,'run':str(out),'log':str(root/'logs'/f'{a.name}.log')}))
    raise SystemExit(0)
env=os.environ.copy()
env.update(OMNIGIBSON_HEADLESS='True',OMNI_KIT_ACCEPT_EULA='YES',PYTHONUNBUFFERED='1',
           OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
log=root/'logs'/f'{a.name}.log'
log.parent.mkdir(exist_ok=True)
with log.open('x') as f:
    proc=subprocess.Popen(['timeout','1800',sys.executable,'-u',str(root/'run_source_replay.py'),
                           '--out',str(out),'--steps',str(a.steps)],cwd=root,env=env,
                          stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
    pid.write_text(str(proc.pid)+'\n')
    rc=proc.wait()
exit_path.write_text(str(rc)+'\n')
sys.exit(rc)
