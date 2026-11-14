"""Inspect the saved, stalled WBC state without starting simulation."""
from pathlib import Path
import json
import numpy as np
from wbog.robot_model import R1ProModel,Q21_NAMES
from wbog.wbc_qp import WbcConfig,build_problem,solve_problem
root=Path(__file__).resolve().parent
run=root/'runs/E_ep543_wbc_identity_20261114_root01'
d=np.load(run/'trajectory.npz')
model=R1ProModel('/home/binjie/BEHAVIOR-1K/datasets/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf')
base=d['base'][-1];q=np.r_[np.zeros(3),d['q'][-1]]
goals={a:d['targets'][-1,j] for j,a in enumerate(('left','right'))}
lo,hi,_=model.joint_limits()
result={'stall_window':{},'limits':[{ 'name':Q21_NAMES[j], 'q':q[j], 'lower_distance':q[j]-lo[j],
                                    'upper_distance':hi[j]-q[j]} for j in range(3,21)],'variants':[]}
for k in (-150,-100,-50,-1):
 result['stall_window'][str(k)]={'q_change_last':float(np.linalg.norm(d['q'][-1]-d['q'][k])),
                                'base_change_last':float(np.linalg.norm(d['base'][-1,:2,3]-d['base'][k,:2,3]))}
for weight in (10.,100.,1000.):
 cfg=WbcConfig(slack_weight_cap=weight)
 problem=build_problem(model,cfg,base,q,goals)
 solution=solve_problem(problem,cfg)
 result['variants'].append({'slack_weight_cap':weight,'status':solution['status'],
                           'u':solution['u'].tolist(),
                           'task_velocity':(problem['E'][:,:21]@solution['u']).tolist(),
                           'desired':problem['desired'].tolist(),
                           'slack':solution['slack'].tolist()})
(run/'qp_stall_diagnosis.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
