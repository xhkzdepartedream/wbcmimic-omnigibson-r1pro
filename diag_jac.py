import json, sys, glob
import numpy as np
sys.path.insert(0,'/home/binjie/yyl/wbcmimic_og')
from wbog.robot_model import R1ProModel, Q21_NAMES
from wbog.util import pose_to_mat_xyzw, rotvec_from_mat

URDF="/home/binjie/BEHAVIOR-1K/datasets/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf"
d=json.load(open(glob.glob("/home/binjie/yyl/wbcmimic_og/runs/aq_*/A3_fk.json")[0]))["data"]
cfg=d["configs"][0]
m=R1ProModel(URDF, {a: np.array(d["eef_offset"][a]["measured_first"]) for a in ("left","right")})
q21=np.array(cfg["actual"]["q21"]); T_wb=pose_to_mat_xyzw(cfg["actual"]["base_pos"], cfg["actual"]["base_quat_xyzw"])
J=m.jacobian_eef(T_wb,q21)
R_wb=T_wb[:3,:3]
for arm in ("left","right"):
    Jarm=J[arm]
    print("##",arm)
    for col in (0,1):
        h=1e-4
        dT=np.eye(4); dT[:3,3]=R_wb[:,col]*h
        Tp=m.fk(T_wb@dT,q21)[arm]; Tm=m.fk(T_wb@np.diag([1,1,1,1.0])@np.block([[np.eye(3),(-R_wb[:,col]*h)[:,None]],[np.zeros((1,4))]]) if False else T_wb@np.block([[np.eye(3),(-R_wb[:,col]*h)[:,None]],[np.zeros((1,3)), np.ones((1,1))]]),q21)[arm]
        v=(Tp[:3,3]-Tm[:3,3])/(2*h)
        R_we=m.fk(T_wb,q21)[arm][:3,:3]
        print("  col",col,Q21_NAMES[col],"analytic",np.round(Jarm[:3,col],5),"fd",np.round(R_we.T@v,5),
              "Rwe^T R_wb[:,col]",np.round(R_we.T@R_wb[:,col],5),"|Rwb col|",round(float(np.linalg.norm(R_wb[:,col])),6))
