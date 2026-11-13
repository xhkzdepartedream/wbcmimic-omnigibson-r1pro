import json, glob, sys
import numpy as np
sys.path.insert(0,'/home/binjie/yyl/wbcmimic_og')
from wbog.robot_model import R1ProModel, Q21_NAMES
from wbog.util import pose_to_mat_xyzw

URDF="/home/binjie/BEHAVIOR-1K/datasets/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf"
d=json.load(open(glob.glob("/home/binjie/yyl/wbcmimic_og/runs/aq_*/A3_fk.json")[0]))["data"]
offs={a: np.array(d["eef_offset"][a]["measured_first"]) for a in ("left","right")}
m=R1ProModel(URDF, offs)
for idx in (0,2):
    cfg=d["configs"][idx]
    q21=np.array(cfg["actual"]["q21"])
    T_wb=pose_to_mat_xyzw(cfg["actual"]["base_pos"], cfg["actual"]["base_quat_xyzw"])
    R_wb=T_wb[:3,:3]; R_we=m.fk(T_wb,q21)["left"][:3,:3]
    J=m.jacobian_eef(T_wb,q21)["left"]
    print("## cfg",cfg["name"])
    for col in (0,1,2):
        h=1e-4
        def fk_shift(sign):
            T=np.eye(4); T[:3,3]=sign*h*R_wb[:,col]; return m.fk(T_wb@T,q21)["left"]
        if col<2:
            Tp, Tm = fk_shift(+1), fk_shift(-1)
        else:
            ang=h
            def rot(sign):
                c,s=np.cos(sign*ang),np.sin(sign*ang)
                dT=np.eye(4); dT[:3,:3]=np.array([[c,-s,0],[s,c,0],[0,0,1]])
                return m.fk(T_wb@dT,q21)["left"]
            Tp,Tm=rot(+1),rot(-1)
        v=(Tp[:3,3]-Tm[:3,3])/(2*h)
        print("  col",col,Q21_NAMES[col])
        print("    analytic world",np.round(R_we@J[:3,col],6))
        print("    fd       world",np.round(v,6))
