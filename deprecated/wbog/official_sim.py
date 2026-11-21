"""使用已安装的官方 eval/r1pro.yaml（而非 A 组的自定义限位）的 R1Pro 适配器。

继承 ``Sim``，直接按官方配置搭建只含 R1Pro 的 OmniGibson 环境，并把官方
动作语义暴露成 21 维速度指令：``action(st, u, grippers, idle_reference)`` 取
21 维速度（前 3 维为底盘、其后 18 维为上半身关节）与 23 维机器人动作之间的
映射，底盘按控制器输入限位归一化，上半身关节为物理弧度。同样校验 action_dim
必须为 23 且 action_normalize 必须为 False。
"""
from pathlib import Path
import copy
import numpy as np
from wbog.robots.r1pro_kinematics import (
    ARM_JOINT_NAMES,
    TRUNK_JOINT_NAMES,
    R1ProKinematicModel as R1ProModel,
)
from wbog.sim.r1pro_check_runtime import CheckSim as Sim
from wbog.sim.r1pro_check_runtime import to_np

class OfficialSim(Sim):
    def __init__(self):
        import omnigibson as og
        import yaml,torch
        from omnigibson.macros import gm
        gm.USE_GPU_DYNAMICS=False
        self.og=og; self.th=torch
        self.config_path=Path(og.__file__).parent/'eval/r1pro.yaml'
        spec=yaml.safe_load(self.config_path.read_text())
        spec.pop('eval',None)
        # 只改传感器分辨率；机器人/控制器的动作语义全部保持官方设定。
        spec['sensor_config']['VisionSensor']['sensor_kwargs'].update(image_height=128,image_width=128)
        spec['obs_modalities']=['proprio','rgb','depth_linear']
        self.robot_config=copy.deepcopy(spec)
        config={'env':{'automatic_reset':False,'initial_pos_z_offset':.1},
                'scene':{'type':'Scene','include_robots':True},'robots':[spec],'objects':[]}
        self.env=og.Environment(configs=config)
        self.robot=self.env.scene.robots[0]
        self.joints=self.robot.joints; self.joint_names=list(self.joints)
        self.n_joint=len(self.joint_names); self.action_dim=int(self.robot.action_dim)
        self.trunk_idx=[self.joint_names.index(n) for n in TRUNK_JOINT_NAMES]
        self.arm_idx={a:[self.joint_names.index(n) for n in ns] for a,ns in ARM_JOINT_NAMES.items()}
        self.finger_idx={a:[i for i,n in enumerate(self.joint_names) if n.startswith(a+'_gripper_finger_joint')]
                         for a in ('left','right')}
        self.model=R1ProModel(str(self.robot.urdf_path))
        from omnigibson.controllers.controller_view import ControllerView as CV
        self.control_dt=float(og.sim.get_sim_step_dt())
        self.control_freq=1/self.control_dt
        self.action_idx={g:to_np(ix).astype(int) for g,ix in self.robot.controller_action_idx.items()}
        self.base_output=np.asarray(spec['controller_config']['base']['command_output_limits'])
        self.base_input=np.asarray(spec['controller_config']['base']['command_input_limits'])
        if self.action_dim!=23 or spec['action_normalize'] is not False:
            raise RuntimeError('Official action contract changed')
        self.cfg=spec

    def action(self,st,u,grippers=None,idle_reference=None):
        u=np.asarray(u,dtype=float)
        if u.shape!=(21,) or not np.isfinite(u).all(): raise ValueError('invalid speed')
        # 底盘仍由它自己的控制器做局部归一化；上半身关节是物理弧度。
        a=np.zeros(23)
        low,high=self.base_output; il,ih=self.base_input
        a[self.action_idx['base']]=il+(u[:3]-low)*(ih-il)/(high-low)
        q=self.q21(st); target=q[3:]+u[3:]*self.control_dt
        a[self.action_idx['trunk']]=target[:4]
        a[self.action_idx['arm_left']]=target[4:11]
        a[self.action_idx['arm_right']]=target[11:18]
        if idle_reference:
            for arm,values in idle_reference.items(): a[self.action_idx['arm_'+arm]]=values
        for arm in ('left','right'): a[self.action_idx['gripper_'+arm]]=(grippers or {}).get(arm,1.)
        if np.abs(a[self.action_idx['base']]).max()>1+1e-8: raise ValueError('base action range')
        return a

    def hold(self,steps=1):
        for _ in range(steps):
            st=self.read(); self.act(self.action(st,np.zeros(21)))
