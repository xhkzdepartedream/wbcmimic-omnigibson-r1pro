"""Attach the verified R1Pro WBC/action adapter to an existing BEHAVIOR scene."""
import copy
import numpy as np
from .official_sim import OfficialSim
from .robot_model import R1ProModel, TRUNK_JOINT_NAMES, ARM_JOINT_NAMES
from .seed_scene import array, robot_record


class BehaviorSim(OfficialSim):
    def __init__(self, env, robot_spec, cabinet):
        import omnigibson as og
        import torch
        self.og, self.th, self.env = og, torch, env
        self.robot = env.scene.robots[0]
        self.cabinet = cabinet
        self.robot_config = self.cfg = copy.deepcopy(robot_spec)
        self.joints = self.robot.joints
        self.joint_names = list(self.joints)
        self.n_joint = len(self.joint_names)
        self.action_dim = int(self.robot.action_dim)
        self.trunk_idx = [self.joint_names.index(n) for n in TRUNK_JOINT_NAMES]
        self.arm_idx = {a: [self.joint_names.index(n) for n in ns] for a, ns in ARM_JOINT_NAMES.items()}
        self.finger_idx = {a: [i for i, n in enumerate(self.joint_names)
                             if n.startswith(a + '_gripper_finger_joint')] for a in ('left', 'right')}
        self.controlled_idx = self.trunk_idx + self.arm_idx['left'] + self.arm_idx['right']
        self.model = R1ProModel(str(self.robot.urdf_path))
        self.control_dt = float(og.sim.get_sim_step_dt())
        self.control_freq = 1 / self.control_dt
        self.action_idx = {g: array(ix).astype(int) for g, ix in self.robot.controller_action_idx.items()}
        self.base_output = np.asarray(robot_spec['controller_config']['base']['command_output_limits'])
        self.base_input = np.asarray(robot_spec['controller_config']['base']['command_input_limits'])
        if self.action_dim != 23 or robot_spec['action_normalize'] is not False:
            raise RuntimeError('The verified official action contract has changed')
        if abs(self.control_dt - 1/30) > 1e-8:
            raise RuntimeError('Source/adapter control period mismatch')
        self.drawer = cabinet.links['left_drawer']
        self.hand_links = {a: {link for name, link in self.robot.links.items()
                              if name.startswith(a) and ('gripper' in name or 'eef' in name)}
                           for a in ('left', 'right')}

    def record(self):
        from .util import pose_to_mat_xyzw
        from omnigibson.utils.usd_utils import RigidContactAPI
        r = robot_record(self.robot, self.controlled_idx, self.cabinet)
        p, q = self.drawer.get_position_orientation()
        r['drawer_pose'] = pose_to_mat_xyzw(array(p), array(q))
        r['joint_positions'] = array(self.robot.get_joint_positions())
        p, q = self.cabinet.get_position_orientation()
        r['cabinet_pose'] = pose_to_mat_xyzw(array(p), array(q))
        r['contact'] = np.array([bool(RigidContactAPI.get_contact_pairs(
            0, self.hand_links[a], {self.drawer}, current_only=True)) for a in ('left', 'right')])
        return r

    def contact_pairs(self):
        from omnigibson.utils.usd_utils import RigidContactAPI
        return {a: sorted(RigidContactAPI.get_contact_pairs(0, links, {self.drawer}, current_only=True))
                for a, links in self.hand_links.items()}
