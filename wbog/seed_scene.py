"""在不改动 BEHAVIOR 文件的前提下还原下载的 ep543/ep577 场景。

两个种子都是 LeRobot 关节空间数据。世界坐标系下的指令目标由每个记录的关节指令
在实际回放的底盘位姿上做 FK 反推得到。原有的 ep543 / instance 188 入口与默认值
保持不变。

主要入口：
- ``source_episode`` / ``load_episode``：选出并校验 episode 的
  (episode, instance, 数据 parquet, zed 视频, 视频起始秒, 里程碑帧) 元组，
  读出 23 维动作与 61 维状态；帧必须连续、有限，采样间隔必须恰为 1/30 s。
- ``configuration``：按 scene/TASK 拼出 OmniGibson 的 env/scene/task 配置。
- ``restore``：载入 TRO 状态、设置底盘质量与初始位姿、按源状态写入受控关节与
  夹爪指关节，再把机器人摆成静止；返回 (robot, 受控索引, 柜体, tro)。
- ``robot_record``：采集一帧回放记录（世界系底盘 4x4、受控关节角、左右末端 4x4、
  末端相对位姿、柜体关节角），供验收指标使用。
"""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from .project_paths import (BEHAVIOR, EP543_DATA, EP577_DATA, EP543_ZED_RGB,
                            EP577_ZED_RGB, SOURCE_EPISODE_START_S, PROJECT as ROOT)
TASK = 'putting_away_Halloween_decorations'
SCENE = 'house_double_floor_lower'
INSTANCE_DIR = BEHAVIOR / f'datasets/2026-challenge-task-instances/scenes/{SCENE}/json'


def array(x):
    return np.asarray(x.detach().cpu() if hasattr(x, 'detach') else x, dtype=float)


@dataclass(frozen=True)
class SourceEpisode:
    episode: int
    instance_id: int
    data: Path
    video: Path
    video_start_s: float
    milestone_frames: tuple


def source_episode(episode=543):
    """选取已验证的 episode/instance/视频元组；绝不从一个名字去推断。"""
    sources = {
        543: SourceEpisode(543, 188, EP543_DATA, EP543_ZED_RGB,
                           SOURCE_EPISODE_START_S, (4451, 4641, 4793, 4919)),
        577: SourceEpisode(577, 241, EP577_DATA, EP577_ZED_RGB,
                           1495.0333333333333, (6690, 6930, 7130, 7197)),
    }
    try:
        return sources[episode]
    except KeyError:
        raise ValueError(f'Unsupported source episode: {episode}') from None


def load_episode(episode=543):
    import pandas as pd
    path = source_episode(episode).data
    df = pd.read_parquet(path, columns=['episode_index', 'frame_index', 'timestamp', 'action', 'observation.state'])
    df = df[df.episode_index == episode].sort_values('frame_index')
    if len(df) < 2:
        raise ValueError(f'Episode {episode} has fewer than two source frames')
    if not np.array_equal(df.frame_index.to_numpy(), np.arange(len(df))):
        raise ValueError('Non-contiguous episode frames')
    actions, states = np.stack(df.action), np.stack(df['observation.state'])
    if actions.shape != (len(df), 23) or states.shape != (len(df), 61):
        raise ValueError('Unexpected source action/state dimensions')
    if not np.isfinite(actions).all() or not np.isfinite(states).all():
        raise ValueError('Non-finite source data')
    if np.max(np.abs(np.diff(df.timestamp.to_numpy()) - 1/30)) > 1e-4:
        raise ValueError('Source control interval is not 1/30 s')
    return actions, states


def episode543():
    """供已验收的 ep543 增广运行使用的兼容入口。"""
    return load_episode(543)


def configuration(resolution=256, instance_id=188):
    import yaml
    spec = yaml.safe_load((BEHAVIOR / 'OmniGibson/omnigibson/eval/r1pro.yaml').read_text())
    spec.pop('eval', None)
    spec['obs_modalities'] = ['proprio', 'rgb']
    spec['sensor_config']['VisionSensor']['sensor_kwargs'].update(image_height=resolution, image_width=resolution)
    # 对应 JoyLo 的 scripts/replay_data.py::replay_hdf5_to_video，覆盖头部相机光圈。
    spec['sensor_config']['zed_link:Camera:0'] = {
        'sensor_kwargs': {'horizontal_aperture': 40.0, 'image_height': resolution, 'image_width': resolution},
        'modalities': ['rgb'],
    }
    return {
        'env': {'automatic_reset': False, 'action_frequency': 30,
                'rendering_frequency': 30, 'physics_frequency': 120, 'num_envs': 1},
        'scene': {'type': 'InteractiveTraversableScene', 'scene_model': SCENE,
                  'scene_instance': None, 'scene_file': str(INSTANCE_DIR / f'{SCENE}_task_{TASK}_0_0_template.json'),
                  'load_room_types': None, 'load_room_instances': None, 'include_robots': False},
        'robots': [spec],
        'task': {'type': 'BehaviorTask', 'activity_name': TASK, 'activity_definition_id': 0,
                 'activity_instance_id': instance_id, 'online_object_sampling': False,
                 'debug_object_sampling': False, 'use_presampled_robot_pose': True,
                 'randomize_presampled_pose': False, 'highlight_task_relevant_objects': False,
                 'termination_config': {'max_steps': 20000},
                 'reward_config': {'r_potential': 1.0}, 'include_obs': False},
    }


def restore(env, source_state, instance_id=188):
    import torch
    import omnigibson as og
    from omnigibson.utils.python_utils import recursively_convert_to_torch
    from .robot_model import ARM_JOINT_NAMES, TRUNK_JOINT_NAMES
    path = INSTANCE_DIR / f'{SCENE}_task_{TASK}_instances/{SCENE}_task_{TASK}_0_{instance_id}_template-tro_state.json'
    tro = json.loads(path.read_text())
    robot = env.scene.robots[0]
    # 这是采集时的质量，由 JoyLo 的 og_robot.py 和 replay_data.py 显式设定。
    og.sim.stop()
    robot.base_footprint_link.mass = 250.0
    og.sim.play()
    env.reset(get_obs=False)
    scope = env.task.object_scopes[0]
    for name, state in tro.items():
        if name != 'robot_poses':
            if name not in scope or scope[name] is None:
                raise RuntimeError(f'Missing TRO object: {name}')
            scope[name].load_state(recursively_convert_to_torch(state), serialized=False)
    initial_pose = tro['robot_poses']['R1Pro'][0]
    robot.set_position_orientation(torch.tensor(initial_pose['position']),
                                   torch.tensor(initial_pose['orientation']), frame='scene')
    names = list(robot.joints)
    q = array(robot.get_joint_positions()).copy()
    controlled = TRUNK_JOINT_NAMES + ARM_JOINT_NAMES['left'] + ARM_JOINT_NAMES['right']
    idx = np.array([names.index(name) for name in controlled])
    q[idx] = np.r_[source_state[53:57], source_state[3:10], source_state[28:35]]
    for arm, start in [('left', 24), ('right', 49)]:
        fi = [i for i, name in enumerate(names) if name.startswith(arm + '_gripper_finger_joint')]
        if len(fi) != 2:
            raise RuntimeError(f'Expected two {arm} finger joints')
        q[fi] = source_state[start:start+2]
    robot.set_joint_positions(torch.tensor(q, dtype=torch.float32))
    robot.set_joint_velocities(torch.zeros(len(q), dtype=torch.float32))
    robot.keep_still()
    # 刷新 USD / 接触 / 传感器状态，与成功恢复的那次运行保持一致。
    og.sim.step()
    og.sim.step()
    return robot, idx, scope['cabinet.n.01_1'], tro


def robot_record(robot, idx, cabinet):
    from .util import pose_to_mat_xyzw
    p, o = robot.get_position_orientation()
    base = pose_to_mat_xyzw(array(p), array(o))
    eef = []
    relative = []
    for arm in ['left', 'right']:
        ep, eo = robot.eef_links[arm].get_position_orientation()
        eef.append(pose_to_mat_xyzw(array(ep), array(eo)))
        rp, ro = robot.get_relative_eef_pose(arm)
        relative.append(pose_to_mat_xyzw(array(rp), array(ro)))
    return {'base': base, 'q': array(robot.get_joint_positions())[idx],
            'eef': np.stack(eef), 'eef_relative': np.stack(relative),
            'cabinet_q': array(cabinet.get_joint_positions())}
