"""依据实际运动与接触情况度量 R05 的接触跟随。

机械臂行程只作为诊断量上报。接触跟随不要求机械臂关节达到最小运动量；运动可以主要
由底盘提供。R05 画像描述的是观测到的关抽屉行为，其数值阈值属于工程筛选门限，
与任务族定义彼此独立。

``THRESHOLDS`` 中的单位与含义（不随翻译改变）：

- ``min_contact_duration_s`` 1.0 s：连续接触时长下限
- ``min_base_displacement_m`` 0.05 m：接触区间内底盘净位移下限
- ``min_drawer_progress_m`` 0.05 m：抽屉关闭行程下限
- ``max_hand_drawer_drift_m`` 0.02 m：手相对抽屉的最大漂移上限
- ``min_base_drawer_simultaneous_s`` 0.5 s：底盘运动与抽屉运动同时发生的最短累计时长
- ``motion_window_s`` 0.1 s：子窗口长度
- ``min_window_base_displacement_m`` / ``min_window_drawer_progress_m`` 各 0.001 m：子窗口内
  判定「同时在动」的门限
- ``closed_drawer_max_q_m`` 0.01 m：判定抽屉已关闭的关节量上限

``push_metrics(records, dt=1/30)`` 输入回放记录（base、q、cabinet_q、eef、drawer_pose、
contact 数组），输出验收结论、被接受的接触区间以及每个接触段与子窗口的明细。
"""
import numpy as np

CRITERION = "r05_contact_following_v1"
ASSESSMENT_PROFILE = {
    "reference_task_family": "R05",
    "behavior": "close_drawer_contact_following",
    "definition_source": "20261105_移动操作L3任务分类.md",
}
THRESHOLDS = {
    "min_contact_duration_s": 1.0,
    "min_base_displacement_m": 0.05,
    "min_drawer_progress_m": 0.05,
    "max_hand_drawer_drift_m": 0.02,
    "min_base_drawer_simultaneous_s": 0.5,
    "motion_window_s": 0.1,
    "min_window_base_displacement_m": 0.001,
    "min_window_drawer_progress_m": 0.001,
    "closed_drawer_max_q_m": 0.01,
}


def push_metrics(records, dt=1/30):
    base = np.asarray(records['base'])
    q = np.asarray(records['q'])
    drawer = np.asarray(records['cabinet_q'])[:, 0]
    eef = np.asarray(records['eef'])[:, 0]
    drawer_pose = np.asarray(records['drawer_pose'])
    contact = np.asarray(records['contact'], dtype=bool)[:, 0]
    n = len(base)
    if not all(len(x) == n for x in (q, drawer, eef, drawer_pose, contact)):
        raise ValueError('Misaligned state/contact arrays')
    starts = np.flatnonzero(contact & ~np.r_[False, contact[:-1]])
    ends = np.flatnonzero(contact & ~np.r_[contact[1:], False])
    relative = np.linalg.solve(drawer_pose, eef)[:, :3, 3]
    spans = []
    accepted = None
    window_s = THRESHOLDS["motion_window_s"]
    stride = int(round(window_s/dt))
    if stride < 1 or abs(stride*dt-window_s) > 1e-8:
        raise ValueError('Acceptance windows require an exact 0.1 s sampling interval')
    for start, end in zip(starts, ends):
        windows = []
        for a in range(int(start), int(end)-stride+1, stride):
            b = a+stride
            bd = float(np.linalg.norm(base[b, :2, 3] - base[a, :2, 3]))
            dd = float(drawer[a]-drawer[b])
            ad = float(np.linalg.norm(q[b, 4:11]-q[a, 4:11]))
            windows.append(dict(start=a, end=b, base_m=bd, drawer_m=dd, arm_rad=ad,
                                simultaneous=bd>.001 and dd>.001 and ad>.002,
                                base_drawer_simultaneous=(
                                    bd>THRESHOLDS["min_window_base_displacement_m"] and
                                    dd>THRESHOLDS["min_window_drawer_progress_m"])))
        def measure(a, b):
            duration = float((b-a)*dt)
            bd = float(np.linalg.norm(base[b, :2, 3]-base[a, :2, 3]))
            dd = float(drawer[a]-drawer[b])
            ad = float(np.linalg.norm(q[b, 4:11]-q[a, 4:11]))
            drift = float(np.max(np.linalg.norm(relative[a:b+1]-relative[a], axis=1)))
            sync = sum(w['simultaneous'] for w in windows if w['start']>=a and w['end']<=b)*stride*dt
            sync_follow = sum(w['base_drawer_simultaneous'] for w in windows if w['start']>=a and w['end']<=b)*stride*dt
            checks = {
                "continuous_contact": duration>=THRESHOLDS["min_contact_duration_s"],
                "base_repositioning": bd>=THRESHOLDS["min_base_displacement_m"],
                "drawer_progress": dd>=THRESHOLDS["min_drawer_progress_m"],
                "hand_follows_drawer": drift<=THRESHOLDS["max_hand_drawer_drift_m"],
                "base_drawer_overlap": sync_follow>=THRESHOLDS["min_base_drawer_simultaneous_s"],
            }
            ok = all(checks.values())
            return dict(start=int(a), end=int(b), duration_s=duration, base_net_m=bd,
                        drawer_progress_m=dd, arm_net_rad=ad, hand_drawer_drift_m=drift,
                        simultaneous_s=sync, base_drawer_simultaneous_s=sync_follow, checks=checks, passed=bool(ok))
        span = measure(start, end)
        span['windows'] = windows
        spans.append(span)
        if accepted is None and span['passed']:
            accepted = {k:v for k,v in span.items() if k!='windows'}
        if accepted is None:
            # 同时检查子区间：回程运动不得抵消掉一次有效的推动。
            for a in range(int(start), int(end)-int(round(THRESHOLDS["min_contact_duration_s"]/dt))+1, stride):
                for b in range(int(end), a+int(round(THRESHOLDS["min_contact_duration_s"]/dt))-1, -stride):
                    candidate = measure(a, b)
                    if candidate['passed']:
                        accepted = candidate
                        break
                if accepted is not None: break
    return dict(assessment_criterion=CRITERION, assessment_profile=ASSESSMENT_PROFILE.copy(),
                thresholds=THRESHOLDS.copy(), passed=accepted is not None, accepted_interval=accepted, contact_spans=spans,
                final_drawer_q_m=float(drawer[-1]), closed=bool(drawer[-1]<=THRESHOLDS['closed_drawer_max_q_m']),
                reference_link='left_drawer', active_arm='left', control_dt=dt)
