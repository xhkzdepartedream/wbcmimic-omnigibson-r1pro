"""Measure the agreed palm-push acceptance using actual state and link contacts.

Contact continuity is sampled at the control rate. This checks the first
trajectory's observable coordination; it does not test task necessity.
"""
import numpy as np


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
    stride = int(round(.1/dt))
    if stride < 1 or abs(stride*dt-.1) > 1e-8:
        raise ValueError('Acceptance windows require an exact 0.1 s sampling interval')
    for start, end in zip(starts, ends):
        windows = []
        for a in range(int(start), int(end)-stride+1, stride):
            b = a+stride
            bd = float(np.linalg.norm(base[b, :2, 3] - base[a, :2, 3]))
            dd = float(drawer[a]-drawer[b])
            ad = float(np.linalg.norm(q[b, 4:11]-q[a, 4:11]))
            windows.append(dict(start=a, end=b, base_m=bd, drawer_m=dd, arm_rad=ad,
                                simultaneous=bd>.001 and dd>.001 and ad>.002))
        def measure(a, b):
            duration = float((b-a)*dt)
            bd = float(np.linalg.norm(base[b, :2, 3]-base[a, :2, 3]))
            dd = float(drawer[a]-drawer[b])
            ad = float(np.linalg.norm(q[b, 4:11]-q[a, 4:11]))
            drift = float(np.max(np.linalg.norm(relative[a:b+1]-relative[a], axis=1)))
            sync = sum(w['simultaneous'] for w in windows if w['start']>=a and w['end']<=b)*stride*dt
            ok = duration>=1. and bd>=.05 and dd>=.05 and ad>=.05 and drift<=.02 and sync>=.5
            return dict(start=int(a), end=int(b), duration_s=duration, base_net_m=bd,
                        drawer_progress_m=dd, arm_net_rad=ad, hand_drawer_drift_m=drift,
                        simultaneous_s=sync, passed=bool(ok))
        span = measure(start, end)
        span['windows'] = windows
        spans.append(span)
        if accepted is None and span['passed']:
            accepted = {k:v for k,v in span.items() if k!='windows'}
        if accepted is None:
            # Inspect subintervals too: a return motion must not cancel a valid push.
            for a in range(int(start), int(end)-int(round(1/dt))+1, stride):
                for b in range(int(end), a+int(round(1/dt))-1, -stride):
                    candidate = measure(a, b)
                    if candidate['passed']:
                        accepted = candidate
                        break
                if accepted is not None: break
    return dict(passed=accepted is not None, accepted_interval=accepted, contact_spans=spans,
                final_drawer_q_m=float(drawer[-1]), closed=bool(drawer[-1]<=.01),
                reference_link='left_drawer', active_arm='left', control_dt=dt)
