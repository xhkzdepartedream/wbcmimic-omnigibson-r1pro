"""离线定位值得复查的运动片段。只给观察证据，不参与任务成败判定。"""
from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


def _ranges(mask, gap=0):
    """返回连续命中的闭区间；合并间隔不超过 gap 步的相邻片段。"""
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    cuts = np.flatnonzero(np.diff(indices) > gap + 1)
    return list(zip(indices[np.r_[0, cuts + 1]].tolist(), indices[np.r_[cuts, -1]].tolist()))


def _upper(values):
    """用四分位距找偏大的观测，供复查排序，不作为物理容差。"""
    low, high = np.percentile(values, [25, 75])
    return float(high + 1.5 * (high - low))


def _series(data, name, shape):
    """按落盘契约检查时间轴、形状和有限性，拒绝错配的数组。"""
    x = data[name]
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f'{name}: 期望有限数组 {shape}，实际 {x.shape}')
    return x


def _motion(data, posture, wbc, tilt_limit):
    """从执行步提取区间和同步证据。状态在动作前保存，手和接触在动作后采样。"""
    source = data['source_index']
    n = len(source)
    if not n:
        return {'status': 'empty', 'events': []}
    if source.shape != (n,) or source.dtype.kind not in 'iu' or n != wbc.get('executed_actions', n):
        raise ValueError('source_index 与执行步数不符')
    dt = (wbc.get('qp_config') or {}).get('control_dt')
    if not isinstance(dt, (int, float)) or not np.isfinite(dt) or dt <= 0:
        raise ValueError('缺少有效的 qp_config.control_dt，无法标定执行时间')
    second = max(1, round(1 / dt))
    err = _series(data, 'position_error_m', (n, 2))
    base = _series(data, 'base_pose', (n, 4, 4))
    hands = _series(data, 'measured_eef', (n, 2, 4, 4))
    tilt = np.degrees(np.arccos(np.clip(base[:, 2, 2], -1, 1)))
    notes = []
    metrics = {'tilt_deg': tilt, 'tracking_m': err.max(axis=1)}
    if (posture is not None and 'chest_pitch_deg' in posture
            and np.array_equal(posture.get('source_index'), source)):
        metrics['chest_pitch_deg'] = _series(posture, 'chest_pitch_deg', (n,))
    else:
        notes.append('姿态记录缺失或源索引不一致，未比较胸部俯仰')

    obj = None
    if 'object_pose' in data:
        obj = _series(data, 'object_pose', (n, 4, 4))[:, :3, 3]
        metrics['object_step_m'] = np.r_[0., np.linalg.norm(np.diff(obj, axis=0), axis=1)]
    else:
        notes.append('缺少物体位置，无法判断跟随')
    available = (_series(data, 'contact_probe_available', (n,)).astype(bool)
                 if 'contact_probe_available' in data else np.zeros(n, bool))
    contacts = {key: _series(data, key, (n,)).astype(bool) & available
                for key in ('contact_robot_object', 'contact_robot_box', 'contact_object_box')
                if key in data}
    if not available.all() or len(contacts) != 3:
        notes.append('接触记录不完整，仅统计有效步')
    grasp, release = wbc.get('grasp_step'), wbc.get('release_step')
    if obj is not None and n > 2:
        # 动作 k 后的手与 k+1 步前物体配对，比较手坐标系中的相对运动。
        relative = np.einsum('taij,tai->taj', hands[:-1, :, :3, :3],
                             obj[1:, None, :] - hands[:-1, :, :3, 3])
        # 只比较同一持物段；纯物理没有抓取边沿，用相邻接触作观察窗口。
        if grasp is not None:
            held = (np.arange(n) >= grasp) & (np.arange(n) < (release if release is not None else n))
        else:
            held = contacts.get('contact_robot_object', np.zeros(n, bool))
        if np.any(held[:-2] & held[1:-1]):
            near = np.linalg.norm(relative, axis=2).argmin(axis=1)
            delta = np.linalg.norm(np.diff(relative, axis=0), axis=2)
            shift = delta[np.arange(n-2), near[:-1]]
            metrics['relative_step_m'] = np.r_[0., shift * (held[:-2] & held[1:-1]), 0.]

    groups, thresholds = _peak_ranges(metrics, tilt_limit, second)
    if grasp is not None and release is not None and 'contact_object_box' in contacts:
        pre = contacts['contact_object_box'] & (np.arange(n) >= grasp) & (np.arange(n) < release)
        for i, j in _ranges(pre):
            groups.append([i, j, {'support_before_release'}])

    # 取每秒内各部位平移路程的上界。原地旋转仍可能发生，故只称低平移。
    if n >= second + 2:
        xyz = [hands[:-1, :, :3, 3], base[1:, None, :3, 3]]
        if obj is not None:
            xyz.append(obj[1:, None, :])
        steps = np.linalg.norm(np.diff(np.concatenate(xyz, axis=1), axis=0), axis=2).max(axis=1)
        speed = np.convolve(steps, np.ones(second), mode='valid') / (dt * second)
        for i, j in _ranges(speed < 0.05, second):
            if j + second - i >= 4 * second:
                groups.append([i, j + second, {'low_translation'}])

    # 各指标保留自己的峰值步；不能用一个最大值替代同一段内先后出现的现象。
    events = []
    for i, j, keys in sorted(groups):
        sl = slice(i, j + 1)
        peaks = {k: int(i + np.argmax(x[sl])) for k, x in metrics.items()}
        frames = sorted({max(0, i-second), i, (i+j)//2, j, min(n-1, j+second), peaks['tracking_m'],
                         *(peaks[k] for k in keys if k in peaks)})
        event = {
            'signals': sorted(keys), 'steps': [i, j], 'source_index': source[[i, j]].tolist(),
            'seconds': [round(i*dt, 3), round((j+1)*dt, 3)], 'review_steps': frames,
            'peaks': {k: {'step': ix, 'value': float(metrics[k][ix])} for k, ix in peaks.items()},
            'max_error_lr_m': err[sl].max(axis=0).tolist(),
            'contact_samples': int(available[sl].sum()),
            'contact_counts': {k: int(x[sl].sum()) for k, x in contacts.items()},
        }
        if obj is not None:
            event['object_z_range_m'] = [float(obj[sl, 2].min()), float(obj[sl, 2].max())]
            event['object_xy_start_m'] = obj[i, :2].tolist()
            event['object_delta_m'] = (obj[j] - obj[i]).tolist()
        if 'low_translation' in keys:
            event['translation_median_mps'] = float(np.median(speed[i:j-second+1]))
        events.append(event)
    return {'status': 'ok', 'steps': n, 'notes': notes, 'control_dt': dt, 'events': events,
            'thresholds': thresholds, 'peak': {k: float(x.max()) for k, x in metrics.items()},
            'peak_steps': {k: int(x.argmax()) for k, x in metrics.items()}}


def _peak_ranges(metrics, tilt_limit, second):
    """只合并相邻尖峰；长等待、释放前接触单独报告，避免串起不同动作。"""
    thresholds = {'tilt_deg': tilt_limit}
    intervals = [(i, j, 'tilt_deg') for i, j in _ranges(metrics['tilt_deg'] >= tilt_limit, second // 2)]
    for key in ('tracking_m', 'object_step_m', 'relative_step_m'):
        if key not in metrics:
            continue
        values = metrics[key]
        thresholds[key] = max(1e-6, _upper(values))  # 静止段忽略微米级舍入噪声
        spans = _ranges(values > thresholds[key], second // 4)
        for i, j in sorted(spans, key=lambda ij: -values[ij[0]:ij[1]+1].max())[:3]:
            intervals.append((i, j, key))
    groups = []
    for i, j, key in sorted(intervals):
        if not groups or i > groups[-1][1] + second // 4:
            groups.append([i, j, {key}])
        else:
            groups[-1][1] = max(j, groups[-1][1])
            groups[-1][2].add(key)
    return groups, thresholds


def diagnose_run(run_dir: Path, wbc: dict, *, tilt_limit: float) -> dict:
    """单轨缺文件、截断或轴不一致时留下原因，不中断其他轨迹。"""
    path = run_dir / 'trajectory.npz'
    if not path.is_file():
        return {'status': 'missing', 'events': [], 'notes': ['无 trajectory.npz']}
    try:
        posture = run_dir / 'posture.npz'
        with (np.load(path, allow_pickle=False) as data,
              np.load(posture, allow_pickle=False) if posture.is_file() else nullcontext() as poses):
            return _motion(data, poses, wbc, tilt_limit)
    except (ValueError, KeyError, IndexError, TypeError, OSError, EOFError, BadZipFile) as exc:
        return {'status': 'invalid', 'events': [], 'notes': [str(exc)]}


def compare_runs(rows):
    """按同一批次的峰值分布找离群轨迹；包括通过轨迹，不以 verdict 筛选。"""
    grouped = defaultdict(list)
    longest = defaultdict(dict)
    for row in rows:
        d = row['diagnostics']
        for event in d['events']:
            start, end = event['seconds']
            for signal in event['signals']:
                item = longest[signal].get(row['tag'])
                if item is None or end-start > item['duration_s']:
                    longest[signal][row['tag']] = {
                        'tag': row['tag'], 'verdict': row['verdict'], 'task_passed': d['task_passed'],
                        'duration_s': round(end-start, 3), 'steps': event['steps'],
                        'max_error_m': event['peaks']['tracking_m']['value']}
        for key, value in d.get('peak', {}).items():
            grouped[key].append((value, row['tag'], d['peak_steps'][key]))
    comparisons = {}
    for key, items in grouped.items():
        values = [x[0] for x in items]
        limit = _upper(values)
        comparisons[key] = {
            'count': len(items), 'median': float(np.median(values)), 'upper': limit,
            'outliers': [{'tag': tag, 'value': value, 'step': step}
                         for value, tag, step in sorted(items, reverse=True) if value > limit],
        }
    return {'peaks': comparisons, 'longest_by_signal': {
        key: sorted(items.values(), key=lambda e: -e['duration_s']) for key, items in longest.items()}}
