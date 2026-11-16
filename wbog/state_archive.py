"""保存序列化 OG 状态，其长度在一次 rollout 过程中可能变化。

长度相等的档案沿用原来的二维 ``states`` 数组；长度可变的档案则存一个扁平数值数组
加偏移量，不使用 pickle，也不做补齐。``state_at`` 同时支持两种格式，
包括此前所有已验收的 ep543 运行结果。
"""
import numpy as np


def save_states(path, states, **metadata):
    values = [np.asarray(state) for state in states]
    if not values or any(v.ndim != 1 for v in values):
        raise ValueError('Expected nonempty list of serialized 1-D states')
    if 'frame' in metadata and len(metadata['frame']) != len(values):
        raise ValueError('Frame/state count mismatch')
    if len({len(v) for v in values}) == 1:
        packed = {'states': np.stack(values)}
    else:
        lengths = np.asarray([len(v) for v in values], dtype=np.int64)
        packed = {'states': np.concatenate(values),
                  'state_offsets': np.r_[0, np.cumsum(lengths)]}
    np.savez_compressed(path, **packed, **metadata)


def state_count(archive):
    """统计仿真帧数，而不是 NPZ 字段数或扁平状态值的个数。"""
    if 'state_offsets' in archive:
        return len(archive['state_offsets']) - 1
    return len(archive['states'])


def state_at(archive, index):
    if 'state_offsets' not in archive:
        return archive['states'][index]
    offsets = archive['state_offsets']
    if not 0 <= index < len(offsets) - 1:
        raise IndexError(index)
    return archive['states'][offsets[index]:offsets[index + 1]]
