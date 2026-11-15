"""Store serialized OG states whose lengths may change during a rollout.

Equal-length archives keep the existing 2-D ``states`` array. Variable-length
archives store a flat numeric array plus offsets; no pickle or padding is used.
``state_at`` reads either format, including all previously accepted ep543 runs.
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
    """Count simulator frames, rather than NPZ fields or flat state values."""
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
