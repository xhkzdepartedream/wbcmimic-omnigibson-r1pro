"""场景快照存取，兼容等长与变长 NPZ 编码。

本模块承接旧 ``state_archive.py`` 的 ``save_states`` / ``state_count`` / ``state_at``：
等长状态沿用二维 ``states`` 数组，变长状态存扁平数值数组加 ``state_offsets`` 偏移表，
不使用 pickle、不做补齐。旧 NPZ 可直接读取。函数名按职责重命名，语义逐项保持。
本模块不创建仿真环境，状态值由调用方传入。
"""
from __future__ import annotations

import numpy as np


def save_scene_snapshots(path, snapshots, **metadata):
    """把一串序列化场景状态写成压缩 NPZ。

    输入:
      · path: 目标 ``.npz`` 路径。
      · snapshots: 一维序列化状态数组序列，长度在一次运行中可能变化。
      · metadata: 额外写入 NPZ 的元数据，例如 ``frame``。
    输出:
      · 无返回值；等长写 ``states`` 二维数组，变长写 ``states`` 扁平数组与
        ``state_offsets``，格式与旧 ``save_states`` 完全一致。
    失败行为:
      · 状态列表为空、任一状态不是一维、或 ``metadata['frame']`` 长度与状态数不符时
        抛 ``ValueError``。
    """
    values = [np.asarray(state) for state in snapshots]
    if not values or any(value.ndim != 1 for value in values):
        raise ValueError("Expected nonempty list of serialized 1-D states")
    if "frame" in metadata and len(metadata["frame"]) != len(values):
        raise ValueError("Frame/state count mismatch")
    if len({len(value) for value in values}) == 1:
        packed = {"states": np.stack(values)}
    else:
        lengths = np.asarray([len(value) for value in values], dtype=np.int64)
        packed = {
            "states": np.concatenate(values),
            "state_offsets": np.r_[0, np.cumsum(lengths)],
        }
    np.savez_compressed(path, **packed, **metadata)


def count_scene_snapshots(archive) -> int:
    """统计场景帧数，而不是 NPZ 字段数或扁平状态值个数。

    输入:
      · archive: ``np.load`` 打开的 NPZ 对象，含 ``states`` 或 ``state_offsets``。
    输出:
      · 返回帧数整数。
    失败行为:
      · 归档既无 ``states`` 又无 ``state_offsets`` 时向上抛 ``KeyError``。
    """
    if "state_offsets" in archive:
        return len(archive["state_offsets"]) - 1
    return len(archive["states"])


def read_scene_snapshot(archive, index: int) -> np.ndarray:
    """按帧索引读取一个场景快照。

    输入:
      · archive: ``np.load`` 打开的 NPZ 对象。
      · index: 帧索引，从 0 开始。
    输出:
      · 返回一维序列化状态数组；等长布局直接取 ``states[index]``，变长布局按偏移表切片。
    失败行为:
      · 索引越界时抛 ``IndexError``；等长布局越界由 NumPy 抛出 ``IndexError``。
    """
    if "state_offsets" not in archive:
        return archive["states"][index]
    offsets = archive["state_offsets"]
    if not 0 <= index < len(offsets) - 1:
        raise IndexError(index)
    return archive["states"][offsets[index] : offsets[index + 1]]
