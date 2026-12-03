"""场景快照存取，兼容等长与变长 NPZ 编码。

等长状态用二维 ``states`` 数组，变长状态用扁平数值数组加 ``state_offsets`` 偏移表，
不使用 pickle、不做补齐。旧 NPZ 可直接读取。
本模块不创建仿真环境，状态值由调用方传入。
"""
from __future__ import annotations

import os

import numpy as np


def save_scene_snapshots(path, snapshots, **metadata):
    """把一串序列化场景状态写成压缩 NPZ。

    输入:
      · path: 目标 ``.npz`` 路径。
      · snapshots: 一维序列化状态数组序列，长度在一次运行中可能变化。
      · metadata: 额外写入 NPZ 的元数据，例如 ``frame``。
    失败行为: 状态列表为空、任一状态不是一维、或 ``metadata['frame']`` 长度与状态数不符时 抛 ``ValueError``。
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

    输入: archive: ``np.load`` 打开的 NPZ 对象，含 ``states`` 或 ``state_offsets``。
    输出: 返回帧数整数。
    失败行为: 归档既无 ``states`` 又无 ``state_offsets`` 时向上抛 ``KeyError``。
    """
    if "state_offsets" in archive:
        return len(archive["state_offsets"]) - 1
    return len(archive["states"])


def read_scene_snapshot(archive, index: int) -> np.ndarray:
    """按帧索引读取一个场景快照。

    输入:
      · archive: ``np.load`` 打开的 NPZ 对象。
      · index: 帧索引，从 0 开始。
    输出: 返回一维序列化状态数组；等长布局直接取 ``states[index]``，变长布局按偏移表切片。
    失败行为:
      · 索引越界时抛 ``IndexError``；等长布局越界由 NumPy 抛出 ``IndexError``。
    """
    if "state_offsets" not in archive:
        return archive["states"][index]
    offsets = archive["state_offsets"]
    if not 0 <= index < len(offsets) - 1:
        raise IndexError(index)
    return archive["states"][offsets[index] : offsets[index + 1]]


def read_snapshot_at(directory: str, frame: int,
                     names=("scene_states.npz", "sim_states.npz")) -> np.ndarray:
    """从运行目录按帧号读取一个序列化场景快照。

    输入:
      · directory: 运行目录，含 ``scene_states.npz`` 或 ``sim_states.npz``。
      · frame: 源帧号，按 NPZ 的 ``frame`` 字段精确匹配；无 ``frame`` 字段时按 0 起索引。
      · names: 候选归档文件名，按优先级排列；存在多个时只取第一个。
    输出: 返回一维序列化状态数组。
    失败行为: 目录无候选归档、帧号不唯一或不存在时抛 ``ValueError``。
    """
    frame = int(frame)
    for name in names:
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        with np.load(path, allow_pickle=False) as archive:
            count = count_scene_snapshots(archive)
            frames = np.asarray(archive["frame"]) if "frame" in archive else np.arange(count)
            matches = np.flatnonzero(frames == frame)
            if len(matches) != 1:
                raise ValueError(
                    f"Scene snapshot for frame {frame} in {path} is missing or ambiguous"
                )
            return read_scene_snapshot(archive, int(matches[0]))
    raise ValueError(f"No scene snapshot archive in {directory}")
