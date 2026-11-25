"""BEHAVIOR R1Pro HDF5 示范的读取：动作序列与起始序列化状态。

HDF5 的 ``data/demo_0`` 保存 23 维环境动作、逐帧序列化状态与状态长度。本模块只读取
轨迹增广所需的区间动作和首帧状态，不解析场景，也不创建仿真环境。
"""
from __future__ import annotations

import numpy as np


def load_hdf5_episode_arrays(
    hdf5_path: str,
    start: int,
    end: int,
    demo: str = "demo_0",
) -> tuple[np.ndarray, np.ndarray]:
    """读取 ``[start, end)`` 的 23 维动作与 ``start`` 帧的序列化状态。

    输入:
      · hdf5_path: BEHAVIOR 示范 HDF5。
      · start: 起始帧，含；必须 ``0 <= start < end``。
      · end: 结束帧，不含；必须不超过动作长度。
      · demo: ``data`` 下的示范组名，默认 ``demo_0``。
    输出: 返回 ``(actions, state)``；动作形状 (N, 23)，状态是长度为 ``state_size`` 的一维数组。
    失败行为: 帧区间非法、缺字段、动作维度不是 23、状态含非有限值时抛 ``ValueError``。
    """
    import h5py

    if start < 0 or end <= start:
        raise ValueError("需要 0 <= start < end")
    with h5py.File(hdf5_path, "r") as handle:
        group = handle[f"data/{demo}"]
        actions = np.asarray(group["action"][start:end], dtype=np.float32)
        raw_state = np.asarray(group["state"][start], dtype=np.float32)
        state_size = int(np.asarray(group["state_size"][start]).item())
    if actions.ndim != 2 or actions.shape[1] != 23:
        raise ValueError("HDF5 动作必须是 (N, 23)")
    if actions.shape[0] != end - start:
        raise ValueError("HDF5 动作长度与请求区间不一致")
    if not np.isfinite(actions).all():
        raise ValueError("HDF5 动作含非有限值")
    if not 0 < state_size <= raw_state.size:
        raise ValueError("HDF5 state_size 越界")
    state = raw_state[:state_size]
    if not np.isfinite(state).all():
        raise ValueError("HDF5 起始状态含非有限值")
    return actions, state
