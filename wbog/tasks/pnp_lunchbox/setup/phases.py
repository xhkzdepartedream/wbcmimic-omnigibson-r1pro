"""PnP 源数据阶段检测：闭爪起点、抓取锁存、释放起点。"""
from __future__ import annotations

import numpy as np


def detect_phase_steps(gripper: np.ndarray, held: np.ndarray) -> tuple[int, int, int]:
    """从右手夹爪命令与 assisted 抓取状态切出三个边界。

    gripper 形状 (N, 2)，列顺序为 left/right；开爪值 >=0.5，闭爪值 <0.5。
    held 形状 (N,)，表示该帧抓取是否挂上。返回 (close_start, grasp_latch, release_start)。
    任一边界缺失时抛 ValueError，不让下游拿错误帧运行。
    """
    right = np.asarray(gripper, dtype=np.float64)
    if right.ndim != 2 or right.shape[1] != 2:
        raise ValueError("gripper 必须是 (N, 2)")
    flags = np.asarray(held, dtype=bool)
    if flags.ndim != 1 or flags.shape[0] != right.shape[0]:
        raise ValueError("held 必须是一维且与 gripper 等长")
    closed = np.where(right[:, 1] < 0.5)[0]
    if closed.size == 0:
        raise ValueError("未检测到右手闭爪起点")
    close_start = int(closed[0])
    latched = np.where(flags)[0]
    if latched.size == 0:
        raise ValueError("未检测到 assisted grasp 挂起")
    grasp_latch = int(latched[0])
    after = np.where((np.arange(len(flags)) > grasp_latch) & (right[:, 1] >= 0.5))[0]
    if after.size == 0:
        raise ValueError("未检测到抓取后的右手开爪起点")
    return close_start, grasp_latch, int(after[0])
