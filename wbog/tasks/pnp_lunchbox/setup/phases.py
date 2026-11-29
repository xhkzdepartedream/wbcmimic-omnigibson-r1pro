"""PnP 源数据阶段检测：闭爪起点、抓取锁存、释放起点。"""
from __future__ import annotations

import numpy as np


_ARM_COLUMN = {"left": 0, "right": 1}


def detect_phase_steps(
    gripper: np.ndarray,
    held: np.ndarray,
    *,
    active_arm: str = "right",
) -> tuple[int, int, int]:
    """从指定手臂的夹爪命令与 assisted 抓取状态切出三个边界。

    输入:
      · gripper: 形状 (N, 2)，列顺序为 left/right；开爪值 >=0.5，闭爪值 <0.5。
      · held: 形状 (N,)，表示该帧抓取是否挂上。
      · active_arm: 执行抓取的手臂名（`'left'` 或 `'right'`），默认 `'right'` 以兼容既有调用。
    输出: 返回 ``(close_start, grasp_latch, release_start)``。
    失败行为: 手臂名非法、数组形状不匹配或任一边界缺失时抛 ``ValueError``。
    """
    arm_key = str(active_arm).strip().lower()
    if arm_key not in _ARM_COLUMN:
        raise ValueError(f"active_arm 必须是 'left' 或 'right'，收到 {active_arm!r}")
    col = _ARM_COLUMN[arm_key]
    arm_label = "左手" if arm_key == "left" else "右手"
    commands = np.asarray(gripper, dtype=np.float64)
    if commands.ndim != 2 or commands.shape[1] != 2:
        raise ValueError("gripper 必须是 (N, 2)")
    flags = np.asarray(held, dtype=bool)
    if flags.ndim != 1 or flags.shape[0] != commands.shape[0]:
        raise ValueError("held 必须是一维且与 gripper 等长")
    closed = np.where(commands[:, col] < 0.5)[0]
    if closed.size == 0:
        raise ValueError(f"未检测到{arm_label}闭爪起点")
    close_start = int(closed[0])
    latched = np.where(flags)[0]
    if latched.size == 0:
        raise ValueError("未检测到 assisted grasp 挂起")
    grasp_latch = int(latched[0])
    after = np.where((np.arange(len(flags)) > grasp_latch) & (commands[:, col] >= 0.5))[0]
    if after.size == 0:
        raise ValueError(f"未检测到抓取后的{arm_label}开爪起点")
    return close_start, grasp_latch, int(after[0])
