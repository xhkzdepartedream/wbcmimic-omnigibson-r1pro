"""PnP 任务内部的共享小工具：NumPy 转换与双臂固定顺序。"""
from __future__ import annotations

from typing import Any

import numpy as np

ARMS = ("left", "right")


def _numpy(value: Any) -> np.ndarray:
    """把 torch 张量或数组转成 NumPy。"""
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _arm_targets(targets: dict[str, np.ndarray]) -> np.ndarray:
    """把左右末端目标字典堆成 (2, 4, 4)，顺序固定为 ``ARMS``。"""
    return np.stack([np.asarray(targets[arm], dtype=np.float64) for arm in ARMS])
