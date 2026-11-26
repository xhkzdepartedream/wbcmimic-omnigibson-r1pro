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


def link_object_map(env: Any) -> dict[str, str]:
    """建立 link prim 路径到物体名的映射，供初态检查与接触采样共用。"""
    mapping: dict[str, str] = {}
    for obj in env.scene.objects:
        for link in getattr(obj, "links", {}).values():
            mapping[link.prim_path] = obj.name
    return mapping


def object_for_prim(prim_path: str | None, mapping: dict[str, str]) -> str | None:
    """把 rigid body prim 路径解析为物体名，取最长匹配前缀。"""
    if not prim_path:
        return None
    if prim_path in mapping:
        return mapping[prim_path]
    best = None
    for path, name in mapping.items():
        if prim_path.startswith(path) and (best is None or len(path) > len(best[0])):
            best = (path, name)
    return best[1] if best else None
