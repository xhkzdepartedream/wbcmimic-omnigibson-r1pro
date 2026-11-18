"""场景碰撞几何代理的数据类型。

本模块只声明数据，依赖标准库与 NumPy，不含 OG 类型或具体任务名。
读取逻辑在 ``wbog/sim/scene_collision_geometry_adapter.py``，消费方在 ``wbog/geometry/``。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SceneCollisionGeometry:
    """一次读出的碰撞代理集合。

    属性:
      · group_boxes: 随组实体的局部 AABB，形状 (G, 3, 2)。
      · group_owners: 每个组盒的实体名，长度 G。
      · group_paths: 每个组盒的刚体路径，长度 G。
      · static_boxes: 静态实体的世界 AABB，形状 (S, 3, 2)。
      · static_paths: 每个静态盒的刚体路径，长度 S。
    """

    group_boxes: np.ndarray
    group_owners: tuple[str, ...]
    group_paths: tuple[str, ...]
    static_boxes: np.ndarray
    static_paths: tuple[str, ...]
