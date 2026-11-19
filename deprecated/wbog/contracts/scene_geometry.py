"""场景碰撞几何的可选读取能力契约。

本模块只声明类型与能力检查，不导入 OG、torch 或具体场景实现。旧 SceneAccess 实现
无需提供此能力；只有显式启用几何快照导出时，调用方才检查能力并给出明确诊断。
读取的是有碰撞几何的刚体世界 AABB；无碰撞的 link 不返回，不能当障碍。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np


class SceneGeometryUnavailable(RuntimeError):
    """场景不提供碰撞几何读取能力，或能力返回空结果时抛出。

    触发条件是新策略要求几何快照，但当前场景没有实现 read_entity_collision_aabbs，
    或给出的组没有任何有碰撞几何的刚体。不得降级成空几何冒充已读。
    """


class SceneGeometryAccess(Protocol):
    """场景碰撞几何读取接口。

    实现者是 ``sim/omnigibson_scene_access.py``，也可是离线测试注入的替身。
    返回按刚体路径索引的世界 AABB，本层不关心几何来源与任务名。
    """

    def read_entity_collision_aabbs(
        self, entity: object
    ) -> Mapping[str, tuple[Sequence[float], Sequence[float]]]:
        """读实体下有碰撞几何的刚体世界 AABB。

        输入:
          · entity: 已绑定的实体引用。
        输出:
          · 刚体路径到 (aabb_lo, aabb_hi) 的映射，均为世界系、单位 m。
        失败行为:
          · 实体无法解析或后端读取失败时抛 ``SceneBindingError`` 或实现侧异常。
        """
        ...


def require_geometry_access(scene: object) -> SceneGeometryAccess:
    """确认场景提供碰撞几何读取能力，否则抛明确诊断。

    输入:
      · scene: 场景访问对象。
    输出:
      · 返回实现了 SceneGeometryAccess 的对象。
    失败行为:
      · 缺能力时抛 ``SceneGeometryUnavailable``，消息写明需要的能力名。
    """
    if not callable(getattr(scene, "read_entity_collision_aabbs", None)):
        raise SceneGeometryUnavailable(
            "几何快照导出要求场景提供 read_entity_collision_aabbs 能力；当前场景未实现"
        )
    return scene  # type: ignore[return-value]


def require_nonempty_boxes(boxes: np.ndarray, name: str) -> np.ndarray:
    """确认盒数组非空，否则抛明确诊断。

    输入:
      · boxes: 形状 (N, 3, 2) 的盒数组。
      · name: 出错信息中的组名。
    输出:
      · 原数组。
    失败行为:
      · N 为 0 时抛 ``SceneGeometryUnavailable``，说明是哪一组为空。
    """
    array = np.asarray(boxes, dtype=np.float64)
    if array.size == 0 or array.shape[0] == 0:
        raise SceneGeometryUnavailable(f"组 {name} 没有有碰撞几何的刚体，无法导出碰撞代理")
    return array
