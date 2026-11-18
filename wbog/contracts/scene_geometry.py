"""场景碰撞几何的可选读取能力契约。

本模块只声明类型与能力检查，不导入 OG、torch 或具体场景实现。旧的 SceneAccess 实现
无需提供此能力；只有显式启用几何排序策略时，调用方才检查能力并给出明确诊断。
实现者是 ``sim/scene_collision_geometry_adapter.py`` 的可注入适配器，也可是测试替身。
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import numpy as np

from wbog.contracts.scene_collision_geometry import SceneCollisionGeometry


class SceneGeometryUnavailable(RuntimeError):
    """场景不提供碰撞几何读取能力时抛出。

    触发条件是新策略要求几何排序，但当前场景没有实现 SceneGeometryAccess。
    不得降级成无排序的原策略，也不得静默丢弃几何查询失败。
    """


class SceneGeometryAccess(Protocol):
    """场景碰撞几何读取接口。

    实现者按刚体路径标识返回组局部盒与静态世界盒；本层不关心几何来源。
    """

    def read_collision_proxies(
        self,
        group_entities: Mapping[str, tuple[str, ...]],
        root_poses: Mapping[str, np.ndarray],
    ) -> SceneCollisionGeometry:
        """读取随组盒与静态盒的碰撞代理。

        输入:
          · group_entities: 实体名 -> 该实体刚体路径元组；这些实体视为随组整体搬移。
          · root_poses: 实体名 -> (4, 4) 源世界位姿，用于把世界 AABB 转入组局部系。
        输出:
          · 返回 ``SceneCollisionGeometry``，含组局部盒与其余场景静态盒。
        失败行为:
          · 几何不可读、实体缺位姿或 probe 失败时抛 ``SceneGeometryUnavailable``
            或 ``SceneBindingError``，不降级成空几何。
        """
        ...


def require_geometry_access(scene: object) -> SceneGeometryAccess:
    """确认场景提供几何读取能力，否则抛明确诊断。

    输入:
      · scene: 场景访问对象。
    输出:
      · 返回实现了 SceneGeometryAccess 的对象。
    失败行为:
      · 缺能力时抛 ``SceneGeometryUnavailable``，消息写明需要的能力名。
    """
    if not callable(getattr(scene, "read_collision_proxies", None)):
        raise SceneGeometryUnavailable(
            "几何排序策略要求场景提供 read_collision_proxies 能力；当前场景未实现"
        )
    return scene  # type: ignore[return-value]
