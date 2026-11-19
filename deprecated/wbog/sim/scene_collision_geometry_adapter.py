"""场景碰撞几何读取适配器：把已解析对象转成几何排序所需的碰撞代理。

本模块在 ``wbog/sim/`` 层持有 Og 风格对象的读取逻辑，但通过可注入的 ``objects`` 注册表
与 ``aabb_probe`` 探针工作，不直接导入 OmniGibson 或 torch。真机由调用方把场景对象表传入；
离线测试注入假对象即可覆盖不同布局与资产尺寸。随组实体由调用方显式给出，其余注册表
对象视为静态场景；同组联动实体应一起传入，组内相对几何由随组变换保持。
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Callable

import numpy as np

from wbog.contracts.scene_collision_geometry import SceneCollisionGeometry
from wbog.sim.scene_collision_geometry import read_scene_collision_geometry


class CollisionGeometryReadError(RuntimeError):
    """碰撞几何无法读取时抛出。

    触发条件是对象表缺失、实体名未注册或探针失败。不得降级成空几何冒充已读。
    """


class SceneCollisionGeometryAdapter:
    """实现 ``SceneGeometryAccess.read_collision_proxies`` 的可注入适配器。

    属性:
      · objects: 对象名 -> 对象的注册表。
      · aabb_probe: 读取单个 link 世界 AABB 的函数。
    """

    def __init__(
        self,
        objects: Mapping[str, object],
        aabb_probe: Callable[[object], tuple[np.ndarray, np.ndarray]],
    ) -> None:
        """用对象注册表与 AABB 探针构造适配器。

        输入:
          · objects: 对象名到对象的注册表。
          · aabb_probe: ``(link) -> (lo, hi)`` 的世界 AABB 探针。
        输出:
          · 返回已配置好的适配器。
        失败行为:
          · objects 不是映射或 aabb_probe 不可调用时抛 ``TypeError``。
        """
        if not isinstance(objects, Mapping):
            raise TypeError("objects must be a mapping")
        if not callable(aabb_probe):
            raise TypeError("aabb_probe must be callable")
        self.objects = dict(objects)
        self.aabb_probe = aabb_probe

    def read_collision_proxies(
        self,
        group_entities: Mapping[str, tuple[str, ...]],
        root_poses: Mapping[str, np.ndarray],
    ) -> SceneCollisionGeometry:
        """区分随组实体与静态场景，读出碰撞代理。

        输入:
          · group_entities: 角色名 -> 该随组实体的对象名元组。
          · root_poses: 对象名 -> (4, 4) 源世界位姿。
        输出:
          · 返回组局部盒与静态世界盒；随组实体不重复计入静态场景。
        失败行为:
          · 任一实体名不在注册表或缺根位姿时抛 ``CollisionGeometryReadError``。
        """
        group_names: set[str] = set()
        for names in group_entities.values():
            group_names.update(names)
        for name in group_names:
            if name not in self.objects:
                raise CollisionGeometryReadError(f"随组实体未注册: {name}")
            if name not in root_poses:
                raise CollisionGeometryReadError(f"随组实体缺根位姿: {name}")
        group_objects = {name: self.objects[name] for name in sorted(group_names)}
        static_objects = {
            name: obj for name, obj in self.objects.items() if name not in group_names
        }
        return read_scene_collision_geometry(
            group_objects, static_objects, dict(root_poses), self.aabb_probe
        )
