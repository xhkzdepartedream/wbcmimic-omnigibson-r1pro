"""场景碰撞几何的可注入读取。

从已解析对象的 link 读取世界 AABB，按刚体路径标识。随组实体的世界 AABB 角点
用组根位姿的逆变换进入组局部系并取包络，供候选位姿变换复用；静态实体保留世界 AABB。
本模块只消费对象、位姿与几何，不识别任务名、柜体模型、房间或任何 R05 规则。
"""
from __future__ import annotations

from typing import Callable, Mapping

import numpy as np

from wbog.contracts.scene_collision_geometry import SceneCollisionGeometry


def default_aabb_probe(link):
    """读取一个 link 的世界 AABB。

    输入:
      · link: 带 ``aabb`` 属性的刚体对象；``aabb`` 返回 (lo, hi) 两个 3 向量。
    输出:
      · 返回 (lo, hi) 两个形状 (3,) 的 float64 数组。
    失败行为:
      · link 无 AABB 或无碰撞几何时由底层抛错；调用方可传自定义 probe 处理。
    """
    lo, hi = link.aabb
    return np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)


def aabb_from_corners(corners):
    """用一组角点求轴对齐包络。

    输入:
      · corners: 形状 (N, 3) 的点。
    输出:
      · 形状 (3, 2) 的 [min, max] 盒。
    失败行为:
      · 空数组或含非有限值时抛 ``ValueError``。
    """
    points = np.asarray(corners, dtype=np.float64)
    if points.size == 0 or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("corners must be a nonempty (N, 3) array")
    if not np.isfinite(points).all():
        raise ValueError("corners contains non-finite values")
    return np.stack([points.min(axis=0), points.max(axis=0)], axis=1)


def local_box_from_world_box(world_lo, world_hi, root_pose):
    """把世界 AABB 的八角点转入组局部系，取局部包络作为保守代理。

    算法与依据:
      · 世界 AABB 的 8 角点经 ``inv(root_pose)`` 变换到实体局部系，再取轴对齐包络。
      · 这比真实旋转盒保守（包络更大的排序代理），只用于排序，不用于合法性判定。
    输入:
      · world_lo / world_hi: 世界 AABB 的 min/max，各为长度 3 向量。
      · root_pose: 实体源世界位姿，形状 (4, 4)。
    输出:
      · 形状 (3, 2) 的局部 AABB。
    失败行为:
      · 位姿不是 (4, 4) 或不可逆时抛 ``ValueError``。
    """
    lo = np.asarray(world_lo, dtype=np.float64)
    hi = np.asarray(world_hi, dtype=np.float64)
    corners = np.array([
        [x, y, z]
        for x in (lo[0], hi[0])
        for y in (lo[1], hi[1])
        for z in (lo[2], hi[2])
    ], dtype=np.float64)
    pose = np.asarray(root_pose, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError("root_pose must be (4, 4)")
    inverse = np.linalg.inv(pose)
    local = (inverse[:3, :3] @ corners.T).T + inverse[:3, 3]
    return aabb_from_corners(local)


def read_scene_collision_geometry(
    group_objects: Mapping[str, object],
    static_objects: Mapping[str, object],
    root_poses: Mapping[str, np.ndarray],
    probe: Callable[[object], tuple[np.ndarray, np.ndarray]] = default_aabb_probe,
) -> SceneCollisionGeometry:
    """从已解析对象读取组局部盒与静态世界盒。

    输入:
      · group_objects: 实体名 -> 带 ``links`` 映射的随组对象。
      · static_objects: 实体名 -> 带 ``links`` 映射的静态对象。
      · root_poses: 组实体名 -> (4, 4) 源世界位姿，用于把世界盒转局部。
      · probe: 读取单个 link 世界 AABB 的可注入函数。
    输出:
      · 返回 ``SceneCollisionGeometry``；无盒时对应数组为空形状 (0, 3, 2)。
    失败行为:
      · 组实体缺根位姿或 probe 返回非法盒时抛 ``ValueError``。
    """
    group_boxes: list[np.ndarray] = []
    group_owners: list[str] = []
    group_paths: list[str] = []
    for name, obj in group_objects.items():
        if name not in root_poses:
            raise ValueError(f"组实体缺根位姿: {name}")
        for link_name, link in getattr(obj, "links", {}).items():
            lo, hi = probe(link)
            local = local_box_from_world_box(lo, hi, root_poses[name])
            group_boxes.append(local)
            group_owners.append(name)
            group_paths.append(str(getattr(link, "prim_path", f"{name}/{link_name}")))
    static_boxes: list[np.ndarray] = []
    static_paths: list[str] = []
    for name, obj in static_objects.items():
        for link_name, link in getattr(obj, "links", {}).items():
            lo, hi = probe(link)
            static_boxes.append(aabb_from_corners(np.stack([lo, hi])))
            static_paths.append(str(getattr(link, "prim_path", f"{name}/{link_name}")))
    return SceneCollisionGeometry(
        group_boxes=np.asarray(group_boxes, dtype=np.float64).reshape(-1, 3, 2),
        group_owners=tuple(group_owners),
        group_paths=tuple(group_paths),
        static_boxes=np.asarray(static_boxes, dtype=np.float64).reshape(-1, 3, 2),
        static_paths=tuple(static_paths),
    )
