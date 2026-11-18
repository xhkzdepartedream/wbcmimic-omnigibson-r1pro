"""几何快照导出：从场景真实碰撞几何生成排序器可直接消费的 JSON。

本模块在 ``wbog/sim/`` 层桥接任务组定义与通用几何排序数据，不导入 OG 或 torch。
它只依赖 SceneAccess 的可选碰撞几何能力；组由任务层给出（含组内成员与源根位姿），
静态边界由通用场景层枚举并读取真实碰撞 AABB。缺少能力或组为空都明确报错，不降级。
场景支撑面等需排除的刚体由调用方显式给出路径（exclude_paths），本层不识别模型名。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from wbog.contracts.scene_entities import SceneEnumerationScope
from wbog.contracts.scene_geometry import (
    require_geometry_access,
    require_nonempty_boxes,
)
from wbog.sim.scene_collision_geometry import local_box_from_world_box


def _box_array(lo: Sequence[float], hi: Sequence[float]) -> np.ndarray:
    """把世界 AABB 端点转成 (3, 2) 盒。

    输入:
      · lo、hi: 各轴最小与最大值。
    输出:
      · 形状 (3, 2) 的盒。
    失败行为:
      · 端点非有限或形状不符时抛 ``ValueError``。
    """
    low = np.asarray(lo, dtype=np.float64)
    high = np.asarray(hi, dtype=np.float64)
    if low.shape != (3,) or high.shape != (3,) or not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("碰撞 AABB 端点必须是有限三维向量")
    return np.stack([low, high], axis=1)


def _is_degenerate(box: np.ndarray) -> bool:
    """判断盒是否零体积（无碰撞几何时不作为障碍）。

    输入:
      · box: 形状 (3, 2) 的盒。
    输出:
      · 任一轴长度为 0 时返回 True。
    失败行为:
      · 无。
    """
    return bool(np.any((box[:, 1] - box[:, 0]) <= 0.0))


def export_geometry_snapshot(
    scene: object,
    groups: Mapping[str, Mapping[str, object]],
    exclude_paths: Sequence[str] = (),
) -> dict[str, Any]:
    """导出 rank CLI 可直接消费的几何快照。

    算法与依据:
      · 随组盒：对每个组遍历其成员的碰撞 AABB，用该组同一个源根位姿反推到组局部系
        （``local_box_from_world_box``），使排序随候选位姿刚体变换。
      · 静态盒：枚举全场景实体，排除随组实体，剩下的世界 AABB 直接作为静态障碍。
      · 无碰撞几何的 link 不返回 AABB；零体积盒被跳过，不作为障碍。
      · exclude_paths 由调用方显式给出（如场景支撑面），本层只按刚体路径过滤。
    输入:
      · scene: 具备 read_entity_collision_aabbs 与 list_scene_entities 的场景访问对象。
      · groups: 角色键到 ``entity_refs`` / ``entity_names`` / ``root_pose`` 的映射。
      · exclude_paths: 要从快照中排除的刚体路径。
    输出:
      · 含 group_boxes / static_boxes / group_source_poses 与路径元数据的 JSON 可序列化字典。
    失败行为:
      · 场景缺几何能力、组为空、AABB 非法或全场景枚举失败时抛明确异常。
    """
    geometry = require_geometry_access(scene)
    excluded = set(exclude_paths)
    group_boxes: list[np.ndarray] = []
    group_poses: list[np.ndarray] = []
    group_paths: list[list[str]] = []
    group_names: list[str] = []
    occupied_names: set[str] = set()

    for name, spec in groups.items():
        root_pose = np.asarray(spec["root_pose"], dtype=np.float64)
        if root_pose.shape != (4, 4) or not np.isfinite(root_pose).all():
            raise ValueError(f"组 {name} 的源根位姿必须是有限 (4, 4) 变换")
        refs = tuple(spec.get("entity_refs", ()))  # type: ignore[arg-type]
        names = tuple(spec.get("entity_names", ()))  # type: ignore[arg-type]
        occupied_names.update(names)
        boxes: list[np.ndarray] = []
        paths: list[str] = []
        for entity in refs:
            aabbs = geometry.read_entity_collision_aabbs(entity)
            for path, (lo, hi) in aabbs.items():
                if path in excluded:
                    continue
                box = _box_array(lo, hi)
                if _is_degenerate(box):
                    continue
                boxes.append(local_box_from_world_box(lo, hi, root_pose))
                paths.append(path)
        group_boxes.append(require_nonempty_boxes(np.array(boxes), name))
        group_poses.append(root_pose)
        group_paths.append(paths)
        group_names.append(name)

    static_boxes: list[np.ndarray] = []
    static_paths: list[str] = []
    entities = scene.list_scene_entities(SceneEnumerationScope(kind="whole_scene"))
    for entity in entities:
        object_name = getattr(entity, "object_name", None)
        if object_name in occupied_names:
            continue
        aabbs = geometry.read_entity_collision_aabbs(entity)
        for path, (lo, hi) in aabbs.items():
            if path in excluded:
                continue
            box = _box_array(lo, hi)
            if _is_degenerate(box):
                continue
            static_boxes.append(box)
            static_paths.append(path)
    static = np.array(static_boxes) if static_boxes else np.empty((0, 3, 2))

    return {
        "group_boxes": [b.tolist() for b in group_boxes],
        "static_boxes": static.tolist(),
        "group_source_poses": [p.tolist() for p in group_poses],
        "group_names": group_names,
        "group_paths": group_paths,
        "static_paths": static_paths,
        "excluded_paths": sorted(excluded),
    }
