"""主台面大范围起点+终点随机增广采样器（离线纯几何，零仿真依赖）。

链路位置：位于 `wbog.tasks.pnp_lunchbox.candidates` 候选生成层，消费场景几何 JSON（含主台面、可选抬高台面如炉灶与台面障碍物 AABB），
按显式随机种子在主台面全部可用无碰撞区域内随机采样多组 `(起点, 终点)` 位姿对，输出与 `run_augmented.py` / `run_task.py` 直接兼容的 candidates JSON（含 `proposal_xy`/`proposal_z`/`place_delta_m`）。
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class SurfaceZone:
    """台面上的一个平坦可用支撑矩形区域。

    属性:
      · name: 支撑面物体名（如 `countertop_kelker_0` 或 `burner_mjvqii_0`）。
      · x_min / x_max / y_min / y_max: 允许物体中心落入的水平矩形边界（已扣除半尺寸与边缘余量），单位 m。
      · surface_z: 该支撑面顶面高度，单位 m。
      · rest_z: 物体平放于该支撑面时的中心高度 `surface_z + rest_offset_z`，单位 m。
      · elevated: 是否为高于主台面的台阶面（例如炉灶）。
    """

    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    surface_z: float
    rest_z: float
    elevated: bool = False

    @property
    def area(self) -> float:
        """返回该矩形区域的水平面积（m²），非法退化区间返回 0.0。"""
        dx = max(0.0, self.x_max - self.x_min)
        dy = max(0.0, self.y_max - self.y_min)
        return float(dx * dy)

    def to_dict(self) -> dict[str, Any]:
        """转为可 JSON 序列化的字典。"""
        return {
            "name": self.name,
            "x_range": [round(self.x_min, 5), round(self.x_max, 5)],
            "y_range": [round(self.y_min, 5), round(self.y_max, 5)],
            "surface_z": round(self.surface_z, 5),
            "rest_z": round(self.rest_z, 5),
            "elevated": self.elevated,
            "area_m2": round(self.area, 5),
        }


def _extract_objects_map(geometry: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """兼容扁平几何字典与 `{named, area_objects}` 嵌套结构，合并返回全量物体几何表。"""
    merged: dict[str, dict[str, Any]] = {}
    for container_key in ("area_objects", "named"):
        block = geometry.get(container_key)
        if isinstance(block, Mapping):
            for name, info in block.items():
                if isinstance(info, Mapping) and "aabb_min" in info and "aabb_max" in info:
                    merged[str(name)] = dict(info)
    for name, info in geometry.items():
        if name in ("area_objects", "named", "area_filter", "frame"):
            continue
        if isinstance(info, Mapping) and "aabb_min" in info and "aabb_max" in info:
            merged[str(name)] = dict(info)
    return merged


def _xy_overlaps_rect(
    xy: np.ndarray,
    half_xy: np.ndarray,
    rect_min: np.ndarray,
    rect_max: np.ndarray,
    margin: float,
) -> bool:
    """判断以 `xy` 为中心、半尺寸 `half_xy` 的足迹是否与外扩 `margin` 的二维矩形相交。"""
    lo = xy - half_xy - margin
    hi = xy + half_xy + margin
    return bool(lo[0] < rect_max[0] and hi[0] > rect_min[0] and lo[1] < rect_max[1] and hi[1] > rect_min[1])


def _detect_tabletop_obstacles(
    objects: Mapping[str, Mapping[str, Any]],
    counter_top_z: float,
    *,
    excluded_names: set[str],
    z_clearance_above: float = 0.005,
    z_height_band: float = 0.42,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """筛出主台面操作高度带内会阻挡物体摆放的真实障碍物二维 AABB。

    算法与依据:
      · 顶面不高于 `counter_top_z + z_clearance_above` 的物体（主台面、齐平侧台面、地柜、低墙）不阻挡台面摆放；
      · 底面不低于 `counter_top_z + z_height_band` 的悬空物体（吊柜、油烟机、高挂杆）不阻挡台面摆放；
      · 其余与台面高度带相交的物体（墙面、砧板、食物、微波炉、开关等）均按障碍物处理。
    """
    obstacles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, info in objects.items():
        if name in excluded_names:
            continue
        aabb_min = np.asarray(info["aabb_min"], dtype=np.float64)
        aabb_max = np.asarray(info["aabb_max"], dtype=np.float64)
        if aabb_max[2] <= counter_top_z + z_clearance_above:
            continue
        if aabb_min[2] >= counter_top_z + z_height_band:
            continue
        obstacles[name] = (aabb_min[:2], aabb_max[:2])
    return obstacles


def _build_surface_zones(
    objects: Mapping[str, Mapping[str, Any]],
    counter_name: str,
    elevated_surface_names: Sequence[str],
    half_xy: np.ndarray,
    rest_offset_z: float,
    *,
    edge_margin_m: float,
    step_margin_m: float,
    x_bounds: tuple[float, float] | None = None,
    y_bounds: tuple[float, float] | None = None,
) -> tuple[list[SurfaceZone], list[tuple[str, np.ndarray, np.ndarray]]]:
    """构建主台面与可选抬高平面的候选采样区域，并记录抬高面边界用于避免跨台阶骑缝。"""
    if counter_name not in objects:
        raise ValueError(f"几何文件缺少主台面 {counter_name!r}")
    c_min = np.asarray(objects[counter_name]["aabb_min"], dtype=np.float64)
    c_max = np.asarray(objects[counter_name]["aabb_max"], dtype=np.float64)
    counter_top_z = float(c_max[2])

    def _clamp_zone(
        name: str,
        raw_min: np.ndarray,
        raw_max: np.ndarray,
        surface_z: float,
        margin: float,
        elevated: bool,
    ) -> SurfaceZone | None:
        """按半尺寸、边缘余量与可选全局裁剪边界构造单个支撑区。"""
        x_lo = float(raw_min[0] + half_xy[0] + margin)
        x_hi = float(raw_max[0] - half_xy[0] - margin)
        y_lo = float(raw_min[1] + half_xy[1] + margin)
        y_hi = float(raw_max[1] - half_xy[1] - margin)
        if x_bounds is not None:
            x_lo = max(x_lo, float(x_bounds[0]))
            x_hi = min(x_hi, float(x_bounds[1]))
        if y_bounds is not None:
            y_lo = max(y_lo, float(y_bounds[0]))
            y_hi = min(y_hi, float(y_bounds[1]))
        if x_hi <= x_lo or y_hi <= y_lo:
            return None
        return SurfaceZone(
            name=name,
            x_min=x_lo,
            x_max=x_hi,
            y_min=y_lo,
            y_max=y_hi,
            surface_z=surface_z,
            rest_z=surface_z + rest_offset_z,
            elevated=elevated,
        )

    zones: list[SurfaceZone] = []
    main_zone = _clamp_zone(counter_name, c_min, c_max, counter_top_z, edge_margin_m, False)
    if main_zone is not None:
        zones.append(main_zone)

    elevated_rects: list[tuple[str, np.ndarray, np.ndarray]] = []
    for surf_name in elevated_surface_names:
        if surf_name not in objects:
            continue
        s_min = np.asarray(objects[surf_name]["aabb_min"], dtype=np.float64)
        s_max = np.asarray(objects[surf_name]["aabb_max"], dtype=np.float64)
        elevated_rects.append((surf_name, s_min[:2], s_max[:2]))
        surf_zone = _clamp_zone(surf_name, s_min, s_max, float(s_max[2]), step_margin_m, True)
        if surf_zone is not None:
            zones.append(surf_zone)
    return zones, elevated_rects


def _distance_to_aisle_segment(
    xy: np.ndarray,
    aisle_x: float,
    aisle_y_range: tuple[float, float],
) -> float:
    """计算台面点 `xy` 到可通行底盘走廊线段 `x=aisle_x, y∈[y_lo, y_hi]` 的最短水平距离（m）。"""
    closest_y = float(np.clip(xy[1], aisle_y_range[0], aisle_y_range[1]))
    return float(np.hypot(float(aisle_x) - float(xy[0]), closest_y - float(xy[1])))


def _point_is_clear(
    xy: np.ndarray,
    zone: SurfaceZone,
    half_xy: np.ndarray,
    obstacles: Mapping[str, tuple[np.ndarray, np.ndarray]],
    elevated_rects: Sequence[tuple[str, np.ndarray, np.ndarray]],
    *,
    obstacle_margin_m: float,
    step_margin_m: float,
    aisle_x: float | None = None,
    aisle_y_range: tuple[float, float] | None = None,
    max_reach_from_aisle_m: float | None = None,
) -> bool:
    """检查候选中心在所属支撑面上是否避开障碍物、不骑跨抬高面台阶边且落在走廊可达半径内。"""
    for obs_min, obs_max in obstacles.values():
        if _xy_overlaps_rect(xy, half_xy, obs_min, obs_max, obstacle_margin_m):
            return False
    if not zone.elevated:
        for _, elev_min, elev_max in elevated_rects:
            if _xy_overlaps_rect(xy, half_xy, elev_min, elev_max, step_margin_m):
                return False
    if max_reach_from_aisle_m is not None and aisle_x is not None and aisle_y_range is not None:
        if _distance_to_aisle_segment(xy, aisle_x, aisle_y_range) > float(max_reach_from_aisle_m):
            return False
    return True


def _sample_point_in_zones(
    rng: np.random.Generator,
    zones: Sequence[SurfaceZone],
    half_xy: np.ndarray,
    obstacles: Mapping[str, tuple[np.ndarray, np.ndarray]],
    elevated_rects: Sequence[tuple[str, np.ndarray, np.ndarray]],
    *,
    obstacle_margin_m: float,
    step_margin_m: float,
    y_window: tuple[float, float] | None = None,
    aisle_x: float | None = None,
    aisle_y_range: tuple[float, float] | None = None,
    max_reach_from_aisle_m: float | None = None,
    max_attempts: int = 500,
) -> tuple[np.ndarray, SurfaceZone] | None:
    """按面积加权在可用支撑区集合中随机拒绝采样一个合法二维中心点。"""
    active_zones: list[SurfaceZone] = []
    for zone in zones:
        if y_window is None:
            active_zones.append(zone)
            continue
        y_lo = max(zone.y_min, float(y_window[0]))
        y_hi = min(zone.y_max, float(y_window[1]))
        if y_hi > y_lo:
            active_zones.append(SurfaceZone(
                name=zone.name, x_min=zone.x_min, x_max=zone.x_max,
                y_min=y_lo, y_max=y_hi,
                surface_z=zone.surface_z, rest_z=zone.rest_z, elevated=zone.elevated,
            ))
    areas = np.array([z.area for z in active_zones], dtype=np.float64)
    total_area = float(areas.sum())
    if total_area <= 0.0:
        return None
    probs = areas / total_area
    for _ in range(max_attempts):
        zone = active_zones[int(rng.choice(len(active_zones), p=probs))]
        xy = np.array([
            rng.uniform(zone.x_min, zone.x_max),
            rng.uniform(zone.y_min, zone.y_max),
        ], dtype=np.float64)
        if _point_is_clear(
            xy, zone, half_xy, obstacles, elevated_rects,
            obstacle_margin_m=obstacle_margin_m, step_margin_m=step_margin_m,
            aisle_x=aisle_x, aisle_y_range=aisle_y_range,
            max_reach_from_aisle_m=max_reach_from_aisle_m,
        ):
            return xy, zone
    return None


def sample_countertop_start_end_candidates(
    geometry: Mapping[str, Any],
    *,
    source_start_pos: Sequence[float],
    source_end_pos: Sequence[float],
    count: int = 6,
    seed: int = 20261129,
    object_name: str = "packing_box_210",
    counter_name: str = "countertop_kelker_0",
    elevated_surface_names: Sequence[str] = ("burner_mjvqii_0",),
    edge_margin_m: float = 0.02,
    obstacle_margin_m: float = 0.025,
    step_margin_m: float = 0.015,
    x_bounds: tuple[float, float] | None = None,
    y_bounds: tuple[float, float] | None = None,
    pick_y_window: tuple[float, float] | None = None,
    place_y_window: tuple[float, float] | None = None,
    min_carry_m: float = 0.45,
    max_carry_m: float | None = None,
    min_pick_shift_m: float = 0.15,
    min_place_shift_m: float = 0.15,
    min_pair_spacing_m: float = 0.22,
    allow_reverse: bool = False,
    aisle_x: float | None = None,
    aisle_y_range: tuple[float, float] | None = None,
    max_reach_from_aisle_m: float | None = None,
    tag_prefix: str = "rand_ct",
    max_pair_attempts: int = 12000,
) -> dict[str, Any]:
    """在主台面可用无碰撞区域内随机采样多组 `(起点, 终点)` 候选，返回标准 candidates JSON 载荷。

    算法与依据:
      · 从场景几何 JSON 提取主台面、抬高台面（如炉灶）与台面高度带内全部真实障碍物；
      · 以显式 `np.random.default_rng(seed)` 做面积加权拒绝采样，强制起点与终点均避开台面边缘、障碍物与台阶骑缝；
      · 按起终点搬运跨度、相对源起/终点的最小偏移、方向约束（默认保持源搬运方向 `place_y > pick_y`，开启 `allow_reverse` 后允许反向）
        以及 4D 候选间距过滤，确保每组样本几何合法且覆盖大范围台面。
    输入:
      · geometry: 场景几何字典（支持 `{named, area_objects}` 或扁平字典）。
      · source_start_pos / source_end_pos: 源示范起止物体三维中心坐标（m）。
      · count / seed: 目标候选数与随机种子。
      · 其余参数控制边缘/障碍/台阶安全余量、采样窗口与跨度约束。
    输出: 含 `proposals`、`support_analysis`、`usable_zones`、`obstacles_considered` 与 `sampling_config` 的字典。
    失败行为: 几何缺关键物体、参数非法或在 `max_pair_attempts` 内采不够 `count` 组时抛 `ValueError` / `RuntimeError`。
    """
    if int(count) < 1:
        raise ValueError("count 必须 >= 1")
    src_start = np.asarray(source_start_pos, dtype=np.float64).reshape(-1)
    src_end = np.asarray(source_end_pos, dtype=np.float64).reshape(-1)
    if src_start.shape != (3,) or src_end.shape != (3,):
        raise ValueError("source_start_pos 与 source_end_pos 必须为长度 3 的坐标")
    if not (np.all(np.isfinite(src_start)) and np.all(np.isfinite(src_end))):
        raise ValueError("source_start_pos 与 source_end_pos 必须为有限值")

    objects = _extract_objects_map(geometry)
    if object_name not in objects:
        raise ValueError(f"几何文件缺少被搬运物体 {object_name!r}")
    if counter_name not in objects:
        raise ValueError(f"几何文件缺少主台面 {counter_name!r}")

    obj_min = np.asarray(objects[object_name]["aabb_min"], dtype=np.float64)
    obj_max = np.asarray(objects[object_name]["aabb_max"], dtype=np.float64)
    half_xy = 0.5 * (obj_max[:2] - obj_min[:2])
    counter_top_z = float(np.asarray(objects[counter_name]["aabb_max"], dtype=np.float64)[2])
    # 物体平放于主台面时的中心离台面高度（如 packing_box_210 为 0.9302 - 0.8875 ≈ 0.0427 m）。
    rest_offset_z = float(src_start[2] - counter_top_z)

    excluded = {object_name, counter_name, *elevated_surface_names}
    obstacles = _detect_tabletop_obstacles(objects, counter_top_z, excluded_names=excluded)
    zones, elevated_rects = _build_surface_zones(
        objects, counter_name, elevated_surface_names, half_xy, rest_offset_z,
        edge_margin_m=edge_margin_m, step_margin_m=step_margin_m,
        x_bounds=x_bounds, y_bounds=y_bounds,
    )
    if not zones:
        raise ValueError("扣除物体半尺寸与安全余量后主台面无任何可用区域")

    source_dir_y = 1.0 if src_end[1] >= src_start[1] else -1.0
    rng = np.random.default_rng(int(seed))
    chosen: list[dict[str, Any]] = []
    chosen_vecs: list[np.ndarray] = []

    if max_reach_from_aisle_m is not None:
        if float(max_reach_from_aisle_m) <= 0.0:
            raise ValueError("max_reach_from_aisle_m 必须 > 0")
        if aisle_x is None or aisle_y_range is None:
            raise ValueError("启用 max_reach_from_aisle_m 时必须同时提供 aisle_x 与 aisle_y_range")

    for _ in range(int(max_pair_attempts)):
        if len(chosen) >= int(count):
            break
        pick_sample = _sample_point_in_zones(
            rng, zones, half_xy, obstacles, elevated_rects,
            obstacle_margin_m=obstacle_margin_m, step_margin_m=step_margin_m,
            y_window=pick_y_window,
            aisle_x=aisle_x, aisle_y_range=aisle_y_range,
            max_reach_from_aisle_m=max_reach_from_aisle_m,
            max_attempts=64,
        )
        if pick_sample is None:
            continue
        place_sample = _sample_point_in_zones(
            rng, zones, half_xy, obstacles, elevated_rects,
            obstacle_margin_m=obstacle_margin_m, step_margin_m=step_margin_m,
            y_window=place_y_window,
            aisle_x=aisle_x, aisle_y_range=aisle_y_range,
            max_reach_from_aisle_m=max_reach_from_aisle_m,
            max_attempts=64,
        )
        if place_sample is None:
            continue
        pick_xy, pick_zone = pick_sample
        place_xy, place_zone = place_sample

        if not allow_reverse and (place_xy[1] - pick_xy[1]) * source_dir_y <= 0.0:
            continue
        carry_dist = float(np.linalg.norm(place_xy - pick_xy))
        if carry_dist < float(min_carry_m):
            continue
        if max_carry_m is not None and carry_dist > float(max_carry_m):
            continue
        pick_shift = np.array([
            pick_xy[0] - src_start[0],
            pick_xy[1] - src_start[1],
            pick_zone.rest_z - src_start[2],
        ], dtype=np.float64)
        place_delta = np.array([
            place_xy[0] - src_end[0],
            place_xy[1] - src_end[1],
            place_zone.rest_z - src_end[2],
        ], dtype=np.float64)
        pick_shift_norm = float(np.linalg.norm(pick_shift[:2]))
        place_shift_norm = float(np.linalg.norm(place_delta[:2]))
        if pick_shift_norm < float(min_pick_shift_m) or place_shift_norm < float(min_place_shift_m):
            continue
        pair_vec = np.array([pick_xy[0], pick_xy[1], place_xy[0], place_xy[1]], dtype=np.float64)
        if any(float(np.linalg.norm(pair_vec - prev)) < float(min_pair_spacing_m) for prev in chosen_vecs):
            continue

        idx = len(chosen)
        chosen_vecs.append(pair_vec)
        reversed_dir = bool((place_xy[1] - pick_xy[1]) * source_dir_y < 0.0)
        entry: dict[str, Any] = {
            "tag": f"{tag_prefix}_{idx:02d}",
            "proposal_xy": [round(float(pick_xy[0]), 5), round(float(pick_xy[1]), 5)],
            "proposal_z": round(float(pick_zone.rest_z), 5),
            "start_surface": pick_zone.name,
            "place_xy": [round(float(place_xy[0]), 5), round(float(place_xy[1]), 5)],
            "place_z": round(float(place_zone.rest_z), 5),
            "place_surface": place_zone.name,
            "place_delta_m": [round(float(v), 5) for v in place_delta],
            "pick_shift_m": [round(float(v), 5) for v in pick_shift],
            "pick_shift_norm_m": round(pick_shift_norm, 4),
            "place_shift_norm_m": round(place_shift_norm, 4),
            "carry_distance_m": round(carry_dist, 4),
            "reversed_direction": reversed_dir,
            "note": (
                f"pick@{pick_zone.name} (d={pick_shift_norm:.2f}m) -> "
                f"place@{place_zone.name} (d={place_shift_norm:.2f}m, carry={carry_dist:.2f}m)"
            ),
        }
        if aisle_x is not None and aisle_y_range is not None:
            entry["pick_aisle_reach_m"] = round(_distance_to_aisle_segment(pick_xy, aisle_x, aisle_y_range), 4)
            entry["place_aisle_reach_m"] = round(_distance_to_aisle_segment(place_xy, aisle_x, aisle_y_range), 4)
        chosen.append(entry)

    if len(chosen) < int(count):
        raise RuntimeError(
            f"在 {max_pair_attempts} 次尝试内仅采到 {len(chosen)}/{count} 组满足约束的起终点对，请放宽跨度或间距条件"
        )

    return {
        "seed": int(seed),
        "object_name": object_name,
        "source_start_pos": [round(float(v), 5) for v in src_start],
        "source_end_pos": [round(float(v), 5) for v in src_end],
        "object_half_xy_m": [round(float(v), 5) for v in half_xy],
        "rest_offset_z_m": round(rest_offset_z, 5),
        "support_analysis": {
            "source_support_object": counter_name,
            "under_support_object": counter_name,
            "elevated_surfaces": list(elevated_surface_names),
            "countertop_top_z": round(counter_top_z, 5),
        },
        "usable_zones": [z.to_dict() for z in zones],
        "obstacles_considered": sorted(obstacles),
        "sampling_config": {
            "count": int(count),
            "edge_margin_m": float(edge_margin_m),
            "obstacle_margin_m": float(obstacle_margin_m),
            "step_margin_m": float(step_margin_m),
            "min_carry_m": float(min_carry_m),
            "max_carry_m": None if max_carry_m is None else float(max_carry_m),
            "min_pick_shift_m": float(min_pick_shift_m),
            "min_place_shift_m": float(min_place_shift_m),
            "min_pair_spacing_m": float(min_pair_spacing_m),
            "allow_reverse": bool(allow_reverse),
            "x_bounds": None if x_bounds is None else [float(x_bounds[0]), float(x_bounds[1])],
            "y_bounds": None if y_bounds is None else [float(y_bounds[0]), float(y_bounds[1])],
            "pick_y_window": None if pick_y_window is None else [float(pick_y_window[0]), float(pick_y_window[1])],
            "place_y_window": None if place_y_window is None else [float(place_y_window[0]), float(place_y_window[1])],
            "aisle_x": None if aisle_x is None else float(aisle_x),
            "aisle_y_range": None if aisle_y_range is None else [float(aisle_y_range[0]), float(aisle_y_range[1])],
            "max_reach_from_aisle_m": None if max_reach_from_aisle_m is None else float(max_reach_from_aisle_m),
        },
        "proposals": chosen,
    }


def _validate_pair(values: Sequence[float] | None, name: str) -> tuple[float, float] | None:
    """校验二维数值区间 `(lo, hi)`，空值返回 None。"""
    if values is None:
        return None
    if len(values) != 2 or float(values[0]) >= float(values[1]):
        raise ValueError(f"{name} 必须是满足 lo < hi 的两个浮点数，收到 {values!r}")
    return float(values[0]), float(values[1])


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：从台面几何 JSON 采样随机起终点并写出标准 candidates JSON。"""
    parser = argparse.ArgumentParser(description="主台面大范围起终点随机增广采样器（离线纯几何）")
    parser.add_argument("--geom", required=True, help="场景几何 JSON 路径")
    parser.add_argument("--out", required=True, help="输出 candidates JSON 路径")
    parser.add_argument("--source-start", required=True, nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="源起点三维坐标 x y z（m）")
    parser.add_argument("--source-end", required=True, nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="源终点三维坐标 x y z（m）")
    parser.add_argument("--count", type=int, default=6, help="采样起终点对数量（默认 6）")
    parser.add_argument("--seed", type=int, default=20261129, help="显式随机种子")
    parser.add_argument("--object", default="packing_box_210", help="被搬运物体名")
    parser.add_argument("--counter", default="countertop_kelker_0", help="主台面名")
    parser.add_argument("--elevated-surfaces", default="burner_mjvqii_0",
                        help="逗号分隔的抬高平面名，空串表示仅用主台面")
    parser.add_argument("--edge-margin", type=float, default=0.02)
    parser.add_argument("--obstacle-margin", type=float, default=0.025)
    parser.add_argument("--step-margin", type=float, default=0.015)
    parser.add_argument("--x-bounds", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                        help="可选 X 裁剪区间 lo hi（m）")
    parser.add_argument("--y-bounds", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                        help="可选 Y 裁剪区间 lo hi（m）")
    parser.add_argument("--pick-y-window", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                        help="可选起点 Y 采样窗口 lo hi（m）")
    parser.add_argument("--place-y-window", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                        help="可选终点 Y 采样窗口 lo hi（m）")
    parser.add_argument("--min-carry", type=float, default=0.45, help="最小搬运距离（m）")
    parser.add_argument("--max-carry", type=float, default=None, help="可选最大搬运距离（m）")
    parser.add_argument("--min-pick-shift", type=float, default=0.15, help="起点相对源起点的最小水平偏移（m）")
    parser.add_argument("--min-place-shift", type=float, default=0.15, help="终点相对源终点的最小水平偏移（m）")
    parser.add_argument("--min-pair-spacing", type=float, default=0.22, help="不同样本间最小 4D 间距（m）")
    parser.add_argument("--allow-reverse", action="store_true", help="允许相对源搬运方向反向")
    parser.add_argument("--aisle-x", type=float, default=None, help="可选底盘走廊中心 X 坐标（m）")
    parser.add_argument("--aisle-y-range", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                        help="可选底盘走廊可通行 Y 区间 lo hi（m）")
    parser.add_argument("--max-reach-from-aisle", type=float, default=None,
                        help="可选走廊可达半径上限（m），用于剔除 L 拐角超臂展死区")
    parser.add_argument("--tag-prefix", default="rand_ct")
    args = parser.parse_args(argv)

    src_start = [float(v) for v in args.source_start]
    src_end = [float(v) for v in args.source_end]
    elevated = [item.strip() for item in args.elevated_surfaces.split(",") if item.strip()]

    geometry = json.loads(Path(args.geom).read_text(encoding="utf-8"))
    payload = sample_countertop_start_end_candidates(
        geometry,
        source_start_pos=src_start,
        source_end_pos=src_end,
        count=args.count,
        seed=args.seed,
        object_name=args.object,
        counter_name=args.counter,
        elevated_surface_names=elevated,
        edge_margin_m=args.edge_margin,
        obstacle_margin_m=args.obstacle_margin,
        step_margin_m=args.step_margin,
        x_bounds=_validate_pair(args.x_bounds, "x_bounds"),
        y_bounds=_validate_pair(args.y_bounds, "y_bounds"),
        pick_y_window=_validate_pair(args.pick_y_window, "pick_y_window"),
        place_y_window=_validate_pair(args.place_y_window, "place_y_window"),
        min_carry_m=args.min_carry,
        max_carry_m=args.max_carry,
        min_pick_shift_m=args.min_pick_shift,
        min_place_shift_m=args.min_place_shift,
        min_pair_spacing_m=args.min_pair_spacing,
        allow_reverse=args.allow_reverse,
        aisle_x=args.aisle_x,
        aisle_y_range=_validate_pair(args.aisle_y_range, "aisle_y_range"),
        max_reach_from_aisle_m=args.max_reach_from_aisle,
        tag_prefix=args.tag_prefix,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {out_path} ({len(payload['proposals'])} proposals, seed={payload['seed']})")
    for item in payload["proposals"]:
        print(f"  {item['tag']}: pick={item['proposal_xy']}@{item['start_surface']} "
              f"-> place={item['place_xy']}@{item['place_surface']} "
              f"(pick_shift={item['pick_shift_norm_m']:.2f}m, place_shift={item['place_shift_norm_m']:.2f}m, "
              f"carry={item['carry_distance_m']:.2f}m, rev={item['reversed_direction']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
