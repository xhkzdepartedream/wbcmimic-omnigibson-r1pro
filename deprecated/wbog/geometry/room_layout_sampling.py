"""房间二维布局采样：支撑点、角色足迹和障碍矩形直接生成候选位姿。

只消费米制平面几何，不知道任务角色或仿真对象。输出仍是候选提议，正式合法性由现有初态检查裁决。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Rect2D:
    """世界系有向矩形足迹，可附高度区间用于垂向筛选。"""

    center_world_m: np.ndarray
    half_extents_m: np.ndarray
    yaw_rad: float = 0.0
    z_range_m: tuple[float, float] | None = None

    def corners(self) -> np.ndarray:
        """返回矩形四个世界角点。

        输入:
          · 无外部输入，使用实例的中心、半长与偏航。
        输出:
          · 返回形状 (4, 2) 的世界坐标角点数组，顺序为左下、右下、右上、左上。
        失败行为:
          · 半长或中心形状非法时由 NumPy 广播报错。
        """
        yaw = float(self.yaw_rad)
        cos_yaw = float(np.cos(yaw))
        sin_yaw = float(np.sin(yaw))
        rotation = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])
        local = np.array([
            [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0],
        ], dtype=np.float64) * np.asarray(self.half_extents_m, dtype=np.float64)
        return local @ rotation.T + np.asarray(self.center_world_m, dtype=np.float64)

    def z_overlaps(self, other: "Rect2D") -> bool:
        """判断自身与另一个矩形是否有垂向重叠。

        输入:
          · other: 另一个带可选高度区间的世界系矩形。
        输出:
          · 两边均给出高度区间时返回区间是否相交；任一边未给出时返回 True。
        失败行为:
          · 区间上下界非法时返回 False。
        """
        if self.z_range_m is None or other.z_range_m is None:
            return True
        return self.z_range_m[0] < other.z_range_m[1] and other.z_range_m[0] < self.z_range_m[1]


@dataclass(frozen=True)
class FootprintRect2D:
    """角色局部坐标系下的带偏置足迹矩形。"""

    center_local_m: np.ndarray
    half_extents_m: np.ndarray
    z_range_m: tuple[float, float] | None = None

    def to_world(self, root_xy: np.ndarray, root_yaw: float) -> Rect2D:
        """按角色根位置和世界偏航变换为世界系有向矩形。

        算法与依据:
          · 局部足迹定义在根位姿旋转为单位阵时的根坐标系；世界矩形中心为 R(yaw) @ 局部中心 + 根 xy，
            偏航直接取根偏航，因此足迹随根位姿做刚体变换。
        输入:
          · root_xy: 角色根世界平面位置，单位 m，长度 2。
          · root_yaw: 角色根世界偏航，单位 rad。
        输出:
          · 返回世界系 ``Rect2D``，高度区间原样保留。
        失败行为:
          · 位置长度不是 2 时由 NumPy 广播报错。
        """
        yaw = float(root_yaw)
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        center = rotation @ np.asarray(self.center_local_m, dtype=np.float64) + np.asarray(root_xy, dtype=np.float64)
        return Rect2D(center, self.half_extents_m, yaw, self.z_range_m)


@dataclass(frozen=True)
class LayoutSample:
    """一次二维布局采样结果与统计。"""

    object_xy_world_m: np.ndarray
    object_yaw_rad: float
    robot_xy_world_m: np.ndarray
    robot_yaw_rad: float
    stats: Mapping[str, object] = field(default_factory=dict)


def _rects_intersect(first: Rect2D, second: Rect2D, margin_m: float) -> bool:
    """二维分离轴判断有向矩形是否相交。

    算法与依据:
      · 分离轴定理：两个凸矩形不相交当且仅当存在一条边法线上投影区间分离；
        只需检查两个矩形各自的 x、y 轴共四条法线。
      · ``margin_m`` 同时加在两侧投影间隔上，等价于把每个矩形向外扩张 margin_m。
      高度区间不相交时直接返回不相交，不做平面判断。
    输入:
      · first / second: 世界系有向矩形。
      · margin_m: 判定外扩余量，单位 m，可为 0。
    输出:
      · 相交（含仅相切在 margin 内）返回 True，否则返回 False。
    失败行为:
      · 矩形数据形状非法时由 NumPy 报错。
    """
    if not first.z_overlaps(second):
        return False
    axes = []
    for rect in (first, second):
        yaw = float(rect.yaw_rad)
        axes.extend((
            np.array([np.cos(yaw), np.sin(yaw)]),
            np.array([-np.sin(yaw), np.cos(yaw)]),
        ))
    delta = np.asarray(second.center_world_m, dtype=np.float64) - np.asarray(
        first.center_world_m, dtype=np.float64
    )
    for axis in axes:
        first_projection = first.corners() @ axis
        second_projection = second.corners() @ axis
        if (first_projection.max() + margin_m < second_projection.min()
                or second_projection.max() + margin_m < first_projection.min()):
            return False
    return True


def _footprint_supported(rect: Rect2D, tree: cKDTree, tolerance_m: float) -> bool:
    """判断矩形内部采样点是否都落在支撑点覆盖内。

    算法与依据:
      · 在矩形自身坐标里按约 ``tolerance_m`` 的步长铺满网格点，变换到世界系后用 K-D 树
        查最近支撑点；全部点距离不超过 ``tolerance_m`` 即视为被支撑区覆盖。
      · 步长下限 0.05 m，保证小矩形也有足够采样点，不出现只测中心点的假通过。
    输入:
      · rect: 世界系足迹矩形，通常是一条接地 link。
      · tree: 支撑点的 K-D 树。
      · tolerance_m: 允许的最近支撑点距离，单位 m。
    输出:
      · 全部网格点被覆盖返回 True，否则返回 False。
    失败行为:
      · 矩形半长非正或支撑树为空时由 NumPy／SciPy 报错。
    """
    half = np.asarray(rect.half_extents_m, dtype=np.float64)
    steps = np.maximum(2, np.ceil(half / max(float(tolerance_m), 0.05)).astype(int))
    local_x = np.linspace(-half[0], half[0], steps[0] * 2 + 1)
    local_y = np.linspace(-half[1], half[1], steps[1] * 2 + 1)
    grid_x, grid_y = np.meshgrid(local_x, local_y, indexing="ij")
    local = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    yaw = float(rect.yaw_rad)
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    points = local @ rotation.T + np.asarray(rect.center_world_m, dtype=np.float64)
    distances, _ = tree.query(points)
    return bool(np.all(distances <= tolerance_m))


def _rect_transforms(tolerance_m: float):
    """构造局部有向矩形到世界有向矩形的变换器。

    输入:
      · tolerance_m: 预留的支撑容差参数，仅用于保持调用签名一致。
    输出:
      · 返回可调用的 ``transform`` 变换器。
    失败行为:
      · 无显式失败行为，参数不被本函数使用。
    """
    def transform(footprints: Sequence[FootprintRect2D], xy: np.ndarray, yaw: float):
        """把一组局部足迹变换成世界矩形。

        输入:
          · footprints: 角色局部系足迹矩形序列。
          · xy: 角色根世界平面位置，单位 m。
          · yaw: 角色根世界偏航，单位 rad。
        输出:
          · 返回与输入等长的世界系 ``Rect2D`` 元组。
        失败行为:
          · 足迹元素缺少变换方法时抛 AttributeError。
        """
        return tuple(item.to_world(xy, yaw) for item in footprints)
    return transform


class _ObstacleIndex:
    """把障碍矩形按均匀网格分桶，避免每个足迹与全部障碍逐一比较。"""

    def __init__(self, obstacles: Sequence[Rect2D], cell_m: float = 1.0):
        """按世界平面均分网格建立障碍索引。

        输入:
          · obstacles: 世界系障碍矩形序列。
          · cell_m: 网格边长，单位 m。
        输出:
          · 无返回值，实例持有网格字典与障碍序列。
        失败行为:
          · 网格边长非正时抛 ValueError。
        """
        if cell_m <= 0:
            raise ValueError("障碍网格边长必须为正")
        self._cell = float(cell_m)
        self._obstacles = tuple(obstacles)
        self._cells: dict[tuple[int, int], list[Rect2D]] = {}
        for obstacle in self._obstacles:
            for key in self._keys(obstacle, 0.0):
                self._cells.setdefault(key, []).append(obstacle)

    def _keys(self, rect: Rect2D, margin_m: float):
        """列出矩形世界包围盒覆盖的网格键。

        输入:
          · rect: 世界系有向矩形。
          · margin_m: 包围盒外扩余量，单位 m，保证近邻不被漏查。
        输出:
          · 返回 ``(cell_x, cell_y)`` 整数键列表。
        失败行为:
          · 矩形数据非法时由 NumPy 报错。
        """
        corners = rect.corners()
        low = corners.min(axis=0) - float(margin_m)
        high = corners.max(axis=0) + float(margin_m)
        first = np.floor(low / self._cell).astype(int)
        last = np.floor(high / self._cell).astype(int)
        return [
            (int(x), int(y))
            for x in range(first[0], last[0] + 1)
            for y in range(first[1], last[1] + 1)
        ]

    def __len__(self) -> int:
        """返回障碍矩形条数。

        输入:
          · 无外部输入。
        输出:
          · 返回索引里保存的障碍矩形数量。
        失败行为:
          · 无显式失败行为。
        """
        return len(self._obstacles)

    def overlaps_any(self, rects: Sequence[Rect2D], margin_m: float) -> bool:
        """判断给定足迹集合中是否有任一矩形与附近障碍相交。

        输入:
          · rects: 待检查的世界系足迹矩形。
          · margin_m: 相交判定外扩余量，单位 m。
        输出:
          · 有相交返回 True，否则返回 False。
        失败行为:
          · 矩形数据非法时由 ``_rects_intersect`` 抛异常。
        """
        for rect in rects:
            for key in self._keys(rect, margin_m):
                for obstacle in self._cells.get(key, ()):
                    if _rects_intersect(rect, obstacle, margin_m):
                        return True
        return False


def _footprints_supported(rects: Sequence[Rect2D], tree: cKDTree, tolerance_m: float) -> bool:
    """判断所有接地足迹是否落在支撑点覆盖内。

    输入:
      · rects: 需要被支撑覆盖的世界系足迹矩形序列。
      · tree: 支撑点的 K-D 树。
      · tolerance_m: 允许的最近支撑点距离，单位 m。
    输出:
      · 全部矩形都被覆盖返回 True；空序列视为 True。
    失败行为:
      · 单个矩形数据非法时由 ``_footprint_supported`` 抛错。
    """
    return all(_footprint_supported(rect, tree, tolerance_m) for rect in rects)


def sample_constrained_room_layout(
    object_support_xy,
    robot_support_xy,
    obstacles: Sequence[Rect2D],
    object_footprints: Sequence[FootprintRect2D],
    robot_footprints: Sequence[FootprintRect2D],
    object_source_xy,
    robot_source_xy,
    min_source_distance_m: float,
    min_pair_distance_m: float,
    rng: np.random.Generator,
    object_attempts: int = 64,
    robot_attempts_per_object: int = 32,
    support_tolerance_m: float = 0.15,
    obstacle_margin_m: float = 0.05,
    pair_margin_m: float = 0.05,
    object_ground_footprints: Sequence[FootprintRect2D] | None = None,
    robot_ground_footprints: Sequence[FootprintRect2D] | None = None,
) -> LayoutSample:
    """联合采样资产与机器人平面位姿，避开障碍与彼此足迹。

    算法与依据:
      · 支撑点来自地图腐蚀；这里用 K-D 树检查每个接地足迹内部采样点仍被支撑覆盖。
      · 每个角色可给多块带局部中心偏置和高度区间的矩形；统一按根位姿偏航做刚体变换。
      · 障碍同样可给多块带高度区间矩形。仅高度区间相交的矩形对参与分离轴排斥。
      · 整体矩形只用于资产与机器人互避和房间边界感知，不替代按 link 的准确足迹。
    输入:
      · object_support_xy / robot_support_xy: (N,2) 世界支撑点，单位 m。
      · obstacles: 世界系障碍矩形，可带高度区间。
      · object_footprints / robot_footprints: 角色局部系带偏置足迹矩形集合。
      · object_ground_footprints / robot_ground_footprints: 仅用于支撑判断的接地足迹；None 时用全部足迹。
      · 其余参数与旧版相同。
    输出:
      · LayoutSample，stats 含尝试和排除计数。
    失败行为:
      · 候选为空或预算耗尽时抛 ValueError，不回退源位姿。
    """
    object_points = np.asarray(object_support_xy, dtype=np.float64).reshape(-1, 2)
    robot_points = np.asarray(robot_support_xy, dtype=np.float64).reshape(-1, 2)
    object_source = np.asarray(object_source_xy, dtype=np.float64).reshape(2)
    robot_source = np.asarray(robot_source_xy, dtype=np.float64).reshape(2)
    if object_points.size == 0 or robot_points.size == 0:
        raise ValueError("二维布局需要非空且有限的支撑点")
    if not object_footprints or not robot_footprints:
        raise ValueError("二维布局需要非空足迹集合")
    object_ground = tuple(object_ground_footprints or object_footprints)
    robot_ground = tuple(robot_ground_footprints or robot_footprints)

    obstacle_index = _ObstacleIndex(obstacles)
    object_tree = cKDTree(object_points)
    robot_tree = cKDTree(robot_points)
    object_indices = rng.permutation(object_points.shape[0])
    stats = {
        "object_support_count": int(object_points.shape[0]),
        "robot_support_count": int(robot_points.shape[0]),
        "obstacle_count": int(len(obstacle_index)),
        "object_footprint_rect_count": int(len(object_footprints)),
        "robot_footprint_rect_count": int(len(robot_footprints)),
        "object_attempts": 0,
        "object_rejected_source": 0,
        "object_rejected_support": 0,
        "object_rejected_obstacle": 0,
        "robot_attempts": 0,
        "robot_rejected_source": 0,
        "robot_rejected_pair": 0,
        "robot_rejected_support": 0,
        "robot_rejected_obstacle": 0,
        "robot_rejected_object": 0,
        "robot_budget_exhausted_for_object": 0,
    }

    for object_index in object_indices[:int(object_attempts)]:
        stats["object_attempts"] += 1
        object_xy = object_points[int(object_index)]
        if np.linalg.norm(object_xy - object_source) < min_source_distance_m:
            stats["object_rejected_source"] += 1
            continue
        object_yaw = float(rng.uniform(-np.pi, np.pi))
        object_rects = tuple(item.to_world(object_xy, object_yaw) for item in object_footprints)
        object_ground_rects = tuple(item.to_world(object_xy, object_yaw) for item in object_ground)
        if not _footprints_supported(object_ground_rects, object_tree, support_tolerance_m):
            stats["object_rejected_support"] += 1
            continue
        if obstacle_index.overlaps_any(object_rects, obstacle_margin_m):
            stats["object_rejected_obstacle"] += 1
            continue

        robot_indices = rng.permutation(robot_points.shape[0])
        for robot_index in robot_indices[:int(robot_attempts_per_object)]:
            stats["robot_attempts"] += 1
            robot_xy = robot_points[int(robot_index)]
            if np.linalg.norm(robot_xy - robot_source) < min_source_distance_m:
                stats["robot_rejected_source"] += 1
                continue
            if np.linalg.norm(robot_xy - object_xy) < min_pair_distance_m:
                stats["robot_rejected_pair"] += 1
                continue
            robot_yaw = float(rng.uniform(-np.pi, np.pi))
            robot_rects = tuple(item.to_world(robot_xy, robot_yaw) for item in robot_footprints)
            robot_ground_rects = tuple(item.to_world(robot_xy, robot_yaw) for item in robot_ground)
            if not _footprints_supported(robot_ground_rects, robot_tree, support_tolerance_m):
                stats["robot_rejected_support"] += 1
                continue
            if obstacle_index.overlaps_any(robot_rects, obstacle_margin_m):
                stats["robot_rejected_obstacle"] += 1
                continue
            if any(_rects_intersect(first, second, pair_margin_m)
                   for first in object_rects for second in robot_rects):
                stats["robot_rejected_object"] += 1
                continue
            return LayoutSample(
                object_xy_world_m=np.asarray(object_xy, dtype=np.float64).copy(),
                object_yaw_rad=object_yaw,
                robot_xy_world_m=np.asarray(robot_xy, dtype=np.float64).copy(),
                robot_yaw_rad=robot_yaw,
                stats={**stats, "succeeded": True},
            )
        stats["robot_budget_exhausted_for_object"] += 1

    stats["succeeded"] = False
    raise ValueError(f"二维布局预算耗尽，没有找到满足约束的位姿: {stats}")
