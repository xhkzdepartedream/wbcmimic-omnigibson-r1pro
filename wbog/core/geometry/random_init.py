"""通用连续随机初态采样：任意 AABB 顶面落点与底盘净空约束的纯几何采样层。

本模块只依赖标准库、NumPy 与 scipy（四元数→旋转矩阵统一走 ``rigid_transforms``），
与 ``planar_clearance`` / ``rigid_transforms`` 同属纯数学层，
不感知仿真器、机器人型号或任务对象。调用方把场景实测几何（AABB 顶面、二维障碍矩形、
底盘参考位姿）转成下列 frozen dataclass 传入，得到的候选可直接喂给落定引擎与执行栈。

采样语义（连续参数化，不是枚举策略）:
  · 物体落点 = 任一 AABB 顶面内按「可用面积」加权的拒绝采样，带 ``keep_out_boxes``
    避碰、相对参考点的最小/最大位移约束与可选 ``yaw`` 连续区间；
  · 底盘增量 = ``(dx, dy, dyaw_deg)`` 连续区间内采样，用底盘圆盘对全部
    ``PlanarObstacle2D`` 的净空判定，并可校验平面可达半径与朝向偏差；
  · 样本之间按最小向量间距去重；采样不足显式抛 ``RuntimeError``，绝不静默降级。
随机性只由显式传入的 ``rng`` 决定，同一 ``rng`` 种子可逐位复现。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from wbog.core.geometry.planar_clearance import (
    PlanarObstacle2D,
    compute_planar_obstacle_clearance,
)
from wbog.core.geometry.rigid_transforms import (
    perturbed_base_pose,
    quaternion_wxyz_to_matrix,
    quaternion_xyzw_to_wxyz,
    rotation_z,
)

#: 初始化报告允许的失败阶段；``None`` 表示整体通过或未执行到该阶段。
FAILURE_STAGES: tuple[str | None, ...] = (
    None,
    "planning",
    "apply_updates",
    "before_settling",
    "settling",
    "after_settling",
)

#: 视为两样本重合的默认阈值，配合 ``min_spacing_m`` 使用。
DEFAULT_MIN_SPACING_M = 0.03

_EPS = 1e-9


def _as_vec(value: Any, size: int, name: str) -> np.ndarray:
    """把输入转为形状 (size,) 的有限 float64 向量。"""
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.shape != (size,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} 必须是 {size} 维有限向量")
    return arr


def _as_range(value: Sequence[float], name: str) -> tuple[float, float]:
    """把输入转为有限且升序的 (low, high) 闭区间。"""
    lo, hi = (float(item) for item in _as_vec(value, 2, name))
    if hi < lo:
        raise ValueError(f"{name} 的上界不能小于下界")
    return lo, hi


def _as_half_extent(half_xy: Sequence[float]) -> tuple[np.ndarray, float]:
    """拆出二维半宽与可选竖直半高；二维输入时竖直半高取 0。"""
    arr = np.asarray(half_xy, dtype=np.float64).reshape(-1)
    if arr.shape not in ((2,), (3,)) or not np.isfinite(arr).all() or np.any(arr < 0.0):
        raise ValueError("half_xy 必须是 2 或 3 维非负有限向量")
    return arr[:2].copy(), float(arr[2]) if arr.shape == (3,) else 0.0


def _as_boxes(value: Any) -> list[tuple[np.ndarray, np.ndarray]]:
    """把 ``keep_out_boxes`` 归一成 ``[(min_xy, max_xy), ...]`` 列表。

    接受单个 ``(min_xy, max_xy)`` 二元组，也接受任意长度的这种二元组序列；
    空输入返回空列表。
    """
    if value is None:
        return []
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        return []
    if arr.shape == (2, 2):
        arr = arr.reshape(1, 2, 2)
    if arr.ndim != 3 or arr.shape[1:] != (2, 2) or not np.isfinite(arr).all():
        raise ValueError("keep_out_boxes 必须是 (min_xy, max_xy) 二元组的序列")
    boxes: list[tuple[np.ndarray, np.ndarray]] = []
    for low, high in arr:
        if np.any(high < low):
            raise ValueError("keep_out_boxes 的 max_xy 不能小于 min_xy")
        boxes.append((low.copy(), high.copy()))
    return boxes


@dataclass(frozen=True)
class SurfaceRegion:
    """任意世界系 AABB 的顶面：``min_xy``/``max_xy`` 为角点，``rest_z`` 为顶面高度。

    ``margin_m`` 是落点距顶面边缘的最小安全余量，用于排除极贴边的落点。
    """

    name: str
    min_xy: tuple[float, float]
    max_xy: tuple[float, float]
    rest_z: float
    margin_m: float = 0.04

    def usable_bounds(self, half_xy: Sequence[float] | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        """返回扣掉边缘余量与物体半宽后的可落点区间；区间退化时返回 ``None``。

        输入: half_xy 为物体二维半宽，``None`` 表示只扣 ``margin_m``。
        输出: ``(low_xy, high_xy)``；任一轴无正长度时为 ``None``。
        """
        low = _as_vec(self.min_xy, 2, "min_xy")
        high = _as_vec(self.max_xy, 2, "max_xy")
        if np.any(high < low):
            raise ValueError(f"顶面 {self.name} 的 max_xy 不能小于 min_xy")
        inset = max(0.0, float(self.margin_m))
        if half_xy is not None:
            inset = inset + _as_half_extent(half_xy)[0]
        usable_low = low + inset
        usable_high = high - inset
        if np.any(usable_high - usable_low <= _EPS):
            return None
        return usable_low, usable_high

    def usable_area(self, half_xy: Sequence[float] | None = None) -> float:
        """返回可落点区间的面积（平方米），不可用时为 ``0.0``。"""
        bounds = self.usable_bounds(half_xy)
        if bounds is None:
            return 0.0
        return float(np.prod(bounds[1] - bounds[0]))


@dataclass(frozen=True)
class ObjectSamplingSpec:
    """单个物体的落点采样规格。

    ``surfaces`` 为候选支撑顶面；``half_xy`` 为物体二维半宽（可带第三位竖直半高，用于
    由顶面高度反推质心高度）；``yaw_range_deg`` 为连续偏航区间；``keep_out_boxes`` 为
    必须避开的相邻物体/台阶二维 AABB；``reference_xy`` 配合 ``min_shift_m`` /
    ``max_shift_m`` 限定相对源起点的位移带；``required_supports`` 供落定引擎校验支撑面。
    """

    name: str
    surfaces: tuple[SurfaceRegion, ...]
    half_xy: tuple[float, float]
    yaw_range_deg: tuple[float, float] = (0.0, 0.0)
    keep_out_boxes: tuple[Any, ...] = ()
    reference_xy: tuple[float, float] | None = None
    min_shift_m: float = 0.0
    max_shift_m: float | None = None
    required_supports: tuple[str, ...] = ()

    def surface_names(self) -> tuple[str, ...]:
        """返回全部候选顶面名称，便于产物审计。"""
        return tuple(item.name for item in self.surfaces)


@dataclass(frozen=True)
class BaseSamplingSpec:
    """底盘初态采样规格：绕参考位姿连续采样 ``(dx, dy, dyaw_deg)``。

    ``obstacles_2d`` 由调用方在采样时单独传入；这里只固化区间、底盘圆盘半径、
    额外安全余量与可选的平面可达域（``focus_xy`` 加半径带、朝向偏差上限）。
    """

    reference_pose: Any
    dx_range: tuple[float, float] = (-0.06, 0.06)
    dy_range: tuple[float, float] = (-0.06, 0.06)
    dyaw_deg_range: tuple[float, float] = (-5.0, 5.0)
    base_radius_m: float = 0.40
    clearance_m: float = 0.03
    focus_xy: tuple[float, float] | None = None
    reach_min_m: float | None = None
    reach_max_m: float | None = None
    face_tol_deg: float | None = None

    def min_clearance_m(self) -> float:
        """返回底盘圆盘表面到障碍必须保有的最小净空。"""
        return float(self.base_radius_m) + max(0.0, float(self.clearance_m))


@dataclass(frozen=True)
class RandomInitProposal:
    """一条连续随机初态候选，字段与既有扰动套件 schema 对齐并保留扩展位。"""

    tag: str
    pick_xy: tuple[float, float]
    pick_z: float
    pick_yaw_deg: float
    pick_surface: str | None
    place_delta_m: tuple[float, float, float]
    place_surface: str | None
    base_delta_xy_yaw: tuple[float, float, float]
    required_supports: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        """返回可直接 JSON 序列化的样本摘要。"""
        return {
            "tag": self.tag,
            "pick_xy": [float(self.pick_xy[0]), float(self.pick_xy[1])],
            "pick_z": float(self.pick_z),
            "pick_yaw_deg": float(self.pick_yaw_deg),
            "pick_surface": self.pick_surface,
            "place_delta_m": [float(item) for item in self.place_delta_m],
            "place_surface": self.place_surface,
            "base_delta_xy_yaw": [float(item) for item in self.base_delta_xy_yaw],
            "required_supports": list(self.required_supports),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class InitializationReport:
    """统一初始化报告：``passed`` 与 ``failure_stage`` 必须自洽，违反即报错。"""

    passed: bool
    failure_stage: str | None = None
    checks: Mapping[str, Any] = field(default_factory=dict)
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """校验阶段取值与通过/失败的一致性，防止归因信息自相矛盾。"""
        if self.failure_stage not in FAILURE_STAGES:
            raise ValueError(f"failure_stage 只能是 {FAILURE_STAGES}，实际 {self.failure_stage!r}")
        if bool(self.passed) and self.failure_stage is not None:
            raise ValueError("passed=True 时 failure_stage 必须为 None")
        if not bool(self.passed) and self.failure_stage is None:
            raise ValueError("passed=False 时必须给出 failure_stage")

    def as_dict(self) -> dict[str, Any]:
        """按 ``passed/failure_stage/checks/details`` 平铺成字典。"""
        return {
            "passed": bool(self.passed),
            "failure_stage": self.failure_stage,
            "checks": dict(self.checks),
            "details": dict(self.details),
        }


def _overlaps_box(center_xy: np.ndarray, half_xy: np.ndarray,
                  box: tuple[np.ndarray, np.ndarray]) -> bool:
    """判断以 ``center_xy`` 为中心、``half_xy`` 为半宽的 AABB 是否与 box 相交。"""
    low, high = box
    return bool(np.all(center_xy + half_xy > low) and np.all(center_xy - half_xy < high))


def sample_weighted_region_xy(
    rng: np.random.Generator,
    regions: Sequence[SurfaceRegion],
    *,
    half_xy: Sequence[float] | None = None,
    accept: Callable[[np.ndarray, SurfaceRegion], bool] | None = None,
    max_attempts: int = 500,
) -> tuple[np.ndarray, SurfaceRegion] | None:
    """在多个顶面间按可用面积加权做拒绝采样，返回合法落点与所属顶面。

    算法与依据:
      · 每个顶面扣掉 ``margin_m`` 与物体二维半宽后的面积作权重，等价于在合并的可用面积上均匀取点，
        避免小台面被与大台面同概率抽中；
      · 抽中顶面后在区间内均匀取 ``xy``，``accept`` 判否的样本丢弃重抽，因此把「障碍物/台阶边/
        走廊可达」等任一额外约束都留给调用方，本函数只负责面积加权与拒绝循环。
    输入: rng: 显式随机数发生器；regions: 候选顶面；half_xy: 物体二维半宽（``None`` 表示只扣边缘余量）；
        accept: 额外的合法性判定；``None`` 表示区间内任何点都合法；max_attempts: 最大拒绝次数。
    输出: ``(xy, region)``；没有任何可用顶面或尝试耗尽时返回 ``None``。
    失败行为: ``max_attempts`` 非正时抛 ``ValueError``。
    """
    if int(max_attempts) <= 0:
        raise ValueError("max_attempts 必须为正整数")
    usable: list[tuple[SurfaceRegion, np.ndarray, np.ndarray, float]] = []
    for region in regions:
        bounds = region.usable_bounds(half_xy)
        if bounds is None:
            continue
        area = float(np.prod(bounds[1] - bounds[0]))
        if area > _EPS:
            usable.append((region, bounds[0], bounds[1], area))
    if not usable:
        return None
    weights = np.array([item[3] for item in usable], dtype=np.float64)
    weights = weights / float(weights.sum())
    for _ in range(int(max_attempts)):
        region, low, high, _area = usable[int(rng.choice(len(usable), p=weights))]
        xy = rng.uniform(low, high)
        if accept is None or accept(xy, region):
            return xy, region
    return None


def sample_surface_pose(
    rng: np.random.Generator,
    spec: ObjectSamplingSpec,
    *,
    max_attempts: int = 500,
) -> tuple[np.ndarray, float, float, str]:
    """在候选 AABB 顶面内按可用面积加权采样一个合法落点。

    算法与依据:
      · 每个顶面扣掉 ``margin_m`` 与物体二维半宽后的面积作为权重，等价于「先在合并的可用
        面积上均匀取点」，避免小台面被与大台面同概率抽中；
      · 抽中顶面后在区间内均匀取 ``xy``，命中 ``keep_out_boxes`` 的样本丢弃重抽；
      · ``min_shift_m`` / ``max_shift_m`` 相对 ``reference_xy`` 限制位移带，保证扰动幅度可控。
    输入:
      · rng: 显式随机数发生器，种子决定全部结果。
      · spec: 物体落点采样规格。
      · max_attempts: 单次采样最大拒绝次数。
    输出: ``(xy, rest_z, yaw_deg, surface_name)``，``rest_z`` 为该顶面高度。
    失败行为: 无可用顶面或超过 ``max_attempts`` 仍无合法点时抛 ``RuntimeError``。
    """
    if int(max_attempts) <= 0:
        raise ValueError("max_attempts 必须为正整数")
    half_xy, _half_z = _as_half_extent(spec.half_xy)
    yaw_low, yaw_high = _as_range(spec.yaw_range_deg, "yaw_range_deg")
    boxes = _as_boxes(spec.keep_out_boxes)
    reference = None if spec.reference_xy is None else _as_vec(spec.reference_xy, 2, "reference_xy")
    min_shift = max(0.0, float(spec.min_shift_m))
    max_shift = None if spec.max_shift_m is None else max(min_shift, float(spec.max_shift_m))

    def accept(xy: np.ndarray, _region: SurfaceRegion) -> bool:
        if any(_overlaps_box(xy, half_xy, box) for box in boxes):
            return False
        if reference is None:
            return True
        shift = float(np.linalg.norm(xy - reference))
        if shift < min_shift - _EPS:
            return False
        return max_shift is None or shift <= max_shift + _EPS

    picked = sample_weighted_region_xy(
        rng, spec.surfaces, half_xy=half_xy, accept=accept, max_attempts=max_attempts)
    if picked is None:
        if not any(region.usable_bounds(half_xy) is not None for region in spec.surfaces):
            raise RuntimeError(f"物体 {spec.name} 没有任何可用顶面（面积或余量不足）")
        raise RuntimeError(
            f"物体 {spec.name} 在 {max_attempts} 次尝试内未采到合法落点（检查 keep_out_boxes 与位移带）")
    xy, region = picked
    yaw = float(rng.uniform(yaw_low, yaw_high))
    return xy, float(region.rest_z), yaw, region.name


def sample_base_delta(
    rng: np.random.Generator,
    spec: BaseSamplingSpec,
    obstacles_2d: Sequence[PlanarObstacle2D] = (),
    *,
    max_attempts: int = 500,
) -> np.ndarray:
    """在连续区间内采样底盘 ``(dx, dy, dyaw_deg)`` 并校验净空与可达域。

    算法与依据:
      · ``dx``/``dy``/``dyaw`` 各自在闭区间内均匀取，位姿由
        ``perturbed_base_pose(reference_pose, delta)`` 得到（世界系平移 + 绕世界 z 偏航）；
      · 底盘按等效圆盘处理，要求对每个 ``PlanarObstacle2D`` 的有向净空
        ``>= base_radius_m + clearance_m``，与速度 QP 里的 ``clearance`` 口径一致；
      · 可选 ``focus_xy`` 用平面距离带 ``[reach_min_m, reach_max_m]`` 与朝向偏差
        ``|dyaw| <= face_tol_deg`` 拦截机械臂够不到的底盘位姿。
    输入:
      · rng: 显式随机数发生器。
      · spec: 底盘采样规格。
      · obstacles_2d: 世界系二维矩形障碍列表（可为空）。
      · max_attempts: 最大拒绝次数。
    输出: 形状 (3,) 的 ``(dx, dy, dyaw_deg)``。
    失败行为: 超过 ``max_attempts`` 仍无合法解时抛 ``RuntimeError``。
    """
    if int(max_attempts) <= 0:
        raise ValueError("max_attempts 必须为正整数")
    pose = np.asarray(spec.reference_pose, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("reference_pose 必须是有限 4x4 位姿")
    dx_low, dx_high = _as_range(spec.dx_range, "dx_range")
    dy_low, dy_high = _as_range(spec.dy_range, "dy_range")
    dyaw_low, dyaw_high = _as_range(spec.dyaw_deg_range, "dyaw_deg_range")
    obstacles = list(obstacles_2d)
    min_clearance = spec.min_clearance_m()
    focus = None if spec.focus_xy is None else _as_vec(spec.focus_xy, 2, "focus_xy")
    reach_min = spec.reach_min_m
    reach_max = spec.reach_max_m
    face_tol = spec.face_tol_deg

    for _ in range(int(max_attempts)):
        delta = np.array([rng.uniform(dx_low, dx_high),
                          rng.uniform(dy_low, dy_high),
                          rng.uniform(dyaw_low, dyaw_high)], dtype=np.float64)
        sampled = perturbed_base_pose(pose, delta)
        xy = sampled[:2, 3]
        blocked = False
        for obstacle in obstacles:
            distance, _normal = compute_planar_obstacle_clearance(xy, obstacle)
            if distance < min_clearance - _EPS:
                blocked = True
                break
        if blocked:
            continue
        if focus is not None and (reach_min is not None or reach_max is not None):
            reach = float(np.linalg.norm(xy - focus))
            if reach_min is not None and reach < float(reach_min) - _EPS:
                continue
            if reach_max is not None and reach > float(reach_max) + _EPS:
                continue
        if face_tol is not None and abs(float(delta[2])) > float(face_tol) + _EPS:
            continue
        return delta
    raise RuntimeError(
        f"底盘在 {max_attempts} 次尝试内未采到合法位姿（净空 {min_clearance:.3f} m，障碍 {len(obstacles)} 个）")


def sample_random_init_suite(
    rng: np.random.Generator,
    *,
    count: int,
    pick_spec: ObjectSamplingSpec | None = None,
    place_spec: ObjectSamplingSpec | None = None,
    place_reference_xy: Sequence[float] | None = None,
    base_spec: BaseSamplingSpec | None = None,
    obstacles_2d: Sequence[PlanarObstacle2D] = (),
    min_spacing_m: float = DEFAULT_MIN_SPACING_M,
    tag_prefix: str = "rand",
    max_attempts_per_sample: int = 500,
) -> list[RandomInitProposal]:
    """一次生成 ``count`` 条连续随机初态候选，并按最小向量间距去重。

    算法与依据:
      · 每条样本依次采「物体起点（含 yaw）→ 托盘内落点增量 → 底盘增量」；
      · ``place_delta_m`` 定义为落点相对 ``place_reference_xy`` 的二维位移
        （与既有扰动套件「相对源终态位移」口径一致，z 分量恒 0）；
      · 与已接受样本的起点平面距离小于 ``min_spacing_m`` 时重抽，避免样本挤在同一点；
      · 起点 ``z`` 由顶面高度加物体竖直半高得到，保证质心落在支撑面上。
    输入:
      · rng: 显式随机数发生器，同种子逐位复现。
      · count: 目标样本数（>=1）。
      · pick_spec / place_spec / base_spec: 三类采样规格，缺省表示该维度不随机。
      · place_reference_xy: 落点位移的参考原点；给 ``place_spec`` 时必填。
      · obstacles_2d: 底盘避障用二维障碍列表。
      · min_spacing_m: 样本间最小平面间距。
      · tag_prefix: 样本标签前缀，编号从 0 起补零两位。
      · max_attempts_per_sample: 单条样本的最大重试次数。
    输出: 长度为 ``count`` 的 ``RandomInitProposal`` 列表，顺序即采样顺序。
    失败行为: 采不足 ``count`` 条时抛 ``RuntimeError``（不静默降级为少于目标数）。
    """
    total = int(count)
    if total <= 0:
        raise ValueError("count 必须为正整数")
    if place_spec is not None and place_reference_xy is None:
        raise ValueError("给定 place_spec 时必须提供 place_reference_xy")
    place_reference = (None if place_reference_xy is None
                       else _as_vec(place_reference_xy, 2, "place_reference_xy"))
    spacing = max(0.0, float(min_spacing_m))
    attempts = int(max_attempts_per_sample)
    if attempts <= 0:
        raise ValueError("max_attempts_per_sample 必须为正整数")

    half_z = 0.0 if pick_spec is None else _as_half_extent(pick_spec.half_xy)[1]
    proposals: list[RandomInitProposal] = []
    used_xy: list[np.ndarray] = []
    for index in range(total):
        accepted = False
        for _ in range(attempts):
            if pick_spec is None:
                pick_xy = np.zeros(2, dtype=np.float64)
                rest_z, yaw, surface = 0.0, 0.0, None
            else:
                pick_xy, rest_z, yaw, surface = sample_surface_pose(rng, pick_spec)
            if any(float(np.linalg.norm(pick_xy - other)) < spacing for other in used_xy):
                continue
            if place_spec is None:
                delta_place = np.zeros(3, dtype=np.float64)
                place_surface = None
            else:
                place_xy, _place_z, _place_yaw, place_surface = sample_surface_pose(rng, place_spec)
                delta_place = np.array([place_xy[0] - place_reference[0],
                                        place_xy[1] - place_reference[1], 0.0])
            if base_spec is None:
                delta_base = np.zeros(3, dtype=np.float64)
            else:
                delta_base = sample_base_delta(rng, base_spec, obstacles_2d)
            metadata: dict[str, Any] = {
                "pick_spec": None if pick_spec is None else pick_spec.name,
                "place_spec": None if place_spec is None else place_spec.name,
                "pick_half_xy": ([] if pick_spec is None else [float(v) for v in pick_spec.half_xy]),
                "sample_index": index,
            }
            if pick_spec is not None:
                metadata["pick_rest_z"] = float(rest_z)
            if place_spec is not None:
                metadata["place_xy"] = [float(place_xy[0]), float(place_xy[1])]
            proposals.append(RandomInitProposal(
                tag=f"{tag_prefix}_{index:02d}",
                pick_xy=(float(pick_xy[0]), float(pick_xy[1])),
                pick_z=float(rest_z + half_z),
                pick_yaw_deg=float(yaw),
                pick_surface=surface,
                place_delta_m=(float(delta_place[0]), float(delta_place[1]), float(delta_place[2])),
                place_surface=place_surface,
                base_delta_xy_yaw=(float(delta_base[0]), float(delta_base[1]), float(delta_base[2])),
                required_supports=tuple(() if pick_spec is None else pick_spec.required_supports),
                metadata=metadata,
            ))
            used_xy.append(pick_xy)
            accepted = True
            break
        if not accepted:
            raise RuntimeError(
                f"仅采到 {len(proposals)}/{total} 条候选（最小间距 {spacing:.3f} m，"
                f"单条预算 {attempts} 次）；请放宽采样区间或减小 min_spacing_m")
    return proposals


def rotated_yaw_quaternion_xyzw(yaw_deg: float, base_xyzw: Sequence[float]) -> np.ndarray:
    """把物体原有朝向绕世界 +Z 叠乘一个偏航，返回 xyzw 四元数。

    算法与依据: 物体朝向 ``R_base`` 左乘世界系偏航 ``R_z(yaw)``，即
    ``R = R_z(yaw) @ R_base``；四元数按 ``q = q_z(yaw) * q_base`` 逐分量相乘即可。
    输入: base_xyzw 为 OmniGibson 次序 ``(x, y, z, w)`` 的单位四元数。
    输出: 归一化后的 ``(x, y, z, w)`` 四元数。
    失败行为: 零范数输入抛 ``ValueError``。
    """
    base = _as_vec(base_xyzw, 4, "base_xyzw")
    norm = float(np.linalg.norm(base))
    if norm <= _EPS:
        raise ValueError("base_xyzw 不能是零四元数")
    base = base / norm
    axis = rotation_z(float(yaw_deg))
    # 由旋转矩阵的迹与轴角反解等价于 q_z(yaw) * q_base；直接构造 q_z 更省事：
    angle = np.deg2rad(float(yaw_deg))
    q_z = np.array([0.0, 0.0, np.sin(angle / 2.0), np.cos(angle / 2.0)])
    x1, y1, z1, w1 = q_z
    x2, y2, z2, w2 = base
    composed = np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])
    # 自检：叠乘后的旋转矩阵必须与 R_z(yaw) @ R_base 一致，防止四元数次序写错。
    expected = axis @ _rotation_from_xyzw(base)
    actual = _rotation_from_xyzw(composed)
    if not np.allclose(actual, expected, atol=1e-9):
        raise ValueError("偏航叠乘自检失败：四元数次序与旋转矩阵不一致")
    return composed / float(np.linalg.norm(composed))


def _rotation_from_xyzw(quat_xyzw: Sequence[float]) -> np.ndarray:
    """由 xyzw 单位四元数构造 3x3 旋转矩阵（复用 rigid_transforms 的四元数映射）。"""
    return quaternion_wxyz_to_matrix(quaternion_xyzw_to_wxyz(quat_xyzw))
