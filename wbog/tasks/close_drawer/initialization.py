"""关抽屉任务的初态改动计划与合法性校验。

本模块承接旧 ``initial_geometry.move_cabinet`` 的四类拒绝语义：新增外部重叠在稳定前
拒绝，Inside 关系丢失、根漂移与机构关节变化在稳定后拒绝。在旧 ``identity`` 与
``explicit_object_translation`` 之外，它实现把柜体、柜内成员与机器人一起换初态的两种策略：
``explicit_task_poses`` 读取显式平面偏移，``random_task_poses`` 按显式种子从区间独立采样。
成员位姿用同一个刚体变换 ``D = O' @ inv(O)`` 搬移，成员相对柜体保持原状。

它只产生计划与检查结果，不写场景、不推进仿真；执行顺序由通用层
``sim/initial_state_updates.py`` 负责。初始化参数中的容差、稳定步数与偏移全部来自任务
清单或请求，本模块不写死数值、不读 YAML，也不导入 OmniGibson、torch 或 ``wbog.sim``。
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from wbog.contracts.scene_entities import (
    EntityPoseUpdate,
    EntityRef,
    FrameRef,
    SceneAccess,
    SceneBindingError,
    SceneEnumerationScope,
    TaskBindings,
)
from wbog.contracts.task_hooks import (
    INITIALIZATION_STRATEGIES,
    InitializationBaseline,
    InitializationCheck,
    InitializationPlan,
    InitializationRequest,
    UnsupportedInitializationStrategy,
)
from wbog.contracts.task_configuration import TaskManifestView
from wbog.geometry.floor_candidate_sampling import (
    FloorSamplingError,
    sample_room_task_poses,
)
from wbog.geometry.room_layout_sampling import (
    FootprintRect2D,
    Rect2D,
    sample_constrained_room_layout,
)
from wbog.geometry.entity_group_transforms import (
    planar_pose,
    pose_difference,
    relative_pose_world,
    rigid_delta,
    transform_group_poses,
)

#: 本任务被操作的角色名。
OPERATED_ROLE = "operated_object"

#: 新策略要求的机器人角色名；旧清单没有该角色时旧流程照常工作。
CONTROLLED_ROLE = "controlled_robot"

#: 实现支持的策略标识。
STRATEGY_IDENTITY = "identity"
STRATEGY_TRANSLATION = "explicit_object_translation"
STRATEGY_EXPLICIT_TASK_POSES = "explicit_task_poses"
STRATEGY_RANDOM_TASK_POSES = "random_task_poses"
STRATEGY_ROOM_TASK_POSES = "random_room_task_poses"
STRATEGY_RANKED_ROOM_TASK_POSES = "ranked_room_task_poses"
STRATEGY_CONSTRAINED_ROOM_TASK_POSES = "constrained_room_task_poses"

#: 需要同时给出机器人与柜体位姿的策略。
STRATEGIES_WITH_GROUP = (
    STRATEGY_EXPLICIT_TASK_POSES,
    STRATEGY_RANDOM_TASK_POSES,
    STRATEGY_ROOM_TASK_POSES,
    STRATEGY_RANKED_ROOM_TASK_POSES,
    STRATEGY_CONSTRAINED_ROOM_TASK_POSES,
)

#: 参数键。
_KEY_TRANSLATION = "translation_world_m"
_KEY_SETTLE = "settle_steps"
_KEY_ROOT_TOL = "max_root_settle_error_m"
_KEY_JOINT_TOL = "max_articulated_joint_change"
_KEY_CONTAINED_POLICY = "contained_object_policy"
_KEY_CONTAINED_CANDIDATES = "contained_object_candidates"
_KEY_OBJECT_TRANSLATION = "object_translation_world_m"
_KEY_OBJECT_YAW = "object_yaw_offset_rad"
_KEY_ROBOT_TRANSLATION = "robot_translation_world_m"
_KEY_ROBOT_YAW = "robot_yaw_offset_rad"
_KEY_OBJECT_XY_BOUNDS = "object_xy_offset_bounds_m"
_KEY_OBJECT_YAW_BOUNDS = "object_yaw_offset_bounds_rad"
_KEY_ROBOT_XY_BOUNDS = "robot_xy_offset_bounds_m"
_KEY_ROBOT_YAW_BOUNDS = "robot_yaw_offset_bounds_rad"
_KEY_MAX_ORIENTATION = "max_orientation_settle_error_rad"
_KEY_MAX_ROBOT_ROOT = "max_robot_root_settle_error_m"
_KEY_MAX_ROBOT_ORIENTATION = "max_robot_orientation_settle_error_rad"
_KEY_MEMBER_REL_POS = "max_member_relative_position_error_m"
_KEY_MEMBER_REL_ROT = "max_member_relative_orientation_error_rad"
_KEY_MEMBER_SETTLE_POS = "max_member_settle_change_m"
_KEY_MEMBER_SETTLE_ROT = "max_member_settle_orientation_change_rad"
_KEY_APPLY_POS = "max_apply_position_error_m"
_KEY_APPLY_ORIENTATION = "max_apply_orientation_error_rad"
_KEY_ROOM_INSTANCE = "room_instance"
_KEY_OBJECT_ROOM_CLEARANCE = "object_room_clearance_m"
_KEY_ROBOT_ROOM_CLEARANCE = "robot_room_clearance_m"
_KEY_MIN_SOURCE_DISTANCE = "min_source_distance_m"
_KEY_MIN_PAIR_DISTANCE = "min_pair_distance_m"
_KEY_LAYOUT_OBJECT_ATTEMPTS = "constrained_object_attempts"
_KEY_LAYOUT_ROBOT_ATTEMPTS = "constrained_robot_attempts_per_object"
_KEY_LAYOUT_SUPPORT_TOLERANCE = "constrained_support_tolerance_m"
_KEY_LAYOUT_OBSTACLE_MARGIN = "constrained_obstacle_margin_m"
_KEY_LAYOUT_PAIR_MARGIN = "constrained_pair_margin_m"
# 排名策略的固定候选字段：世界 xy/yaw 与可追溯元数据。
_KEY_CANDIDATE_OBJECT_XY = "candidate_object_xy_world_m"
_KEY_CANDIDATE_OBJECT_YAW = "candidate_object_yaw_world_rad"
_KEY_CANDIDATE_ROBOT_XY = "candidate_robot_xy_world_m"
_KEY_CANDIDATE_ROBOT_YAW = "candidate_robot_yaw_world_rad"
_KEY_CANDIDATE_ID = "candidate_id"
_KEY_CANDIDATE_SCORE = "candidate_score"
_KEY_CANDIDATE_RANK = "candidate_rank"
_KEY_CANDIDATE_ORDER = "candidate_order"

#: 新策略的默认容差；任务清单应当显式给出，缺省值只用于兼容不带这些键的旧清单。
_DEFAULT_TOLERANCES = {
    _KEY_MAX_ORIENTATION: 0.01,
    _KEY_MAX_ROBOT_ROOT: 0.002,
    _KEY_MAX_ROBOT_ORIENTATION: 0.01,
    _KEY_MEMBER_REL_POS: 0.002,
    _KEY_MEMBER_REL_ROT: 0.002,
    _KEY_MEMBER_SETTLE_POS: 0.01,
    _KEY_MEMBER_SETTLE_ROT: 0.02,
    _KEY_APPLY_POS: 0.002,
    _KEY_APPLY_ORIENTATION: 0.008726646259971648,
}

#: 支持的 Inside 保留策略与候选范围。
_POLICY_PRESERVE = "preserve_current_membership"
_CANDIDATES_BEHAVIOR_SCOPE = "behavior_task_scope"
_CANDIDATES_WHOLE_SCENE = "whole_scene"

#: 计划关系种类；检查方法据此区分旧单对象模式与新整组模式。
RELATION_LEGACY = "preserve_contained_entities"
RELATION_GROUP = "task_poses_group"

#: 整组外部重叠在基线里的键名。
GROUP_KEY = "moved_group"

#: 失败原因。
REASON_OK = "ok"
REASON_NEW_OVERLAP = "NEW_EXTERNAL_OVERLAP"
REASON_RELATION_CHANGED = "INITIAL_RELATION_OR_STATE_CHANGED"
REASON_APPLY_MISMATCH = "PLANNED_POSE_NOT_APPLIED"
REASON_MEMBER_RELATIVE = "MEMBER_RELATIVE_POSE_CHANGED"


def _require_role(bindings: TaskBindings, role: str) -> EntityRef:
    """取绑定中的必需角色实体。

    输入:
      · bindings: 本次运行的绑定结果。
      · role: 角色名。
    输出:
      · 返回该角色的 ``EntityRef``。
    失败行为:
      · 角色缺失时抛 ``SceneBindingError``。
    """
    try:
        return bindings.entities[role]
    except KeyError as exc:
        raise SceneBindingError(f"绑定缺少角色: {role}") from exc


def _tolerance(parameters: Mapping[str, object], key: str) -> float:
    """读取一个容差参数，缺省时用本模块声明的默认值。

    输入:
      · parameters: 合并后的初始化参数。
      · key: 参数名。
    输出:
      · 返回 float 容差。
    失败行为:
      · 取值非有限或为负时抛 ``UnsupportedInitializationStrategy``。
    """
    value = parameters.get(key, _DEFAULT_TOLERANCES.get(key))
    if value is None:
        raise UnsupportedInitializationStrategy(f"缺少容差参数: {key}")
    number = float(value)
    if not np.isfinite(number) or number < 0:
        raise UnsupportedInitializationStrategy(f"{key} 必须是非负有限数")
    return number


class CloseDrawerInitializer:
    """R05 关抽屉任务的初态计划与前后校验器。"""

    def __init__(self, task_manifest: TaskManifestView) -> None:
        """保存任务清单中的初始化参数。

        输入:
          · task_manifest: 已校验的任务配置，其 ``initialization`` 含策略与参数。
        输出:
          · 返回持有该配置引用、不创建任何仿真对象的初始化器。
        失败行为:
          · 参数字段缺失时本构造函数不预判，留到对应策略被请求时抛错。
        """
        self._manifest = task_manifest
        self._layout_context: Mapping[str, object] | None = None

    # ------------------------------------------------------------------ 候选与基线
    def _contained_candidates(
        self, scene: SceneAccess, bindings: TaskBindings, parameters: Mapping[str, object]
    ) -> tuple[EntityRef, ...]:
        """列出 Inside 检查使用的候选实体。

        输入:
          · scene: 场景访问实现。
          · bindings: 本次运行的绑定结果。
          · parameters: 初始化参数映射。
        输出:
          · 返回候选实体元组，已排除被操作实体与机器人。
        失败行为:
          · 候选范围不受支持或场景枚举失败时抛 ``UnsupportedInitializationStrategy``
            或 ``SceneBindingError``。
        """
        candidate_key = parameters.get(_KEY_CONTAINED_CANDIDATES)
        if candidate_key not in (_CANDIDATES_BEHAVIOR_SCOPE, _CANDIDATES_WHOLE_SCENE):
            raise UnsupportedInitializationStrategy(
                f"未实现的 Inside 候选范围: {candidate_key!r}"
            )
        entity = _require_role(bindings, OPERATED_ROLE)
        excluded = {entity, *bindings.entities.values()}
        return tuple(
            candidate for candidate in scene.list_scene_entities(
                SceneEnumerationScope(kind=candidate_key)
            )
            if candidate not in excluded
        )

    @staticmethod
    def _collect_members(
        scene: SceneAccess, container: EntityRef, candidates: tuple[EntityRef, ...]
    ) -> tuple[EntityRef, ...]:
        """递归收集容器内部成员，含嵌套容器里的物体。

        算法与依据:
          · 先查容器直接 Inside 成员，再把这些成员当作新的容器继续查，直到候选集不再变化。
          · 去重按 ``EntityRef``，不按对象名，也不把已经搬移的中间状态当源位姿。
        输入:
          · scene: 场景访问实现。
          · container: 外层容器。
          · candidates: 候选集合。
        输出:
          · 返回成员元组，顺序为首次发现顺序。
        失败行为:
          · 场景查询失败时抛 ``SceneBindingError``。
        """
        seen: set[EntityRef] = {container}
        members: list[EntityRef] = []
        frontier = [container]
        while frontier:
            current = frontier.pop(0)
            remaining = tuple(item for item in candidates if item not in seen)
            if not remaining:
                continue
            for ref in scene.list_contained_entities(current, remaining):
                if ref in seen:
                    continue
                seen.add(ref)
                members.append(ref)
                frontier.append(ref)
        return tuple(members)

    def _group_entities(self, baseline: InitializationBaseline) -> tuple[EntityRef, ...]:
        """取本次需要整体搬移的实体：柜体与其内部成员。

        输入:
          · baseline: 改动前基线。
        输出:
          · 返回实体元组，柜体在前，成员按基线顺序。
        失败行为:
          · 基线缺少柜体角色时抛 ``SceneBindingError``。
        """
        cabinet = _require_role_from_baseline(baseline)
        members = baseline.contained_entities.get(OPERATED_ROLE, ())
        return (cabinet, *members)

    @staticmethod
    def _group_paths(scene: SceneAccess, entities: tuple[EntityRef, ...]) -> frozenset[str]:
        """取整组搬移实体的全部刚体路径。

        输入:
          · scene: 场景访问实现。
          · entities: 组内实体。
        输出:
          · 返回刚体路径集合，用于过滤组内路径对。
        失败行为:
          · 实体不可读时抛 ``SceneBindingError``。
        """
        paths: set[str] = set()
        for entity in entities:
            paths.update(scene.list_entity_rigid_body_paths(entity))
        return frozenset(paths)

    @staticmethod
    def _group_overlaps(scene: SceneAccess, entities: tuple[EntityRef, ...]) -> frozenset:
        """查询整组实体的外部重叠，剔除组内路径对。

        输入:
          · scene: 场景访问实现。
          · entities: 组内实体。
        输出:
          · 返回剔除组内路径对后的路径对集合，保留 ``RigidBodyPathPair`` 粒度。
        失败行为:
          · 实体不可读时抛 ``SceneBindingError``。
        """
        paths = CloseDrawerInitializer._group_paths(scene, entities)
        pairs: set[tuple[str, str]] = set()
        for entity in entities:
            for pair in scene.query_external_overlaps(entity):
                if pair[1] in paths:
                    continue
                pairs.add(pair)
        return frozenset(pairs)

    def prepare_layout_context(self, scene: SceneAccess, bindings: TaskBindings):
        """在批次开始时缓存一次二维布局数据。

        输入:
          · scene: 场景访问实现。
          · bindings: 本次运行的绑定结果。
        输出:
          · 返回缓存的布局上下文映射。
        失败行为:
          · 当前策略不是二维约束策略或场景缺少能力时抛错。
        """
        if self._manifest.initialization.strategy_id != STRATEGY_CONSTRAINED_ROOM_TASK_POSES:
            raise UnsupportedInitializationStrategy(
                "只有 constrained_room_task_poses 需要二维布局上下文"
            )
        parameters = self._manifest.initialization.parameters
        for key in (_KEY_ROOM_INSTANCE, _KEY_OBJECT_ROOM_CLEARANCE, _KEY_ROBOT_ROOM_CLEARANCE):
            if key not in parameters:
                raise UnsupportedInitializationStrategy(f"缺少房间采样参数: {key}")
        prepare = getattr(scene, "prepare_room_layout_context", None)
        if prepare is None:
            raise UnsupportedInitializationStrategy("当前场景访问没有二维布局数据准备能力")
        # 随组搬移的柜内成员不是障碍：它们跟着柜体一起搬，若当障碍会把整个可行域判死。
        entity = _require_role(bindings, OPERATED_ROLE)
        candidates = self._contained_candidates(scene, bindings, parameters)
        members = self._collect_members(scene, entity, candidates)
        excluded = tuple(
            str(name) for name in (getattr(member, "object_name", None) for member in members)
            if name
        )
        self._layout_context = prepare(
            str(parameters[_KEY_ROOM_INSTANCE]),
            bindings,
            object_clearance_m=float(parameters[_KEY_OBJECT_ROOM_CLEARANCE]),
            robot_clearance_m=float(parameters[_KEY_ROBOT_ROOM_CLEARANCE]),
            excluded_object_names=excluded,
        )
        return self._layout_context

    def capture_initialization_baseline(
        self, scene: SceneAccess, bindings: TaskBindings
    ) -> InitializationBaseline:
        """读取改动前的实测基线。

        输入:
          · scene: 场景访问实现。
          · bindings: 本次运行的绑定结果。
        输出:
          · 返回柜体与机器人位姿、柜体关节位置、Inside 成员、外部重叠与逐实体数值基线。
        失败行为:
          · 任一必需读数缺失、Inside 策略不受支持或场景查询失败时抛
            ``SceneBindingError`` 或 ``UnsupportedInitializationStrategy``。
        """
        entity = _require_role(bindings, OPERATED_ROLE)
        parameters = self._manifest.initialization.parameters
        policy = parameters.get(_KEY_CONTAINED_POLICY)
        if policy != _POLICY_PRESERVE:
            raise UnsupportedInitializationStrategy(
                f"未实现的内部物体策略: {policy!r}"
            )
        root_pose = np.asarray(
            scene.read_frame_pose_world(FrameRef(entity=entity)), dtype=np.float64
        ).copy()
        joints = np.asarray(
            scene.read_articulated_joint_positions(entity), dtype=np.float64
        ).copy()
        candidates = self._contained_candidates(scene, bindings, parameters)
        members = self._collect_members(scene, entity, candidates)
        overlaps = frozenset(scene.query_external_overlaps(entity))

        root_poses: dict[str, np.ndarray] = {OPERATED_ROLE: root_pose}
        joint_positions: dict[str, np.ndarray] = {OPERATED_ROLE: joints}
        entities: dict[str, EntityRef] = {OPERATED_ROLE: entity}
        baseline_values: dict[EntityRef, dict[str, object]] = {
            entity: {
                "pose_world": root_pose,
                "rigid_body_paths": list(scene.list_entity_rigid_body_paths(entity)),
            }
        }
        external: dict[str, frozenset] = {OPERATED_ROLE: overlaps}
        robot = bindings.entities.get(CONTROLLED_ROLE)
        if robot is not None:
            robot_pose = np.asarray(
                scene.read_frame_pose_world(FrameRef(entity=robot)), dtype=np.float64
            ).copy()
            root_poses[CONTROLLED_ROLE] = robot_pose
            entities[CONTROLLED_ROLE] = robot
            baseline_values[robot] = {
                "pose_world": robot_pose,
                "rigid_body_paths": list(scene.list_entity_rigid_body_paths(robot)),
            }
        for member in members:
            baseline_values[member] = {
                "pose_world": np.asarray(
                    scene.read_frame_pose_world(FrameRef(entity=member)), dtype=np.float64
                ).copy(),
            }
        # 新策略的整组口径必须无条件记录：空柜时若漏记，柜体原有重叠会被当成"新增"。
        # 旧策略的两个检查只读 OPERATED_ROLE 键，多记 GROUP_KEY 不改变其判定。
        group = (entity, *members)
        group_pairs = set(self._group_overlaps(scene, group))
        if robot is not None:
            group_pairs |= set(scene.query_external_overlaps(robot))
        external[GROUP_KEY] = frozenset(group_pairs)

        sampling_domains = {}
        layout_context = None
        strategy_id = self._manifest.initialization.strategy_id
        if strategy_id in (STRATEGY_ROOM_TASK_POSES, STRATEGY_RANKED_ROOM_TASK_POSES):
            if robot is None:
                raise SceneBindingError(
                    f"策略 {STRATEGY_ROOM_TASK_POSES} 需要角色 {CONTROLLED_ROLE}"
                )
            for key in (_KEY_ROOM_INSTANCE, _KEY_OBJECT_ROOM_CLEARANCE,
                        _KEY_ROBOT_ROOM_CLEARANCE):
                if key not in parameters:
                    raise UnsupportedInitializationStrategy(f"缺少房间采样参数: {key}")
            room = str(parameters[_KEY_ROOM_INSTANCE])
            sampling_domains[OPERATED_ROLE] = scene.read_floor_placement_candidates(
                room, float(parameters[_KEY_OBJECT_ROOM_CLEARANCE]))
            sampling_domains[CONTROLLED_ROLE] = scene.read_floor_placement_candidates(
                room, float(parameters[_KEY_ROBOT_ROOM_CLEARANCE]))
        elif strategy_id == STRATEGY_CONSTRAINED_ROOM_TASK_POSES:
            if robot is None:
                raise SceneBindingError(
                    f"策略 {STRATEGY_CONSTRAINED_ROOM_TASK_POSES} 需要角色 {CONTROLLED_ROLE}"
                )
            if self._layout_context is None:
                # 单请求生成入口没有批筛的显式准备阶段；按同一配置懒加载一次，
                # 显式种子和同一场景仍得到相同布局。批筛路径不会走这里。
                self.prepare_layout_context(scene, bindings)
            layout_context = self._layout_context

        return InitializationBaseline(
            root_poses_world=root_poses,
            joint_positions=joint_positions,
            contained_entities={OPERATED_ROLE: members},
            external_overlaps=external,
            entities=entities,
            entity_baselines=baseline_values,
            sampling_domains=sampling_domains,
            layout_context=layout_context,
        )

    # ------------------------------------------------------------------ 计划
    def _resolve_offsets(
        self,
        strategy: str,
        parameters: Mapping[str, object],
        request: InitializationRequest,
        rng: np.random.Generator,
    ) -> dict[str, object]:
        """按策略解析或采样柜体与机器人的平面偏移。

        算法与依据:
          · 随机策略对六个自由度各调用一次 ``rng.uniform(lo, hi)``，顺序固定为
            柜体 x、柜体 y、柜体偏航、机器人 x、机器人 y、机器人偏航，保证同种子同计划。
          · 只使用调用方传入的生成器，不使用全局随机状态。
        输入:
          · strategy: 策略标识。
          · parameters: 合并后的初始化参数。
          · request: 原始请求，用其随机种子做缺失校验。
          · rng: 显式随机数生成器。
        输出:
          · 返回含四个偏移量的字典，数值为 float 或三维列表。
        失败行为:
          · 缺少参数、区间非法或随机策略缺种子时抛 ``UnsupportedInitializationStrategy``。
        """
        if strategy == STRATEGY_EXPLICIT_TASK_POSES:
            for key in (
                _KEY_OBJECT_TRANSLATION,
                _KEY_OBJECT_YAW,
                _KEY_ROBOT_TRANSLATION,
                _KEY_ROBOT_YAW,
            ):
                if key not in parameters:
                    raise UnsupportedInitializationStrategy(
                        f"策略 {strategy} 缺少参数 {key}"
                    )
            object_xy = np.asarray(parameters[_KEY_OBJECT_TRANSLATION], dtype=np.float64)
            robot_xy = np.asarray(parameters[_KEY_ROBOT_TRANSLATION], dtype=np.float64)
            for name, value in (
                (_KEY_OBJECT_TRANSLATION, object_xy),
                (_KEY_ROBOT_TRANSLATION, robot_xy),
            ):
                if value.shape != (3,) or not np.isfinite(value).all():
                    raise UnsupportedInitializationStrategy(f"{name} 必须是有限三维向量")
                if value[2] != 0.0:
                    raise UnsupportedInitializationStrategy(f"{name} 首轮只支持零 z 偏移")
            object_yaw = float(parameters[_KEY_OBJECT_YAW])
            robot_yaw = float(parameters[_KEY_ROBOT_YAW])
            for name, value in ((_KEY_OBJECT_YAW, object_yaw), (_KEY_ROBOT_YAW, robot_yaw)):
                if not np.isfinite(value):
                    raise UnsupportedInitializationStrategy(f"{name} 必须是有限值")
        else:
            if request.random_seed is None:
                raise UnsupportedInitializationStrategy(
                    "随机策略必须提供非负整数 random_seed；0 是合法种子"
                )
            for key in (
                _KEY_OBJECT_XY_BOUNDS,
                _KEY_OBJECT_YAW_BOUNDS,
                _KEY_ROBOT_XY_BOUNDS,
                _KEY_ROBOT_YAW_BOUNDS,
            ):
                if key not in parameters:
                    raise UnsupportedInitializationStrategy(
                        f"策略 {strategy} 缺少参数 {key}"
                    )
            object_xy_bounds = _bounds(parameters[_KEY_OBJECT_XY_BOUNDS], _KEY_OBJECT_XY_BOUNDS)
            robot_xy_bounds = _bounds(parameters[_KEY_ROBOT_XY_BOUNDS], _KEY_ROBOT_XY_BOUNDS)
            object_yaw_bounds = _bounds(parameters[_KEY_OBJECT_YAW_BOUNDS], _KEY_OBJECT_YAW_BOUNDS)
            robot_yaw_bounds = _bounds(parameters[_KEY_ROBOT_YAW_BOUNDS], _KEY_ROBOT_YAW_BOUNDS)
            if len(object_xy_bounds) != 2 or len(robot_xy_bounds) != 2:
                raise UnsupportedInitializationStrategy("平面区间必须同时给出 x 与 y")
            object_xy = np.array([
                rng.uniform(*object_xy_bounds[0]),
                rng.uniform(*object_xy_bounds[1]),
                0.0,
            ])
            object_yaw = float(rng.uniform(*object_yaw_bounds[0]))
            robot_xy = np.array([
                rng.uniform(*robot_xy_bounds[0]),
                rng.uniform(*robot_xy_bounds[1]),
                0.0,
            ])
            robot_yaw = float(rng.uniform(*robot_yaw_bounds[0]))
        return {
            "object_translation_world_m": [float(value) for value in object_xy],
            "object_yaw_offset_rad": float(object_yaw),
            "robot_translation_world_m": [float(value) for value in robot_xy],
            "robot_yaw_offset_rad": float(robot_yaw),
        }

    def _plan_room_task_poses(
        self,
        baseline: InitializationBaseline,
        parameters: Mapping[str, object],
        request: InitializationRequest,
        rng: np.random.Generator,
    ) -> InitializationPlan:
        """从房间地面候选域各采一个地点与整圈偏航，再按成组搬移落到计划里。

        算法与依据:
          · 采样在纯数值层完成；这里只把选中世界 xy 换成现有成组计划需要的世界平移，
            偏航换成相对本次实测源朝向的偏移。
          · 不使用全局随机状态，缺种子时在写场景前失败。
        输入:
          · baseline: 已含两个角色候选域的基线。
          · parameters: 合并后的初始化参数。
          · request: 原始请求，提供随机种子与可选的采样域覆盖。
          · rng: 显式随机数生成器。
        输出:
          · 返回整组搬移计划，``sampled_offsets`` 含房间采样记录。
        失败行为:
          · 缺种子、缺候选域、候选为空或参数非法时抛
            ``UnsupportedInitializationStrategy``。
        """
        if request.random_seed is None:
            raise UnsupportedInitializationStrategy(
                "房间级随机策略必须提供非负整数 random_seed；0 是合法种子"
            )
        domains = baseline.sampling_domains
        if OPERATED_ROLE not in domains or CONTROLLED_ROLE not in domains:
            raise UnsupportedInitializationStrategy(
                "房间级随机策略缺少候选域；基线未按该策略采集"
            )
        for key in (_KEY_SETTLE, _KEY_MIN_SOURCE_DISTANCE, _KEY_MIN_PAIR_DISTANCE):
            if key not in parameters:
                raise UnsupportedInitializationStrategy(f"策略 {STRATEGY_ROOM_TASK_POSES} 缺少参数 {key}")
        cabinet_source = np.asarray(baseline.root_poses_world[OPERATED_ROLE], dtype=np.float64)
        robot_source = np.asarray(baseline.root_poses_world[CONTROLLED_ROLE], dtype=np.float64)
        try:
            sample = sample_room_task_poses(
                domains[OPERATED_ROLE].xy_world_m,
                domains[CONTROLLED_ROLE].xy_world_m,
                cabinet_source[:2, 3],
                robot_source[:2, 3],
                float(parameters[_KEY_MIN_SOURCE_DISTANCE]),
                float(parameters[_KEY_MIN_SOURCE_DISTANCE]),
                float(parameters[_KEY_MIN_PAIR_DISTANCE]),
                rng,
            )
        except FloorSamplingError as exc:
            raise UnsupportedInitializationStrategy(f"房间候选不足: {exc}") from exc
        object_delta = sample.object_xy_world - cabinet_source[:2, 3]
        robot_delta = sample.robot_xy_world - robot_source[:2, 3]
        offsets = {
            "object_translation_world_m": [float(object_delta[0]), float(object_delta[1]), 0.0],
            "object_yaw_offset_rad": _wrap_pi(sample.object_yaw_rad - _pose_yaw(cabinet_source)),
            "robot_translation_world_m": [float(robot_delta[0]), float(robot_delta[1]), 0.0],
            "robot_yaw_offset_rad": _wrap_pi(sample.robot_yaw_rad - _pose_yaw(robot_source)),
        }
        room_sampling = {
            "room_instance": str(parameters[_KEY_ROOM_INSTANCE]),
            "object_room_clearance_m": float(parameters[_KEY_OBJECT_ROOM_CLEARANCE]),
            "robot_room_clearance_m": float(parameters[_KEY_ROBOT_ROOM_CLEARANCE]),
            "object_grid_resolution_m": float(domains[OPERATED_ROLE].grid_resolution_m),
            "robot_grid_resolution_m": float(domains[CONTROLLED_ROLE].grid_resolution_m),
            "object_map_source": dict(domains[OPERATED_ROLE].source_description),
            "robot_map_source": dict(domains[CONTROLLED_ROLE].source_description),
            "object_candidates_before": sample.object_candidates_before,
            "object_candidates_after": sample.object_candidates_after,
            "robot_candidates_before": sample.robot_candidates_before,
            "robot_candidates_after": sample.robot_candidates_after,
            "object_index": sample.object_index,
            "robot_index": sample.robot_index,
            "object_xy_world": [float(value) for value in sample.object_xy_world],
            "robot_xy_world": [float(value) for value in sample.robot_xy_world],
            "object_yaw_rad": sample.object_yaw_rad,
            "robot_yaw_rad": sample.robot_yaw_rad,
            "object_source_distance_m": sample.object_source_distance_m,
            "robot_source_distance_m": sample.robot_source_distance_m,
            "pair_distance_m": sample.pair_distance_m,
            "detail": dict(sample.detail),
        }
        return self._plan_group_poses(
            baseline, offsets, parameters, STRATEGY_ROOM_TASK_POSES,
            extra_sampling={"room_sampling": room_sampling},
        )

    def _plan_constrained_room_task_poses(
        self,
        baseline: InitializationBaseline,
        parameters: Mapping[str, object],
        request: InitializationRequest,
        rng: np.random.Generator,
    ) -> InitializationPlan:
        """按二维支撑点与足迹排斥联合采样柜体和机器人位姿。

        算法与依据:
          · 使用基线里一次性缓存的房间支撑点、静态障碍矩形和角色足迹，在通用二维几何层做
            有界回溯采样；候选仍要走正式初态检查，二维规则只改变提议分布。
          · 世界 xy/yaw 减去实测源根位姿得到相对偏移，沿用房间级策略的刚体搬移公式。
        输入:
          · baseline: 已带 ``layout_context`` 的实测基线。
          · parameters: 合并后的初始化参数，可覆盖采样尝试与余量。
          · request: 提供显式随机种子。
          · rng: 显式随机数生成器。
        输出:
          · 返回整组搬移计划，``sampled_offsets`` 含二维采样统计。
        失败行为:
          · 缺布局上下文、缺种子或二维预算耗尽时抛 ``UnsupportedInitializationStrategy``。
        """
        if request.random_seed is None:
            raise UnsupportedInitializationStrategy(
                "二维约束房间策略必须提供非负整数 random_seed"
            )
        from dataclasses import asdict
        context = asdict(baseline.layout_context) if baseline.layout_context is not None else {}
        if context is None:
            raise UnsupportedInitializationStrategy("二维约束房间策略缺少布局上下文")
        cabinet_source = np.asarray(baseline.root_poses_world[OPERATED_ROLE], dtype=np.float64)
        robot_source = np.asarray(baseline.root_poses_world[CONTROLLED_ROLE], dtype=np.float64)
        obstacles = tuple(
            Rect2D(
                np.asarray(item["center_world_m"], dtype=np.float64),
                np.asarray(item["half_extents_m"], dtype=np.float64),
                float(item.get("yaw_rad", 0.0)),
                _layout_z_range(item.get("z_range_m")),
            )
            for item in context["obstacles"]
        )
        object_footprints = _layout_footprint_rects(context["object_footprints"])
        robot_footprints = _layout_footprint_rects(context["robot_footprints"])
        sample = sample_constrained_room_layout(
            np.asarray(context["object_support_xy_m"], dtype=np.float64),
            np.asarray(context["robot_support_xy_m"], dtype=np.float64),
            obstacles,
            object_footprints,
            robot_footprints,
            cabinet_source[:2, 3],
            robot_source[:2, 3],
            float(parameters[_KEY_MIN_SOURCE_DISTANCE]),
            float(parameters[_KEY_MIN_PAIR_DISTANCE]),
            rng,
            object_attempts=int(parameters.get(_KEY_LAYOUT_OBJECT_ATTEMPTS, 256)),
            robot_attempts_per_object=int(parameters.get(_KEY_LAYOUT_ROBOT_ATTEMPTS, 32)),
            support_tolerance_m=float(parameters.get(_KEY_LAYOUT_SUPPORT_TOLERANCE, 0.15)),
            obstacle_margin_m=float(parameters.get(_KEY_LAYOUT_OBSTACLE_MARGIN, 0.05)),
            pair_margin_m=float(parameters.get(_KEY_LAYOUT_PAIR_MARGIN, 0.05)),
            object_ground_footprints=_layout_footprint_rects(context["object_ground_footprints"]),
            robot_ground_footprints=_layout_footprint_rects(context["robot_ground_footprints"]),
        )
        object_delta = sample.object_xy_world_m - cabinet_source[:2, 3]
        robot_delta = sample.robot_xy_world_m - robot_source[:2, 3]
        offsets = {
            "object_translation_world_m": [float(object_delta[0]), float(object_delta[1]), 0.0],
            "object_yaw_offset_rad": _wrap_pi(sample.object_yaw_rad - _pose_yaw(cabinet_source)),
            "robot_translation_world_m": [float(robot_delta[0]), float(robot_delta[1]), 0.0],
            "robot_yaw_offset_rad": _wrap_pi(sample.robot_yaw_rad - _pose_yaw(robot_source)),
        }
        constrained = {
            "strategy": STRATEGY_CONSTRAINED_ROOM_TASK_POSES,
            "object_xy_world_m": [float(v) for v in sample.object_xy_world_m],
            "object_yaw_world_rad": sample.object_yaw_rad,
            "robot_xy_world_m": [float(v) for v in sample.robot_xy_world_m],
            "robot_yaw_world_rad": sample.robot_yaw_rad,
            "object_source_distance_m": float(np.linalg.norm(object_delta)),
            "robot_source_distance_m": float(np.linalg.norm(robot_delta)),
            "pair_distance_m": float(np.linalg.norm(sample.robot_xy_world_m - sample.object_xy_world_m)),
            "object_footprint_count": len(object_footprints),
            "robot_footprint_count": len(robot_footprints),
            "obstacle_rectangle_count": len(obstacles),
            "sampling_stats": dict(sample.stats),
            "source_description": dict(context.get("source_description", {})),
        }
        return self._plan_group_poses(
            baseline, offsets, parameters, STRATEGY_CONSTRAINED_ROOM_TASK_POSES,
            extra_sampling={"constrained_room_sampling": constrained},
        )

    def _plan_ranked_room_task_poses(
        self,
        baseline: InitializationBaseline,
        parameters: Mapping[str, object],
        request: InitializationRequest,
    ) -> InitializationPlan:
        """按请求里已固定的候选世界位姿生成整组搬移计划。

        算法与依据:
          · 候选位姿由排序 CLI 预先固定并写入请求，本方法不重新采样、不改变尝试顺序。
          · 世界 xy/yaw 减去本次实测源根位姿得到相对偏移，沿用 ``_plan_group_poses``
            的刚体变换公式，因此与手工显式位姿入口完全同构。
          · 候选 ID、分数、名次与顺序作为元数据写入 ``sampled_offsets``，供报告追溯；
            它们不参与几何计算，只用于对照统计。
        输入:
          · baseline: 已含两组源位姿的实测基线。
          · parameters: 合并后的初始化参数，必须含 settle_steps。
          · request: 提供固定候选字段的初始化请求。
        输出:
          · 返回整组搬移计划，``sampled_offsets`` 含候选元数据。
        失败行为:
          · 候选字段缺失、非有限、组角色缺失或 settle 参数非法时抛
            ``UnsupportedInitializationStrategy`` 或 ``SceneBindingError``。
        """
        for key in (_KEY_CANDIDATE_OBJECT_XY, _KEY_CANDIDATE_OBJECT_YAW,
                    _KEY_CANDIDATE_ROBOT_XY, _KEY_CANDIDATE_ROBOT_YAW):
            if key not in parameters:
                raise UnsupportedInitializationStrategy(
                    f"策略 {STRATEGY_RANKED_ROOM_TASK_POSES} 缺少参数 {key}"
                )
        cabinet_source = np.asarray(baseline.root_poses_world[OPERATED_ROLE], dtype=np.float64)
        robot_source = np.asarray(baseline.root_poses_world[CONTROLLED_ROLE], dtype=np.float64)
        object_xy = np.asarray(parameters[_KEY_CANDIDATE_OBJECT_XY], dtype=np.float64).reshape(-1)
        robot_xy = np.asarray(parameters[_KEY_CANDIDATE_ROBOT_XY], dtype=np.float64).reshape(-1)
        if object_xy.size != 2 or robot_xy.size != 2:
            raise UnsupportedInitializationStrategy("候选世界 xy 必须是长度 2 的向量")
        if not np.isfinite(object_xy).all() or not np.isfinite(robot_xy).all():
            raise UnsupportedInitializationStrategy("候选世界 xy 必须是有限值")
        object_yaw = float(parameters[_KEY_CANDIDATE_OBJECT_YAW])
        robot_yaw = float(parameters[_KEY_CANDIDATE_ROBOT_YAW])
        if not np.isfinite(object_yaw) or not np.isfinite(robot_yaw):
            raise UnsupportedInitializationStrategy("候选世界偏航必须是有限值")
        offsets = {
            "object_translation_world_m": [
                float(object_xy[0] - cabinet_source[0, 3]),
                float(object_xy[1] - cabinet_source[1, 3]),
                0.0,
            ],
            "object_yaw_offset_rad": _wrap_pi(object_yaw - _pose_yaw(cabinet_source)),
            "robot_translation_world_m": [
                float(robot_xy[0] - robot_source[0, 3]),
                float(robot_xy[1] - robot_source[1, 3]),
                0.0,
            ],
            "robot_yaw_offset_rad": _wrap_pi(robot_yaw - _pose_yaw(robot_source)),
        }
        metadata = {
            "strategy": STRATEGY_RANKED_ROOM_TASK_POSES,
            "candidate_id": str(parameters.get(_KEY_CANDIDATE_ID, "")),
            "candidate_seed": request.random_seed,
            "candidate_score": float(parameters.get(_KEY_CANDIDATE_SCORE, 0.0)),
            "candidate_rank": int(parameters.get(_KEY_CANDIDATE_RANK, -1)),
            "candidate_order": str(parameters.get(_KEY_CANDIDATE_ORDER, "")),
            "candidate_object_xy_world_m": [float(v) for v in object_xy],
            "candidate_object_yaw_world_rad": object_yaw,
            "candidate_robot_xy_world_m": [float(v) for v in robot_xy],
            "candidate_robot_yaw_world_rad": robot_yaw,
        }
        return self._plan_group_poses(
            baseline, offsets, parameters, STRATEGY_RANKED_ROOM_TASK_POSES,
            extra_sampling={"ranked_candidate": metadata},
        )

    def _plan_group_poses(
        self,
        baseline: InitializationBaseline,
        offsets: Mapping[str, object],
        parameters: Mapping[str, object],
        strategy: str,
        extra_sampling: Mapping[str, object] | None = None,
    ) -> InitializationPlan:
        """用同一刚体变换搬移柜体与内部成员，并单独给出机器人新位姿。

        算法与依据:
          · 柜体新位姿 ``O' = planar_pose(O, xy, yaw)``，偏航绕柜体自身原点。
          · ``D = O' @ inv(O)``，成员目标 ``D @ M``；因此成员相对柜体的位姿严格不变。
          · 机器人新位姿用同一 ``planar_pose`` 公式但独立偏移，不参与 ``D``。
        输入:
          · baseline: 改动前基线。
          · offsets: 已解析或采样的四个偏移。
          · parameters: 合并后的初始化参数。
          · strategy: 策略标识。
        输出:
          · 返回含全部位姿更新、机器人根位姿与清零实体清单的计划。
        失败行为:
          · 基线缺柜体或机器人位姿时抛 ``SceneBindingError``。
        """
        cabinet = _require_role_from_baseline(baseline)
        robot = baseline.entities.get(CONTROLLED_ROLE)
        if robot is None:
            raise SceneBindingError(f"策略 {strategy} 需要角色 {CONTROLLED_ROLE}")
        if CONTROLLED_ROLE not in baseline.root_poses_world:
            raise SceneBindingError(f"基线缺少角色位姿: {CONTROLLED_ROLE}")
        source = np.asarray(baseline.root_poses_world[OPERATED_ROLE], dtype=np.float64)
        target = planar_pose(
            source,
            offsets["object_translation_world_m"],
            offsets["object_yaw_offset_rad"],
        )
        delta = rigid_delta(source, target)
        members = baseline.contained_entities.get(OPERATED_ROLE, ())
        member_poses = {}
        for member in members:
            entry = baseline.entity_baselines.get(member, {})
            pose = entry.get("pose_world")
            if pose is None:
                raise SceneBindingError(f"基线缺少成员位姿: {member.object_name}")
            member_poses[member] = pose
        targets = transform_group_poses(member_poses, delta) if member_poses else {}

        updates = [EntityPoseUpdate(entity=cabinet, target_pose_world=target)]
        for member in sorted(targets, key=lambda ref: ref.object_name):
            updates.append(EntityPoseUpdate(entity=member, target_pose_world=targets[member]))

        robot_target = planar_pose(
            np.asarray(baseline.root_poses_world[CONTROLLED_ROLE], dtype=np.float64),
            offsets["robot_translation_world_m"],
            offsets["robot_yaw_offset_rad"],
        )
        settle = int(parameters.get(_KEY_SETTLE, 0))
        if settle < 0:
            raise UnsupportedInitializationStrategy("settle_steps 不能为负")
        return InitializationPlan(
            entity_pose_updates=tuple(updates),
            robot_root_pose_world=robot_target,
            settle_steps=settle,
            required_relations=(
                {
                    "kind": RELATION_GROUP,
                    "members": [member.object_name for member in members],
                    "robot": robot.object_name,
                    "strategy": strategy,
                },
            ),
            zero_velocity_entities=(cabinet, *members, robot),
            replay_physics_after_pose_write=strategy in (
            STRATEGY_ROOM_TASK_POSES, STRATEGY_RANKED_ROOM_TASK_POSES,
            STRATEGY_CONSTRAINED_ROOM_TASK_POSES,
        ),
            sampled_offsets={**dict(offsets), **dict(extra_sampling or {})},
        )

    def placement_groups_from_baseline(self, baseline):
        """从实测基线给出摆放分组，供几何快照导出使用。

        输入:
          · baseline: 已捕获的实测基线。
        输出:
          · 角色键到实体引用、对象名与源根位姿的映射；组内成员共用一个源根位姿。
        失败行为:
          · 被操作角色缺实体或缺根位姿时抛 ``KeyError``。
        """
        from wbog.tasks.close_drawer.placement_groups import placement_groups_from_baseline

        return placement_groups_from_baseline(baseline)

    def plan_initial_state_updates(
        self,
        baseline: InitializationBaseline,
        request: InitializationRequest,
        rng: np.random.Generator,
    ) -> InitializationPlan:
        """根据请求产生初态改动计划。

        输入:
          · baseline: 改动前实测基线。
          · request: 初始化请求。
          · rng: 显式传入的随机数生成器；identity 与两种显式策略都不消耗它。
        输出:
          · 返回有序位姿更新计划；``identity`` 返回空计划且不移动实体。
        失败行为:
          · 策略未实现、参数非法、随机策略缺种子或稳定步数非法时抛
            ``UnsupportedInitializationStrategy``，且发生在任何场景修改之前。
        """
        strategy = request.strategy_id
        if strategy not in INITIALIZATION_STRATEGIES:
            raise UnsupportedInitializationStrategy(f"未实现的初始化策略: {strategy!r}")
        defaults = dict(self._manifest.initialization.parameters)
        parameters = dict(defaults)
        parameters.update(request.parameters)

        if strategy == STRATEGY_IDENTITY:
            return InitializationPlan(
                entity_pose_updates=(),
                robot_root_pose_world=None,
                settle_steps=int(parameters.get(_KEY_SETTLE, 0)),
                required_relations=(),
            )
        if strategy == STRATEGY_ROOM_TASK_POSES:
            return self._plan_room_task_poses(baseline, parameters, request, rng)
        if strategy == STRATEGY_CONSTRAINED_ROOM_TASK_POSES:
            return self._plan_constrained_room_task_poses(baseline, parameters, request, rng)
        if strategy == STRATEGY_RANKED_ROOM_TASK_POSES:
            return self._plan_ranked_room_task_poses(baseline, parameters, request)
        if strategy in STRATEGIES_WITH_GROUP:
            if _KEY_SETTLE not in parameters:
                raise UnsupportedInitializationStrategy(f"策略 {strategy} 缺少参数 {_KEY_SETTLE}")
            offsets = self._resolve_offsets(strategy, parameters, request, rng)
            return self._plan_group_poses(baseline, offsets, parameters, strategy)
        if strategy != STRATEGY_TRANSLATION:
            raise UnsupportedInitializationStrategy(f"未实现的初始化策略: {strategy!r}")

        if _KEY_TRANSLATION not in parameters:
            raise UnsupportedInitializationStrategy(
                f"策略 {strategy} 缺少参数 {_KEY_TRANSLATION}"
            )
        translation = np.asarray(parameters[_KEY_TRANSLATION], dtype=np.float64)
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise UnsupportedInitializationStrategy(
                f"{_KEY_TRANSLATION} 必须是有限三维向量"
            )
        for key in (_KEY_SETTLE, _KEY_ROOT_TOL, _KEY_JOINT_TOL):
            if key not in parameters:
                raise UnsupportedInitializationStrategy(f"策略 {strategy} 缺少参数 {key}")
        settle = int(parameters[_KEY_SETTLE])
        if settle < 0:
            raise UnsupportedInitializationStrategy("settle_steps 不能为负")
        entity = _require_role_from_baseline(baseline)
        source = np.asarray(baseline.root_poses_world[OPERATED_ROLE], dtype=np.float64)
        target = source.copy()
        target[:3, 3] += translation
        update = EntityPoseUpdate(entity=entity, target_pose_world=target)
        return InitializationPlan(
            entity_pose_updates=(update,),
            robot_root_pose_world=None,
            settle_steps=settle,
            required_relations=({"kind": RELATION_LEGACY},),
        )

    # ------------------------------------------------------------------ 检查
    @staticmethod
    def _relation_kind(plan: InitializationPlan) -> str:
        """取出计划声明的关系种类。

        输入:
          · plan: 已执行的计划。
        输出:
          · 返回关系种类字符串；没有关系声明时返回空字符串。
        失败行为:
          · 关系项不是映射时抛 ``SceneBindingError``。
        """
        for relation in plan.required_relations if plan is not None else ():
            if isinstance(relation, Mapping):
                return str(relation.get("kind", ""))
        return ""

    def check_initial_state_before_settling(
        self,
        scene: SceneAccess,
        bindings: TaskBindings,
        baseline: InitializationBaseline,
        plan: InitializationPlan,
    ) -> InitializationCheck:
        """在推进仿真之前检查计划落地、成员相对位姿与新增外部重叠。

        输入:
          · scene: 场景访问实现。
          · bindings: 本次运行的绑定结果。
          · baseline: 改动前基线。
          · plan: 已执行的改动计划。
        输出:
          · 返回检查结果；无新增路径对且成员相对位姿不变时 ``valid=True``。
        失败行为:
          · 场景查询失败时抛 ``SceneBindingError``；本方法不推进仿真。
        """
        if self._relation_kind(plan) != RELATION_GROUP:
            return self._check_legacy_before_settling(scene, bindings, baseline, plan)
        parameters = dict(self._manifest.initialization.parameters)
        parameters.update(dict(plan.sampled_offsets))
        merged = dict(parameters)
        merged.update(dict(plan.sampled_offsets))
        apply_tol = _tolerance(merged, _KEY_APPLY_POS)
        apply_orientation_tol = _tolerance(merged, _KEY_APPLY_ORIENTATION)
        robot_root_tol = _tolerance(merged, _KEY_MAX_ROBOT_ROOT)
        robot_orientation_tol = _tolerance(merged, _KEY_MAX_ROBOT_ORIENTATION)
        member_pos_tol = _tolerance(merged, _KEY_MEMBER_REL_POS)
        member_rot_tol = _tolerance(merged, _KEY_MEMBER_REL_ROT)
        joint_tol = float(merged.get(_KEY_JOINT_TOL, 0.002))

        cabinet = _require_role_from_baseline(baseline)
        cabinet_planned = _target_for(plan, cabinet)
        cabinet_actual = np.asarray(
            scene.read_frame_pose_world(FrameRef(entity=cabinet)), dtype=np.float64
        )
        cabinet_apply_pos, cabinet_apply_rot = pose_difference(cabinet_actual, cabinet_planned)
        members = baseline.contained_entities.get(OPERATED_ROLE, ())
        member_details = []
        worst_member_pos = 0.0
        worst_member_rot = 0.0
        for member in members:
            planned = _target_for(plan, member)
            actual = np.asarray(
                scene.read_frame_pose_world(FrameRef(entity=member)), dtype=np.float64
            )
            apply_pos, apply_rot = pose_difference(actual, planned)
            source_rel = relative_pose_world(
                np.asarray(baseline.root_poses_world[OPERATED_ROLE], dtype=np.float64),
                np.asarray(baseline.entity_baselines[member]["pose_world"], dtype=np.float64),
            )
            current_rel = relative_pose_world(cabinet_actual, actual)
            rel_pos, rel_rot = pose_difference(current_rel, source_rel)
            worst_member_pos = max(worst_member_pos, rel_pos)
            worst_member_rot = max(worst_member_rot, rel_rot)
            member_details.append({
                "name": member.object_name,
                "apply_position_error_m": apply_pos,
                "apply_orientation_error_rad": apply_rot,
                "relative_position_error_m": rel_pos,
                "relative_orientation_error_rad": rel_rot,
            })
        robot = baseline.entities.get(CONTROLLED_ROLE)
        robot_apply_pos = 0.0
        robot_apply_rot = 0.0
        if robot is not None and plan.robot_root_pose_world is not None:
            robot_actual = np.asarray(
                scene.read_frame_pose_world(FrameRef(entity=robot)), dtype=np.float64
            )
            robot_apply_pos, robot_apply_rot = pose_difference(
                robot_actual, plan.robot_root_pose_world
            )
        joints_now = np.asarray(
            scene.read_articulated_joint_positions(cabinet), dtype=np.float64
        )
        joint_change = float(np.max(np.abs(
            joints_now - np.asarray(baseline.joint_positions[OPERATED_ROLE], dtype=np.float64)
        )))

        group = (cabinet, *members)
        after = self._group_overlaps(scene, group)
        if robot is not None:
            after = frozenset(set(after) | set(scene.query_external_overlaps(robot)))
        before_group = baseline.external_overlaps.get(GROUP_KEY, frozenset())
        added = sorted(after - before_group)
        details = {
            "cabinet_apply_position_error_m": cabinet_apply_pos,
            "cabinet_apply_orientation_error_rad": cabinet_apply_rot,
            "max_apply_position_error_m": apply_tol,
            "max_apply_orientation_error_rad": apply_orientation_tol,
            "robot_apply_position_error_m": robot_apply_pos,
            "robot_apply_orientation_error_rad": robot_apply_rot,
            "max_robot_root_settle_error_m": robot_root_tol,
            "max_robot_orientation_settle_error_rad": robot_orientation_tol,
            "cabinet_joint_change": joint_change,
            "max_articulated_joint_change": joint_tol,
            "members": member_details,
            "member_relative_position_error_m": worst_member_pos,
            "member_relative_orientation_error_rad": worst_member_rot,
            "max_member_relative_position_error_m": member_pos_tol,
            "max_member_relative_orientation_error_rad": member_rot_tol,
            "baseline_group_overlaps": [list(pair) for pair in sorted(before_group)],
            "current_group_overlaps": [list(pair) for pair in sorted(after)],
            "new_external_overlaps": [list(pair) for pair in added],
            "settle_steps_executed": 0,
        }
        # 位置与朝向分别用 m 与 rad 的门槛，不能拿位置容差去比角度。
        if (cabinet_apply_pos > apply_tol
                or cabinet_apply_rot > apply_orientation_tol
                or robot_apply_pos > robot_root_tol
                or robot_apply_rot > robot_orientation_tol):
            return InitializationCheck(valid=False, reason=REASON_APPLY_MISMATCH, details=details)
        if joint_change > joint_tol:
            return InitializationCheck(valid=False, reason=REASON_RELATION_CHANGED, details=details)
        if worst_member_pos > member_pos_tol or worst_member_rot > member_rot_tol:
            return InitializationCheck(valid=False, reason=REASON_MEMBER_RELATIVE, details=details)
        if added:
            return InitializationCheck(valid=False, reason=REASON_NEW_OVERLAP, details=details)
        return InitializationCheck(valid=True, reason=REASON_OK, details=details)

    def _check_legacy_before_settling(
        self,
        scene: SceneAccess,
        bindings: TaskBindings,
        baseline: InitializationBaseline,
        plan: InitializationPlan,
    ) -> InitializationCheck:
        """旧策略的稳定前检查：只看柜体新增外部重叠。

        输入:
          · scene: 场景访问实现。
          · bindings: 本次运行的绑定结果。
          · baseline: 改动前基线。
          · plan: 已执行的改动计划。
        输出:
          · 返回检查结果；无新增路径对时 ``valid=True``。
        失败行为:
          · 场景查询失败时抛 ``SceneBindingError``。
        """
        entity = _require_role(bindings, OPERATED_ROLE)
        after = frozenset(scene.query_external_overlaps(entity))
        before = baseline.external_overlaps.get(OPERATED_ROLE, frozenset())
        added = after - before
        details = {
            "baseline_external_overlaps": [list(pair) for pair in sorted(before)],
            "current_external_overlaps": [list(pair) for pair in sorted(after)],
            "new_external_overlaps": [list(pair) for pair in sorted(added)],
        }
        if added:
            return InitializationCheck(
                valid=False, reason=REASON_NEW_OVERLAP, details=details
            )
        return InitializationCheck(valid=True, reason=REASON_OK, details=details)

    def check_initial_state_after_settling(
        self,
        scene: SceneAccess,
        bindings: TaskBindings,
        baseline: InitializationBaseline,
        plan: InitializationPlan,
    ) -> InitializationCheck:
        """在稳定步数之后检查 Inside、根位姿与机构关节是否保持。

        输入:
          · scene: 场景访问实现。
          · bindings: 本次运行的绑定结果。
          · baseline: 改动前基线。
          · plan: 已执行的改动计划。
        输出:
          · 返回检查结果；三类误差均在容差内时 ``valid=True``。
        失败行为:
          · 场景查询失败或缺少容差参数时抛 ``SceneBindingError``
            或 ``UnsupportedInitializationStrategy``。
        """
        if self._relation_kind(plan) != RELATION_GROUP:
            return self._check_legacy_after_settling(scene, bindings, baseline, plan)
        parameters = dict(self._manifest.initialization.parameters)
        merged = dict(parameters)
        merged.update(dict(plan.sampled_offsets))
        root_tol = float(merged.get(_KEY_ROOT_TOL, 0.002))
        orientation_tol = _tolerance(merged, _KEY_MAX_ORIENTATION)
        joint_tol = float(merged.get(_KEY_JOINT_TOL, 0.002))
        robot_root_tol = _tolerance(merged, _KEY_MAX_ROBOT_ROOT)
        robot_orientation_tol = _tolerance(merged, _KEY_MAX_ROBOT_ORIENTATION)
        settle_pos_tol = _tolerance(merged, _KEY_MEMBER_SETTLE_POS)
        settle_rot_tol = _tolerance(merged, _KEY_MEMBER_SETTLE_ROT)

        cabinet = _require_role_from_baseline(baseline)
        cabinet_actual = np.asarray(
            scene.read_frame_pose_world(FrameRef(entity=cabinet)), dtype=np.float64
        )
        cabinet_root_error, cabinet_orientation_error = pose_difference(
            cabinet_actual, _target_for(plan, cabinet)
        )
        robot = baseline.entities.get(CONTROLLED_ROLE)
        robot_apply_pos = 0.0
        robot_apply_rot = 0.0
        if robot is not None and plan.robot_root_pose_world is not None:
            robot_actual = np.asarray(
                scene.read_frame_pose_world(FrameRef(entity=robot)), dtype=np.float64
            )
            robot_apply_pos, robot_apply_rot = pose_difference(
                robot_actual, plan.robot_root_pose_world
            )
        joints_now = np.asarray(
            scene.read_articulated_joint_positions(cabinet), dtype=np.float64
        )
        joint_change = float(np.max(np.abs(
            joints_now - np.asarray(baseline.joint_positions[OPERATED_ROLE], dtype=np.float64)
        )))
        members = baseline.contained_entities.get(OPERATED_ROLE, ())
        member_details = []
        worst_settle_pos = 0.0
        worst_settle_rot = 0.0
        for member in members:
            actual = np.asarray(
                scene.read_frame_pose_world(FrameRef(entity=member)), dtype=np.float64
            )
            planned_rel = relative_pose_world(_target_for(plan, cabinet), _target_for(plan, member))
            settled_rel = relative_pose_world(cabinet_actual, actual)
            settle_pos, settle_rot = pose_difference(settled_rel, planned_rel)
            worst_settle_pos = max(worst_settle_pos, settle_pos)
            worst_settle_rot = max(worst_settle_rot, settle_rot)
            member_details.append({
                "name": member.object_name,
                "settled_relative_position_change_m": settle_pos,
                "settled_relative_orientation_change_rad": settle_rot,
            })

        candidates = self._contained_candidates(scene, bindings, parameters)
        # 基线的成员是闭包（含嵌套容器内的物体），稳定后必须用同一口径复查，
        # 否则球在盒子里会被误报成"从柜体内部丢失"。
        current_contained = frozenset(self._collect_members(scene, cabinet, candidates))
        baseline_contained = frozenset(baseline.contained_entities.get(OPERATED_ROLE, ()))
        lost = sorted(ref.object_name for ref in baseline_contained - current_contained)

        robot = baseline.entities.get(CONTROLLED_ROLE)
        robot_details: dict[str, object] = {}
        robot_root_error = 0.0
        robot_orientation_error = 0.0
        if robot is not None and plan.robot_root_pose_world is not None:
            robot_actual = np.asarray(
                scene.read_frame_pose_world(FrameRef(entity=robot)), dtype=np.float64
            )
            robot_root_error, robot_orientation_error = pose_difference(
                robot_actual, plan.robot_root_pose_world
            )
            robot_details = {
                "settled_robot_root_error_m": robot_root_error,
                "settled_robot_orientation_error_rad": robot_orientation_error,
                "max_robot_root_settle_error_m": robot_root_tol,
                "max_robot_orientation_settle_error_rad": robot_orientation_tol,
            }

        details = {
            "lost_inside": lost,
            "settled_root_error_m": cabinet_root_error,
            "settled_orientation_error_rad": cabinet_orientation_error,
            "settled_joint_change": joint_change,
            "max_root_settle_error_m": root_tol,
            "max_orientation_settle_error_rad": orientation_tol,
            "max_articulated_joint_change": joint_tol,
            "members": member_details,
            "member_settle_position_change_m": worst_settle_pos,
            "member_settle_orientation_change_rad": worst_settle_rot,
            "max_member_settle_change_m": settle_pos_tol,
            "max_member_settle_orientation_change_rad": settle_rot_tol,
            **robot_details,
        }
        if lost:
            return InitializationCheck(
                valid=False, reason=REASON_RELATION_CHANGED, details=details
            )
        failed = (
            cabinet_root_error > root_tol
            or cabinet_orientation_error > orientation_tol
            or joint_change > joint_tol
            or worst_settle_pos > settle_pos_tol
            or worst_settle_rot > settle_rot_tol
        )
        if failed:
            return InitializationCheck(
                valid=False, reason=REASON_RELATION_CHANGED, details=details
            )
        if robot is not None and plan.robot_root_pose_world is not None:
            if robot_root_error > robot_root_tol or robot_orientation_error > robot_orientation_tol:
                return InitializationCheck(
                    valid=False, reason=REASON_RELATION_CHANGED, details=details
                )
        return InitializationCheck(valid=True, reason=REASON_OK, details=details)

    def _check_legacy_after_settling(
        self,
        scene: SceneAccess,
        bindings: TaskBindings,
        baseline: InitializationBaseline,
        plan: InitializationPlan,
    ) -> InitializationCheck:
        """旧策略的稳定后检查：柜体根位姿、Inside 成员与机构关节。

        输入:
          · scene: 场景访问实现。
          · bindings: 本次运行的绑定结果。
          · baseline: 改动前基线。
          · plan: 已执行的改动计划。
        输出:
          · 返回检查结果；三类误差均在容差内时 ``valid=True``。
        失败行为:
          · 场景查询失败或缺少容差参数时抛 ``SceneBindingError``
            或 ``UnsupportedInitializationStrategy``。
        """
        entity = _require_role(bindings, OPERATED_ROLE)
        parameters = dict(self._manifest.initialization.parameters)
        for key in (_KEY_ROOT_TOL, _KEY_JOINT_TOL):
            if key not in parameters:
                raise UnsupportedInitializationStrategy(f"缺少容差参数: {key}")
        root_tol = float(parameters[_KEY_ROOT_TOL])
        joint_tol = float(parameters[_KEY_JOINT_TOL])

        current_root = np.asarray(
            scene.read_frame_pose_world(FrameRef(entity=entity)), dtype=np.float64
        )
        baseline_root = np.asarray(baseline.root_poses_world[OPERATED_ROLE], dtype=np.float64)
        # 显式平移策略要求稳定后仍停在请求位姿，因此误差对"计划目标"算；没有对应更新时
        # 退回基线，等价于「没要求移动」的情形。
        expected_root = baseline_root
        for update in (plan.entity_pose_updates if plan is not None else ()):
            if update.entity.object_name == entity.object_name:
                expected_root = np.asarray(update.target_pose_world, dtype=np.float64)
                break
        root_error = float(np.linalg.norm(current_root[:3, 3] - expected_root[:3, 3]))

        current_joints = np.asarray(
            scene.read_articulated_joint_positions(entity), dtype=np.float64
        )
        baseline_joints = np.asarray(baseline.joint_positions[OPERATED_ROLE], dtype=np.float64)
        joint_change = float(np.max(np.abs(current_joints - baseline_joints)))

        candidates = self._contained_candidates(scene, bindings, parameters)
        current_contained = frozenset(scene.list_contained_entities(entity, candidates))
        baseline_contained = frozenset(baseline.contained_entities.get(OPERATED_ROLE, ()))
        lost = sorted(
            ref.object_name for ref in baseline_contained - current_contained
        )
        details = {
            "lost_inside": lost,
            "settled_root_error_m": root_error,
            "settled_joint_change": joint_change,
            "max_root_settle_error_m": root_tol,
            "max_articulated_joint_change": joint_tol,
        }
        if lost:
            return InitializationCheck(
                valid=False, reason=REASON_RELATION_CHANGED, details=details
            )
        if root_error > root_tol or joint_change > joint_tol:
            return InitializationCheck(
                valid=False, reason=REASON_RELATION_CHANGED, details=details
            )
        return InitializationCheck(valid=True, reason=REASON_OK, details=details)


def _layout_z_range(value: object) -> tuple[float, float] | None:
    """把布局上下文里的高度区间转成元组。

    输入:
      · value: ``[lo, hi]`` 形式的取值，或缺失。
    输出:
      · 有值时返回 ``(lo, hi)`` 浮点元组，缺失或空值时返回 None。
    失败行为:
      · 结构不符或非有限值时抛 ``UnsupportedInitializationStrategy``。
    """
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size != 2 or not np.isfinite(array).all():
        raise UnsupportedInitializationStrategy("布局高度区间必须是两个有限值")
    if array[0] >= array[1]:
        raise UnsupportedInitializationStrategy("布局高度区间上界必须大于下界")
    return (float(array[0]), float(array[1]))


def _layout_footprint_rects(items: object) -> tuple[FootprintRect2D, ...]:
    """把布局上下文里的足迹元数据转成角色局部足迹矩形。

    输入:
      · items: 足迹元数据序列，元素含 center_local_m、half_extents_m 与可选 z_range_m。
    输出:
      · 返回 ``FootprintRect2D`` 元组，顺序与输入一致。
    失败行为:
      · 元素缺字段或数值非法时抛 ``UnsupportedInitializationStrategy``。
    """
    rects = []
    for item in tuple(items or ()):
        try:
            center = np.asarray(item["center_local_m"], dtype=np.float64).reshape(-1)
            half = np.asarray(item["half_extents_m"], dtype=np.float64).reshape(-1)
        except KeyError as exc:
            raise UnsupportedInitializationStrategy(f"布局足迹缺少字段: {exc}") from exc
        if center.size != 2 or half.size != 2:
            raise UnsupportedInitializationStrategy("布局足迹中心与半长必须各是两个分量")
        if not np.isfinite(center).all() or not np.isfinite(half).all():
            raise UnsupportedInitializationStrategy("布局足迹数值必须有限")
        if (half <= 0).any():
            raise UnsupportedInitializationStrategy("布局足迹半长必须为正")
        rects.append(FootprintRect2D(center, half, _layout_z_range(item.get("z_range_m"))))
    return tuple(rects)


def _bounds(value: object, name: str) -> list[list[float]]:
    """校验采样区间并统一成 ``[[lo, hi], ...]``。

    输入:
      · value: 参数取值，形如 ``[[lo, hi], [lo, hi]]`` 或 ``[lo, hi]``。
      · name: 参数名。
    输出:
      · 返回二维浮点列表。
    失败行为:
      · 结构不符、非有限或出现反向区间时抛 ``UnsupportedInitializationStrategy``。
    """
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != 2:
        raise UnsupportedInitializationStrategy(f"{name} 必须是 [[lo, hi], ...] 形式")
    if not np.isfinite(array).all():
        raise UnsupportedInitializationStrategy(f"{name} 必须是有限值")
    if (array[:, 0] > array[:, 1]).any():
        raise UnsupportedInitializationStrategy(f"{name} 存在反向区间")
    return [[float(lo), float(hi)] for lo, hi in array]


def _target_for(plan: InitializationPlan, entity: EntityRef) -> np.ndarray:
    """从计划里取某实体的目标位姿。

    输入:
      · plan: 已执行的计划。
      · entity: 目标实体。
    输出:
      · 返回 (4, 4) 目标位姿副本。
    失败行为:
      · 计划里没有该实体时抛 ``SceneBindingError``。
    """
    for update in plan.entity_pose_updates:
        if update.entity == entity:
            return np.asarray(update.target_pose_world, dtype=np.float64)
    raise SceneBindingError(f"计划缺少实体位姿: {entity.object_name}")


def _require_role_from_baseline(baseline: InitializationBaseline) -> EntityRef:
    """从基线反推出被操作实体引用。

    输入:
      · baseline: 改动前实测基线。
    输出:
      · 返回被操作角色的 ``EntityRef``。
    失败行为:
      · 基线没有该角色位姿时抛 ``SceneBindingError``。
    """
    entity = baseline.entities.get(OPERATED_ROLE)
    if entity is None:
        raise SceneBindingError(
            f"基线缺少角色实体: {OPERATED_ROLE}；计划阶段不能把角色名当对象名"
        )
    return entity

def _pose_yaw(pose_world) -> float:
    """取世界位姿的偏航角。

    输入:
      · pose_world: (4, 4) 位姿。
    输出:
      · 返回 ``atan2(R[1,0], R[0,0])``，单位 rad。
    失败行为:
      · 形状不符时由 NumPy 抛 ``ValueError``。
    """
    matrix = np.asarray(pose_world, dtype=np.float64)
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def _wrap_pi(angle_rad: float) -> float:
    """把角度折到 [-π, π)。

    输入:
      · angle_rad: 任意角度，单位 rad。
    输出:
      · 返回同余角。
    失败行为:
      · 非有限值时由 NumPy 返回 nan，调用方按非法偏移处理。
    """
    wrapped = (float(angle_rad) + np.pi) % (2.0 * np.pi) - np.pi
    return float(wrapped)
