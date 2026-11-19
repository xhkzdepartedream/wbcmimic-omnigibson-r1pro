"""场景访问实现：``contracts.scene_entities.SceneAccess`` 的 OmniGibson 后端。

本模块实现 ``SceneAccess`` 全部十个方法，向任务层只暴露 ``EntityRef`` / ``FrameRef`` 等
契约类型，不泄露 OmniGibson 句柄。接触与重叠查询保留 ``(query_prim_path, filter_prim_path)``
原始粒度；对象根帧表示全部 link，不是只查根刚体；``current_only=False`` 表示自上次非物理
步以来的接触而非整段累计。资产解析覆盖 ``behavior_scope`` / ``scene_object`` /
``external_asset`` 三种来源，外部资产描述完整送入原生对象构建器。所有 OmniGibson 与 torch
依赖只在函数内使用，所有后端能力都可注入替代实现以便用假场景做行为测试。场景对象与作用域
容器在读取入口统一归一化：对象列表按 ``.name`` 建表，作用域列表按映射序列处理，屏蔽
真实后端与注入假对象之间的形态差异。绑定返回的实体名一律取自对象的实际 ``.name``，作用域语义键只用于查找，绝不充当对象名。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import degrees

import numpy as np

from wbog.contracts.scene_entities import (
    ASSET_SOURCES,
    SCENE_SCOPES,
    AssetDescription,
    EntityPoseUpdate,
    EntityRef,
    FloorPlacementCandidates,
    FrameRef,
    PredicateSpec,
    RigidBodyPathPair,
    SceneAccess,
    SceneBindingError,
    SceneEnumerationScope,
    TaskBindings,
)

#: 可按名字读取的任务谓词白名单。不按字符串执行任意代码，未知谓词一律报错。
SUPPORTED_PREDICATES = ("Open", "Inside", "OnTop", "Touching", "Overlapping")


def to_numpy(value):
    """把张量或数组转成 float64 的 NumPy 数组。

    输入:
      · value: 带 ``detach`` 的张量、带 ``tolist`` 的对象或任意可转换值。
    输出:
      · 返回 float64 的 ``np.ndarray``。
    失败行为:
      · 输入无法转换为数值数组时抛 ``TypeError`` 或 ``ValueError``。
    """
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().astype(np.float64)
    return np.asarray(value, dtype=np.float64)


def _pose_array(values):
    """把位姿分量转成 USD 写入可接受的 float32 张量。

    输入:
      · values: 一维数值序列。
    输出:
      · 返回 float32 ``torch.Tensor``；torch 不可用时返回 float32 NumPy 数组。
    失败行为:
      · 值非数值时由底层转换抛错。
    """
    import numpy as np

    array = np.asarray(values, dtype=np.float32)
    try:
        import torch
    except ImportError:  # 离线测试环境没有 torch
        return array
    return torch.tensor(array, dtype=torch.float32)


def quaternion_xyzw_to_wxyz(quat):
    """把 (x, y, z, w) 四元数转成 (w, x, y, z) 顺序。

    输入:
      · quat: 长度为 4 的四元数，顺序为 (x, y, z, w)。
    输出:
      · 返回 float64 数组，顺序为 (w, x, y, z)。
    失败行为:
      · 输入长度不是 4 时由 NumPy 广播规则抛出异常。
    """
    q = np.asarray(quat, dtype=np.float64)
    return np.array([q[3], q[0], q[1], q[2]])


def quaternion_wxyz_to_xyzw(quat):
    """把 (w, x, y, z) 四元数转成 (x, y, z, w) 顺序。

    输入:
      · quat: 长度为 4 的四元数，顺序为 (w, x, y, z)。
    输出:
      · 返回 float64 数组，顺序为 (x, y, z, w)。
    失败行为:
      · 输入长度不是 4 时由 NumPy 广播规则抛出异常。
    """
    q = np.asarray(quat, dtype=np.float64)
    return np.array([q[1], q[2], q[3], q[0]])


def pose_matrix_from_xyzw(position, quat_xyzw):
    """用平移加 (x, y, z, w) 四元数构造 4x4 刚体变换矩阵。

    输入:
      · position: 长度为 3 的平移，单位 m。
      · quat_xyzw: 长度为 4 的四元数，顺序为 (x, y, z, w)。
    输出:
      · 返回 (4, 4) float64 刚体变换矩阵。
    失败行为:
      · 四元数零模或输入形状不符时抛出线性代数相关异常。
    """
    w, x, y, z = quaternion_xyzw_to_wxyz(quat_xyzw)
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    if norm == 0:
        raise ValueError("zero quaternion")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(position, dtype=np.float64)
    return matrix


def pose_to_quaternion_wxyz(matrix):
    """从 4x4 刚体变换矩阵提取平移与 (w, x, y, z) 四元数。

    输入:
      · matrix: 形状 (4, 4) 的有限刚体变换。
    输出:
      · 返回 ``(position, quaternion_wxyz)``，均为 float64 数组。
    失败行为:
      · 矩阵形状不符、迹导致负数开方或旋转退化时抛 ``ValueError``。
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("pose must be a finite 4x4 matrix")
    rotation = matrix[:3, :3]
    trace = np.trace(rotation)
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        w = 0.25 * s
        x = (rotation[2, 1] - rotation[1, 2]) / s
        y = (rotation[0, 2] - rotation[2, 0]) / s
        z = (rotation[1, 0] - rotation[0, 1]) / s
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2
        w = (rotation[2, 1] - rotation[1, 2]) / s
        x = 0.25 * s
        y = (rotation[0, 1] + rotation[1, 0]) / s
        z = (rotation[0, 2] + rotation[2, 0]) / s
    elif rotation[1, 1] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2
        w = (rotation[0, 2] - rotation[2, 0]) / s
        x = (rotation[0, 1] + rotation[1, 0]) / s
        y = 0.25 * s
        z = (rotation[1, 2] + rotation[2, 1]) / s
    else:
        s = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2
        w = (rotation[1, 0] - rotation[0, 1]) / s
        x = (rotation[0, 2] + rotation[2, 0]) / s
        y = (rotation[1, 2] + rotation[2, 1]) / s
        z = 0.25 * s
    quaternion = np.array([w, x, y, z], dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    return matrix[:3, 3].copy(), quaternion


class OmniGibsonSceneAccess:
    """``SceneAccess`` 的 OmniGibson 实现，可用注入的假后端做离线行为测试。

    构造参数中的 ``scene_objects`` / ``behavior_scopes`` 显式给出对象注册表时优先使用，
    否则从 ``env.scene.objects`` / ``env.task.object_scopes`` 惰性获取；``external_asset_builder``、
    ``overlap_probe``、``contact_probe``、``inside_probe`` 可注入替代实现，缺省走真实 OG 后端。
    """

    def __init__(self, env=None, og=None, torch=None, *, scene_objects=None,
                 behavior_scopes=None, external_asset_builder=None,
                 overlap_probe=None, contact_probe=None, inside_probe=None):
        """用 OmniGibson 会话句柄或注入的假后端构造场景访问实现。

        输入:
          · env / og / torch: 真实会话句柄，离线测试可省略。
          · scene_objects: 可选的对象名到对象注册表，或按 ``.name`` 建表的对象列表。
          · behavior_scopes: 可选的作用域映射或作用域映射序列，映射键仅作注入形式保留。
          · external_asset_builder: 可选的 ``(name, config) -> 对象`` 外部资产构建器。
          · overlap_probe: 可选的 ``(对象) -> set[(link_path, body)]`` 原始重叠探针。
          · contact_probe: 可选的 ``(手, 目标集合, current_only) -> 路径对元组`` 接触探针。
          · inside_probe: 可选的 ``(容器对象, 候选对象) -> bool`` 内部关系探针。
        输出:
          · 返回已配置好的场景访问实现。
        失败行为:
          · 构造过程不触碰重量级依赖，正常情况下不抛异常。
        """
        self.env = env
        self.og = og
        self.th = torch
        self._scene_objects = scene_objects
        self._behavior_scopes = behavior_scopes
        self._external_objects = {}
        self._external_asset_builder = external_asset_builder
        self._overlap_probe = overlap_probe
        self._contact_probe = contact_probe
        self._inside_probe = inside_probe

    # ------------------------------------------------------------------ 注册表
    @staticmethod
    def _normalize_objects(objects):
        """把对象容器归一化为 ``对象名 -> 对象`` 的映射副本。

        输入:
          · objects: 对象名到对象的映射，或每个对象带 ``.name`` 的序列。
        输出:
          · 返回对象名到对象句柄的字典；输入映射返回浅拷贝，输入序列按 ``.name`` 建表。
        失败行为:
          · 序列元素缺少 ``.name`` 或名字为空时抛 ``SceneBindingError``，不用 ``str`` 兜底。
        """
        if isinstance(objects, Mapping):
            return dict(objects)
        normalized = {}
        for obj in objects:
            name = getattr(obj, "name", None)
            if not isinstance(name, str) or not name:
                raise SceneBindingError("scene object without a name")
            normalized[name] = obj
        return normalized

    @staticmethod
    def _normalize_scope_mapping(scope):
        """把单个作用域归一化为 ``对象名 -> 对象`` 的映射。

        输入:
          · scope: 作用域映射，或带 ``.objects`` 属性的作用域对象，``.objects`` 可为映射或对象列表。
        输出:
          · 返回作用域映射；带 ``.objects`` 时取其内容，列表按对象 ``.name`` 建表。
        失败行为:
          · 作用域既不是映射也没有可用的 ``.objects`` 时抛 ``SceneBindingError``。
        """
        if isinstance(scope, Mapping):
            return scope
        objects = getattr(scope, "objects", None)
        if isinstance(objects, Mapping):
            return objects
        if isinstance(objects, Sequence) and not isinstance(objects, (str, bytes)):
            return OmniGibsonSceneAccess._normalize_objects(objects)
        raise SceneBindingError("behavior scope is not a mapping")

    def _robot_named(self, name):
        """按实际名字查场景机器人。

        输入:
          · name: 机器人对象名。
        输出:
          · 返回命中的机器人句柄；没有会话或没有同名机器人时返回 None。
        失败行为:
          · 机器人容器形态非法时返回 None，不抛错。
        """
        if self.env is None or not hasattr(self.env, "scene"):
            return None
        robots = getattr(self.env.scene, "robots", None)
        if not robots:
            return None
        for robot in robots:
            if getattr(robot, "name", None) == name:
                return robot
        return None

    def _objects(self):
        """取得当前场景归一化的 ``对象名 -> 对象`` 注册表。

        输入:
          · 无参数。
        输出:
          · 返回对象名到对象句柄的映射；没有场景时返回空字典。
        失败行为:
          · 对象列表元素缺少有效名字时抛 ``SceneBindingError``；无场景时返回空字典。
        """
        if self._scene_objects is not None:
            return self._normalize_objects(self._scene_objects)
        if self.env is not None and hasattr(self.env, "scene"):
            objects = getattr(self.env.scene, "objects", None)
            if objects is not None:
                return self._normalize_objects(objects)
        return {}

    def _scope_mappings(self):
        """取得 BEHAVIOR 任务作用域映射序列。

        输入:
          · 无参数。
        输出:
          · 返回 ``(作用域映射, ...)`` 元组；映射注入取 ``values()``，序列注入保持原顺序，
            元素带 ``.objects`` 时取其映射；没有任务时返回空元组。
        失败行为:
          · 注入形态非法或元素既不是映射也无 ``.objects`` 时抛 ``SceneBindingError``。
        """
        source = self._behavior_scopes
        if source is None and self.env is not None and hasattr(self.env, "task"):
            source = getattr(self.env.task, "object_scopes", None)
        if source is None:
            return ()
        if isinstance(source, Mapping):
            return tuple(self._normalize_scope_mapping(scope) for scope in source.values())
        return tuple(self._normalize_scope_mapping(scope) for scope in source)


    def _keyed_scope_mappings(self):
        """取得作用域键到归一化作用域映射的字典，供按名称枚举使用。

        输入:
          · 无参数。
        输出:
          · 返回作用域键到作用域映射的字典；序列形态使用 ``scope_0`` 形式的合成键。
        失败行为:
          · 作用域元素既不是映射也无 ``.objects`` 时抛 ``SceneBindingError``。
        """
        source = self._behavior_scopes
        if source is None and self.env is not None and hasattr(self.env, "task"):
            source = getattr(self.env.task, "object_scopes", None)
        if source is None:
            return {}
        if isinstance(source, Mapping):
            return {key: self._normalize_scope_mapping(scope)
                    for key, scope in source.items()}
        return {f"scope_{index}": self._normalize_scope_mapping(scope)
                for index, scope in enumerate(source)}

    @staticmethod
    def _require_actual_name(obj, context):
        """读取对象句柄的实际 ``.name`` 并要求是非空字符串。

        输入:
          · obj: 待读取名称的对象句柄或 None。
          · context: 写进错误信息的上下文描述字符串。
        输出:
          · 返回对象的非空实际名称字符串。
        失败行为:
          · obj 为 None、缺少 ``.name`` 或名称为空时抛 ``SceneBindingError``。
        """
        name = getattr(obj, "name", None)
        if not isinstance(name, str) or not name:
            raise SceneBindingError(f"{context}: object has no valid name")
        return name

    def _scope_selector_hits(self, selector):
        """收集所有作用域中 selector 键对应的对象值，而不是键本身。

        输入:
          · selector: 作用域映射里的键。
        输出:
          · 返回命中对象值的列表，顺序沿用作用域映射顺序。
        失败行为:
          · 作用域形态非法时由 ``_scope_mappings`` 抛 ``SceneBindingError``。
        """
        return [scope[selector] for scope in self._scope_mappings()
                if selector in scope]

    def _scope_objects_named(self, name):
        """收集所有作用域里实际名称为 name 的对象句柄。

        输入:
          · name: 目标实际对象名。
        输出:
          · 返回名称等于 name 的对象句柄列表，可含同一句柄的重复项。
        失败行为:
          · 作用域形态非法时由 ``_scope_mappings`` 抛 ``SceneBindingError``。
        """
        found = []
        for scope in self._scope_mappings():
            for obj in scope.values():
                if obj is not None and getattr(obj, "name", None) == name:
                    found.append(obj)
        return found

    def _resolve_object(self, entity):
        """把 ``EntityRef`` 解析成已注册的对象句柄。

        输入:
          · entity: 已绑定的实体引用，其 ``object_name`` 为对象实际名称。
        输出:
          · 返回对应对象句柄；注册表键与实际名称不一致时按对象 ``.name`` 兜底查找。
        失败行为:
          · 对象未注册且无同名对象时抛 ``SceneBindingError``。
        """
        name = entity.object_name
        if name in self._external_objects:
            return self._external_objects[name]
        objects = self._objects()
        if name in objects:
            return objects[name]
        for obj in objects.values():
            if obj is not None and getattr(obj, "name", None) == name:
                return obj
        robot = self._robot_named(name)
        if robot is not None:
            return robot
        raise SceneBindingError(f"object not found: {name}")

    def read_entity_collision_aabbs(self, entity):
        """读实体下有碰撞几何的刚体世界 AABB。

        算法与依据:
          · OG 的 ``RigidPrim.aabb`` 由 ``collision_boundary_points_world`` 求得，
            即真实碰撞几何的世界轴对齐包络；没有碰撞网格的 link 直接跳过，不当障碍。
        输入:
          · entity: 已绑定的实体引用。
        输出:
          · 刚体路径到 ``(aabb_lo, aabb_hi)`` 的映射，均为世界系 float64 数组。
        失败行为:
          · 实体无法解析时抛 ``SceneBindingError``；AABB 读取失败时向上抛出。
        """
        import numpy as np

        obj = self._resolve_object(entity)
        result = {}
        for link in getattr(obj, "links", {}).values():
            if not getattr(link, "collision_meshes", None):
                continue
            lo, hi = link.aabb

            def as_array(value):
                """把 OG 张量或数组转成 numpy float64 一维数组。

                输入:
                  · value: 张量或数组。
                输出:
                  · float64 numpy 数组。
                失败行为:
                  · 无；非张量直接交给 numpy 转换。
                """
                if hasattr(value, "detach"):
                    value = value.detach()
                if hasattr(value, "cpu"):
                    value = value.cpu()
                return np.asarray(value, dtype=np.float64)

            result[str(link.prim_path)] = (as_array(lo), as_array(hi))
        return result

    def _object_for_frame(self, frame):
        """解析帧所属对象并确认根或 link 可读。

        输入:
          · frame: 待解析的坐标系。
        输出:
          · 返回 ``(对象, link_or_None)``。
        失败行为:
          · 实体未绑定或 link 不存在时抛 ``SceneBindingError``。
        """
        obj = self._resolve_object(frame.entity)
        link = None
        if frame.link_name is not None:
            links = getattr(obj, "links", {})
            if frame.link_name not in links:
                raise SceneBindingError(
                    f"link {frame.link_name!r} not found on {frame.entity.object_name!r}"
                )
            link = links[frame.link_name]
        return obj, link

    def _as_backend_array(self, values):
        """把数组转成后端可接受的张量或 NumPy 数组。

        输入:
          · values: 一维数值序列。
        输出:
          · 若已注入 torch 则返回张量，否则返回 float32 NumPy 数组。
        失败行为:
          · 数值非法时由底层转换抛出异常。
        """
        if self.th is not None:
            return self.th.tensor(values, dtype=self.th.float32)
        return np.asarray(values, dtype=np.float32)

    # ------------------------------------------------------------------ 契约方法
    def resolve_scene_entity(self, description: AssetDescription) -> EntityRef:
        """按资产描述唯一解析出实体。

        输入:
          · description: 含来源、选择子与外部原生配置的解析请求。
        输出:
          · 返回唯一的 ``EntityRef``；其 ``object_name`` 一律取解析到对象的实际 ``.name``，表键与对象名不一致时以对象 ``.name`` 为准。
        失败行为:
          · 来源不受支持、作用域内为空或不唯一、对象名不存在、外部资产缺原生配置或重名时
            抛 ``SceneBindingError``。
        """
        source = description.source
        selector = description.selector
        if source not in ASSET_SOURCES:
            raise SceneBindingError(f"unsupported asset source: {source}")
        if source == "behavior_scope":
            hits = self._scope_selector_hits(selector)
            if not hits:
                raise SceneBindingError(f"behavior scope object not found: {selector}")
            if len(hits) != 1:
                raise SceneBindingError(f"ambiguous behavior scope object: {selector}")
            obj = hits[0]
            name = self._require_actual_name(obj, f"behavior scope {selector}")
            owners = {id(candidate) for candidate in self._scope_objects_named(name)}
            if len(owners) > 1:
                raise SceneBindingError(f"ambiguous behavior scope object: {name}")
            return EntityRef(object_name=name)
        if source == "scene_object":
            objects = self._objects()
            if selector not in objects:
                # 机器人在 OmniGibson 里注册在 ``scene.robots``，不在 ``scene.objects``；
                # 只有按名精确命中才接受，不按类别猜对象。
                robot = self._robot_named(selector)
                if robot is None:
                    raise SceneBindingError(f"scene object not found: {selector}")
                return EntityRef(object_name=self._require_actual_name(robot, f"scene robot {selector}"))
            name = self._require_actual_name(objects[selector], f"scene object {selector}")
            return EntityRef(object_name=name)
        config = description.native_object_config
        if config is None or not hasattr(config, "keys"):
            raise SceneBindingError(f"external asset requires a native object config: {selector}")
        if selector in self._objects() or selector in self._external_objects:
            raise SceneBindingError(f"duplicate object name: {selector}")
        if self._external_asset_builder is None:
            raise SceneBindingError(f"no external asset builder configured for: {selector}")
        built = self._external_asset_builder(selector, config)
        if built is None:
            raise SceneBindingError(f"external asset builder returned nothing: {selector}")
        self._external_objects[selector] = built
        return EntityRef(object_name=selector)

    def validate_frame_reference(self, frame: FrameRef) -> None:
        """确认指定根或 link 可读。

        输入:
          · frame: 待校验的坐标系。
        输出:
          · 校验通过时静默返回。
        失败行为:
          · 实体未绑定或 link 不存在时抛 ``SceneBindingError``。
        """
        self._object_for_frame(frame)

    def read_frame_pose_world(self, frame: FrameRef) -> np.ndarray:
        """读取坐标系的实际世界位姿。

        输入:
          · frame: 目标坐标系。
        输出:
          · 返回形状 (4, 4) 的 float64 刚体变换。
        失败行为:
          · 坐标系不可读时抛 ``SceneBindingError``，不以单位矩阵代替缺失位姿。
        """
        obj, link = self._object_for_frame(frame)
        target = link if link is not None else obj
        if not hasattr(target, "get_position_orientation"):
            raise SceneBindingError(f"pose not readable for frame: {frame}")
        position, orientation = target.get_position_orientation()
        return pose_matrix_from_xyzw(to_numpy(position), to_numpy(orientation))

    def read_articulated_joint_positions(self, entity: EntityRef) -> np.ndarray:
        """读取一个关节对象按既定顺序排列的关节位置。

        输入:
          · entity: 关节对象。
        输出:
          · 返回一维 float64 关节位置数组。
        失败行为:
          · 对象不可读或不是关节对象时抛 ``SceneBindingError``。
        """
        obj = self._resolve_object(entity)
        if not hasattr(obj, "get_joint_positions"):
            raise SceneBindingError(f"object is not articulated: {entity.object_name}")
        return to_numpy(obj.get_joint_positions())

    def query_hand_contact_pairs(
        self, end_effector: str, frame: FrameRef, current_only: bool = True
    ) -> tuple[RigidBodyPathPair, ...]:
        """查询指定手与指定对象或 link 之间的接触对。

        输入:
          · end_effector: ``left`` 或 ``right``。
          · frame: 查询目标；对象根帧表示该对象全部 link。
          · current_only: True 只看当前物理步，False 取自上次非物理步以来的接触。
        输出:
          · 返回保留原始粒度的 ``RigidBodyPathPair`` 元组；无接触时为空元组。
        失败行为:
          · 手标识非法、目标不可读或后端不支持接触查询时抛 ``SceneBindingError``。
        """
        if end_effector not in ("left", "right"):
            raise SceneBindingError(f"unsupported end effector: {end_effector}")
        obj, link = self._object_for_frame(frame)
        target = link if link is not None else obj
        if self._contact_probe is not None:
            return tuple(self._contact_probe(end_effector, [target], current_only))
        return self._default_contact_probe(end_effector, target, current_only)

    def _default_contact_probe(self, end_effector, target, current_only):
        """用 OG 的 ``RigidContactAPI`` 读取接触对。

        输入:
          · end_effector: ``left`` 或 ``right``。
          · target: 对象句柄（根帧）或 link 句柄。
          · current_only: 是否只看当前物理步。
        输出:
          · 返回 ``RigidBodyPathPair`` 元组。
        失败行为:
          · OG 接触查询不可用时抛 ``SceneBindingError``。
        """
        from omnigibson.utils.usd_utils import RigidContactAPI

        # ``RigidContactAPI`` 接受 link 句柄集合；传名字会静默返回空接触。
        hand_links = {
            link for name, link in self.robot_links().items()
            if name.startswith(end_effector) and ("gripper" in name or "eef" in name)
        }
        if not hand_links:
            raise SceneBindingError(f"no hand links for {end_effector}")
        pairs = RigidContactAPI.get_contact_pairs(
            0, hand_links, {target}, current_only=current_only
        )
        return tuple((str(a), str(b)) for a, b in pairs)

    def robot_links(self):
        """取得会话中机器人的全部 link。

        输入:
          · 无参数。
        输出:
          · 返回 ``link 名 -> link`` 的字典。
        失败行为:
          · 无会话或无机器人时返回空字典。
        """
        if self.env is not None and hasattr(self.env, "scene"):
            robots = getattr(self.env.scene, "robots", None)
            if robots:
                return robots[0].links
        return {}

    def query_external_overlaps(self, entity: EntityRef) -> set[RigidBodyPathPair]:
        """查询与指定实体发生外部重叠的刚体路径对。

        输入:
          · entity: 被检查实体。
        输出:
          · 返回剔除自身 link 后、按 ``(link.prim_path, body)`` 去重的路径对集合。
        失败行为:
          · 实体没有碰撞几何时抛 ``SceneBindingError``，不返回空集合冒充“已检查”。
        """
        obj = self._resolve_object(entity)
        own = {getattr(link, "prim_path", None) for link in getattr(obj, "links", {}).values()}
        has_geometry = any(getattr(link, "collision_meshes", None)
                           for link in getattr(obj, "links", {}).values())
        if not has_geometry:
            raise SceneBindingError(f"no collision geometry for {entity.object_name}")
        raw = self._overlap_probe(obj) if self._overlap_probe is not None else self._default_overlap_probe(obj)
        return {(link_path, body) for link_path, body in raw if body not in own}

    def _default_overlap_probe(self, obj):
        """用 OG 物理后端枚举对象各 link 碰撞几何的重叠刚体。

        输入:
          · obj: 被查询对象。
        输出:
          · 返回 ``(link_path, body)`` 原始路径对集合。
        失败行为:
          · 未查到任何碰撞几何时抛 ``SceneBindingError``。
        """
        import omnigibson as og
        import omnigibson.lazy as lazy

        hits = set()
        meshes = 0
        for link in obj.links.values():
            for geom in link.collision_meshes.values():
                path = geom.prim_path
                link_path = link.prim_path

                def report(hit, link_path=link_path):
                    """把一个物理命中转成路径对并加入重叠集合。

                    输入:
                      · hit: OG 后端返回的刚体命中。
                      · link_path: 当前被查询 link 的 prim 路径。
                    输出:
                      · 返回 True 以继续后端枚举。
                    失败行为:
                      · 命中无刚体时忽略，不抛异常。
                    """
                    body = str(hit.rigid_body)
                    if body:
                        hits.add((link_path, body))
                    return True

                mesh_id = lazy.pxr.PhysicsSchemaTools.encodeSdfPath(path)
                if geom.prim.GetTypeName() == "Mesh":
                    og.sim.physics_backend.overlap_mesh(*mesh_id, reportFn=report)
                else:
                    og.sim.physics_backend.overlap_shape(*mesh_id, reportFn=report)
                meshes += 1
        if meshes == 0:
            raise SceneBindingError(f"no collision geometry for {obj}")
        return hits

    def list_contained_entities(
        self, entity: EntityRef, candidate_entities: Sequence[EntityRef]
    ) -> tuple[EntityRef, ...]:
        """在显式候选集合内查询位于实体内部的成员。

        输入:
          · entity: 容器实体。
          · candidate_entities: 由任务绑定提供的候选实体序列。
        输出:
          · 返回满足 Inside 关系的实体元组，顺序沿用候选顺序。
        失败行为:
          · 缺少 Inside 语义能力或实体不可读时抛 ``SceneBindingError``。
        """
        container = self._resolve_object(entity)
        result = []
        for candidate_ref in candidate_entities:
            candidate = self._resolve_object(candidate_ref)
            if self._inside_probe is not None:
                inside = bool(self._inside_probe(container, candidate))
            else:
                inside = self._default_inside_check(container, candidate)
            if inside:
                result.append(candidate_ref)
        return tuple(result)

    def _default_inside_check(self, container, candidate):
        """用 OG 的 Inside 对象状态判断候选是否在容器内部。

        输入:
          · container: 容器对象。
          · candidate: 候选对象。
        输出:
          · 返回布尔值；候选不支持 Inside 时返回 False。
        失败行为:
          · Inside 状态不可导入时抛 ``SceneBindingError``。
        """
        try:
            from omnigibson.object_states import Inside
        except Exception as exc:  # noqa: BLE001
            raise SceneBindingError(f"Inside state unavailable: {exc}") from exc
        states = getattr(candidate, "states", {})
        if Inside not in states:
            return False
        return bool(states[Inside].get_value(container))

    def read_task_predicate(
        self, predicate_spec: PredicateSpec, bindings: TaskBindings
    ) -> bool:
        """读取配置声明的任务谓词当前取值。

        输入:
          · predicate_spec: 谓词名与参与帧。
          · bindings: 当前运行的绑定结果。
        输出:
          · 返回布尔值。
        失败行为:
          · 谓词未支持、参与帧无法解析或状态能力缺失时抛 ``SceneBindingError``。
        """
        name = predicate_spec.name
        if name not in SUPPORTED_PREDICATES:
            raise SceneBindingError(f"unsupported predicate: {name}")
        subject, _ = self._object_for_frame(predicate_spec.subject)
        from omnigibson import object_states

        state_cls = getattr(object_states, name, None)
        if state_cls is None:
            raise SceneBindingError(f"predicate state not available: {name}")
        states = getattr(subject, "states", {})
        if state_cls not in states:
            raise SceneBindingError(f"subject does not support predicate: {name}")
        if predicate_spec.object is None:
            return bool(states[state_cls].get_value())
        other, _ = self._object_for_frame(predicate_spec.object)
        return bool(states[state_cls].get_value(other))

    def read_floor_placement_candidates(
        self, room_instance: str, clearance_m: float
    ) -> FloorPlacementCandidates:
        """从会话已加载的房间实例图与障碍通行图筛出空闲地面候选点。

        算法与依据:
          · 通行图取 ``scene.trav_map.floor_map[floor]``，房间掩码取
            ``scene.seg_map.room_ins_map``，两者都是方形栅格；分辨率不同时把房间掩码按
            最近邻缩放到通行图尺寸，不混用两套分辨率。
          · 掩码 = (通行图非零) 且 (房间实例 id 相同)；对掩码做欧氏距离变换，
            保留到最近障碍／房间边界距离严格大于 ``clearance_m`` 的格点。
          · 世界坐标由 ``trav_map.map_to_world`` 给出：它按
            ``flip((pixel - map_size / 2) * resolution)`` 同时处理行列翻转与半格偏移，
            因此调用方不能自己按行列当世界 xy。
          · 不使用 OmniGibson 里带全局 torch 随机状态的
            ``get_random_point_by_room_instance``。
        输入:
          · room_instance: 房间实例名，例如 ``living_room_0``。
          · clearance_m: 二维收缩半径，单位 m。
        输出:
          · 返回 ``FloorPlacementCandidates``；没有格点可用时返回空 (0, 2) 数组。
        失败行为:
          · 会话没有房间图或通行图、房间名不存在、房间掩码形状非法或参数非有限时抛
            ``SceneBindingError``。
        """
        if not isinstance(room_instance, str) or not room_instance:
            raise SceneBindingError("room_instance must be a non-empty string")
        clearance = float(clearance_m)
        if not np.isfinite(clearance) or clearance < 0:
            raise SceneBindingError("clearance_m must be a non-negative finite number")
        scene = getattr(self.env, "scene", None) if self.env is not None else None
        trav_map = getattr(scene, "trav_map", None) if scene is not None else None
        seg_map = getattr(scene, "seg_map", None) if scene is not None else None
        if trav_map is None or seg_map is None:
            raise SceneBindingError("当前后端没有房间／通行图能力，不能做房间级初态采样")
        room_names = getattr(seg_map, "room_ins_name_to_ins_id", None) or {}
        if room_instance not in room_names:
            raise SceneBindingError(f"房间实例不存在: {room_instance}")
        instance_id = int(room_names[room_instance])

        trav_grid = self._map_grid(getattr(trav_map, "floor_map", None), 0)
        room_grid = self._map_grid(getattr(seg_map, "room_ins_map", None), None)
        resolution = float(getattr(trav_map, "map_resolution", 0.1))
        if not np.isfinite(resolution) or resolution <= 0:
            raise SceneBindingError("地图分辨率非法")
        if room_grid.shape != trav_grid.shape:
            room_grid = self._resize_nearest(room_grid, trav_grid.shape)

        mask = (trav_grid >= 255) & (room_grid == instance_id)
        from scipy.ndimage import distance_transform_edt

        distance = distance_transform_edt(mask)
        keep = distance > (clearance / resolution)
        rows, cols = np.nonzero(keep)
        xy_world = self._map_pixels_to_world(trav_map, rows, cols)
        return FloorPlacementCandidates(
            room_instance=room_instance,
            xy_world_m=xy_world,
            grid_resolution_m=resolution,
            clearance_m=clearance,
            source_description={
                "traversability_map": "scene.trav_map.floor_map[0]",
                "room_instance_map": "scene.seg_map.room_ins_map",
                "world_mapping": "trav_map.map_to_world: flip((pixel - map_size/2) * resolution)",
                "map_size": int(trav_grid.shape[0]),
                "mask_rule": "trav >= 255 and room instance id; keep euclidean distance to blocked cell > clearance_m",
                "clearance_pixels": clearance / resolution,
            },
        )

    #: 二维布局里判定 link 接触地面的世界高度阈值，单位 m。
    #: 实测柜体底座下界约 -0.0004 m、轮毂下界约 0.005 m，闭合抽屉下界约 0.037 m；
    #: 0.025 m 能区分"贴地"与"悬空"，不把抽屉当成支撑足迹。
    GROUND_CONTACT_HEIGHT_M = 0.025

    #: 二维布局里参与障碍判定的最高世界高度，单位 m；更高的 link 不再参与平面排斥。
    LAYOUT_MAX_OBSTACLE_HEIGHT_M = 1.6

    def _room_object_names(self, room_instance):
        """把场景对象按房间归属分成"本房间／未标注／其它房间"三组。

        算法与依据:
          · 直接用 OmniGibson 对象的 ``in_rooms`` 标注：BEHAVIOR 场景给每个对象登记所属房间实例名。
          · 标注为空字符串（``['']``）或为空列表的对象是跨房间结构件，例如墙、屋顶，墙体本身是
            房间边界，必须保留为障碍，因此与"未标注"一起归入保留组。
          · 标注了别的房间且不含目标房间的对象，其几何与本次候选不可能相交，提前排除。
        输入:
          · room_instance: 房间实例名，例如 ``living_room_0``。
        输出:
          · 返回 ``(kept_names, other_room_names)`` 两个集合；两个集合互不重叠。
        失败行为:
          · 对象注册表不可读时由 ``_objects`` 抛 ``SceneBindingError``。
        """
        kept, other = set(), set()
        for name, obj in self._objects().items():
            assignments = getattr(obj, "in_rooms", None) or ()
            labeled = {str(item) for item in assignments if item}
            if labeled and room_instance not in labeled:
                other.add(str(name))
            else:
                kept.add(str(name))
        return kept, other

    def prepare_room_layout_context(
        self,
        room_instance,
        bindings=None,
        object_clearance_m=0.35,
        robot_clearance_m=0.25,
        excluded_object_names=(),
    ):
        """一次性准备房间二维布局数据，供同一批次候选复用。

        算法与依据:
          · 支撑点直接复用 ``read_floor_placement_candidates``，它已经把通行图与房间掩码
            相交并按各自 clearance 做欧氏腐蚀。
          · 角色足迹按 link 逐条构造：取该 link 世界轴对齐包围盒的八个角点，用角色源根位姿
            的旋转逆变换回根局部系，再取局部轴对齐包围矩形；高度区间保留世界 z 上下界。
            单个 link 的包围盒在任意候选偏航下仍包含真实碰撞几何，因此这是保守足迹。
          · 接地足迹取高度下界不超过 ``GROUND_CONTACT_HEIGHT_M`` 的 link；抽屉、手臂等悬空
            足迹只参与碰撞与房间边界排斥，不要求落在支撑区内。
          · 障碍按场景对象逐条碰撞几何构造世界轴对齐矩形（偏航 0），保留与角色足迹世界高度
            区间相交、且不是薄地板块的几何；薄地板块（最大高度不超过 0.02 m）与地板、天花板、
            房间壳按规则跳过，因为角色本来就站在它们上面。
        输入:
          · room_instance: 房间实例名。
          · bindings: 任务绑定，提供被操作角色与机器人角色。
          · object_clearance_m / robot_clearance_m: 地图腐蚀半径，单位 m。
          · excluded_object_names: 随组搬移的成员对象名，它们不是障碍。
        输出:
          · 返回可 JSON 序列化的 ``RoomLayoutContext``。
        失败行为:
          · 房间图缺失、角色缺失、角色没有碰撞几何或没有可用支撑点时抛 ``SceneBindingError``。
        """
        import numpy as np

        from wbog.contracts.scene_entities import EntityRef, FrameRef, RoomLayoutContext

        domains = {
            "object": self.read_floor_placement_candidates(room_instance, object_clearance_m),
            "robot": self.read_floor_placement_candidates(room_instance, robot_clearance_m),
        }
        if any(np.asarray(domain.xy_world_m).shape[0] == 0 for domain in domains.values()):
            raise SceneBindingError("房间二维支撑点为空")

        role_entities = {}
        for role in ("operated_object", "controlled_robot"):
            entity = getattr(bindings, "entities", {}).get(role)
            if entity is None:
                raise SceneBindingError(f"二维布局需要角色 {role}")
            role_entities[role] = entity

        object_footprints = self._entity_layout_footprints(role_entities["operated_object"])
        robot_footprints = self._entity_layout_footprints(role_entities["controlled_robot"])
        object_ground = tuple(
            item for item in object_footprints
            if item["z_range_m"][0] <= self.GROUND_CONTACT_HEIGHT_M
        )
        robot_ground = tuple(
            item for item in robot_footprints
            if item["z_range_m"][0] <= self.GROUND_CONTACT_HEIGHT_M
        )
        if not object_ground or not robot_ground:
            raise SceneBindingError("二维布局缺少接地足迹，无法判断支撑覆盖")

        role_boxes = object_footprints + robot_footprints
        height_low = min(item["z_range_m"][0] for item in role_boxes)
        height_high = min(
            max(item["z_range_m"][1] for item in role_boxes),
            self.LAYOUT_MAX_OBSTACLE_HEIGHT_M,
        )

        skip_names = {getattr(entity, "object_name", None) for entity in role_entities.values()}
        skip_names |= {str(name) for name in excluded_object_names}
        kept_names, other_room_names = self._room_object_names(room_instance)
        obstacles = []
        skipped_flat = 0
        skipped_height = 0
        skipped_other_room = 0
        # 对象注册表统一走 ``_objects()``：显式注入与真实 ``env.scene.objects`` 同一入口，
        # 机器人注册在 ``scene.robots`` 的差异已在那里处理。
        for name in self._objects():
            if not name or name in skip_names:
                continue
            if name in other_room_names:
                skipped_other_room += 1
                continue
            if str(name).startswith(("floors_", "floor_", "ceilings_", "ceiling_", "rooms_", "ground_")):
                continue
            try:
                boxes = self.read_entity_collision_aabbs(EntityRef(object_name=name))
            except Exception:
                continue
            lows = [np.asarray(lo, dtype=np.float64) for lo, _ in boxes.values()]
            highs = [np.asarray(hi, dtype=np.float64) for _, hi in boxes.values()]
            if not lows:
                continue
            object_low = float(np.min([low[2] for low in lows]))
            object_high = float(np.max([high[2] for high in highs]))
            if object_high <= 0.02:
                skipped_flat += 1
                continue
            if object_high <= height_low or object_low >= height_high:
                skipped_height += 1
                continue
            for path, (lo, hi) in sorted(boxes.items()):
                low = np.asarray(lo, dtype=np.float64)
                high = np.asarray(hi, dtype=np.float64)
                half = (high[:2] - low[:2]) / 2.0
                low = np.asarray(lo, dtype=np.float64)
                high = np.asarray(hi, dtype=np.float64)
                half = (high[:2] - low[:2]) / 2.0
                if float(np.max(half)) < 0.02:
                    continue
                z_low = max(float(low[2]), height_low)
                z_high = min(float(high[2]), height_high)
                if z_high <= z_low:
                    continue
                obstacles.append({
                    "name": str(name),
                    "link": str(path).rsplit("/", 1)[-1],
                    "center_world_m": [float(v) for v in (low[:2] + high[:2]) / 2.0],
                    "half_extents_m": [float(v) for v in half],
                    "yaw_rad": 0.0,
                    "z_range_m": [z_low, z_high],
                })

        return RoomLayoutContext(
            object_support_xy_m=np.asarray(domains["object"].xy_world_m, dtype=np.float64),
            robot_support_xy_m=np.asarray(domains["robot"].xy_world_m, dtype=np.float64),
            obstacles=tuple(obstacles),
            object_footprints=object_footprints,
            robot_footprints=robot_footprints,
            object_ground_footprints=object_ground,
            robot_ground_footprints=robot_ground,
            source_description={
                "room_instance": room_instance,
                "object_clearance_m": float(object_clearance_m),
                "robot_clearance_m": float(robot_clearance_m),
                "object_map_source": dict(domains["object"].source_description),
                "robot_map_source": dict(domains["robot"].source_description),
                "footprint_rule": (
                    "per link: world AABB corners rotated into root frame, local axis-aligned "
                    "bounding rectangle, world z range kept"
                ),
                "ground_rule": f"link z low <= {self.GROUND_CONTACT_HEIGHT_M} m",
                "obstacle_rule": (
                    "per collision geometry inside the target room mask: world axis-aligned rectangle "
                    f"from AABB; skipped flat slabs (max height <= 0.02 m, {skipped_flat} objects), "
                    f"height-disjoint objects ({skipped_height} objects), objects assigned only to other "
                    f"rooms ({skipped_other_room} objects), floors, ceilings, room shells, bound roles and "
                    f"excluded group members; height clipped to [{height_low:.3f}, {height_high:.3f}] m"
                ),
                "obstacle_count": len(obstacles),
            },
        )

    def _entity_layout_footprints(self, entity):
        """把单个角色的全部碰撞几何按 link 换成根局部系保守足迹。

        算法与依据:
          · 每个 link 取世界轴对齐包围盒的八个角点，左乘源根位姿旋转的转置得到局部坐标，
            再取局部轴对齐包围矩形；因包围盒包含真实几何、矩形包含包围盒，足迹对任意候选
            偏航都是保守的。
        输入:
          · entity: 角色实体引用。
        输出:
          · 返回足迹元组，元素含 ``link``、``center_local_m``、``half_extents_m``、``z_range_m``。
        失败行为:
          · 角色没有碰撞几何或位姿非有限时抛 ``SceneBindingError``。
        """
        import numpy as np

        from wbog.contracts.scene_entities import FrameRef

        boxes = self.read_entity_collision_aabbs(entity)
        if not boxes:
            raise SceneBindingError("二维布局角色缺少碰撞几何")
        pose = np.asarray(
            self.read_frame_pose_world(FrameRef(entity=entity)), dtype=np.float64
        )
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise SceneBindingError("二维布局角色根位姿非法")
        rotation = pose[:3, :3]
        origin = pose[:3, 3]
        footprints = []
        for path, (lo, hi) in sorted(boxes.items()):
            low = np.asarray(lo, dtype=np.float64)
            high = np.asarray(hi, dtype=np.float64)
            corners = np.array([
                [x, y, z]
                for x in (low[0], high[0])
                for y in (low[1], high[1])
                for z in (low[2], high[2])
            ])
            local = (corners - origin) @ rotation
            center = (local.max(axis=0) + local.min(axis=0)) / 2.0
            half = (local.max(axis=0) - local.min(axis=0)) / 2.0
            if float(np.max(half[:2])) < 0.01:
                continue
            footprints.append({
                "link": str(path).rsplit("/", 1)[-1],
                "center_local_m": [float(v) for v in center[:2]],
                "half_extents_m": [float(v) for v in half[:2]],
                "z_range_m": [float(low[2]), float(high[2])],
            })
        if not footprints:
            raise SceneBindingError("二维布局角色足迹为空")
        return tuple(footprints)

    @staticmethod
    def _map_grid(container, floor=None):
        """把一个地图容器取成 NumPy 二维数组。

        输入:
          · container: 单个数组、按楼层排列的序列或后端张量。
          · floor: 楼层下标；None 表示不按楼层取值。
        输出:
          · 返回二维 NumPy 数组。
        失败行为:
          · 容器为空、形状不是二维或楼层越界时抛 ``SceneBindingError``。
        """
        if container is None:
            raise SceneBindingError("地图数据缺失")
        grid = container
        if floor is not None:
            if isinstance(grid, (list, tuple)):
                if floor >= len(grid):
                    raise SceneBindingError(f"地图缺少楼层 {floor}")
                grid = grid[floor]
        if hasattr(grid, "detach"):
            grid = grid.detach().cpu().numpy()
        array = np.asarray(grid)
        if array.ndim != 2:
            raise SceneBindingError(f"地图形状非法: {array.shape}")
        return array

    @staticmethod
    def _resize_nearest(values, shape):
        """按最近邻把二维数组缩放到目标形状。

        输入:
          · values: 源二维数组。
          · shape: 目标 (行, 列)。
        输出:
          · 返回目标形状的数组。
        失败行为:
          · 源数组为空时抛 ``SceneBindingError``。
        """
        if values.size == 0:
            raise SceneBindingError("房间掩码为空")
        rows = np.arange(shape[0]) * values.shape[0] // shape[0]
        cols = np.arange(shape[1]) * values.shape[1] // shape[1]
        return values[np.ix_(rows, cols)]

    def _map_pixels_to_world(self, trav_map, rows, cols):
        """把像素行列转成世界 xy，交给地图自己的换算处理翻转与半格偏移。

        输入:
          · trav_map: ``TraversableMap`` 句柄。
          · rows: 行下标数组。
          · cols: 列下标数组。
        输出:
          · 返回形状 (N, 2) 的 float64 世界坐标，单位 m。
        失败行为:
          · 地图缺少 ``map_to_world`` 或返回形状不符时抛 ``SceneBindingError``。
        """
        if rows.size == 0:
            return np.zeros((0, 2), dtype=np.float64)
        converter = getattr(trav_map, "map_to_world", None)
        if not callable(converter):
            raise SceneBindingError("地图缺少 map_to_world")
        pixels = np.stack([rows, cols], axis=1).astype(np.float64)
        if self.th is not None:
            world = converter(self.th.tensor(pixels, dtype=self.th.float64))
        else:
            import torch as th

            world = converter(th.tensor(pixels, dtype=th.float64))
        array = world.detach().cpu().numpy() if hasattr(world, "detach") else np.asarray(world)
        if array.shape != pixels.shape:
            raise SceneBindingError(f"map_to_world 返回形状非法: {array.shape}")
        return np.asarray(array, dtype=np.float64)

    def list_entity_rigid_body_paths(self, entity: EntityRef) -> tuple[str, ...]:
        """列出实体全部 link 的刚体路径。

        输入:
          · entity: 目标实体。
        输出:
          · 返回各 link 的 prim 路径元组；重叠路径对按此集合判为同一实体组。
        失败行为:
          · 实体没有 link 或没有可用路径时抛 ``SceneBindingError``。
        """
        obj = self._resolve_object(entity)
        paths: list[str] = []
        for link in getattr(obj, "links", {}).values():
            path = getattr(link, "prim_path", None)
            if path:
                paths.append(str(path))
        root = getattr(obj, "root_link", None)
        root_path = getattr(root, "prim_path", None)
        if root_path and str(root_path) not in paths:
            paths.append(str(root_path))
        if not paths:
            raise SceneBindingError(f"no rigid body paths for {entity.object_name}")
        return tuple(paths)

    def clear_entity_velocities(self, entity: EntityRef) -> None:
        """把实体根线速度、根角速度与关节速度清零。

        输入:
          · entity: 目标实体。
        输出:
          · 无返回值；只清速度，不改位姿与关节位置。
        失败行为:
          · 实体未绑定或后端拒绝写入速度时抛 ``SceneBindingError``。
        """
        obj = self._resolve_object(entity)
        zeros = self._as_backend_array(np.zeros(3, dtype=np.float64))
        try:
            obj.set_linear_velocity(zeros)
            obj.set_angular_velocity(zeros)
            dof = int(getattr(obj, "n_dof", 0) or 0)
            if dof > 0:
                obj.set_joint_velocities(
                    velocities=self._as_backend_array(np.zeros(dof, dtype=np.float64)), drive=False
                )
        except Exception as exc:  # noqa: BLE001
            raise SceneBindingError(
                f"cannot clear velocities for {entity.object_name}: {exc}"
            ) from exc

    def set_entity_pose_world(self, update: EntityPoseUpdate) -> None:
        """把实体根位姿写到指定世界位姿。

        输入:
          · update: 目标实体与目标 (4, 4) 世界位姿。
        输出:
          · 无返回值；只改根位姿，不递归移动内部物体，不改关节。
        失败行为:
          · 位姿非有限刚体变换或实体未绑定时抛 ``SceneBindingError``。
        """
        obj = self._resolve_object(update.entity)
        position, quaternion = pose_to_quaternion_wxyz(update.target_pose_world)
        orientation = quaternion_wxyz_to_xyzw(quaternion)
        obj.set_position_orientation(
            position=self._as_backend_array(position),
            orientation=self._as_backend_array(orientation),
        )

    def apply_stopped_physics_teleport(
        self,
        updates,
        robot_root_pose_world=None,
        robot_joint_positions=None,
    ) -> None:
        """在物理停止态写入根位姿与关节状态，重播后核对实测状态。

        算法与依据:
          · 播放态 ``set_world_poses`` 只写 tensorized 缓冲；``sync_physx_to_fabric``、
            ``flush_changes``、``update_articulations_kinematic``、``render`` 与
            ``update_handles`` 都不刷新 PhysX 场景查询结构（现场实测物理步计数不变）。
          · 停播后写 USD 根位姿与 ``PhysxSchema.JointStateAPI`` 关节状态，无物理推进地重建碰撞几何与控制器视图。
          · 用重建后的 PhysX 视图核对各实体的根位姿与关节位置。
        输入:
          · updates: 有序的实体根位姿更新。
          · robot_root_pose_world: 机器人根位姿；None 表示不动机器人。
          · robot_joint_positions: 重播时机器人应有的关节位置；None 表示沿用当前值。
        输出:
          · 无返回值；返回时物理处于运行态，实测位姿与关节在容差内等于计划值。
        失败行为:
          · 位姿非有限、实体不可写、或重播后核对超差时抛出 ``SceneBindingError``。
          · 重建失败时向上抛出，调用方必须关闭会话。
        """
        import numpy as np

        og = self.og
        if og is None:
            raise SceneBindingError("stopped-physics teleport requires a live OmniGibson session")
        targets = []
        for update in updates:
            matrix = np.asarray(update.target_pose_world, dtype=np.float64)
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise SceneBindingError("target_pose_world must be a finite 4x4 matrix")
            targets.append((self._resolve_object(update.entity), matrix))
        robot = None
        robot_matrix = None
        if robot_root_pose_world is not None:
            robot_matrix = np.asarray(robot_root_pose_world, dtype=np.float64)
            if robot_matrix.shape != (4, 4) or not np.isfinite(robot_matrix).all():
                raise SceneBindingError("robot_root_pose_world must be a finite 4x4 matrix")
            robots = getattr(getattr(self.env, "scene", None), "robots", None) or []
            if not robots:
                raise SceneBindingError("stopped-physics teleport needs the scene robot")
            robot = robots[0]

        joint_state = {}
        for obj, _ in targets:
            positions = self._joint_positions(obj)
            if positions is not None:
                joint_state[obj] = positions
        if robot is not None and robot_joint_positions is not None:
            values = np.asarray(robot_joint_positions, dtype=np.float64)
            if values.ndim != 1 or not np.isfinite(values).all():
                raise SceneBindingError("robot_joint_positions must be a finite 1-D array")
            joint_state[robot] = values

        from wbog.sim.physx_geometry_restart import play_with_rebuilt_physx_geometry

        og.sim.stop()
        for obj, matrix in targets:
            self._write_root_pose(obj, matrix)
        if robot is not None:
            self._write_root_pose(robot, robot_matrix)
        with og.sim.editing_usd():
            for obj, values in joint_state.items():
                self._write_joint_state(obj, values)
        play_with_rebuilt_physx_geometry(og.sim)
        self._verify_replay(targets, joint_state, robot, robot_matrix)

    @staticmethod
    def _joint_positions(obj):
        """读取对象关节位置，非关节对象返回 None。

        输入:
          · obj: 场景对象句柄。
        输出:
          · 返回 float64 关节位置数组，或 None。
        失败行为:
          · 关节读取本身失败时异常原样抛出。
        """
        getter = getattr(obj, "get_joint_positions", None)
        if getter is None or obj.n_joints == 0:
            return None
        values = np.asarray(to_numpy(getter()), dtype=np.float64)
        return values if values.size else None

    @staticmethod
    def _write_root_pose(obj, matrix):
        """把根位姿写进 USD（路径自带 ``editing_usd`` 上下文）。

        输入:
          · obj: 场景对象句柄。
          · matrix: (4, 4) 世界位姿。
        输出:
          · 无返回值。
        失败行为:
          · 位姿写入失败时异常原样抛出。
        """
        from omnigibson.prims.xform_prim import XFormPrim
        from wbog.geometry.rigid_transforms import matrix_to_quaternion_wxyz

        quat_wxyz = matrix_to_quaternion_wxyz(matrix[:3, :3])
        XFormPrim.set_position_orientation(
            obj,
            position=_pose_array(matrix[:3, 3]),
            orientation=_pose_array(
                np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])),
        )

    @staticmethod
    def _write_joint_state(obj, values):
        """将 OG 关节位置转换成 USD PhysX 属性并写入停止态。

        算法与依据:
          · OG 的转动关节读数为 rad，USD angular JointStateAPI 使用度，直线关节继续使用 m。
        输入:
          · obj: 关节对象句柄。
          · values: 与 ``obj.joints`` 顺序对齐的关节位置。
        输出:
          · 无返回值；调用方须已处于 ``editing_usd`` 上下文。
        失败行为:
          · 关节数量不一致、关节类型不受支持或属性写入失败时抛 ``SceneBindingError``。
        """
        from pxr import PhysxSchema

        joints = getattr(obj, "joints", None) or {}
        names = list(joints)
        if len(names) != len(values):
            raise SceneBindingError(
                f"joint count mismatch for {getattr(obj, 'name', obj)}: "
                f"{len(names)} joints vs {len(values)} values")
        for index, name in enumerate(names):
            joint = joints[name]
            prim = joint.prim
            type_name = str(prim.GetTypeName())
            if "Prismatic" in type_name:
                group = "linear"
            elif "Revolute" in type_name:
                group = "angular"
            else:
                raise SceneBindingError(
                    f"unsupported joint type for stopped replay: {type_name} at {prim.GetPath()}")
            value = float(values[index])
            usd_position = degrees(value) if group == "angular" else value
            joint_state_api = PhysxSchema.JointStateAPI.Apply(prim, group)
            if not joint_state_api.GetPositionAttr().Set(usd_position):
                raise SceneBindingError(f"failed to author joint position at {prim.GetPath()}")
            if not joint_state_api.GetVelocityAttr().Set(0.0):
                raise SceneBindingError(f"failed to author joint velocity at {prim.GetPath()}")

    @staticmethod
    def _verify_replay(targets, joint_state, robot, robot_matrix):
        """核对重播后的根位姿与关节是否落在计划值上。

        输入:
          · targets: ``(对象, 目标位姿)`` 序列。
          · joint_state: 对象到目标关节位置的映射。
          · robot: 机器人句柄或 None。
          · robot_matrix: 机器人目标位姿或 None。
        输出:
          · 无返回值；全部在容差内时静默返回。
        失败行为:
          · 位置误差超过 2 mm、转角超过 0.0087 rad 或关节误差超过 1e-4 时抛
            ``SceneBindingError``，消息给出实际误差。
        """
        from scipy.spatial.transform import Rotation

        root_targets = list(targets)
        if robot is not None and robot_matrix is not None:
            root_targets.append((robot, robot_matrix))
        for obj, matrix in root_targets:
            position, quaternion = obj.get_position_orientation()
            name = obj.name
            actual = np.asarray(to_numpy(position), dtype=np.float64)
            error = float(np.linalg.norm(actual - matrix[:3, 3]))
            if not np.isfinite(error) or error > 2e-3:
                raise SceneBindingError(f"replayed root pose drifted for {name}: {error:.6f} m")
            actual_rot = Rotation.from_quat(to_numpy(quaternion))
            target_rot = Rotation.from_matrix(matrix[:3, :3])
            angle = float((actual_rot * target_rot.inv()).magnitude())
            if angle > 8.726646259971648e-3:
                raise SceneBindingError(f"replayed root orientation drifted for {name}: {angle:.6f} rad")
        for obj, values in joint_state.items():
            getter = getattr(obj, "get_joint_positions", None)
            if getter is None:
                continue
            actual = np.asarray(to_numpy(getter()), dtype=np.float64)
            if actual.shape != values.shape:
                raise SceneBindingError(
                    f"replayed joint shape changed for {getattr(obj, 'name', obj)}")
            error = float(np.max(np.abs(actual - values)))
            if not np.isfinite(error) or error > 1e-4:
                raise SceneBindingError(
                    f"replayed joint state drifted for {getattr(obj, 'name', obj)}: {error:.6f}")

    def list_scene_entities(
        self, scope: SceneEnumerationScope
    ) -> tuple[EntityRef, ...]:
        """按指定范围枚举场景实体。

        输入:
          · scope: 枚举范围。
        输出:
          · 返回实体元组；元素名为对象实际 ``.name``；范围为空时为空元组。
        失败行为:
          · 范围类型未支持、作用域键不存在、作用域形态非法或同名对应不同句柄时抛 ``SceneBindingError``。
        """
        if scope.kind not in SCENE_SCOPES:
            raise SceneBindingError(f"unsupported scene scope: {scope.kind}")
        if scope.kind == "whole_scene":
            return tuple(EntityRef(object_name=name) for name in self._objects())
        if scope.scope_key is None:
            selected = self._scope_mappings()
        else:
            keyed = self._keyed_scope_mappings()
            if scope.scope_key not in keyed:
                raise SceneBindingError(f"unknown scope key: {scope.scope_key}")
            selected = (keyed[scope.scope_key],)
        names = []
        owners = {}
        for mapping in selected:
            for obj in mapping.values():
                name = self._require_actual_name(obj, "behavior task scope")
                if name in owners:
                    if owners[name] is not obj:
                        raise SceneBindingError(f"ambiguous scene entity name: {name}")
                else:
                    owners[name] = obj
                    names.append(name)
        return tuple(EntityRef(object_name=name) for name in names)
