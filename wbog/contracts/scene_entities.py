"""场景实体与资产绑定的接口类型。

本模块只声明"任务怎样看待场景"：角色名如何解析成实体、帧如何指向对象根或某个 link、位姿如何读写、接触与重叠如何查询。不含 OmniGibson 类型，也不含具体任务的对象名——对象名与 link 名一律由任务配置和任务实现提供，本层不出现。

依赖方向：只依赖标准库与 NumPy 数组类型。``sim/omnigibson_scene_access.py`` 实现``SceneAccess``，``tasks/`` 消费它。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence, runtime_checkable

import numpy as np


class SceneBindingError(RuntimeError):
    """资产、实体或帧无法唯一解析时抛出。

    触发条件包括：来源不受支持、作用域内为空或不唯一、对象名不存在、指定 link 不存在。调用方不得把本错误降级成"空对象"、"无接触"或单位矩阵。
    """


#: 资产来源。``behavior_scope`` 从 BEHAVIOR 任务作用域取既有对象；``scene_object`` 按
#: 已有对象名从场景注册表取；``external_asset`` 在创建环境前合并原生对象配置再按名绑定。
ASSET_SOURCES = ("behavior_scope", "scene_object", "external_asset")

#: 场景枚举范围。``behavior_task_scope`` 只列当前 BEHAVIOR 任务作用域；``whole_scene``
#: 列全场景。当前抽屉任务用前者，不能悄悄换成后者。
SCENE_SCOPES = ("behavior_task_scope", "whole_scene")

#: 有序刚体路径对：(被查询刚体路径, 对侧刚体路径)。
#:
#: 接触与重叠都保留这个原始粒度，不合并成对象名。原算法在 ``initial_geometry.py:26`` 按
#: ``(link.prim_path, body)`` 去重、``:54`` 用集合差判断新增重叠；OmniGibson
#: ``usd_utils.py:1652`` 的 ``get_contact_pairs`` 同样返回 ``(query_prim_path, filter_prim_path)``。
#: 若把路径对压成 ``EntityRef``，同一面墙上新增另一个 link 的碰撞就查不出来，未注册成任务角色的
#: 墙面或地面也无法参与检测。
RigidBodyPathPair = tuple[str, str]


@dataclass(frozen=True)
class EntityRef:
    """已唯一绑定的对象标识。

    ``object_name`` 是场景内唯一的对象名。任务代码不接触 OmniGibson 对象句柄，所有场景操作都经 ``SceneAccess`` 传入本类型。本类型可哈希，可作字典键与集合元素。
    """

    object_name: str


@dataclass(frozen=True)
class FrameRef:
    """实体上的一个坐标系。

    ``link_name`` 为 None 表示对象根坐标系；非 None 时提交给``validate_frame_reference``必须确认该 link 真实存在。位姿读写都以本类型为键，避免裸字符串在调用链里丢失归属。
    """

    entity: EntityRef
    link_name: str | None = None


@dataclass(frozen=True)
class TaskBindings:
    """一次运行开始时解析出的角色与帧绑定。

    ``entities`` 是角色名到实体的映射，``frames`` 是帧名到坐标系的映射。两者在运行开始时建立一次；同一运行内不得重新指向不同对象。任务实现按配置里的角色名取值，不按类别名猜。
    """

    entities: Mapping[str, EntityRef]
    frames: Mapping[str, FrameRef]


@dataclass(frozen=True)
class AssetDescription:
    """一次资产解析请求。

    属性:
      · source: 三选一，见 ``ASSET_SOURCES``，决定 selector 的含义。
      · selector: ``behavior_scope`` 用 BEHAVIOR 任务作用域键；``scene_object`` 用已有对象名；``external_asset`` 用新对象名。
      · native_object_config: 仅 ``external_asset`` 使用，保存完整 OmniGibson 原生对象配置（类型、尺度、语义、刚体与关节属性）；其余来源为 None。

    只给文件路径、不给完整原生描述的外部资产描述视为无效：不能假定它可交互。
    """

    source: str
    selector: str
    native_object_config: Mapping[str, object] | None = None


@dataclass(frozen=True)
class EntityPoseUpdate:
    """把一个实体的根位姿写到指定世界位姿。

    ``target_pose_world`` 是形状 (4, 4) 的有限刚体变换，平移单位 m，右手系，旋转部分行列式为 +1。本更新只改该实体根位姿，不递归移动其内部物体，也不改关节角。
    """

    entity: EntityRef
    target_pose_world: np.ndarray


@dataclass(frozen=True)
class PredicateSpec:
    """任务谓词的读取请求。

    ``name`` 是场景谓词名（例如 ``Open``、``Inside``），``subject`` 与 ``object`` 是参与该谓词的帧。未知谓词必须报错，不按字符串执行任意代码，也不返回猜测值。
    """

    name: str
    subject: FrameRef
    object: FrameRef | None = None


@dataclass(frozen=True)
class FloorPlacementCandidates:
    """一次房间地面粗筛的结果。

    属性:
      · room_instance: 房间实例名，例如 ``living_room_0``。
      · xy_world_m: 形状 (N, 2) 的世界系地面候选点，单位 m。
      · grid_resolution_m: 生成这些点的地图分辨率，单位 m。
      · clearance_m: 对房间掩码与通行图交集做二维收缩的半径，单位 m。
      · source_description: 地图来源、坐标换算规则与掩码规则，可 JSON 序列化。

    这只是二维粗筛，不是三维合法摆放证明；三维碰撞仍由原始刚体路径对检查负责。
    """

    room_instance: str
    xy_world_m: np.ndarray
    grid_resolution_m: float
    clearance_m: float
    source_description: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class RoomLayoutContext:
    """单批次复用的二维房间布局数据。

    属性:
      · object_support_xy_m / robot_support_xy_m: 已经按角色余量筛出的世界系支撑点。
      · obstacles: 世界系障碍矩形元数据，每个参与对象的每个碰撞几何一条，元素含
        ``name``、``link``、``center_world_m``、``half_extents_m``、``yaw_rad``、``z_range_m``。
      · object_footprints / robot_footprints: 角色根局部系足迹矩形元数据，每个 link 一条，元素含
        ``link``、``center_local_m``、``half_extents_m``、``z_range_m``（世界高度区间）。
      · object_ground_footprints / robot_ground_footprints: 上述足迹中实际接触地面的子集，
        只用于支撑覆盖判断；悬空 link 不要求落在支撑区内。
      · source_description: 地图、足迹和障碍来源，可 JSON 序列化。

    足迹是世界系轴对齐包围盒换到根局部系后的保守矩形，比真实碰撞几何大，不宣称精确形状；
    最终合法性仍由 PhysX 实际路径对与任务初态检查裁决。
    """

    object_support_xy_m: np.ndarray
    robot_support_xy_m: np.ndarray
    obstacles: tuple[Mapping[str, object], ...]
    object_footprints: tuple[Mapping[str, object], ...]
    robot_footprints: tuple[Mapping[str, object], ...]
    object_ground_footprints: tuple[Mapping[str, object], ...] = ()
    robot_ground_footprints: tuple[Mapping[str, object], ...] = ()
    source_description: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SceneEnumerationScope:
    """场景实体枚举范围。

    ``kind`` 取 ``SCENE_SCOPES`` 之一；``scope_key`` 仅在 ``behavior_task_scope`` 下使用，指向 BEHAVIOR 任务对象作用域。
    """

    kind: str
    scope_key: str | None = None


@runtime_checkable
class SceneAccess(Protocol):
    """场景读取与写入的能力集合。

    实现见 ``sim/omnigibson_scene_access.py``。所有方法都只接受本模块的类型，不暴露OmniGibson 句柄；任务代码通过它操作实体，因此更换仿真后端不改变任务实现。

    约定：``read_*`` 返回仿真实测值，不用指令值或单位矩阵补缺；``query_*`` 在能力缺失时明确报错，不返回空集合冒充"已检查且无结果"。
    """

    def resolve_scene_entity(self, description: AssetDescription) -> EntityRef:
        """按资产描述唯一解析出实体。

        输入:
          · description: 解析请求，含来源与选择子。
        输出:
          · 返回唯一的 ``EntityRef``。
        失败行为:
          · 来源不受支持、作用域内为空或不唯一、对象名不存在时抛 ``SceneBindingError``；重名或属性不匹配同样报错，不按类别猜对象。
        """
        ...

    def validate_frame_reference(self, frame: FrameRef) -> None:
        """确认指定根或 link 可读。

        输入:
          · frame: 待校验的坐标系。
        输出:
          · 无返回值；校验通过即静默返回。
        失败行为:
          · 实体未绑定或 link 不存在时抛 ``SceneBindingError``。
        """
        ...

    def read_frame_pose_world(self, frame: FrameRef) -> np.ndarray:
        """读取坐标系的实际世界位姿。

        输入:
          · frame: 目标坐标系。
        输出:
          · 返回形状 (4, 4) 的 float64 刚体变换，平移单位 m。
        失败行为:
          · 坐标系不可读时抛 ``SceneBindingError``；不得以单位矩阵代替缺失位姿。
        """
        ...

    def read_articulated_joint_positions(self, entity: EntityRef) -> np.ndarray:
        """读取一个关节对象按既定顺序排列的关节位置。

        输入:
          · entity: 关节对象（例如柜体）。
        输出:
          · 返回一维 float64 数组，顺序为该对象的关节模型顺序，单位由关节类型决定。
        失败行为:
          · 不是关节对象、或关节模型与调用方预期不一致时抛 ``SceneBindingError``。
        """
        ...

    def query_hand_contact_pairs(
        self, end_effector: str, frame: FrameRef, current_only: bool = True
    ) -> tuple[RigidBodyPathPair, ...]:
        """查询指定手与指定对象或 link 之间的接触对。

        输入:
          · end_effector: 手标识，取 ``left`` 或 ``right``。
          · frame: 查询目标；传对象根帧表示该对象全部 link，而不是只查根刚体。
          · current_only: True 只看当前物理步；False 取自上次非物理步以来的接触，不是整段轨迹的累计接触，调用方不得把它当作全程统计。
        输出:
          · 返回 ``RigidBodyPathPair`` 元组，保留原始刚体路径粒度；无接触时为空元组。
        失败行为:
          · 设备或目标不支持接触查询时抛 ``SceneBindingError``，不得当作"无接触"。
        """
        ...

    def query_external_overlaps(self, entity: EntityRef) -> set[RigidBodyPathPair]:
        """查询与指定实体发生外部重叠的刚体路径对。

        输入:
          · entity: 被检查实体。
        输出:
          · 返回路径对集合，已按原规则剔除自身各 link；保留对侧原始刚体路径，因此同一面墙上新增另一个 link 的碰撞会表现为新的路径对。
        失败行为:
          · 该实体没有碰撞几何时抛 ``SceneBindingError``；不得返回空集合冒充"已检查"。
        """
        ...

    def list_contained_entities(
        self, entity: EntityRef, candidate_entities: Sequence[EntityRef]
    ) -> tuple[EntityRef, ...]:
        """在显式候选集合内查询位于实体内部的成员。

        输入:
          · entity: 容器实体。
          · candidate_entities: 候选集合，由任务绑定提供。
        输出:
          · 返回满足 Inside 关系的实体元组，顺序沿用候选顺序。
        失败行为:
          · 缺少语义能力或实体不可读时抛 ``SceneBindingError``；不得擅自扩大候选到全场景。
        """
        ...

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
          · 谓词未支持、参与帧无法解析时抛 ``SceneBindingError``；不按字符串执行代码。
        """
        ...

    def read_floor_placement_candidates(
        self, room_instance: str, clearance_m: float
    ) -> FloorPlacementCandidates:
        """读取指定房间的空闲地面候选点。

        输入:
          · room_instance: 房间实例名。
          · clearance_m: 二维收缩半径，单位 m。
        输出:
          · 返回世界系候选点；房间存在但没有可用格点时返回空数组。
        失败行为:
          · 后端没有房间图能力、房间实例不存在或参数非有限时抛 ``SceneBindingError``。
            不得用全局随机状态取点，也不得返回伪造点。
        """
        ...

    def list_entity_rigid_body_paths(self, entity: EntityRef) -> tuple[str, ...]:
        """列出实体全部刚体的原始路径。

        输入:
          · entity: 目标实体。
        输出:
          · 返回该实体各 link 的刚体路径元组；用于把重叠路径对按实体分组。
        失败行为:
          · 实体未绑定或没有刚体时抛 ``SceneBindingError``；不得返回空元组冒充"已检查"。
        """
        ...

    def clear_entity_velocities(self, entity: EntityRef) -> None:
        """把实体的根线速度、根角速度与关节速度清零。

        输入:
          · entity: 目标实体。
        输出:
          · 无返回值；只清速度，不改根位姿与关节位置。
        失败行为:
          · 实体未绑定或后端不支持速度写入时抛 ``SceneBindingError``。
        """
        ...

    def set_entity_pose_world(self, update: EntityPoseUpdate) -> None:
        """把实体根位姿写到指定世界位姿。

        输入:
          · update: 目标实体与目标位姿。
        输出:
          · 无返回值；写入后由调用方负责刷新几何。
        失败行为:
          · 位姿非有限刚体变换或实体未绑定时抛 ``SceneBindingError``；不递归移动内部物体，不自行改变关节。
        """
        ...

    def apply_stopped_physics_teleport(
        self,
        updates: Sequence[EntityPoseUpdate],
        robot_root_pose_world: np.ndarray | None,
        robot_joint_positions: np.ndarray | None,
    ) -> None:
        """在物理停止态写入根位姿与关节状态，再重播使碰撞几何对应新位姿。

        算法与依据:
          · 播放态下 ``set_world_poses`` 只改缓冲，PhysX 场景查询仍指向换位前的碰撞体；
            ``sync_physx_to_fabric``／``flush_changes``／``update_articulations_kinematic``
            都不刷新查询结构（现场实测，物理步计数不变）。
          · 因此把根位姿与关节状态写进 USD，由重播让 PhysX 重建几何；重播后必须核对
            位姿与关节确实落在计划值上，不能把部分重置当成功。
        输入:
          · updates: 有序的实体根位姿更新。
          · robot_root_pose_world: 机器人根位姿；None 表示不动机器人。
          · robot_joint_positions: 重播时机器人应有的关节位置；None 表示沿用当前值。
        输出:
          · 无返回值；调用返回后物理处于运行态，且实测位姿/关节与计划一致。
        失败行为:
          · 位姿或关节非有限、实体未绑定、写入后核对超出容差时抛 ``SceneBindingError``。
        """
        ...

    def list_scene_entities(
        self, scope: SceneEnumerationScope
    ) -> tuple[EntityRef, ...]:
        """按指定范围枚举场景实体。

        输入:
          · scope: 枚举范围。
        输出:
          · 返回实体元组；范围为空时为空元组。
        失败行为:
          · 范围类型未支持或作用域键不存在时抛 ``SceneBindingError``。
        """
        ...
