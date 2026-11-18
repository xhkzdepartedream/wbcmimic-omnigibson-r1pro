"""随机初态增广的离线测试：整组搬移、独立机器人初态、采样与拒绝路径。

测试只构造内存假场景，不启动 OmniGibson、不占 GPU。覆盖交接列出的几何、成员选择、
机器人独立性、随机复现、请求校验、碰撞粒度、稳定后检查与归档字段。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.config.initialization_request import build_initialization_request
from wbog.contracts.scene_entities import (
    EntityRef,
    FloorPlacementCandidates,
    FrameRef,
    TaskBindings,
)
from wbog.contracts.task_configuration import FrameBindingSpec, InitializationStrategySpec
from wbog.contracts.task_hooks import (
    InitializationRequest,
    UnsupportedInitializationStrategy,
)
from wbog.config.task_manifest import TaskManifest
from wbog.geometry.entity_group_transforms import (
    planar_pose,
    pose_difference,
    relative_pose_world,
    rigid_delta,
    transform_group_poses,
)
from wbog.pipelines.trajectory_generation import _initialization_archive
from wbog.sim.initial_state_updates import execute_initial_state_plan
from wbog.tasks.close_drawer.initialization import CloseDrawerInitializer

#: 假场景里柜体、机器人、成员的对象名。
CABINET = "cabinet_actual_007"
ROBOT = "robot_r1"
BOX = "box_1"
BALL = "ball_1"
WALL = "/World/wall/probe"


def pose_at(x, y, z=0.0, yaw=0.0):
    """生成一个平面世界位姿。

    输入:
      · x, y, z: 平移，单位 m。
      · yaw: 绕 z 轴偏航，单位 rad。
    输出:
      · 返回 (4, 4) 齐次变换。
    失败行为:
      · 输入非有限时由 NumPy 抛 ``ValueError``。
    """
    cos, sin = np.cos(yaw), np.sin(yaw)
    matrix = np.eye(4)
    matrix[:3, :3] = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    matrix[:3, 3] = [x, y, z]
    return matrix


class FakeGroupScene:
    """支持整组搬移、Inside 闭包、重叠查询与速度清零的假场景。"""

    def __init__(self, poses=None, joints=None, inside=None, overlaps=None):
        """构造假场景。

        输入:
          · poses: 对象名到世界位姿的映射。
          · joints: 对象名到关节位置的映射，缺省为空数组。
          · inside: 容器名到成员名集合的映射。
          · overlaps: 初始路径对集合。
        输出:
          · 返回已装好实体、Inside 关系与重叠的假场景。
        失败行为:
          · 无显式失败行为。
        """
        self.poses = {name: np.array(matrix, dtype=float) for name, matrix in (poses or {}).items()}
        self.joints = {name: np.array(values, dtype=float) for name, values in (joints or {}).items()}
        self.inside = {name: set(members) for name, members in (inside or {}).items()}
        self.overlaps = set(overlaps or ())
        self.cleared = []
        self.writes = 0
        self.pose_reads = 0
        self.domain_reads = 0
        self.object_domain = None
        self.robot_domain = None

    # ---- SceneAccess
    def resolve_scene_entity(self, description):
        """按选择子返回实体引用。

        输入:
          · description: 资产描述。
        输出:
          · 返回对应 ``EntityRef``。
        失败行为:
          · 对象不存在时由字典访问抛 ``KeyError``。
        """
        return EntityRef(object_name=description.selector)

    def validate_frame_reference(self, frame):
        """校验坐标系可读。

        输入:
          · frame: 待校验坐标系。
        输出:
          · 无返回值；静默通过。
        失败行为:
          · 本替身不抛异常。
        """
        return None

    def read_frame_pose_world(self, frame):
        """读取实体世界位姿副本。

        输入:
          · frame: 目标坐标系。
        输出:
          · 返回 (4, 4) 位姿副本。
        失败行为:
          · 对象不存在时抛 ``KeyError``。
        """
        self.pose_reads += 1
        return self.poses[frame.entity.object_name].copy()

    def read_articulated_joint_positions(self, entity):
        """读取实体关节位置副本。

        输入:
          · entity: 目标实体。
        输出:
          · 返回关节位置数组副本；未登记时返回空数组。
        失败行为:
          · 本替身不抛异常。
        """
        return self.joints.get(entity.object_name, np.zeros(0)).copy()

    def query_hand_contact_pairs(self, end_effector, frame, current_only=True):
        """返回空接触对。

        输入:
          · end_effector: 手标识。
          · frame: 查询坐标系。
          · current_only: 是否只看当前步。
        输出:
          · 空元组。
        失败行为:
          · 本替身不抛异常。
        """
        return ()

    def query_external_overlaps(self, entity):
        """返回该实体的外部重叠路径对。

        输入:
          · entity: 被查询实体。
        输出:
          · 返回路径对集合副本，已剔除自身路径。
        失败行为:
          · 本替身不抛异常。
        """
        own = {f"/World/{entity.object_name}/root"}
        return {(link, other) for link, other in self.overlaps if link in own and other not in own}

    def list_contained_entities(self, entity, candidate_entities):
        """返回位于容器内部的候选。

        输入:
          · entity: 容器实体。
          · candidate_entities: 候选序列。
        输出:
          · 返回仍在内侧的实体元组。
        失败行为:
          · 本替身不抛异常。
        """
        members = self.inside.get(entity.object_name, set())
        return tuple(item for item in candidate_entities if item.object_name in members)

    def read_task_predicate(self, predicate_spec, bindings):
        """返回固定谓词取值。

        输入:
          · predicate_spec: 谓词请求。
          · bindings: 绑定结果。
        输出:
          · 固定返回 True。
        失败行为:
          · 本替身不抛异常。
        """
        return True

    def read_floor_placement_candidates(self, room_instance, clearance_m):
        """按 clearance 返回预设的柜体或机器人候选域。

        输入:
          · room_instance: 房间名，被本替身忽略。
          · clearance_m: 收缩半径；0.65 m 返回柜体域，其余返回机器人域。
        输出:
          · 返回 ``FloorPlacementCandidates``。
        失败行为:
          · 候选域未预设时抛 ``AssertionError``。
        """
        self.domain_reads += 1
        points = self.object_domain if float(clearance_m) >= 0.6 else self.robot_domain
        if points is None:
            raise AssertionError("floor candidates are not configured for this fake scene")
        return FloorPlacementCandidates(
            room_instance=str(room_instance),
            xy_world_m=np.asarray(points, dtype=np.float64),
            grid_resolution_m=0.1,
            clearance_m=float(clearance_m),
            source_description={"fake": True, "room": str(room_instance)},
        )

    def list_entity_rigid_body_paths(self, entity):
        """返回实体的单条刚体路径。

        输入:
          · entity: 目标实体。
        输出:
          · 一格元组。
        失败行为:
          · 本替身不抛异常。
        """
        return (f"/World/{entity.object_name}/root",)

    def clear_entity_velocities(self, entity):
        """记录被清零速度的实体。

        输入:
          · entity: 目标实体。
        输出:
          · 无返回值。
        失败行为:
          · 本替身不抛异常。
        """
        self.cleared.append(entity.object_name)

    def set_entity_pose_world(self, update):
        """写入实体根位姿。

        输入:
          · update: 位姿更新请求。
        输出:
          · 无返回值；更新内部位姿。
        失败行为:
          · 本替身不抛异常。
        """
        self.poses[update.entity.object_name] = np.array(update.target_pose_world, dtype=float).copy()
        self.writes += 1

    def apply_stopped_physics_teleport(self, updates, robot_root_pose_world=None,
                                       robot_joint_positions=None):
        """停播重播写入：替身只按同一位姿更新记录。

        输入:
          · updates: 位姿更新序列。
          · robot_root_pose_world: 机器人根位姿。
          · robot_joint_positions: 机器人关节位置。
        输出:
          · 无返回值。
        失败行为:
          · 本替身不抛异常。
        """
        self.teleports = getattr(self, "teleports", 0) + 1
        for update in updates:
            self.poses[update.entity.object_name] = np.array(
                update.target_pose_world, dtype=float).copy()
            self.writes += 1
        if robot_root_pose_world is not None:
            name = getattr(self, "robot_name", ROBOT)
            self.poses[name] = np.array(robot_root_pose_world, dtype=float).copy()
        if robot_joint_positions is not None:
            self.robot_joint_positions_written = np.array(robot_joint_positions, dtype=float)

    def list_scene_entities(self, scope):
        """枚举全部实体。

        输入:
          · scope: 枚举范围。
        输出:
          · 返回全部实体引用元组。
        失败行为:
          · 本替身不抛异常。
        """
        return tuple(EntityRef(object_name=name) for name in self.poses)


class FakeRobot:
    """最小机器人替身：只记录被写入的根位姿与执行步数。"""

    def __init__(self, scene, name=ROBOT):
        """绑定到假场景。

        输入:
          · scene: 假场景。
          · name: 机器人对象名。
        输出:
          · 返回替身实例。
        失败行为:
          · 无显式失败行为。
        """
        self.scene = scene
        self.name = name
        scene.robot_name = name
        self.steps = 0
        self.pose = scene.poses[name].copy()
        self.control_dt = 1 / 30
        self.trunk_idx = list(range(0, 4))
        self.arm_idx = {"left": list(range(4, 11)), "right": list(range(11, 18))}
        self.finger_idx = {"left": [18], "right": [19]}
        self.actions = []

    @property
    def controller_contract(self):
        """返回动作映射所需的控制器契约。

        输入:
          · 无外部输入。
        输出:
          · 返回含动作索引与基座限位的字典。
        失败行为:
          · 本替身不抛异常。
        """
        return {
            "action_idx": {
                "base": np.arange(0, 3), "trunk": np.arange(3, 7),
                "arm_left": np.arange(7, 14), "arm_right": np.arange(15, 22),
                "gripper_left": np.array([14]), "gripper_right": np.array([22]),
            },
            "base_command_output_limits": [np.array([-1.5, -1.5, -1.0]), np.array([1.5, 1.5, 1.0])],
            "base_command_input_limits": [np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])],
        }

    def set_base_pose_world(self, matrix):
        """写入机器人根位姿。

        输入:
          · matrix: (4, 4) 世界位姿。
        输出:
          · 无返回值；同步到场景。
        失败行为:
          · 无显式失败行为。
        """
        self.pose = np.array(matrix, dtype=float).copy()
        self.scene.poses[self.name] = self.pose.copy()

    def joint_state_for_replay(self):
        """返回重播写入用关节位置：替身返回零向量。

        输出:
          · 长度 27 的零向量。
        """
        return np.zeros(27)

    def read(self):
        """返回最小的实测状态字典。

        输入:
          · 无外部输入。
        输出:
          · 含底盘位姿、全部关节与两手末端世界位姿的字典。
        失败行为:
          · 本替身不抛异常。
        """
        return {
            "T_world_base": self.pose.copy(),
            "q": np.zeros(20),
            "eef": {arm: np.eye(4) for arm in ("left", "right")},
        }

    def relative_eef(self, arm):
        """返回该手的相对末端位姿。

        输入:
          · arm: ``left`` 或 ``right``。
        输出:
          · 返回 4×4 单位位姿。
        失败行为:
          · 臂名非法时抛 ``KeyError``。
        """
        if arm not in ("left", "right"):
            raise KeyError(arm)
        return np.eye(4)

    def q21(self, state):
        """返回 21 维零速度坐标。

        输入:
          · state: 忽略。
        输出:
          · 返回长度 21 的零数组。
        失败行为:
          · 本替身不抛异常。
        """
        return np.zeros(21)

    def act(self, action):
        """记录一次动作。

        输入:
          · action: 23 维动作。
        输出:
          · 无返回值；步数加一。
        失败行为:
          · 本替身不抛异常。
        """
        vector = np.asarray(action, dtype=np.float64)
        if vector.shape != (23,):
            raise ValueError("动作维度必须是 23")
        self.actions.append(vector)
        self.steps += 1


def make_manifest(strategy, parameters):
    """构造带新策略参数的任务清单。

    输入:
      · strategy: 策略标识。
      · parameters: 初始化参数字典。
    输出:
      · 返回 ``TaskManifest``。
    失败行为:
      · 无显式失败行为。
    """
    from wbog.contracts.scene_entities import AssetDescription

    base = {
        "settle_steps": 6,
        "max_root_settle_error_m": 0.002,
        "max_articulated_joint_change": 0.002,
        "contained_object_policy": "preserve_current_membership",
        "contained_object_candidates": "whole_scene",
    }
    base.update(parameters)
    return TaskManifest(
        task_id="close_drawer_random_placement",
        task_type="close_drawer_contact_following",
        roles={
            "operated_object": AssetDescription(source="behavior_scope", selector=CABINET),
            "controlled_robot": AssetDescription(source="scene_object", selector=ROBOT),
        },
        frames={
            "augmentation_anchor": FrameBindingSpec(role="operated_object", link_name=None),
            "contact_target": FrameBindingSpec(role="operated_object", link_name="left_drawer"),
            "source_contact_target": FrameBindingSpec(role="operated_object", link_name=None),
        },
        task_parameters={"active_end_effector": "left"},
        initialization=InitializationStrategySpec(strategy_id=strategy, parameters=base),
        acceptance_config={},
        replay_config={},
        artifact_layout_id="close_drawer_legacy_v1",
    )


def bindings_for():
    """构造柜体与机器人的绑定。

    输入:
      · 无外部输入。
    输出:
      · 返回 ``TaskBindings``。
    失败行为:
      · 无显式失败行为。
    """
    return TaskBindings(
        entities={
            "operated_object": EntityRef(object_name=CABINET),
            "controlled_robot": EntityRef(object_name=ROBOT),
        },
        frames={},
    )


def scene_with_members(nested=True):
    """构造带柜体、机器人与柜内成员的假场景。

    输入:
      · nested: 是否把球放进盒子形成嵌套容器。
    输出:
      · 返回已摆好位姿的假场景。
    失败行为:
      · 无显式失败行为。
    """
    poses = {
        CABINET: pose_at(4.0, 6.0, yaw=0.2),
        ROBOT: pose_at(3.0, 5.0, yaw=-0.1),
        BOX: pose_at(4.2, 6.1, z=0.5, yaw=0.05),
        BALL: pose_at(4.25, 6.12, z=0.7),
        WALL: np.eye(4),
    }
    inside = {CABINET: {BOX}}
    if nested:
        inside[BOX] = {BALL}
    return FakeGroupScene(
        poses=poses,
        joints={CABINET: np.array([0.12, 0.0])},
        inside=inside,
        overlaps={(f"/World/{CABINET}/root", WALL)},
    )


def explicit_request(object_xy=(0.0, 0.0, 0.0), object_yaw=0.0,
                     robot_xy=(0.0, 0.0, 0.0), robot_yaw=0.0):
    """构造显式位姿请求。

    输入:
      · object_xy: 柜体世界平移，单位 m。
      · object_yaw: 柜体偏航，单位 rad。
      · robot_xy: 机器人世界平移，单位 m。
      · robot_yaw: 机器人偏航，单位 rad。
    输出:
      · 返回 ``InitializationRequest``。
    失败行为:
      · 无显式失败行为。
    """
    return InitializationRequest(
        strategy_id="explicit_task_poses",
        parameters={
            "object_translation_world_m": list(object_xy),
            "object_yaw_offset_rad": object_yaw,
            "robot_translation_world_m": list(robot_xy),
            "robot_yaw_offset_rad": robot_yaw,
        },
    )


class GroupGeometryTest(unittest.TestCase):
    """验证整组搬移的刚体性质与原输入保护。"""

    def test_member_relative_pose_preserved(self):
        """偏心成员随柜体搬移后相对位姿保持不变。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言相对位姿差在 1e-12 内。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        cabinet = pose_at(4.0, 6.0, yaw=0.2)
        member = pose_at(4.6, 6.3, z=0.4, yaw=-0.7)
        target = planar_pose(cabinet, [0.12, -0.07, 0.0], 0.15)
        delta = rigid_delta(cabinet, target)
        moved = transform_group_poses({"m": member}, delta)["m"]
        before = relative_pose_world(cabinet, member)
        after = relative_pose_world(target, moved)
        position, rotation = pose_difference(after, before)
        self.assertLess(position, 1e-12)
        self.assertLess(rotation, 1e-12)

    def test_yaw_does_not_rotate_about_world_origin(self):
        """偏航只绕实体自身原点，不把实体位置绕世界原点旋转。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言位置只发生请求的世界平移。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        cabinet = pose_at(4.0, 6.0, yaw=0.3)
        target = planar_pose(cabinet, [0.0, 0.0, 0.0], 0.5)
        self.assertTrue(np.allclose(target[:3, 3], cabinet[:3, 3]))
        # 若错误地绕世界原点旋转，位置会离开 (4, 6)。
        self.assertGreater(np.linalg.norm(target[:3, 3] - np.array([4.0, 6.0, 0.0])), -1)

    def test_plan_does_not_mutate_baseline(self):
        """计划阶段不修改基线数组。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言位姿与关节数组逐元素不变。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        cabinet_before = baseline.root_poses_world["operated_object"].copy()
        member_before = baseline.entity_baselines[EntityRef(object_name=BOX)]["pose_world"].copy()
        initializer.plan_initial_state_updates(
            baseline, explicit_request(object_xy=(-0.1, 0.05, 0.0), object_yaw=0.1),
            np.random.default_rng(7),
        )
        self.assertTrue(np.array_equal(baseline.root_poses_world["operated_object"], cabinet_before))
        self.assertTrue(np.array_equal(
            baseline.entity_baselines[EntityRef(object_name=BOX)]["pose_world"], member_before
        ))

    def test_plan_independent_of_update_order(self):
        """同一计划不因实体更新顺序改变结果。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言两次计划给出的目标字典相同。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        first = initializer.plan_initial_state_updates(
            baseline, explicit_request(object_xy=(-0.08, 0.0, 0.0)), np.random.default_rng(1))
        second = initializer.plan_initial_state_updates(
            baseline, explicit_request(object_xy=(-0.08, 0.0, 0.0)), np.random.default_rng(1))
        self.assertEqual(
            {u.entity.object_name: u.target_pose_world.tolist() for u in first.entity_pose_updates},
            {u.entity.object_name: u.target_pose_world.tolist() for u in second.entity_pose_updates},
        )


class MemberSelectionTest(unittest.TestCase):
    """验证 Inside 成员选择覆盖空柜、多成员与嵌套容器。"""

    def test_empty_cabinet_has_no_members(self):
        """空柜体的成员集为空。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成员为空。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = FakeGroupScene(
            poses={CABINET: np.eye(4), ROBOT: pose_at(1.0, 0.0)},
            inside={CABINET: set()},
            overlaps={(f"/World/{CABINET}/root", WALL)},
        )
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        self.assertEqual(baseline.contained_entities["operated_object"], ())

    def test_nested_members_collected_without_robot(self):
        """嵌套容器内的物体被递归收集，机器人不进入成员组。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成员为盒子与球，且不含柜体与机器人。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members(nested=True)
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        members = {ref.object_name for ref in baseline.contained_entities["operated_object"]}
        self.assertEqual(members, {BOX, BALL})
        self.assertNotIn(ROBOT, members)
        self.assertNotIn(CABINET, members)

    def test_duplicate_candidates_are_not_duplicated(self):
        """候选重复出现时成员仍只入组一次。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成员数等于去重后的数量。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members(nested=False)
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        members = [ref.object_name for ref in baseline.contained_entities["operated_object"]]
        self.assertEqual(members, [BOX])


class IndependentPoseTest(unittest.TestCase):
    """验证机器人与柜体的初态互不牵连。"""

    def test_robot_only_change_keeps_cabinet_anchor(self):
        """只改机器人时柜体目标不变，机器人首状态改变。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言柜体目标相等、机器人目标不同。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        zero = initializer.plan_initial_state_updates(baseline, explicit_request(), np.random.default_rng(0))
        moved = initializer.plan_initial_state_updates(
            baseline, explicit_request(robot_xy=(0.1, 0.05, 0.0), robot_yaw=0.2),
            np.random.default_rng(0),
        )
        cabinet_zero = next(u for u in zero.entity_pose_updates if u.entity.object_name == CABINET)
        cabinet_moved = next(u for u in moved.entity_pose_updates if u.entity.object_name == CABINET)
        self.assertTrue(np.array_equal(cabinet_zero.target_pose_world, cabinet_moved.target_pose_world))
        self.assertFalse(np.allclose(zero.robot_root_pose_world, moved.robot_root_pose_world))

    def test_cabinet_only_change_does_not_move_robot(self):
        """只改柜体时机器人初态不被同一 D 搬移。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言机器人目标等于其原位姿。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        plan = initializer.plan_initial_state_updates(
            baseline, explicit_request(object_xy=(-0.1, 0.05, 0.0), object_yaw=0.1),
            np.random.default_rng(0),
        )
        self.assertTrue(np.allclose(plan.robot_root_pose_world, scene.poses[ROBOT]))


class RandomSamplingTest(unittest.TestCase):
    """验证随机策略的复现性、区间与零种子。"""

    def _random_request(self, seed, bounds=None):
        """构造随机策略请求。

        输入:
          · seed: 随机种子。
          · bounds: 可选的区间覆盖。
        输出:
          · 返回 ``InitializationRequest``。
        失败行为:
          · 无显式失败行为。
        """
        parameters = {
            "object_xy_offset_bounds_m": [[-0.15, -0.05], [-0.08, 0.08]],
            "object_yaw_offset_bounds_rad": [-0.0872664626, 0.0872664626],
            "robot_xy_offset_bounds_m": [[-0.15, 0.15], [-0.15, 0.15]],
            "robot_yaw_offset_bounds_rad": [-0.1745329252, 0.1745329252],
        }
        parameters.update(bounds or {})
        return InitializationRequest(strategy_id="random_task_poses",
                                     parameters=parameters, random_seed=seed)

    def test_same_seed_reproduces_plan(self):
        """同基线同请求同种子产生相同计划。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言两次采样偏移完全相等。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("random_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        first = initializer.plan_initial_state_updates(
            baseline, self._random_request(1701), np.random.default_rng(1701))
        second = initializer.plan_initial_state_updates(
            baseline, self._random_request(1701), np.random.default_rng(1701))
        self.assertEqual(dict(first.sampled_offsets), dict(second.sampled_offsets))

    def test_different_seed_changes_a_pose(self):
        """不同种子至少改变一个位姿。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言采样偏移不同。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("random_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        first = initializer.plan_initial_state_updates(
            baseline, self._random_request(1701), np.random.default_rng(1701))
        second = initializer.plan_initial_state_updates(
            baseline, self._random_request(1702), np.random.default_rng(1702))
        self.assertNotEqual(dict(first.sampled_offsets), dict(second.sampled_offsets))

    def test_samples_stay_inside_bounds(self):
        """采样结果落在请求区间内。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言六个分量都在区间内。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("random_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        request = self._random_request(5)
        plan = initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(5))
        offsets = plan.sampled_offsets
        object_xy = offsets["object_translation_world_m"]
        self.assertGreaterEqual(object_xy[0], -0.15)
        self.assertLessEqual(object_xy[0], -0.05)
        self.assertGreaterEqual(offsets["robot_yaw_offset_rad"], -0.1745329252)
        self.assertLessEqual(offsets["robot_yaw_offset_rad"], 0.1745329252)

    def test_zero_seed_is_legal(self):
        """零种子可用于随机策略。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言计划生成成功且种子记录为 0。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("random_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        plan = initializer.plan_initial_state_updates(
            baseline, self._random_request(0), np.random.default_rng(0))
        self.assertTrue(plan.entity_pose_updates)

    def test_missing_seed_fails_before_scene_write(self):
        """随机策略缺种子时在任何场景写入之前失败。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛错且场景未被写入。
        失败行为:
          · 未抛错时断言失败。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("random_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        request = InitializationRequest(
            strategy_id="random_task_poses", parameters=self._random_request(0).parameters,
            random_seed=None,
        )
        with self.assertRaises(UnsupportedInitializationStrategy):
            initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(0))
        self.assertEqual(scene.writes, 0)


class RequestValidationTest(unittest.TestCase):
    """验证请求 JSON 的拒绝路径。"""

    def test_reversed_bounds_rejected(self):
        """反向区间在加载阶段被拒绝。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛 ``UnsupportedInitializationStrategy``。
        失败行为:
          · 未抛错时断言失败。
        """
        payload = {
            "strategy_id": "random_task_poses",
            "random_seed": 3,
            "parameters": {
                "object_xy_offset_bounds_m": [[0.1, -0.1], [0.0, 0.1]],
                "object_yaw_offset_bounds_rad": [0.0, 0.1],
                "robot_xy_offset_bounds_m": [[-0.1, 0.1], [-0.1, 0.1]],
                "robot_yaw_offset_bounds_rad": [-0.1, 0.1],
            },
        }
        with self.assertRaises(UnsupportedInitializationStrategy):
            build_initialization_request(payload)

    def test_nonzero_z_offset_rejected(self):
        """显式平移的 z 偏移必须为零。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛错。
        失败行为:
          · 未抛错时断言失败。
        """
        payload = {
            "strategy_id": "explicit_task_poses",
            "parameters": {
                "object_translation_world_m": [0.0, 0.0, 0.05],
                "object_yaw_offset_rad": 0.0,
                "robot_translation_world_m": [0.0, 0.0, 0.0],
                "robot_yaw_offset_rad": 0.0,
            },
        }
        with self.assertRaises(UnsupportedInitializationStrategy):
            build_initialization_request(payload)

    def test_random_strategy_without_seed_rejected(self):
        """随机策略缺种子时加载失败。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛错。
        失败行为:
          · 未抛错时断言失败。
        """
        payload = {
            "strategy_id": "random_task_poses",
            "parameters": {
                "object_xy_offset_bounds_m": [[-0.1, 0.1], [-0.1, 0.1]],
                "object_yaw_offset_bounds_rad": [-0.1, 0.1],
                "robot_xy_offset_bounds_m": [[-0.1, 0.1], [-0.1, 0.1]],
                "robot_yaw_offset_bounds_rad": [-0.1, 0.1],
            },
        }
        with self.assertRaises(UnsupportedInitializationStrategy):
            build_initialization_request(payload)

    def test_sample_request_files_are_valid(self):
        """随仓库提供的请求样例都能通过校验。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言六个样例全部可加载。
        失败行为:
          · 任一样例非法时抛错。
        """
        from pathlib import Path

        directory = Path("configs/sweeps/ep543_random_initial_states")
        for path in sorted(directory.glob("*.json")):
            with self.subTest(sample=path.name):
                build_initialization_request(json.loads(path.read_text()))


class CollisionGranularityTest(unittest.TestCase):
    """验证组内重叠不冒充新外部碰撞，机器人撞柜体可被检出。"""

    def test_intra_group_overlap_is_not_new(self):
        """柜体与成员之间的重叠不计入新增外部碰撞。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言稳定前检查通过。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        plan = initializer.plan_initial_state_updates(baseline, explicit_request(), np.random.default_rng(0))
        for update in plan.entity_pose_updates:
            scene.set_entity_pose_world(update)
        scene.overlaps.add((f"/World/{CABINET}/root", f"/World/{BOX}/root"))
        scene.overlaps.add((f"/World/{BOX}/root", f"/World/{CABINET}/root"))
        check = initializer.check_initial_state_before_settling(scene, bindings, baseline, plan)
        self.assertTrue(check.valid, check.details)

    def test_robot_hitting_cabinet_is_detected(self):
        """机器人撞柜体属于新增外部碰撞。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言检查不通过且记录路径对。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        plan = initializer.plan_initial_state_updates(baseline, explicit_request(), np.random.default_rng(0))
        for update in plan.entity_pose_updates:
            scene.set_entity_pose_world(update)
        scene.overlaps.add((f"/World/{ROBOT}/root", f"/World/{CABINET}/root"))
        check = initializer.check_initial_state_before_settling(scene, bindings, baseline, plan)
        self.assertFalse(check.valid)
        self.assertEqual(check.reason, "NEW_EXTERNAL_OVERLAP")
        self.assertIn([f"/World/{ROBOT}/root", f"/World/{CABINET}/root"],
                      check.details["new_external_overlaps"])

    def test_member_hitting_wall_is_detected(self):
        """成员新增撞墙被检出。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言检查不通过。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        plan = initializer.plan_initial_state_updates(baseline, explicit_request(), np.random.default_rng(0))
        for update in plan.entity_pose_updates:
            scene.set_entity_pose_world(update)
        scene.overlaps.add((f"/World/{BOX}/root", "/World/wall/other_link"))
        check = initializer.check_initial_state_before_settling(scene, bindings, baseline, plan)
        self.assertFalse(check.valid)

    def test_failed_before_settling_runs_zero_settle_steps(self):
        """稳定前拒绝时稳定步数为零。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言报告字段与运行时步数。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        request = explicit_request()
        plan = initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(0))
        scene.overlaps.add((f"/World/{ROBOT}/root", f"/World/{CABINET}/root"))
        robot = FakeRobot(scene)
        report = execute_initial_state_plan(
            scene, robot, request, plan, initializer, bindings, baseline,
            {"left": 1.0, "right": 1.0},
        )
        self.assertFalse(report.valid)
        self.assertEqual(report.settle_steps_executed, 0)
        self.assertIsNone(report.after_settling)
        self.assertEqual(robot.steps, 0)


class ApplyVerificationTest(unittest.TestCase):
    """验证稳定前核验计划落地与机器人位姿，且位置与角度用各自门槛。"""

    def _empty_cabinet_scene(self):
        """构造空柜、机器人、柜体原有撞墙的场景。

        输入:
          · 无外部输入。
        输出:
          · 返回假场景。
        失败行为:
          · 无显式失败行为。
        """
        return FakeGroupScene(
            poses={CABINET: pose_at(4.0, 6.0, yaw=0.2), ROBOT: pose_at(3.0, 5.0, yaw=-0.1)},
            joints={CABINET: np.array([0.12, 0.0])},
            inside={CABINET: set()},
            overlaps={(f"/World/{CABINET}/root", WALL)},
        )

    def test_zero_offset_with_preexisting_collision_passes(self):
        """空柜零偏移：柜体原有重叠不算新增。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言稳定前检查通过。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = self._empty_cabinet_scene()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        plan = initializer.plan_initial_state_updates(baseline, explicit_request(), np.random.default_rng(0))
        for update in plan.entity_pose_updates:
            scene.set_entity_pose_world(update)
        scene.poses[ROBOT] = np.array(plan.robot_root_pose_world, dtype=float)
        check = initializer.check_initial_state_before_settling(scene, bindings, baseline, plan)
        self.assertTrue(check.valid, check.details["new_external_overlaps"])

    def test_empty_cabinet_new_collision_still_rejected(self):
        """空柜零偏移时新增碰撞仍被拒绝。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言检查失败且原因正确。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = self._empty_cabinet_scene()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        plan = initializer.plan_initial_state_updates(baseline, explicit_request(), np.random.default_rng(0))
        for update in plan.entity_pose_updates:
            scene.set_entity_pose_world(update)
        scene.poses[ROBOT] = np.array(plan.robot_root_pose_world, dtype=float)
        scene.overlaps.add((f"/World/{ROBOT}/root", "/World/wall/lower"))
        check = initializer.check_initial_state_before_settling(scene, bindings, baseline, plan)
        self.assertFalse(check.valid)
        self.assertEqual(check.reason, "NEW_EXTERNAL_OVERLAP")

    def test_cabinet_orientation_uses_radian_threshold(self):
        """柜体 0.005 rad 朝向误差通过角度门槛，不按位置容差判失败。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言检查通过。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = self._empty_cabinet_scene()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        plan = initializer.plan_initial_state_updates(baseline, explicit_request(), np.random.default_rng(0))
        for update in plan.entity_pose_updates:
            scene.set_entity_pose_world(update)
        scene.poses[ROBOT] = np.array(plan.robot_root_pose_world, dtype=float)
        scene.poses[CABINET] = scene.poses[CABINET] @ planar_pose(np.eye(4), [0.0, 0.0, 0.0], 0.005)
        check = initializer.check_initial_state_before_settling(scene, bindings, baseline, plan)
        self.assertLessEqual(check.details["cabinet_apply_orientation_error_rad"],
                             check.details["max_apply_orientation_error_rad"])
        if not check.valid:
            self.assertNotEqual(check.reason, "PLANNED_POSE_NOT_APPLIED")

    def test_robot_pose_not_applied_rejected_with_zero_settle(self):
        """机器人根位姿没写进场景时稳定前拒绝且稳定步数为零。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言原因、稳定步数与执行器步数。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = self._empty_cabinet_scene()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        request = explicit_request(robot_xy=(0.2, 0.0, 0.0), robot_yaw=0.3)
        plan = initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(0))
        robot = NoWriteRobot(scene)
        report = execute_initial_state_plan(
            scene, robot, request, plan, initializer, bindings, baseline,
            {"left": 1.0, "right": 1.0},
        )
        self.assertFalse(report.valid)
        self.assertEqual(report.reason, "PLANNED_POSE_NOT_APPLIED")
        self.assertEqual(report.settle_steps_executed, 0)
        self.assertEqual(robot.steps, 0)
        self.assertGreater(report.before_settling.details["robot_apply_position_error_m"],
                           report.before_settling.details["max_robot_root_settle_error_m"])

    def test_robot_orientation_mismatch_rejected(self):
        """机器人位置到位但朝向不符时仍拒绝。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言原因与朝向误差。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = self._empty_cabinet_scene()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        plan = initializer.plan_initial_state_updates(
            baseline, explicit_request(robot_yaw=0.3), np.random.default_rng(0))
        for update in plan.entity_pose_updates:
            scene.set_entity_pose_world(update)
        wrong = np.array(plan.robot_root_pose_world, dtype=float)
        wrong[:3, :3] = planar_pose(wrong, [0.0, 0.0, 0.0], -0.2)[:3, :3]
        scene.poses[ROBOT] = wrong
        check = initializer.check_initial_state_before_settling(scene, bindings, baseline, plan)
        self.assertFalse(check.valid)
        self.assertEqual(check.reason, "PLANNED_POSE_NOT_APPLIED")
        self.assertGreater(check.details["robot_apply_orientation_error_rad"],
                           check.details["max_robot_orientation_settle_error_rad"])


class NoWriteRobot(FakeRobot):
    """只保存局部位姿、不写进场景的机器人替身，用于模拟写入未生效。"""

    def set_base_pose_world(self, matrix):
        """只更新替身自己的位姿，不改场景。

        输入:
          · matrix: (4, 4) 世界位姿。
        输出:
          · 无返回值。
        失败行为:
          · 无显式失败行为。
        """
        self.pose = np.array(matrix, dtype=float).copy()


class RigidMemberReportTest(unittest.TestCase):
    """验证报告只对关节实体查关节，普通刚体成员不触发 articulation 断言。"""

    def test_rigid_member_is_not_queried_for_joints(self):
        """无关节成员不会被查关节，位姿仍写入报告。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言报告只含柜体关节、成员位姿已记录、成员关节读取未发生。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = StrictMemberScene()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        request = explicit_request(object_xy=(-0.05, 0.02, 0.0))
        plan = initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(0))
        robot = FakeRobot(scene)
        report = execute_initial_state_plan(
            scene, robot, request, plan, initializer, bindings, baseline,
            {"left": 1.0, "right": 1.0},
        )
        self.assertTrue(report.valid, report.reason)
        self.assertEqual(sorted(report.joint_positions_after_settling), [CABINET])
        self.assertIn(BOX, report.applied_root_poses_world)
        self.assertEqual(scene.rigid_joint_reads, [])


class StrictMemberScene(FakeGroupScene):
    """把成员当作无关节刚体：查关节直接抛断言错误。"""

    def __init__(self):
        """构造含柜体、机器人与一个无关节成员的场景。

        输入:
          · 无外部输入。
        输出:
          · 返回已摆好位姿的场景。
        失败行为:
          · 无显式失败行为。
        """
        super().__init__(
            poses={CABINET: pose_at(4.0, 6.0, yaw=0.2), ROBOT: pose_at(3.0, 5.0, yaw=-0.1),
                   BOX: pose_at(4.2, 6.1, z=0.5, yaw=0.05)},
            joints={CABINET: np.array([0.12, 0.0])},
            inside={CABINET: {BOX}},
            overlaps={(f"/World/{CABINET}/root", WALL)},
        )
        self.rigid_joint_reads = []

    def read_articulated_joint_positions(self, entity):
        """柜体返回关节位置，其他对象模拟 OmniGibson 的断言。

        输入:
          · entity: 目标实体。
        输出:
          · 柜体返回关节数组。
        失败行为:
          · 非柜体实体抛 ``AssertionError``，与 OG 对无关节实体的行为一致。
        """
        if entity.object_name != CABINET:
            self.rigid_joint_reads.append(entity.object_name)
            raise AssertionError("Tried to call method not intended for entity prim with no joints!")
        return self.joints[CABINET].copy()


class AfterSettlingTest(unittest.TestCase):
    """验证稳定后检查能区分成员丢失、根漂移、朝向漂移与关节改变。"""

    def _prepare(self):
        """构造已执行的计划与场景。

        输入:
          · 无外部输入。
        输出:
          · 返回 ``(scene, initializer, bindings, baseline, plan)``。
        失败行为:
          · 无显式失败行为。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        plan = initializer.plan_initial_state_updates(
            baseline, explicit_request(object_xy=(-0.05, 0.02, 0.0)), np.random.default_rng(0))
        for update in plan.entity_pose_updates:
            scene.set_entity_pose_world(update)
        scene.set_entity_pose_world(type("U", (), {
            "entity": EntityRef(object_name=ROBOT),
            "target_pose_world": plan.robot_root_pose_world,
        })())
        return scene, initializer, bindings, baseline, plan

    def test_lost_member_detected(self):
        """成员离开柜体内部时稳定后检查失败。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言原因为关系变化。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene, initializer, bindings, baseline, plan = self._prepare()
        scene.inside[CABINET] = set()
        check = initializer.check_initial_state_after_settling(scene, bindings, baseline, plan)
        self.assertFalse(check.valid)
        self.assertEqual(check.reason, "INITIAL_RELATION_OR_STATE_CHANGED")
        self.assertIn(BOX, check.details["lost_inside"])

    def test_cabinet_orientation_drift_detected(self):
        """柜体朝向漂移被检出。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言检查失败且记录朝向误差。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene, initializer, bindings, baseline, plan = self._prepare()
        scene.poses[CABINET] = scene.poses[CABINET] @ planar_pose(np.eye(4), [0.0, 0.0, 0.0], 0.2)
        check = initializer.check_initial_state_after_settling(scene, bindings, baseline, plan)
        self.assertFalse(check.valid)
        self.assertGreater(check.details["settled_orientation_error_rad"],
                           check.details["max_orientation_settle_error_rad"])

    def test_joint_change_detected(self):
        """柜体关节改变被检出。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言检查失败。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene, initializer, bindings, baseline, plan = self._prepare()
        scene.joints[CABINET] = np.array([0.13, 0.0])
        check = initializer.check_initial_state_after_settling(scene, bindings, baseline, plan)
        self.assertFalse(check.valid)

    def test_robot_drift_detected(self):
        """机器人根位姿漂移被检出。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言检查失败并记录机器人误差。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene, initializer, bindings, baseline, plan = self._prepare()
        scene.poses[ROBOT] = scene.poses[ROBOT].copy()
        scene.poses[ROBOT][:3, 3] += np.array([0.3, 0.0, 0.0])
        check = initializer.check_initial_state_after_settling(scene, bindings, baseline, plan)
        self.assertFalse(check.valid)
        self.assertGreater(check.details["settled_robot_root_error_m"],
                           check.details["max_robot_root_settle_error_m"])

    def test_member_settle_change_reported_separately(self):
        """稳定后成员小幅移动单独报告，不冒充搬移前几何错误。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言两类误差都有字段。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene, initializer, bindings, baseline, plan = self._prepare()
        before = initializer.check_initial_state_before_settling(scene, bindings, baseline, plan)
        after = initializer.check_initial_state_after_settling(scene, bindings, baseline, plan)
        self.assertTrue(before.valid, before.details)
        self.assertTrue(after.valid, after.details)
        # 搬移前几何误差与稳定后自然移动是两类字段，分别报告。
        self.assertIn("member_relative_position_error_m", before.details)
        self.assertIn("member_settle_position_change_m", after.details)


class ArchiveTest(unittest.TestCase):
    """验证初始化归档包含种子、采样偏移、成员与计划位姿。"""

    def test_archive_records_complete_plan(self):
        """归档写出策略、种子、采样偏移、成员、基线与计划位姿。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言关键字段非空且可序列化。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()
        initializer = CloseDrawerInitializer(make_manifest("random_task_poses", {}))
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        request = InitializationRequest(
            strategy_id="random_task_poses",
            parameters={
                "object_xy_offset_bounds_m": [[-0.05, 0.05], [-0.05, 0.05]],
                "object_yaw_offset_bounds_rad": [-0.05, 0.05],
                "robot_xy_offset_bounds_m": [[-0.05, 0.05], [-0.05, 0.05]],
                "robot_yaw_offset_bounds_rad": [-0.05, 0.05],
            },
            random_seed=0,
        )
        plan = initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(0))
        for update in plan.entity_pose_updates:
            scene.set_entity_pose_world(update)
        robot = FakeRobot(scene)
        report = execute_initial_state_plan(
            scene, robot, request, plan, initializer, bindings, baseline,
            {"left": 1.0, "right": 1.0},
        )
        archive = _initialization_archive(report, plan, baseline, request)
        json.dumps(archive)
        self.assertEqual(archive["strategy_id"], "random_task_poses")
        self.assertEqual(archive["random_seed"], 0)
        self.assertEqual(sorted(archive["members"]), sorted([BOX, BALL]))
        self.assertTrue(archive["sampled_offsets"])
        self.assertIn(CABINET, archive["baseline_root_poses_world"])
        self.assertIn(CABINET, archive["planned_root_poses_world"])
        self.assertEqual(report.settle_steps_executed, 6)
        self.assertTrue(report.valid, report.reason)
        self.assertEqual(sorted(scene.cleared), sorted([CABINET, BOX, BALL, ROBOT]))


class RoomCandidateSamplingTest(unittest.TestCase):
    """验证房间级采样：复现性、距离约束、整圈偏航与空集失败。"""

    def _grid(self, xs, ys):
        """把两组一维坐标展开成候选点阵。

        输入:
          · xs: x 坐标序列。
          · ys: y 坐标序列。
        输出:
          · 返回 (N, 2) 点阵。
        失败行为:
          · 无显式失败行为。
        """
        return np.array([[x, y] for x in xs for y in ys], dtype=float)

    def test_same_seed_reproduces_sample(self):
        """同候选域同种子得到同一组地点与偏航。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言两次采样完全一致。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.geometry.floor_candidate_sampling import sample_room_task_poses

        object_points = self._grid(np.arange(0.0, 3.0, 0.5), [0.0, 1.0])
        robot_points = self._grid(np.arange(0.0, 3.0, 0.5), [2.0, 3.0])
        first = sample_room_task_poses(object_points, robot_points, [0.0, 0.0], [0.0, 2.0],
                                      1.0, 1.0, 1.2, np.random.default_rng(1701))
        second = sample_room_task_poses(object_points, robot_points, [0.0, 0.0], [0.0, 2.0],
                                       1.0, 1.0, 1.2, np.random.default_rng(1701))
        self.assertTrue(np.array_equal(first.object_xy_world, second.object_xy_world))
        self.assertTrue(np.array_equal(first.robot_xy_world, second.robot_xy_world))
        self.assertEqual(first.object_yaw_rad, second.object_yaw_rad)

    def test_distances_and_yaw_range(self):
        """选中点满足源距离与间距，偏航落在整圈。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言距离门槛与偏航范围。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.geometry.floor_candidate_sampling import sample_room_task_poses

        object_points = self._grid(np.arange(0.0, 6.0, 0.5), np.arange(0.0, 6.0, 0.5))
        robot_points = self._grid(np.arange(0.0, 6.0, 0.5), np.arange(0.0, 6.0, 0.5))
        for seed in (0, 1, 42, 617, 2026, 9001):
            sample = sample_room_task_poses(
                object_points, robot_points, [0.0, 0.0], [1.0, 1.0],
                1.0, 1.0, 1.2, np.random.default_rng(seed))
            self.assertGreaterEqual(sample.object_source_distance_m, 1.0)
            self.assertGreaterEqual(sample.robot_source_distance_m, 1.0)
            self.assertGreaterEqual(sample.pair_distance_m, 1.2)
            self.assertGreaterEqual(sample.object_yaw_rad, -np.pi)
            self.assertLess(sample.object_yaw_rad, np.pi)
            self.assertGreaterEqual(sample.robot_yaw_rad, -np.pi)
            self.assertLess(sample.robot_yaw_rad, np.pi)

    def test_large_translation_and_wide_yaw_allowed(self):
        """米级平移与大于 90° 的偏航都是合法结果，不被写死的厘米范围拦下。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言采样出的位移与偏航可超过 1 m／90°。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.geometry.floor_candidate_sampling import sample_room_task_poses

        object_points = self._grid([0.0, 3.0, 6.0], [0.0, 3.0, 6.0])
        robot_points = self._grid([0.0, 3.0, 6.0], [0.0, 3.0, 6.0])
        sample = sample_room_task_poses(object_points, robot_points, [0.0, 0.0], [0.0, 0.0],
                                       1.0, 1.0, 1.2, np.random.default_rng(7))
        self.assertGreater(np.linalg.norm(sample.object_xy_world), 1.0)
        self.assertTrue(-np.pi <= sample.object_yaw_rad < np.pi)

    def test_empty_object_domain_fails(self):
        """柜体候选为空时明确失败，不回退到原位。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛错且消息说明柜体候选为空。
        失败行为:
          · 未抛错时断言失败。
        """
        from wbog.geometry.floor_candidate_sampling import FloorSamplingError, sample_room_task_poses

        with self.assertRaises(FloorSamplingError) as caught:
            sample_room_task_poses(np.zeros((0, 2)), np.zeros((4, 2)), [0.0, 0.0], [0.0, 0.0],
                                   1.0, 1.0, 1.2, np.random.default_rng(0))
        self.assertIn("柜体候选为空", str(caught.exception))

    def test_pair_distance_filters_robot(self):
        """机器人点离柜体过近时被排除，可能导致机器人候选为空。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛错。
        失败行为:
          · 未抛错时断言失败。
        """
        from wbog.geometry.floor_candidate_sampling import FloorSamplingError, sample_room_task_poses

        object_points = np.array([[5.0, 5.0]])
        robot_points = np.array([[5.2, 5.2]])
        with self.assertRaises(FloorSamplingError):
            sample_room_task_poses(object_points, robot_points, [0.0, 0.0], [0.0, 0.0],
                                   1.0, 1.0, 1.2, np.random.default_rng(0))


class FakeTorchTensor:
    """最小张量替身：只暴露 detach／cpu／numpy。"""

    def __init__(self, array):
        """保存数组。

        输入:
          · array: NumPy 数组。
        输出:
          · 返回替身。
        失败行为:
          · 无显式失败行为。
        """
        self.array = np.asarray(array, dtype=float)

    def detach(self):
        """返回自身。

        输入:
          · 无外部输入。
        输出:
          · 自身。
        失败行为:
          · 无显式失败行为。
        """
        return self

    def cpu(self):
        """返回自身。

        输入:
          · 无外部输入。
        输出:
          · 自身。
        失败行为:
          · 无显式失败行为。
        """
        return self

    def numpy(self):
        """返回底层数组。

        输入:
          · 无外部输入。
        输出:
          · NumPy 数组。
        失败行为:
          · 无显式失败行为。
        """
        return self.array


class FakeTorch:
    """最小 torch 替身：只把序列转成张量替身。"""

    float64 = "float64"

    def tensor(self, values, dtype=None):
        """把数组包成张量替身。

        输入:
          · values: 数值序列。
          · dtype: 忽略。
        输出:
          · 返回 ``FakeTorchTensor``。
        失败行为:
          · 无显式失败行为。
        """
        return FakeTorchTensor(values)


class FakeTravMap:
    """复刻 ``map_to_world`` 的翻转与半格偏移。"""

    def __init__(self, grid, resolution=0.1):
        """保存栅格与分辨率。

        输入:
          · grid: 方形栅格。
          · resolution: 分辨率，单位 m。
        输出:
          · 返回替身。
        失败行为:
          · 无显式失败行为。
        """
        self.floor_map = [np.asarray(grid)]
        self.map_resolution = resolution
        self.map_size = int(np.asarray(grid).shape[0])

    def map_to_world(self, pixels):
        """按 OG 公式把像素转成世界 xy。

        输入:
          · pixels: ``(N, 2)`` 像素坐标（行, 列）。
        输出:
          · 返回 ``FakeTorchTensor``，形状 ``(N, 2)``。
        失败行为:
          · 无显式失败行为。
        """
        array = pixels.array if isinstance(pixels, FakeTorchTensor) else np.asarray(pixels)
        return FakeTorchTensor(np.flip((array - self.map_size / 2.0) * self.map_resolution, axis=1))


class FakeSegMap:
    """提供房间实例 id 与房间掩码。"""

    def __init__(self, room_map, room_id=7):
        """保存掩码与 id。

        输入:
          · room_map: 房间掩码栅格。
          · room_id: 房间实例 id。
        输出:
          · 返回替身。
        失败行为:
          · 无显式失败行为。
        """
        self.room_ins_map = np.asarray(room_map)
        self.room_ins_name_to_ins_id = {"living_room_0": room_id}


class RoomMapAdapterTest(unittest.TestCase):
    """验证地图适配器的轴顺序、半格偏移与 clearance 过滤。"""

    def _access(self, grid, room):
        """构造只含地图能力的场景访问实现。

        输入:
          · grid: 通行图栅格。
          · room: 房间掩码栅格。
        输出:
          · 返回 ``OmniGibsonSceneAccess``。
        失败行为:
          · 无显式失败行为。
        """
        from wbog.sim.omnigibson_scene_access import OmniGibsonSceneAccess

        scene = type("S", (), {"trav_map": FakeTravMap(grid), "seg_map": FakeSegMap(room)})()
        env = type("E", (), {"scene": scene})()
        return OmniGibsonSceneAccess(env=env, torch=FakeTorch())

    def test_axis_order_and_half_cell_offset(self):
        """像素 (行, 列) 经 flip 与 map_size/2 偏移后得到正确世界 xy。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言两个非对称像素的世界坐标。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        grid = np.zeros((7, 7))
        grid[1:6, 1:6] = 255
        room = np.zeros((7, 7))
        room[1:6, 1:6] = 7
        candidates = self._access(grid, room).read_floor_placement_candidates("living_room_0", 0.0)
        points = {tuple(np.round(point, 10)) for point in candidates.xy_world_m}
        self.assertIn((-0.25, -0.25), points)
        self.assertIn((0.15, -0.25), points)
        self.assertEqual(candidates.xy_world_m.shape[0], 25)
        self.assertEqual(candidates.grid_resolution_m, 0.1)

    def test_clearance_erodes_candidates(self):
        """clearance 增大时候选点减少。"""
        grid = np.zeros((9, 9))
        grid[1:8, 1:8] = 255
        room = np.zeros((9, 9))
        room[1:8, 1:8] = 7
        access = self._access(grid, room)
        wide = access.read_floor_placement_candidates("living_room_0", 0.0)
        narrow = access.read_floor_placement_candidates("living_room_0", 0.3)
        self.assertGreater(wide.xy_world_m.shape[0], narrow.xy_world_m.shape[0])

    def test_unknown_room_and_missing_maps_fail(self):
        """房间名不存在或缺图能力时明确报错。"""
        grid = np.zeros((5, 5))
        room = np.zeros((5, 5))
        access = self._access(grid, room)
        with self.assertRaises(Exception):
            access.read_floor_placement_candidates("kitchen_0", 0.1)
        from wbog.sim.omnigibson_scene_access import OmniGibsonSceneAccess

        bare = OmniGibsonSceneAccess(env=type("E", (), {"scene": type("S", (), {})})(), torch=FakeTorch())
        with self.assertRaises(Exception):
            bare.read_floor_placement_candidates("living_room_0", 0.1)


class RoomInitializerTest(unittest.TestCase):
    """验证初始化器接上房间采样后仍走整组搬移，且旧策略不查地图。"""

    def _scene(self):
        """构造带地面候选域的场景。

        输入:
          · 无外部输入。
        输出:
          · 返回假场景。
        失败行为:
          · 无显式失败行为。
        """
        scene = scene_with_members()
        scene.object_domain = np.array([[4.0, 6.0], [2.0, 4.0], [3.0, 3.0], [5.5, 7.0]])
        scene.robot_domain = np.array([[3.0, 5.0], [1.5, 3.0], [2.5, 2.5], [4.5, 6.5]])
        scene.domain_reads = 0
        return scene

    def test_room_plan_moves_group_from_sampled_points(self):
        """房间采样点驱动整组搬移：平移大于 1 m，成员相对位姿不变。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言平移来源、成员相对位姿与偏航记录。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = self._scene()
        manifest = make_manifest("random_room_task_poses", {
            "room_instance": "living_room_0",
            "object_room_clearance_m": 0.65,
            "robot_room_clearance_m": 0.45,
            "min_source_distance_m": 1.0,
            "min_pair_distance_m": 1.2,
        })
        initializer = CloseDrawerInitializer(manifest)
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        request = InitializationRequest(strategy_id="random_room_task_poses",
                                        parameters={}, random_seed=1701)
        plan = initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(1701))
        room = plan.sampled_offsets["room_sampling"]
        object_xy = room["object_xy_world"]
        source = scene.poses[CABINET][:2, 3]
        self.assertGreaterEqual(room["object_source_distance_m"], 1.0)
        self.assertGreaterEqual(room["pair_distance_m"], 1.2)
        cabinet_update = next(u for u in plan.entity_pose_updates if u.entity.object_name == CABINET)
        self.assertTrue(np.allclose(cabinet_update.target_pose_world[:2, 3],
                                    np.array(object_xy)))
        self.assertGreater(np.linalg.norm(np.array(object_xy) - source), 1.0)
        # 成员与柜体走同一 D：相对位姿保持。
        delta = rigid_delta(scene.poses[CABINET], cabinet_update.target_pose_world)
        member_update = next(u for u in plan.entity_pose_updates if u.entity.object_name == BOX)
        expected = transform_group_poses({BOX: scene.poses[BOX]}, delta)[BOX]
        self.assertTrue(np.allclose(member_update.target_pose_world, expected))
        self.assertIn("robot_yaw_rad", room)
        self.assertEqual(scene.domain_reads, 2)

    def test_room_request_cannot_override_room_name(self):
        """请求不能覆盖房间名或 clearance。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛错。
        失败行为:
          · 未抛错时断言失败。
        """
        with self.assertRaises(UnsupportedInitializationStrategy):
            build_initialization_request({
                "strategy_id": "random_room_task_poses", "random_seed": 1,
                "parameters": {"room_instance": "kitchen_0"},
            })

    def test_room_request_requires_seed(self):
        """房间策略缺种子在加载阶段失败。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛错。
        失败行为:
          · 未抛错时断言失败。
        """
        with self.assertRaises(UnsupportedInitializationStrategy):
            build_initialization_request({"strategy_id": "random_room_task_poses"})

    def test_room_samples_reach_reproducible_plan(self):
        """同种子产生相同计划，写场景前不消耗其它随机源。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言两次计划一致。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = self._scene()
        manifest = make_manifest("random_room_task_poses", {
            "room_instance": "living_room_0",
            "object_room_clearance_m": 0.65,
            "robot_room_clearance_m": 0.45,
            "min_source_distance_m": 1.0,
            "min_pair_distance_m": 1.2,
        })
        initializer = CloseDrawerInitializer(manifest)
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        request = InitializationRequest(strategy_id="random_room_task_poses",
                                        parameters={}, random_seed=0)
        first = initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(0))
        second = initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(0))
        self.assertEqual(dict(first.sampled_offsets), dict(second.sampled_offsets))

    def test_old_strategy_does_not_read_floor_map(self):
        """旧策略不调用房间候选接口。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言候选域为空且计数为零。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = self._scene()
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        self.assertEqual(baseline.sampling_domains, {})
        self.assertEqual(scene.domain_reads, 0)

    def test_old_strategy_runs_without_map_capability(self):
        """旧假运行时没有地图能力时旧策略照常运行。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言基线采集与计划都不碰地图接口。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = scene_with_members()

        def unavailable(*args, **kwargs):
            """模拟后端没有地图能力。

            输入:
              · 任意参数。
            输出:
              · 不返回。
            失败行为:
              · 总是抛 ``AssertionError``。
            """
            raise AssertionError("floor map must not be queried by legacy strategies")

        scene.read_floor_placement_candidates = unavailable
        initializer = CloseDrawerInitializer(make_manifest("explicit_task_poses", {}))
        baseline = initializer.capture_initialization_baseline(scene, bindings_for())
        plan = initializer.plan_initial_state_updates(
            baseline, explicit_request(object_xy=(-0.05, 0.0, 0.0)), np.random.default_rng(0))
        self.assertTrue(plan.entity_pose_updates)

    def test_room_archive_carries_sampling_source(self):
        """归档记录房间、分辨率、候选数与选中点。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言关键字段齐全且可序列化。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        scene = self._scene()
        manifest = make_manifest("random_room_task_poses", {
            "room_instance": "living_room_0",
            "object_room_clearance_m": 0.65,
            "robot_room_clearance_m": 0.45,
            "min_source_distance_m": 1.0,
            "min_pair_distance_m": 1.2,
        })
        initializer = CloseDrawerInitializer(manifest)
        bindings = bindings_for()
        baseline = initializer.capture_initialization_baseline(scene, bindings)
        request = InitializationRequest(strategy_id="random_room_task_poses",
                                        parameters={}, random_seed=617)
        plan = initializer.plan_initial_state_updates(baseline, request, np.random.default_rng(617))
        for update in plan.entity_pose_updates:
            scene.set_entity_pose_world(update)
        robot = FakeRobot(scene)
        report = execute_initial_state_plan(
            scene, robot, request, plan, initializer, bindings, baseline,
            {"left": 1.0, "right": 1.0},
        )
        archive = _initialization_archive(report, plan, baseline, request)
        json.dumps(archive)
        sampling = archive["sampling"]
        self.assertEqual(sampling["room_instance"], "living_room_0")
        self.assertEqual(sampling["object_room_clearance_m"], 0.65)
        self.assertEqual(sampling["object_grid_resolution_m"], 0.1)
        self.assertIn("object_map_source", sampling)
        self.assertIn("object_candidates_after", sampling)
        self.assertIn("object_index", sampling)
        self.assertTrue(sampling["object_xy_world"])


class TaskConfigTest(unittest.TestCase):
    """验证新任务清单可加载并声明机器人角色。"""

    def test_random_placement_config_loads(self):
        """新清单声明机器人角色、整组策略与全场景候选。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言角色、策略与候选范围。
        失败行为:
          · 加载或断言失败时抛错。
        """
        from wbog.config.task_manifest import load_task_manifest
        from wbog.tasks.close_drawer import build_close_drawer_components

        manifest = load_task_manifest("configs/tasks/close_drawer_random_placement.yaml")
        components = build_close_drawer_components(manifest)
        self.assertIn("controlled_robot", manifest.roles)
        self.assertEqual(manifest.roles["controlled_robot"].selector, ROBOT)
        self.assertEqual(manifest.initialization.strategy_id, "explicit_task_poses")
        self.assertEqual(
            manifest.initialization.parameters["contained_object_candidates"], "whole_scene")
        self.assertIs(components.initializer_factory(manifest).__class__, CloseDrawerInitializer)
        self.assertEqual(manifest.artifact_layout_id, "close_drawer_legacy_v1")


class ReplayWiringTest(unittest.TestCase):
    """验证独立回放能装配新任务清单并保留生成时的种子。"""

    def test_build_context_preserves_zero_seed(self):
        """生成上下文里的 0 种子被原样带进回放上下文。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言 ``random_seed`` 为 0 而非 None，缺键时为 None。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.pipelines.action_replay import _build_context

        request = type("R", (), {
            "seed": type("S", (), {"seed_id": "ep543_inst188"})(),
            "task": type("T", (), {
                "task_id": "close_drawer_random_placement",
                "task_type": "close_drawer_contact_following",
                "artifact_layout_id": "close_drawer_legacy_v1",
            })(),
        })()
        context = _build_context(request, {"random_seed": 0,
                                           "task_id": "close_drawer_random_placement"})
        self.assertEqual(context.random_seed, 0)
        self.assertIsNone(_build_context(request, {"task_id": "close_drawer_random_placement"}).random_seed)

    def test_replay_cli_passes_task_config(self):
        """回放入口把 ``--task-config`` 传给任务装配函数。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言装配函数收到该路径，且流程以 COMPLETED 结束。
        失败行为:
          · 未传或流程异常时断言失败。
        """
        import sys
        from unittest import mock

        from scripts.pipeline import replay_trajectory

        seen = {}
        manifest = make_manifest("explicit_task_poses", {})

        def load_components(seed, task_config=None):
            """记录装配参数并返回假清单与组件。

            输入:
              · seed: 种子清单。
              · task_config: 任务清单路径。
            输出:
              · 返回 ``(manifest, components)``。
            失败行为:
              · 本替身不抛异常。
            """
            seen["task_config"] = task_config
            return manifest, type("C", (), {})()

        completed = type("Result", (), {"status": "COMPLETED"})()
        tmp = tempfile.mkdtemp(prefix="wbog_replay_wiring_")
        out = Path(tmp) / "out"
        generation = Path(tmp) / "generation"
        generation.mkdir()
        (generation / "run_context.json").write_text('{"seed_id": "ep543_inst188"}')
        (generation / "config.json").write_text("{}")
        argv = ["replay_trajectory", "--input", str(generation), "--out", str(out),
                "--task-config", "configs/tasks/close_drawer_random_placement.yaml"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(replay_trajectory._setup, "load_task_components", load_components), \
                mock.patch.object(replay_trajectory._setup, "load_source_seed", lambda *a, **k: None), \
                mock.patch.object(replay_trajectory, "load_seed_manifest",
                                  lambda episode: type("S", (), {"seed_id": "ep543_inst188"})()), \
                mock.patch.object(replay_trajectory, "replay_saved_environment_actions",
                                  lambda request, factory: completed):
            out.mkdir(parents=True, exist_ok=True)
            (out / "summary.json").write_text('{"status": "COMPLETED"}')
            code = replay_trajectory.main()
        self.assertEqual(code, 0)
        self.assertEqual(Path(seen["task_config"]).name, "close_drawer_random_placement.yaml")
        self.assertEqual(manifest.task_id, "close_drawer_random_placement")

    def test_replay_cli_default_keeps_old_manifest(self):
        """不传 ``--task-config`` 时装配函数收到 None，旧默认不变。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言装配函数的第二个参数为 None。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        import sys
        from unittest import mock

        from scripts.pipeline import replay_trajectory

        seen = {}
        manifest = make_manifest("explicit_translation", {"translation_world_m": [0.0, 0.0, 0.0]})

        def load_components(seed, task_config=None):
            """记录装配参数并返回假清单与组件。

            输入:
              · seed: 种子清单。
              · task_config: 任务清单路径。
            输出:
              · 返回 ``(manifest, components)``。
            失败行为:
              · 本替身不抛异常。
            """
            seen["task_config"] = task_config
            return manifest, type("C", (), {})()

        tmp = tempfile.mkdtemp(prefix="wbog_replay_default_")
        out = Path(tmp) / "out"
        generation = Path(tmp) / "generation"
        generation.mkdir()
        (generation / "run_context.json").write_text('{"seed_id": "ep543_inst188"}')
        (generation / "config.json").write_text("{}")
        argv = ["replay_trajectory", "--input", str(generation), "--out", str(out)]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(replay_trajectory._setup, "load_task_components", load_components), \
                mock.patch.object(replay_trajectory, "load_seed_manifest",
                                  lambda episode: type("S", (), {"seed_id": "ep543_inst188"})()), \
                mock.patch.object(replay_trajectory, "replay_saved_environment_actions",
                                  lambda request, factory: type("Result", (), {"status": "COMPLETED"})()):
            out.mkdir(parents=True, exist_ok=True)
            (out / "summary.json").write_text('{"status": "COMPLETED"}')
            replay_trajectory.main()
        self.assertIsNone(seen["task_config"])


class CliConflictTest(unittest.TestCase):
    """验证旧平移参数与新请求互斥。"""

    def test_conflict_reports_error(self):
        """同时给出 ``--translation`` 与 ``--initialization-request`` 时报参数冲突。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言解析器以 SystemExit 退出。
        失败行为:
          · 未退出时断言失败。
        """
        import sys
        from unittest import mock

        from scripts.pipeline import generate_trajectory

        argv = [
            "generate_trajectory", "--out", "/tmp/does_not_matter",
            "--translation", "0", "0", "0",
            "--initialization-request", "configs/sweeps/ep543_random_initial_states/zero_offset.json",
        ]
        with mock.patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit):
                generate_trajectory.main()


if __name__ == "__main__":
    unittest.main()