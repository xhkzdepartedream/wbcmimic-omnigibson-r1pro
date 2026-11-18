"""初态更新执行：只执行计划，不判断合法性，不递归移动内部物体。

本模块承接 ``initial_geometry`` 中刚体搬移的执行部分，拆成通用动作：把实体根位姿按
``EntityPoseUpdate`` 写入指定世界位姿、把机器人根位姿写入指定世界位姿并刷新、用计数型
执行器按源夹爪命令让机器人空跑若干控制步稳定物理状态，以及按固定顺序编排“写位姿→
稳定前检查→稳定→稳定后检查”。新增重叠的合法性判断属于任务初始化器；本模块保证稳定前
拒绝时稳定步数为零且不伪造后置检查。
"""
from __future__ import annotations

import numpy as np

from wbog.contracts.scene_entities import EntityPoseUpdate, EntityRef, FrameRef
from wbog.geometry.rigid_transforms import matrix_to_quaternion_wxyz


def apply_robot_root_pose(runtime, pose_4x4):
    """把机器人根位姿写到指定世界位姿并刷新运行时几何。

    输入:
      · runtime: 提供 ``set_base_pose_world`` 或 ``set_base`` 的机器人执行器。
      · pose_4x4: 形状 (4, 4) 的目标世界位姿矩阵。
    输出:
      · 无返回值；调用运行时写入接口，由该接口在写入后刷新内部几何。
    失败行为:
      · 位姿非有限或不是 4x4 时抛 ``ValueError``；运行时两个接口都不可用或写入失败时抛 ``RuntimeError``。
    """
    matrix = np.asarray(pose_4x4, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("robot_root_pose_world must be a finite 4x4 matrix")
    writer = getattr(runtime, "set_base_pose_world", None)
    if callable(writer):
        writer(matrix)
        return
    writer = getattr(runtime, "set_base", None)
    if callable(writer):
        writer(matrix[:3, 3], matrix_to_quaternion_wxyz(matrix[:3, :3]))
        return
    raise RuntimeError("运行时没有可用的根位姿写入接口")


def apply_entity_pose_updates(scene, updates):
    """按给定顺序把每个实体的根位姿写到目标世界位姿。

    输入:
      · scene: 实现了 ``SceneAccess.set_entity_pose_world`` 的场景接口。
      · updates: ``EntityPoseUpdate`` 序列，顺序即写入顺序。
    输出:
      · 返回实际写入的更新数量。
    失败行为:
      · 任一更新位姿非法或写入失败时异常原样抛出，不吞掉已写入部分。
    """
    # 先全部校验再写入：任一计划位姿非法时不能留下"搬了一半"的场景。
    for update in updates:
        if not isinstance(update, EntityPoseUpdate):
            raise TypeError("each update must be an EntityPoseUpdate")
        matrix = np.asarray(update.target_pose_world, dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("target_pose_world must be a finite 4x4 matrix")
    written = 0
    for update in updates:
        scene.set_entity_pose_world(update)
        written += 1
    return written


def hold_robot_for_steps(runtime, steps, gripper_commands=None):
    """让机器人按源夹爪命令空跑指定步数，使物理状态稳定。

    输入:
      · runtime: 提供 ``read`` / ``q21`` / ``controller_contract`` / ``act`` 的机器人运行时。
      · steps: 稳定步数，必须为非负整数。
      · gripper_commands: 每步原样写进动作的源夹爪命令映射，steps 大于 0 时必填。
    输出:
      · 返回实际执行的步数。
    失败行为:
      · steps 为负数或 steps 大于 0 且缺夹爪命令时抛 ``ValueError``；执行器读写失败时异常原样抛出。
    """
    from wbog.robots.r1pro_action_mapping import map_body_velocity_to_environment_action
    from wbog.robots.r1pro_state import capture_robot_state

    if steps < 0:
        raise ValueError("steps must be non-negative")
    if steps > 0 and gripper_commands is None:
        raise ValueError("稳定步数大于 0 时必须提供源夹爪命令")
    for _ in range(steps):
        state = capture_robot_state(runtime)
        action = map_body_velocity_to_environment_action(
            state, np.zeros(21), runtime.controller_contract, runtime.control_dt, gripper_commands,
        )
        runtime.act(action)
    return steps


def clear_plan_velocities(scene, entities):
    """把计划指定的实体根速度与关节速度清零。

    算法与依据:
      · 搬移后残留的速度会让物体在第一个物理步里先被推开；因此清零必须紧跟位姿写入，
        与写入之间不能插入物理步。
      · 只清计划显式列出的实体；旧策略的 ``zero_velocity_entities`` 为空，行为不变。
    输入:
      · scene: 场景接口。
      · entities: ``EntityRef`` 序列。
    输出:
      · 返回实际清零的实体数量。
    失败行为:
      · 后端不支持速度写入时由场景接口抛 ``SceneBindingError``，不吞掉失败。
    """
    cleared = 0
    for entity in entities:
        scene.clear_entity_velocities(entity)
        cleared += 1
    return cleared


def apply_poses_with_replay(scene, runtime, plan):
    """在物理停止态写入计划位姿与关节状态，再重播并核对实测状态。

    算法与依据:
      · 播放态根位姿写入只更新 tensorized 缓冲，PhysX 场景查询仍指向换位前的碰撞体；
        窄相碰撞检查必须基于重播后重建的几何，否则会把旧几何当成真实重叠。
      · 重播会重建关节与控制器模式，因此机器人关节位置要显式给出：受控关节沿用实测，
        浮动基座关节按目标位姿重算。
    输入:
      · scene: 实现 ``apply_stopped_physics_teleport`` 的场景接口。
      · runtime: 提供 ``joint_state_for_replay`` 的机器人执行器。
      · plan: 已计划的 ``InitializationPlan``，其 ``replay_physics_after_pose_write`` 为真。
    输出:
      · 无返回值；返回时物理已重播且实测位姿与关节在容差内等于计划值。
    失败行为:
      · 场景缺少该能力、机器人缺少关节重算接口、或重播核对超差时抛
        ``RuntimeError``／``SceneBindingError``，不退回播放态写入。
    """
    teleport = getattr(scene, "apply_stopped_physics_teleport", None)
    if not callable(teleport):
        raise RuntimeError("scene backend cannot replay physics after pose write")
    robot_pose = plan.robot_root_pose_world
    robot_joints = None
    if robot_pose is not None:
        planner = getattr(runtime, "joint_state_for_replay", None)
        if not callable(planner):
            raise RuntimeError("robot runtime cannot provide joints for stopped replay")
        robot_joints = planner()
    teleport(plan.entity_pose_updates, robot_pose, robot_joints)


def execute_initial_state_plan(
    scene, runtime, request, plan, initializer, bindings, baseline, gripper_commands=None
):
    """按固定顺序执行初态计划并在稳定前拒绝时不执行任何稳定步。

    输入:
      · scene: 场景接口。
      · runtime: 机器人执行器。
      · request: 原始 ``InitializationRequest``。
      · plan: 已计划的 ``InitializationPlan``。
      · initializer: 提供稳定前/后检查的任务初始化器。
      · bindings: 当前绑定的 ``TaskBindings``。
      · baseline: 改动前实测 ``InitializationBaseline``。
      · gripper_commands: 稳定期每步原样透传的源夹爪命令映射，steps 大于 0 时必填。
    输出:
      · 返回 ``InitializationReport``；稳定前拒绝时 settle_steps_executed=0、after_settling=None。
    失败行为:
      · 位姿写入、根位姿写入、场景查询或稳定执行失败时异常原样抛出；检查不合法时返回失败报告而非抛错。
    """
    from wbog.contracts.task_hooks import InitializationReport

    if plan.replay_physics_after_pose_write:
        apply_poses_with_replay(scene, runtime, plan)
    else:
        apply_entity_pose_updates(scene, plan.entity_pose_updates)
        if plan.robot_root_pose_world is not None:
            apply_robot_root_pose(runtime, plan.robot_root_pose_world)
    clear_plan_velocities(scene, plan.zero_velocity_entities)
    requested = {
        update.entity.object_name: np.array(update.target_pose_world, dtype=float)
        for update in plan.entity_pose_updates
    }
    applied_before = {
        name: np.array(scene.read_frame_pose_world(FrameRef(entity=EntityRef(object_name=name))), dtype=float)
        for name in requested
    }
    applied_robot_before = _read_robot_root_pose(runtime)
    before = initializer.check_initial_state_before_settling(scene, bindings, baseline, plan)
    common = {
        "request": request,
        "requested_root_poses_world": requested,
        "relation_checks": {},
    }
    if not before.valid:
        return InitializationReport(
            valid=False, reason=before.reason, failure_stage="before_settling",
            settle_steps_executed=0, before_settling=before, after_settling=None,
            joint_positions_after_settling=None,
            applied_root_poses_world=applied_before,
            requested_robot_root_pose_world=_copy_robot_pose(plan.robot_root_pose_world),
            applied_robot_root_pose_world=applied_robot_before, **common,
        )

    steps = hold_robot_for_steps(runtime, plan.settle_steps, gripper_commands)
    after = initializer.check_initial_state_after_settling(scene, bindings, baseline, plan)
    applied_after = {
        name: np.array(scene.read_frame_pose_world(FrameRef(entity=EntityRef(object_name=name))), dtype=float)
        for name in requested
    }
    return InitializationReport(
        valid=after.valid, reason=after.reason,
        failure_stage=None if after.valid else "after_settling",
        settle_steps_executed=steps, before_settling=before, after_settling=after,
        applied_root_poses_world=applied_after,
        requested_robot_root_pose_world=_copy_robot_pose(plan.robot_root_pose_world),
        applied_robot_root_pose_world=_read_robot_root_pose(runtime),
        joint_positions_after_settling=_joint_positions_after_settling(
            scene, baseline, requested),
        **common,
    )


def _copy_robot_pose(pose):
    """复制计划里的机器人根位姿，供报告落盘。

    输入:
      · pose: 计划中的 (4, 4) 位姿或 None。
    输出:
      · 返回位姿副本；None 原样返回。
    失败行为:
      · 位姿形状不符时由 NumPy 抛 ``ValueError``。
    """
    if pose is None:
        return None
    return np.array(pose, dtype=float)


def _read_robot_root_pose(runtime):
    """读取机器人实测根位姿，读不到时返回 None。

    输入:
      · runtime: 机器人运行时。
    输出:
      · 返回 (4, 4) 位姿副本；运行时无位姿接口时返回 None。
    失败行为:
      · 位姿形状不符时由 NumPy 抛 ``ValueError``；属性缺失不抛错，改为返回 None。
    """
    from wbog.robots.r1pro_state import capture_robot_state

    try:
        state = capture_robot_state(runtime)
    except Exception:  # noqa: BLE001
        return None
    pose = getattr(state, "base_pose_world", None)
    if pose is None:
        return None
    return np.array(pose, dtype=float)


def _joint_positions_after_settling(scene, baseline, requested):
    """只读取基线里记为关节实体的那些搬移实体。

    算法与依据:
      · 基线按角色记录 ``joint_positions``；经 ``baseline.entities`` 换成实际对象名后，
        才对这些实体查询关节位置。
      · 普通刚体（例如柜内杯子）没有关节，OmniGibson 的 ``get_joint_positions`` 会抛
        ``AssertionError``；因此不能按"计划里搬移了谁"逐个查关节。
      · 报告键沿用实际对象名，与旧报告一致。
    输入:
      · scene: 场景接口。
      · baseline: 改动前实测基线。
      · requested: 计划写入的对象名序列。
    输出:
      · 返回对象名到关节位置数组的映射，只含确实有关节的实体。
    失败行为:
      · 关节实体读取失败时异常原样抛出；无关节实体不会进入该映射。
    """
    joint_names = {}
    for role in getattr(baseline, "joint_positions", {}) or {}:
        entity = getattr(baseline, "entities", {}).get(role)
        if entity is not None:
            joint_names[entity.object_name] = role
    return {
        name: scene.read_articulated_joint_positions(EntityRef(object_name=name))
        for name in requested
        if name in joint_names
    }
