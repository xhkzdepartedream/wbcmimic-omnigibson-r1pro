"""初态更新执行的行为测试：稳定前拒绝不执行 settle，合法计划才推进。

用假场景接口与计数型假执行器，不创建 OmniGibson 环境。覆盖写位姿、机器人根位姿写入与
刷新、稳定期源夹爪命令透传、稳定前拒绝零步、合法计划执行步数以及非法位姿拒绝。
"""
from __future__ import annotations

import unittest

import numpy as np

from wbog.contracts.scene_entities import EntityPoseUpdate, EntityRef
from wbog.contracts.task_hooks import (
    InitializationBaseline,
    InitializationCheck,
    InitializationPlan,
    InitializationRequest,
    TaskBindings,
)
from wbog.sim.initial_state_updates import (
    apply_entity_pose_updates,
    apply_robot_root_pose,
    execute_initial_state_plan,
    hold_robot_for_steps,
)


class FakeScene:
    """记录型假场景：保存写入的位姿并对全部实体返回当前位姿。"""

    def __init__(self):
        """初始化记录型假场景：置空位姿字典、写入列表与重叠集合。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；初始化供测试使用的内部字段。
        失败行为:
          · 无显式失败行为。
        """
        self.poses = {}
        self.pose_writes = []
        self.overlaps = set()

    def list_entity_rigid_body_paths(self, entity):
        """返回实体的单条刚体路径。

        输入:
          · entity: 被查询实体。
        输出:
          · 返回含一条路径的元组。
        失败行为:
          · 本替身不抛异常。
        """
        return (f"/World/{entity.object_name}/root",)

    def clear_entity_velocities(self, entity):
        """记录被清零速度的实体。

        输入:
          · entity: 被清零实体。
        输出:
          · None。
        失败行为:
          · 本替身不抛异常。
        """
        self.velocity_clears = getattr(self, "velocity_clears", []) + [entity.object_name]

    def set_entity_pose_world(self, update):
        """写入位姿替身：把更新追加到记录并按实体名保存目标位姿。

        输入:
          · update: 位姿更新，含实体名与目标 4x4 位姿。
        输出:
          · 无返回值；更新写入内部字典与列表供测试断言，不刷新几何。
        失败行为:
          · 位姿无法转成 float 数组时由 np.asarray 抛出转换异常。
        """
        self.pose_writes.append(update)
        self.poses[update.entity.object_name] = np.array(update.target_pose_world, dtype=float)

    def read_frame_pose_world(self, frame):
        """读取位姿替身：按实体名返回已记录位姿，未记录则报错。

        输入:
          · frame: 帧引用，仅取其 entity.object_name 作为查询键。
        输出:
          · 返回该实体最近一次写入的位姿数组。
        失败行为:
          · 实体名未写入过时抛 KeyError。
        """
        name = frame.entity.object_name
        if name not in self.poses:
            raise KeyError(name)
        return self.poses[name]

    def read_articulated_joint_positions(self, entity):
        """读取关节替身：返回固定长度 4 的零关节位置数组。

        输入:
          · entity: 实体引用，仅占位不使用。
        输出:
          · 返回长度 4 的零数组。
        失败行为:
          · 无显式失败行为。
        """
        return np.zeros(4)


class CountingRuntime:
    """计数型假执行器：read / action / act 都计数，不启动仿真。"""

    def __init__(self):
        """初始化计数型假执行器：置零 read、act、action 计数并置空夹爪记录。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；初始化全部计数与 gripper_calls。
        失败行为:
          · 无显式失败行为。
        """
        self.read_calls = 0
        self.act_calls = 0
        self.actions = []
        self.control_dt = 1.0 / 30.0
        self.trunk_idx = list(range(0, 4))
        self.arm_idx = {"left": list(range(4, 11)), "right": list(range(11, 18))}
        self.finger_idx = {"left": [18], "right": [19]}
        self.ctrl = {"action_idx": {
            "base": np.arange(0, 3), "trunk": np.arange(3, 7),
            "arm_left": np.arange(7, 14), "arm_right": np.arange(15, 22),
            "gripper_left": np.array([14]), "gripper_right": np.array([22]),
        }}

    def read(self):
        """返回一份最小的实测状态字典。

        输入:
          · 无外部输入。
        输出:
          · 返回含底盘位姿、全部关节与末端世界位姿的字典，同时更新 read_calls。
        失败行为:
          · 无显式失败行为。
        """
        self.read_calls += 1
        q = np.zeros(20)
        eef = {arm: np.eye(4) for arm in ("left", "right")}
        return {"T_world_base": np.eye(4), "q": q, "eef": eef}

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
          · 无显式失败行为。
        """
        return np.zeros(21)

    @property
    def controller_contract(self):
        """返回动作映射所需的控制器契约。

        输入:
          · 无外部输入。
        输出:
          · 返回含动作索引与基座限位的字典。
        失败行为:
          · 无显式失败行为。
        """
        return {
            "action_idx": self.ctrl["action_idx"],
            "base_command_output_limits": [np.array([-1.5, -1.5, -1.0]), np.array([1.5, 1.5, 1.0])],
            "base_command_input_limits": [np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])],
        }

    def act(self, action):
        """执行动作替身：记录动作并把 act 次数加一，不产生仿真效果。

        输入:
          · action: 动作数组，记入 actions 供测试断言。
        输出:
          · 返回 ``(False, False)``。
        失败行为:
          · 动作维度不符时抛 ``ValueError``。
        """
        vector = np.asarray(action, dtype=np.float64)
        if vector.shape != (23,):
            raise ValueError("动作维度必须是 23")
        self.actions.append(vector)
        self.act_calls += 1
        return False, False


class RootPoseRuntime(CountingRuntime):
    """记录型假执行器：额外提供 ``set_base_pose_world`` 根位姿写入接口。"""

    def __init__(self):
        """初始化根位姿型假执行器：调用父类计数初始化并置空写入记录。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；初始化计数与 base_pose_writes。
        失败行为:
          · 无显式失败行为。
        """
        super().__init__()
        self.base_pose_writes = []

    def set_base_pose_world(self, pose):
        """根位姿写入替身：把传入位姿按 float 数组追加到写入记录。

        输入:
          · pose: 要写入的 4x4 位姿，转成 float 数组后保存副本。
        输出:
          · 无返回值；记录供测试断言，不刷新几何。
        失败行为:
          · 输入无法转成 float 数组时由 np.asarray 抛出转换异常。
        """
        self.base_pose_writes.append(np.array(pose, dtype=float))


class FallbackBaseRuntime(CountingRuntime):
    """仅提供 ``set_base`` 的假执行器，用于验证接口回退与四元数分解。"""

    def __init__(self):
        """初始化回退型假执行器：调用父类计数初始化并置空 base_writes。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；初始化计数与 base_writes。
        失败行为:
          · 无显式失败行为。
        """
        super().__init__()
        self.base_writes = []

    def set_base(self, position, quat_wxyz):
        """回退接口写入：把位置与四元数按 float 数组成对记入 base_writes。

        输入:
          · position: 要记录的位置。
          · quat_wxyz: 要记录的 wxyz 顺序四元数。
        输出:
          · 无返回值；供测试断言平移与四元数分解结果。
        失败行为:
          · 输入无法转成 float 数组时由 np.asarray 抛出转换异常。
        """
        self.base_writes.append((np.array(position, dtype=float), np.array(quat_wxyz, dtype=float)))


class ShiftingScene(FakeScene):
    """每次推进后根位姿平移一段的假场景，用于验证稳定后重新读取。"""

    SHIFT = np.array([0.1, 0.2, 0.3])

    def __init__(self):
        """初始化位移型假场景：调用父类初始化并把位移计数置零。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；初始化位姿字段与 shift_count。
        失败行为:
          · 无显式失败行为。
        """
        super().__init__()
        self.shift_count = 0

    def read_frame_pose_world(self, frame):
        """读取带位移的根位姿：在父类结果上叠加已推进步数乘 SHIFT 的平移。

        输入:
          · frame: 帧引用，仅取实体名用于读取，不改变位移逻辑。
        输出:
          · 返回叠加位移后的位姿副本。
        失败行为:
          · 实体位姿未记录时由父类抛出 KeyError。
        """
        pose = super().read_frame_pose_world(frame).copy()
        pose[:3, 3] += self.shift_count * self.SHIFT
        return pose


class ShiftingRuntime(CountingRuntime):
    """每次 act 都推进场景位姿的假执行器，与 ShiftingScene 配合。"""

    def __init__(self, scene):
        """初始化推进型假执行器：调用父类计数初始化并保存关联场景。

        输入:
          · scene: 要推进的假场景，保存为 scene 属性。
        输出:
          · 无返回值；初始化计数并关联场景。
        失败行为:
          · 无显式失败行为。
        """
        super().__init__()
        self.scene = scene

    def act(self, action):
        """推进假执行器动作：先计 act 次数，再把场景位移计数加一。

        输入:
          · action: 动作数组，仅透传给父类计数，不参与场景推进。
        输出:
          · 无返回值；同时更新 act_calls 与场景 shift_count。
        失败行为:
          · 无显式失败行为。
        """
        super().act(action)
        self.scene.shift_count += 1


class FakeInitializer:
    """假初始化器：稳定前检查可配置是否拒绝，稳定后检查固定通过。"""

    def __init__(self, before_valid):
        """初始化假初始化器：保存稳定前是否通过，并把两个检查计数置零。

        输入:
          · before_valid: 稳定前检查是否通过，决定 before 检查结果。
        输出:
          · 无返回值；初始化检查计数与开关字段。
        失败行为:
          · 无显式失败行为。
        """
        self.before_valid = before_valid
        self.before_calls = 0
        self.after_calls = 0

    def check_initial_state_before_settling(self, scene, bindings, baseline, plan):
        """稳定前检查替身：计前置检查次数并按配置返回是否通过。

        输入:
          · before_valid 由构造时给定，决定返回检查结果的 valid 字段。
          · scene、bindings、baseline、plan: 均不参与判定，仅透传占位。
        输出:
          · 返回 InitializationCheck，valid 取 before_valid，reason 为 ok 或 NEW_EXTERNAL_OVERLAP。
        失败行为:
          · 无显式失败行为。
        """
        self.before_calls += 1
        return InitializationCheck(
            valid=self.before_valid,
            reason="ok" if self.before_valid else "NEW_EXTERNAL_OVERLAP",
        )

    def check_initial_state_after_settling(self, scene, bindings, baseline, plan):
        """稳定后检查替身：计后置检查次数并返回固定通过的检查结果。

        输入:
          · scene、bindings、baseline、plan: 均不参与判定，仅透传占位。
        输出:
          · 返回 valid 为 True、reason 为 ok 的 InitializationCheck。
        失败行为:
          · 无显式失败行为。
        """
        self.after_calls += 1
        return InitializationCheck(valid=True, reason="ok")


def make_plan(settle_steps=6, robot_root_pose_world=None):
    """构造一个只改一个实体根位姿的初态计划。

    输入:
      · settle_steps: 稳定步数，传入 InitializationPlan。
      · robot_root_pose_world: 机器人根位姿，默认 None 表示不改根位姿。
    输出:
      · 返回一个 InitializationPlan，含 subject 位姿更新及上述两个字段。
    失败行为:
      · 无显式失败行为；位姿构造由 numpy 完成。
    """
    target = np.eye(4)
    target[:3, 3] = [0.5, 0.0, 0.0]
    return InitializationPlan(
        entity_pose_updates=(EntityPoseUpdate(EntityRef("subject"), target),),
        settle_steps=settle_steps,
        robot_root_pose_world=robot_root_pose_world,
    )


GRIPPERS = {"left": 0.6, "right": -0.4}


class InitialStateUpdatesTest(unittest.TestCase):
    """初态更新执行层的真实行为测试集合。"""

    def test_apply_entity_pose_updates_writes_ordered_updates(self):
        """按顺序写入位姿更新，返回写入计数。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        scene = FakeScene()
        target = np.eye(4)
        updates = (
            EntityPoseUpdate(EntityRef("a"), target),
            EntityPoseUpdate(EntityRef("b"), target),
        )
        self.assertEqual(apply_entity_pose_updates(scene, updates), 2)
        self.assertEqual([u.entity.object_name for u in scene.pose_writes], ["a", "b"])

    def test_apply_entity_pose_updates_rejects_non_finite_pose(self):
        """非有限 4x4 位姿应被拒绝且不写入。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        scene = FakeScene()
        bad = np.eye(4)
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            apply_entity_pose_updates(scene, (EntityPoseUpdate(EntityRef("a"), bad),))
        self.assertEqual(scene.pose_writes, [])

    def test_plan_with_robot_root_pose_calls_write_interface_once(self):
        """有计划机器人根位姿时调用写入接口一次且位姿正确。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        scene = FakeScene()
        runtime = RootPoseRuntime()
        target = np.eye(4)
        target[:3, 3] = [0.2, 0.3, 0.4]
        plan = make_plan(settle_steps=0, robot_root_pose_world=target)
        report = execute_initial_state_plan(
            scene, runtime, InitializationRequest("explicit_object_translation"),
            plan, FakeInitializer(before_valid=True), TaskBindings({}, {}),
            InitializationBaseline({}, {}, {}, {}),
        )
        self.assertTrue(report.valid)
        self.assertEqual(len(runtime.base_pose_writes), 1)
        np.testing.assert_array_equal(runtime.base_pose_writes[0], target)

    def test_robot_root_pose_missing_interface_raises(self):
        """运行时无任何根位姿写入接口时抛 RuntimeError。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        scene = FakeScene()
        runtime = CountingRuntime()
        target = np.eye(4)
        plan = make_plan(settle_steps=0, robot_root_pose_world=target)
        with self.assertRaisesRegex(RuntimeError, "运行时没有可用的根位姿写入接口"):
            execute_initial_state_plan(
                scene, runtime, InitializationRequest("explicit_object_translation"),
                plan, FakeInitializer(before_valid=True), TaskBindings({}, {}),
                InitializationBaseline({}, {}, {}, {}),
            )

    def test_robot_root_pose_falls_back_to_set_base(self):
        """无 set_base_pose_world 时退回 set_base，平移与四元数分解正确。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        runtime = FallbackBaseRuntime()
        target = np.eye(4)
        target[:3, 3] = [0.2, 0.3, 0.4]
        apply_robot_root_pose(runtime, target)
        self.assertEqual(len(runtime.base_writes), 1)
        position, quat = runtime.base_writes[0]
        np.testing.assert_array_equal(position, [0.2, 0.3, 0.4])
        np.testing.assert_allclose(quat, [1.0, 0.0, 0.0, 0.0], atol=1e-12)

    def test_settle_steps_positive_requires_gripper_commands(self):
        """稳定步数大于 0 且未提供源夹爪命令时抛 ValueError。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        scene = FakeScene()
        runtime = CountingRuntime()
        with self.assertRaisesRegex(ValueError, "稳定步数大于 0 时必须提供源夹爪命令"):
            execute_initial_state_plan(
                scene, runtime, InitializationRequest("explicit_object_translation"),
                make_plan(settle_steps=6), FakeInitializer(before_valid=True),
                TaskBindings({}, {}), InitializationBaseline({}, {}, {}, {}),
            )
        with self.assertRaisesRegex(ValueError, "稳定步数大于 0 时必须提供源夹爪命令"):
            hold_robot_for_steps(runtime, 6)

    def test_hold_robot_for_steps_passes_same_gripper_commands(self):
        """每步都原样透传传入的夹爪命令，6 次调用参数相同且非空。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        runtime = CountingRuntime()
        self.assertEqual(hold_robot_for_steps(runtime, 6, GRIPPERS), 6)
        self.assertEqual(len(runtime.actions), 6)
        self.assertTrue(all(action[14] == 0.6 and action[22] == -0.4 for action in runtime.actions))

    def test_hold_robot_for_steps_executes_exact_count(self):
        """稳定执行器执行且只执行指定步数。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        runtime = CountingRuntime()
        self.assertEqual(hold_robot_for_steps(runtime, 6, GRIPPERS), 6)
        self.assertEqual(runtime.act_calls, 6)
        self.assertEqual(runtime.read_calls, 6)

    def test_reject_before_settling_runs_zero_settle_steps(self):
        """新增重叠在稳定前被拒绝：settle 调用为 0、后置检查为 None。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        scene = FakeScene()
        runtime = CountingRuntime()
        initializer = FakeInitializer(before_valid=False)
        report = execute_initial_state_plan(
            scene, runtime, InitializationRequest("explicit_object_translation"),
            make_plan(), initializer, TaskBindings({}, {}), InitializationBaseline({}, {}, {}, {}),
        )
        self.assertFalse(report.valid)
        self.assertEqual(report.failure_stage, "before_settling")
        self.assertEqual(report.settle_steps_executed, 0)
        self.assertEqual(runtime.act_calls, 0)
        self.assertIsNone(report.after_settling)
        self.assertIsNone(report.joint_positions_after_settling)
        self.assertEqual(initializer.after_calls, 0)

    def test_valid_plan_executes_settle_steps_and_after_check(self):
        """合法计划执行稳定步数并给出后置检查。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        scene = FakeScene()
        runtime = CountingRuntime()
        initializer = FakeInitializer(before_valid=True)
        report = execute_initial_state_plan(
            scene, runtime, InitializationRequest("explicit_object_translation"),
            make_plan(settle_steps=4), initializer, TaskBindings({}, {}),
            InitializationBaseline({}, {}, {}, {}), gripper_commands=GRIPPERS,
        )
        self.assertTrue(report.valid)
        self.assertEqual(report.failure_stage, None)
        self.assertEqual(report.settle_steps_executed, 4)
        self.assertEqual(runtime.act_calls, 4)
        self.assertIsNotNone(report.after_settling)
        self.assertEqual(initializer.after_calls, 1)

    def test_success_reports_pose_read_after_settling(self):
        """成功路径记录稳定后重新读取的根位姿，而非写入时读到的值。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        scene = ShiftingScene()
        runtime = ShiftingRuntime(scene)
        initializer = FakeInitializer(before_valid=True)
        plan = make_plan(settle_steps=3)
        write_pose = np.array(plan.entity_pose_updates[0].target_pose_world, dtype=float)
        report = execute_initial_state_plan(
            scene, runtime, InitializationRequest("explicit_object_translation"),
            plan, initializer, TaskBindings({}, {}),
            InitializationBaseline({}, {}, {}, {}), gripper_commands=GRIPPERS,
        )
        expected = write_pose.copy()
        expected[:3, 3] += 3 * ShiftingScene.SHIFT
        self.assertTrue(report.valid)
        np.testing.assert_array_equal(report.applied_root_poses_world["subject"], expected)
        self.assertFalse(
            np.array_equal(report.applied_root_poses_world["subject"], write_pose)
        )


if __name__ == "__main__":
    unittest.main()


class _RecordingTorch:
    """记录 ``tensor`` 调用的最小 torch 替身。"""

    float32 = "float32"
    float64 = "float64"

    def __init__(self):
        """构造替身。

        输入:
          · 无外部输入。
        输出:
          · 返回记录列表为空的替身。
        失败行为:
          · 无显式失败行为。
        """
        self.calls = []

    def tensor(self, values, dtype=None):
        """记录取值与 dtype 并返回 ``(values, dtype)``。

        输入:
          · values: 数值序列。
          · dtype: 目标 dtype。
        输出:
          · 返回 ``(list(values), dtype)``。
        失败行为:
          · 无显式失败行为。
        """
        converted = values.tolist() if hasattr(values, "tolist") else list(values)
        self.calls.append((converted, dtype))
        return (converted, dtype)


class _RecordingRobot:
    """记录 ``set_position_orientation`` 调用的机器人替身。"""

    def __init__(self):
        """构造替身。

        输入:
          · 无外部输入。
        输出:
          · 返回记录列表为空的替身。
        失败行为:
          · 无显式失败行为。
        """
        self.writes = []

    def set_position_orientation(self, position=None, orientation=None):
        """记录一次根位姿写入。

        输入:
          · position: 位置张量替身。
          · orientation: 朝向张量替身。
        输出:
          · 无返回值。
        失败行为:
          · 无显式失败行为。
        """
        self.writes.append((position, orientation))


def _bare_runtime():
    """构造只带 robot/th 属性、不建控制器表的运行时。

    输入:
      · 无外部输入。
    输出:
      · 返回 ``(runtime, robot, torch, events)``。
    失败行为:
      · 无显式失败行为。
    """
    from wbog.sim.r1pro_robot_runtime import R1ProRobotRuntime

    runtime = R1ProRobotRuntime.__new__(R1ProRobotRuntime)
    robot = _RecordingRobot()
    torch = _RecordingTorch()
    runtime.robot = robot
    runtime.th = torch
    events = []
    runtime.step_sim = lambda n=1: events.append(("step_sim", int(n)))
    return runtime, robot, torch, events


class NoStepBasePoseTest(unittest.TestCase):
    """验证初始化用的根位姿写入不推进物理，旧 set_base 行为保留。"""

    def _yaw_pose(self, yaw, xyz=(0.5, -0.25, 0.0)):
        """构造绕 z 轴旋转的位姿。

        输入:
          · yaw: 偏航，单位 rad。
          · xyz: 平移。
        输出:
          · 返回 (4, 4) 位姿。
        失败行为:
          · 无显式失败行为。
        """
        cos, sin = np.cos(yaw), np.sin(yaw)
        pose = np.eye(4)
        pose[:3, :3] = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
        pose[:3, 3] = np.array(xyz)
        return pose

    def test_set_base_pose_world_does_not_step_physics(self):
        """新初始化写入路径不调用任何物理推进，且四元数顺序正确。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言无 step_sim、平移与 xyzw 四元数正确。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        runtime, robot, torch, events = _bare_runtime()
        pose = self._yaw_pose(np.pi / 2)
        runtime.set_base_pose_world(pose)
        self.assertEqual(events, [])
        self.assertEqual(len(robot.writes), 1)
        position, orientation = robot.writes[0]
        self.assertTrue(np.allclose(np.array(position[0]), [0.5, -0.25, 0.0], atol=1e-12))
        self.assertEqual(position[1], "float32")
        self.assertTrue(np.allclose(
            np.array(orientation[0]), [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)], atol=1e-12))

    def test_set_base_keeps_two_step_refresh(self):
        """旧 ``set_base`` 仍空跑两步，参数含义与四元数顺序不变。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言 step_sim(2) 与 xyzw 四元数。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        runtime, robot, torch, events = _bare_runtime()
        runtime.set_base([0.0, 0.0, 0.0], [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])
        self.assertEqual(events, [("step_sim", 2)])
        orientation = robot.writes[0][1]
        self.assertTrue(np.allclose(
            np.array(orientation[0]), [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)], atol=1e-12))

    def test_set_base_pose_world_rejects_bad_pose(self):
        """非有限或形状不符的位姿被拒绝，不写后端。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛错且没有写入。
        失败行为:
          · 未抛错时断言失败。
        """
        runtime, robot, torch, events = _bare_runtime()
        for bad in (np.eye(3), np.full((4, 4), np.nan)):
            with self.assertRaises(ValueError):
                runtime.set_base_pose_world(bad)
        self.assertEqual(robot.writes, [])
        self.assertEqual(events, [])


class InitializationEventOrderTest(unittest.TestCase):
    """验证初始化执行顺序：写位姿 → 清速度 → 稳定前检查 → hold → 稳定后检查。"""

    def _ordered_pieces(self, reject_before=False):
        """构造按共享事件列表记录顺序的替身。

        输入:
          · reject_before: 稳定前检查是否拒绝。
        输出:
          · 返回 ``(scene, runtime, initializer, bindings, baseline, events)``。
        失败行为:
          · 无显式失败行为。
        """
        from wbog.contracts.task_hooks import InitializationBaseline, InitializationCheck

        events = []

        class Scene:
            """记录位姿与清速度顺序的假场景。"""

            def set_entity_pose_world(self, update):
                """记录一次实体位姿写入。

                输入:
                  · update: 位姿更新。
                输出:
                  · 无返回值。
                失败行为:
                  · 无显式失败行为。
                """
                events.append(("pose", update.entity.object_name))

            def clear_entity_velocities(self, entity):
                """记录一次速度清零。

                输入:
                  · entity: 目标实体。
                输出:
                  · 无返回值。
                失败行为:
                  · 无显式失败行为。
                """
                events.append(("clear", entity.object_name))

            def read_frame_pose_world(self, frame):
                """返回单位位姿。

                输入:
                  · frame: 坐标系。
                输出:
                  · (4, 4) 单位阵。
                失败行为:
                  · 无显式失败行为。
                """
                return np.eye(4)

            def read_articulated_joint_positions(self, entity):
                """返回空关节数组。

                输入:
                  · entity: 目标实体。
                输出:
                  · 长度 0 的数组。
                失败行为:
                  · 无显式失败行为。
                """
                return np.zeros(0)

        class Runtime:
            """记录根位姿写入与执行步的假运行时。"""

            def __init__(self):
                """初始化最小机器人属性。

                输入:
                  · 无外部输入。
                输出:
                  · 无返回值。
                失败行为:
                  · 无显式失败行为。
                """
                self.control_dt = 1.0 / 30.0
                self.trunk_idx = list(range(0, 4))
                self.arm_idx = {"left": list(range(4, 11)), "right": list(range(11, 18))}
                self.finger_idx = {"left": [18], "right": [19]}

            @property
            def controller_contract(self):
                """返回动作映射所需的控制器契约。

                输入:
                  · 无外部输入。
                输出:
                  · 含动作索引与基座限位的字典。
                失败行为:
                  · 无显式失败行为。
                """
                return {
                    "action_idx": {
                        "base": np.arange(0, 3), "trunk": np.arange(3, 7),
                        "arm_left": np.arange(7, 14), "arm_right": np.arange(15, 22),
                        "gripper_left": np.array([14]), "gripper_right": np.array([22]),
                    },
                    "base_command_output_limits": [
                        np.array([-1.5, -1.5, -1.0]), np.array([1.5, 1.5, 1.0])],
                    "base_command_input_limits": [
                        np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])],
                }

            def read(self):
                """返回最小的实测状态字典。

                输入:
                  · 无外部输入。
                输出:
                  · 含底盘位姿、关节与末端位姿的字典。
                失败行为:
                  · 无显式失败行为。
                """
                return {"T_world_base": np.eye(4), "q": np.zeros(20),
                        "eef": {arm: np.eye(4) for arm in ("left", "right")}}

            def relative_eef(self, arm):
                """返回相对末端位姿。

                输入:
                  · arm: ``left`` 或 ``right``。
                输出:
                  · (4, 4) 单位阵。
                失败行为:
                  · 臂名非法时抛 ``KeyError``。
                """
                if arm not in ("left", "right"):
                    raise KeyError(arm)
                return np.eye(4)

            def set_base_pose_world(self, pose):
                """记录机器人位姿写入。

                输入:
                  · pose: 目标位姿。
                输出:
                  · 无返回值。
                失败行为:
                  · 无显式失败行为。
                """
                events.append(("robot_pose", None))

            def set_base(self, position, quat_wxyz):
                """记录旧接口被调用，便于断言不被使用。

                输入:
                  · position: 平移。
                  · quat_wxyz: 四元数。
                输出:
                  · 无返回值。
                失败行为:
                  · 无显式失败行为。
                """
                events.append(("legacy_set_base", None))

            def act(self, action):
                """记录稳定步。

                输入:
                  · action: 动作。
                输出:
                  · 返回 ``(False, False)``。
                失败行为:
                  · 无显式失败行为。
                """
                events.append(("hold", None))

        class Initializer:
            """记录前后检查顺序的假初始化器。"""

            def check_initial_state_before_settling(self, scene, bindings, baseline, plan):
                """记录并返回稳定前结论。

                输入:
                  · 四个参数均忽略。
                输出:
                  · 返回 ``InitializationCheck``。
                失败行为:
                  · 无显式失败行为。
                """
                events.append(("before", None))
                return InitializationCheck(valid=not reject_before, reason="ok" if not reject_before else "NEW_EXTERNAL_OVERLAP", details={})

            def check_initial_state_after_settling(self, scene, bindings, baseline, plan):
                """记录并返回稳定后结论。

                输入:
                  · 四个参数均忽略。
                输出:
                  · 返回通过的检查。
                失败行为:
                  · 无显式失败行为。
                """
                events.append(("after", None))
                return InitializationCheck(valid=True, reason="ok", details={})

        from wbog.contracts.scene_entities import EntityPoseUpdate, EntityRef
        from wbog.contracts.task_hooks import InitializationPlan, InitializationRequest

        plan = InitializationPlan(
            entity_pose_updates=(
                EntityPoseUpdate(entity=EntityRef("cabinet"), target_pose_world=np.eye(4)),
                EntityPoseUpdate(entity=EntityRef("cup"), target_pose_world=np.eye(4)),
            ),
            robot_root_pose_world=np.eye(4),
            settle_steps=2,
            zero_velocity_entities=(EntityRef("cabinet"), EntityRef("cup")),
        )
        baseline = InitializationBaseline(
            root_poses_world={}, joint_positions={"operated_object": np.zeros(0)},
            contained_entities={}, external_overlaps={},
            entities={"operated_object": EntityRef("cabinet")},
        )
        return (Scene(), Runtime(), Initializer(), None, baseline, events), InitializationRequest(
            strategy_id="random_room_task_poses"), plan

    def test_all_poses_and_velocity_clear_precede_before_check(self):
        """全部位姿与速度清零先完成，之后才是稳定前检查与显式 hold。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言事件序列与旧接口未被调用。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.sim.initial_state_updates import execute_initial_state_plan

        (scene, runtime, initializer, bindings, baseline, events), request, plan = \
            self._ordered_pieces()
        report = execute_initial_state_plan(
            scene, runtime, request, plan, initializer, bindings, baseline,
            {"left": 1.0, "right": 1.0})
        self.assertTrue(report.valid)
        order = [name for name, _ in events]
        self.assertEqual(order[:5], ["pose", "pose", "robot_pose", "clear", "clear"])
        self.assertEqual(order[5], "before")
        self.assertNotIn("legacy_set_base", order)
        self.assertEqual(order.count("hold"), 2)
        self.assertEqual(order[-1], "after")

    def test_rejection_before_settling_runs_no_hold(self):
        """稳定前拒绝时不 hold，也不暗中推进物理。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言事件止于 before，报告步数为 0。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.sim.initial_state_updates import execute_initial_state_plan

        (scene, runtime, initializer, bindings, baseline, events), request, plan = \
            self._ordered_pieces(reject_before=True)
        report = execute_initial_state_plan(
            scene, runtime, request, plan, initializer, bindings, baseline,
            {"left": 1.0, "right": 1.0})
        self.assertFalse(report.valid)
        self.assertEqual(report.settle_steps_executed, 0)
        self.assertEqual([name for name, _ in events][-1], "before")
        self.assertNotIn("hold", [name for name, _ in events])
        self.assertNotIn("legacy_set_base", [name for name, _ in events])


class _ReplayScene:
    """记录停播重播调用与速度清零顺序的假场景。"""

    def __init__(self, events):
        """构造替身。

        输入:
          · events: 共享事件列表。
        输出:
          · 无返回值。
        失败行为:
          · 无显式失败行为。
        """
        self.events = events
        self.teleports = []

    def apply_stopped_physics_teleport(self, updates, robot_root_pose_world, robot_joint_positions):
        """记录一次停播重播写入。

        输入:
          · updates: 位姿更新序列。
          · robot_root_pose_world: 机器人根位姿。
          · robot_joint_positions: 机器人关节位置。
        输出:
          · 无返回值。
        失败行为:
          · 无显式失败行为。
        """
        self.events.append(("teleport", len(tuple(updates))))
        self.teleports.append((tuple(updates), robot_root_pose_world, robot_joint_positions))

    def set_entity_pose_world(self, update):
        """记录旧写入路径被误用。

        输入:
          · update: 位姿更新。
        输出:
          · 无返回值。
        失败行为:
          · 无显式失败行为。
        """
        self.events.append(("legacy_pose_write", update.entity.object_name))

    def clear_entity_velocities(self, entity):
        """记录速度清零。

        输入:
          · entity: 目标实体。
        输出:
          · 无返回值。
        失败行为:
          · 无显式失败行为。
        """
        self.events.append(("clear", entity.object_name))

    def read_frame_pose_world(self, frame):
        """返回单位位姿。

        输入:
          · frame: 坐标系。
        输出:
          · (4, 4) 单位阵。
        失败行为:
          · 无显式失败行为。
        """
        return np.eye(4)

    def read_articulated_joint_positions(self, entity):
        """返回空关节数组。

        输入:
          · entity: 目标实体。
        输出:
          · 长度 0 的数组。
        失败行为:
          · 无显式失败行为。
        """
        return np.zeros(0)


class _ReplayRuntime:
    """记录关节重算请求的假运行时。"""

    def __init__(self, events, supported=True):
        """构造替身。

        输入:
          · events: 共享事件列表。
          · supported: 是否提供 ``joint_state_for_replay``。
        输出:
          · 无返回值。
        失败行为:
          · 无显式失败行为。
        """
        self.events = events
        self.supported = supported
        self.control_dt = 1.0 / 30.0
        self.trunk_idx = list(range(3, 7))
        self.arm_idx = {"left": list(range(7, 14)), "right": list(range(15, 22))}
        self.finger_idx = {"left": [24], "right": [26]}
        if supported:
            self.requested_poses = []

            def joint_state_for_replay():
                """记录调用并返回固定关节向量。

                输出:
                  · 长度 27 的零向量。
                """
                self.requested_poses.append(True)
                return np.zeros(27)

            self.joint_state_for_replay = joint_state_for_replay

    @property
    def controller_contract(self):
        """返回最小控制器契约。

        输入:
          · 无外部输入。
        输出:
          · 动作索引与限位字典。
        失败行为:
          · 无显式失败行为。
        """
        return {
            "action_idx": {
                "base": np.arange(0, 3), "trunk": np.arange(3, 7),
                "arm_left": np.arange(7, 14), "arm_right": np.arange(15, 22),
                "gripper_left": np.array([14]), "gripper_right": np.array([22]),
            },
            "base_command_output_limits": [
                np.array([-1.5, -1.5, -1.0]), np.array([1.5, 1.5, 1.0])],
            "base_command_input_limits": [
                np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])],
        }

    def read(self):
        """返回最小实测状态。

        输入:
          · 无外部输入。
        输出:
          · 状态字典。
        失败行为:
          · 无显式失败行为。
        """
        return {"T_world_base": np.eye(4), "q": np.zeros(27),
                "eef": {arm: np.eye(4) for arm in ("left", "right")}}

    def relative_eef(self, arm):
        """返回相对末端位姿。

        输入:
          · arm: 臂名。
        输出:
          · (4, 4) 单位阵。
        失败行为:
          · 臂名非法时抛 ``KeyError``。
        """
        if arm not in ("left", "right"):
            raise KeyError(arm)
        return np.eye(4)

    def set_base_pose_world(self, pose):
        """记录旧路径的根位姿写入。

        输入:
          · pose: 目标位姿。
        输出:
          · 无返回值。
        失败行为:
          · 无显式失败行为。
        """
        self.events.append(("legacy_robot_pose", None))

    def act(self, action):
        """记录稳定步。

        输入:
          · action: 动作。
        输出:
          · 返回 ``(False, False)``。
        失败行为:
          · 无显式失败行为。
        """
        self.events.append(("hold", None))
        return False, False


class ReplayTeleportTest(unittest.TestCase):
    """验证路线 C：随机房间策略走停播重播，旧策略与旧入口不变。"""

    def _plan(self, replay):
        """构造带一个位姿更新与机器人根位姿的计划。

        输入:
          · replay: 是否要求停播重播。
        输出:
          · 返回 ``InitializationPlan``。
        失败行为:
          · 无显式失败行为。
        """
        from wbog.contracts.scene_entities import EntityPoseUpdate, EntityRef
        from wbog.contracts.task_hooks import InitializationPlan

        target = np.eye(4)
        target[:3, 3] = [1.0, 2.0, 0.0]
        robot_pose = np.eye(4)
        robot_pose[:3, 3] = [3.0, 4.0, 0.0]
        return InitializationPlan(
            entity_pose_updates=(EntityPoseUpdate(entity=EntityRef("cabinet"),
                                                  target_pose_world=target),),
            robot_root_pose_world=robot_pose,
            settle_steps=2,
            zero_velocity_entities=(EntityRef("cabinet"),),
            replay_physics_after_pose_write=replay,
        ), target

    def test_replay_strategy_teleports_before_clear_and_check(self):
        """重播路径按顺序执行：重播写入 → 清速度 → 稳定前检查 → hold → 稳定后检查。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言事件顺序与关节重算调用。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.contracts.task_hooks import InitializationCheck, InitializationRequest
        from wbog.sim.initial_state_updates import execute_initial_state_plan

        events = []
        plan, target = self._plan(replay=True)
        scene = _ReplayScene(events)
        runtime = _ReplayRuntime(events)
        initializer = _OrderedInitializer(events)
        report = execute_initial_state_plan(
            scene, runtime, InitializationRequest(strategy_id="random_room_task_poses"),
            plan, initializer, None, _empty_baseline(), {"left": 1.0, "right": 1.0})
        order = [name for name, _ in events]
        self.assertEqual(order[:3], ["teleport", "clear", "before"])
        self.assertNotIn("legacy_pose_write", order)
        self.assertEqual(len(scene.teleports), 1)
        self.assertTrue(np.allclose(scene.teleports[0][1][:3, 3], [3.0, 4.0, 0.0]))
        self.assertEqual(len(runtime.requested_poses), 1)
        self.assertEqual(report.settle_steps_executed, 2)

    def test_legacy_plan_keeps_playing_mode_writes(self):
        """不带重播标志的计划仍按旧写入顺序执行，不调用新能力。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言无 teleport 事件。
        失败行为:
          · 断言不成立时抛 ``AssertionError``。
        """
        from wbog.contracts.task_hooks import InitializationRequest
        from wbog.sim.initial_state_updates import execute_initial_state_plan

        events = []
        plan, _ = self._plan(replay=False)
        scene = _ReplayScene(events)
        runtime = _ReplayRuntime(events)
        execute_initial_state_plan(
            scene, runtime, InitializationRequest(strategy_id="translate_world"),
            plan, _OrderedInitializer(events), None, _empty_baseline(),
            {"left": 1.0, "right": 1.0})
        order = [name for name, _ in events]
        self.assertEqual(order[:3], ["legacy_pose_write", "legacy_robot_pose", "clear"])
        self.assertNotIn("teleport", order)

    def test_missing_backend_capability_fails_loudly(self):
        """场景不支持停播重播时抛错，不静默退回播放态写入。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言抛 ``RuntimeError``。
        失败行为:
          · 未抛错时断言失败。
        """
        from wbog.contracts.task_hooks import InitializationRequest
        from wbog.sim.initial_state_updates import execute_initial_state_plan

        class NoTeleport:
            """缺少停播重播能力的假场景，其余接口沿用记录型替身。"""

            def __init__(self, events):
                """保存事件列表。

                输入:
                  · events: 共享事件列表。
                输出:
                  · 无返回值。
                失败行为:
                  · 无显式失败行为。
                """
                self.inner = _ReplayScene(events)

            def __getattr__(self, name):
                """把其余方法转发给记录型替身，但隐藏停播重播能力。

                输入:
                  · name: 属性名。
                输出:
                  · 对应属性。
                失败行为:
                  · 属性不存在或为停播重播能力时抛 ``AttributeError``。
                """
                if name == "apply_stopped_physics_teleport":
                    raise AttributeError(name)
                return getattr(self.inner, name)

        events = []
        plan, _ = self._plan(replay=True)
        scene = NoTeleport(events)
        with self.assertRaises(RuntimeError):
            execute_initial_state_plan(
                scene, _ReplayRuntime(events),
                InitializationRequest(strategy_id="random_room_task_poses"), plan,
                _OrderedInitializer(events), None, _empty_baseline(),
                {"left": 1.0, "right": 1.0})


class _OrderedInitializer:
    """记录稳定前后检查顺序的假初始化器。"""

    def __init__(self, events):
        """构造替身。

        输入:
          · events: 共享事件列表。
        输出:
          · 无返回值。
        失败行为:
          · 无显式失败行为。
        """
        self.events = events

    def check_initial_state_before_settling(self, scene, bindings, baseline, plan):
        """记录并返回通过的稳定前检查。

        输入:
          · 四个参数均忽略。
        输出:
          · ``InitializationCheck``。
        失败行为:
          · 无显式失败行为。
        """
        from wbog.contracts.task_hooks import InitializationCheck

        self.events.append(("before", None))
        return InitializationCheck(valid=True, reason="ok", details={})

    def check_initial_state_after_settling(self, scene, bindings, baseline, plan):
        """记录并返回通过的稳定后检查。

        输入:
          · 四个参数均忽略。
        输出:
          · ``InitializationCheck``。
        失败行为:
          · 无显式失败行为。
        """
        from wbog.contracts.task_hooks import InitializationCheck

        self.events.append(("after", None))
        return InitializationCheck(valid=True, reason="ok", details={})


def _empty_baseline():
    """返回只含操作对象角色的最小基线。

    输入:
      · 无外部输入。
    输出:
      · ``InitializationBaseline``。
    失败行为:
      · 无显式失败行为。
    """
    from wbog.contracts.scene_entities import EntityRef
    from wbog.contracts.task_hooks import InitializationBaseline

    return InitializationBaseline(
        root_poses_world={}, joint_positions={}, contained_entities={},
        external_overlaps={}, entities={"operated_object": EntityRef("cabinet")})

