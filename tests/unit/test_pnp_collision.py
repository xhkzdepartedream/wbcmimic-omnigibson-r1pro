"""PnP 两阶段碰撞检查单测：OBB 原语、开口盒、筛查拦截、只读采样与离线裁判。"""
import json
import os
import tempfile
import unittest

import numpy as np

import wbog.runtime.sim.trajectory_stepper as flow
from wbog.core.geometry.oriented_boxes import (
    obb_from_aabb,
    obb_from_pose,
    obb_intersects,
    open_top_box_walls,
)
from wbog.evaluation.collision_assessment import assess_run_collisions
from wbog.tasks.pnp_lunchbox import BOX_NAME as DEFAULT_BOX, OBJECT_NAME as DEFAULT_OBJECT
from wbog.tasks.pnp_lunchbox.screen import (
    _sweep_poses_hit_any,
    _two_stage_hit,
    delta_profile,
)
from wbog.runtime.sim.trajectory_source import DecodedSourcePath
from wbog.runtime.sim.trajectory_stepper import ExecutionConfig, run_controller_trajectory


def assess_pnp_run(run_dir, **kwargs):
    """以 PnP 默认实体名调用通用碰撞判定（历史上的 PnP 外壳已删除，默认名只剩一处真源）。

    输入: run_dir 与 ``assess_run_collisions`` 同名参数。
    输出: 判定字典；未显式给出几何回退键名时用 ``club_sandwich_209`` / ``packing_box_210``。
    """
    kwargs.setdefault("geometry_object_name", DEFAULT_OBJECT)
    kwargs.setdefault("geometry_box_name", DEFAULT_BOX)
    return assess_run_collisions(run_dir, **kwargs)


def _pose(position, rotation=None):
    """构造平移位置与可选 3x3 旋转的 4x4 位姿。"""
    pose = np.eye(4)
    pose[:3, 3] = np.asarray(position, dtype=float)
    if rotation is not None:
        pose[:3, :3] = np.asarray(rotation, dtype=float)
    return pose


def _rotation_z(angle_rad):
    """绕 Z 轴旋转矩阵。"""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


class ObbPrimitiveTest(unittest.TestCase):
    """OBB 的 15 轴 SAT 判定覆盖相交、分离与旋转边界。"""

    def test_aabb_overlap_and_separate(self):
        """两个重叠 AABB 相交，远处 AABB 分离。"""
        left = obb_from_aabb([0., 0., 0.], [1., 1., 1.])
        overlap = obb_from_aabb([0.5, 0.5, 0.5], [1.5, 1.5, 1.5])
        far = obb_from_aabb([3., 0., 0.], [4., 1., 1.])
        self.assertTrue(obb_intersects(left, overlap))
        self.assertFalse(obb_intersects(left, far))

    def test_rotated_boundary(self):
        """旋转 45° 的长条与轴对齐盒按真实几何判定，不按 AABB 近似。"""
        box = obb_from_aabb([0., 0., 0.], [1., 1., 1.])
        rotated_far = obb_from_pose(_pose([2.0, 0.5, 0.5], _rotation_z(np.pi / 4)),
                                    (0.5, 0.05, 0.05))
        rotated_near = obb_from_pose(_pose([0.5, 0.5, 0.5], _rotation_z(np.pi / 4)),
                                     (0.5, 0.05, 0.05))
        self.assertFalse(obb_intersects(box, rotated_far))
        self.assertTrue(obb_intersects(box, rotated_near))

    def test_margin_expands_aabb(self):
        """margin 只向外扩，不收缩实体。"""
        base = obb_from_aabb([0., 0., 0.], [1., 1., 1.])
        probe = obb_from_aabb([1.05, 0.5, 0.5], [1.2, 0.6, 0.6])
        self.assertFalse(obb_intersects(base, probe))
        self.assertTrue(obb_intersects(obb_from_aabb([0., 0., 0.], [1., 1., 1.], 0.1), probe))


class OpenTopBoxTest(unittest.TestCase):
    """开口盒：顶口上方放行、侧面低空撞壁拦截。"""

    box_min = np.array([-0.5, -0.5, 0.0])
    box_max = np.array([0.5, 0.5, 1.0])

    def test_walls_only(self):
        """只返回底面与四面侧壁，不包含顶盖。"""
        walls = open_top_box_walls(self.box_min, self.box_max, 0.005)
        self.assertEqual(set(walls), {"bottom", "x_min", "x_max", "y_min", "y_max"})

    def test_from_above_is_clear(self):
        """三明治从正上方进入空腔：不与四面侧壁相交。"""
        walls = {k: v for k, v in
                 open_top_box_walls(self.box_min, self.box_max, 0.005).items() if k != "bottom"}
        carried = obb_from_pose(_pose([0., 0., 1.2]), (0.1, 0.1, 0.05))
        self.assertTrue(all(not obb_intersects(carried, wall) for wall in walls.values()))

    def test_side_low_hits_wall(self):
        """三明治贴侧壁低空进入：必撞 x_min 壁。"""
        walls = open_top_box_walls(self.box_min, self.box_max, 0.005)
        carried = obb_from_pose(_pose([-0.49, 0., 0.5]), (0.1, 0.1, 0.05))
        self.assertTrue(obb_intersects(carried, walls["x_min"]))


def _screening_fixture():
    """构造两阶段筛查用的合成几何与源路径。"""
    geometry = {
        "chopping_board_211": {
            "aabb_min": [3.88, -0.21, 0.887],
            "aabb_max": [5.20, 1.10, 0.953],
        },
        "packing_box_210": {
            "aabb_min": [4.086, -0.604, 0.912],
            "aabb_max": [4.334, -0.305, 1.050],
        },
        "club_sandwich_209": {
            "aabb_min": [4.20, 0.05, 0.945],
            "aabb_max": [4.34, 0.35, 0.985],
            "pos": [4.27, 0.20, 0.965],
        },
    }
    count, grasp, release, close = 130, 110, 120, 100
    targets = np.repeat(np.eye(4)[None, None], count * 2, axis=0).reshape(count, 2, 4, 4)
    # 手位放在盒子上方正中央，取Box上方安全高度，避免默认手位与实心盒相交。
    targets[:, :, :3, 3] = np.array([4.21, -0.45, 1.25]) - np.array([0., 0., -0.05])
    base_pose = np.repeat(np.eye(4)[None], count, axis=0)
    base_pose[:, :3, 3] = np.array([5.08, -0.21, 0.0])
    source_path = {
        "targets": targets,
        "base_pose": base_pose,
        "object_pose": np.repeat(_pose([4.27, 0.20, 0.965])[None], count, axis=0),
        "grasp_step": grasp,
        "release_step": release,
        "close_start": close,
    }
    return geometry, source_path


class ScreenTwoStageTest(unittest.TestCase):
    """两阶段筛查拦截三类坏候选，并放行绕开盒子的合法候选。"""

    def test_stage1_box_between_hand_and_sandwich(self):
        """盒子挡在初始手位与三明治之间：阶段 1 拦截。"""
        geometry, source = _screening_fixture()
        source["targets"][:5, 1, :3, 3] = np.array([4.21, -0.45, 0.98]) - np.array([0., 0., -0.05])
        hit = _two_stage_hit(geometry, source, np.zeros(2), np.zeros((130, 3)))
        self.assertIsNotNone(hit)
        self.assertIn("stage1", hit)
        self.assertIn("hits_packing_box_210", hit)

    def test_stage1_sweeps_through_new_sandwich(self):
        """接近段提前扫穿新位置三明治：阶段 1 拦截。"""
        geometry, source = _screening_fixture()
        dxy = np.array([0.30, -0.14])
        new_center = np.array([4.27, 0.20, 0.965])
        new_center[:2] += dxy
        for k in range(0, 21):
            source["targets"][k, 1, :3, 3] = new_center - np.array([0., 0., -0.05])
        hit = _two_stage_hit(geometry, source, dxy, np.zeros((130, 3)))
        self.assertIsNotNone(hit)
        self.assertIn("stage1", hit)
        self.assertIn("new_sandwich", hit)

    def test_stage2_side_hits_box_wall(self):
        """搬运段从侧面撞盒壁：阶段 2 拦截。"""
        geometry, source = _screening_fixture()
        dxy = np.array([0.0, -0.55])
        tvec = delta_profile(dxy, 130, 110, 120)
        hit = _two_stage_hit(geometry, source, dxy, tvec)
        self.assertIsNotNone(hit)
        self.assertIn("stage2", hit)
        self.assertIn("object_hits", hit)

    def test_clear_candidate_passes(self):
        """双手与三明治均绕开盒壁：放行。"""
        geometry, source = _screening_fixture()
        self.assertIsNone(_two_stage_hit(geometry, source, np.zeros(2),
                                         np.zeros((130, 3))))

    def test_right_gripper_hits_box_inside_sandwich_exemption(self):
        """close_start-10 落在三明治豁免窗内，但右手撞实心盒仍须在阶段 1 拦截。

        回归验收缺口：三明治豁免只作用于新位置三明治，绝不豁免对盒的检查。
        """
        geometry, source = _screening_fixture()
        k = int(source["close_start"]) - 10  # 90：阶段 1 全程，sand_cut 豁免仅影响三明治
        # GRIPPER_LOCAL_OFFSET_M 的 z=-0.05，故平移需补偿到盒内中心 z=0.98。
        source["targets"][k, 1, :3, 3] = np.array([4.21, -0.45, 0.98]) - np.array([0., 0., -0.05])
        hit = _two_stage_hit(geometry, source, np.zeros(2), np.zeros((130, 3)))
        self.assertIsNotNone(hit)
        self.assertIn("stage1:right_gripper_hits_packing_box_210", hit)


class SweepFidelityTest(unittest.TestCase):
    """扫掠必须忠实逐帧轨迹：不得把弯曲中段合并拉直而漏检。"""

    def test_bent_trajectory_dipping_into_box_is_caught(self):
        """首尾在盒上方、中段连续多帧下探撞盒：必须命中中段真实帧。

        若把连续近邻帧合并为 (lo-1, hi) 的直线扫掠，直线全程在盒上方，
        中段下探会被跳过而漏检；本测试锁定逐帧判定不被回退。
        """
        obstacle = obb_from_aabb([4.0, -0.5, 0.9], [4.5, 0.0, 1.05])
        poses = np.repeat(np.eye(4)[None], 10, axis=0)
        for k in range(10):
            # 首尾在 z=1.30（盒上方安全），中段 1..8 下探到盒内 z=0.98。
            z = 1.30 if k in (0, 9) else 0.98
            poses[k, :3, 3] = np.array([4.25, -0.25, z])
        hit = _sweep_poses_hit_any(
            poses, list(range(10)), (0.05, 0.05, 0.05), (0., 0., 0.),
            {"packing_box_210": obstacle}, {"packing_box_210": 0.5})
        self.assertEqual(hit, "packing_box_210")

    def test_rotated_obstacle_aabb_prefilter_does_not_miss(self):
        """旋转 45° 的细长障碍必须命中：AABB 预筛要乘 axes。

        若障碍 AABB 用 center±half_extents（漏乘 axes），其在 Y 方向的包围盒只有 ±0.05，
        位于斜向长轴上的帧会被近邻预筛错误剔除而漏检；乘 axes 后 Y 向扩展到约 ±0.39，
        近邻帧保留并由 obb_intersects 忠实命中。
        """
        obstacle = obb_from_pose(
            _pose([0.0, 0.0, 1.0], _rotation_z(np.pi / 4.0)),
            (0.5, 0.05, 0.05))
        poses = np.repeat(np.eye(4)[None], 1, axis=0)
        poses[0, :3, 3] = np.array([0.25, 0.25, 1.0])
        hit = _sweep_poses_hit_any(
            poses, [0], (0.05, 0.05, 0.05), (0., 0., 0.),
            {"rotated": obstacle}, {})
        self.assertEqual(hit, "rotated")


class _Object:
    """最小物体替身。"""

    def __init__(self, name, position=(0., 0., 0.)):
        self.name = name
        self._position = np.asarray(position, dtype=float)
        self._orientation = np.array([0., 0., 0., 1.])

    def get_position(self):
        """返回当前位置。"""
        return self._position.copy()

    def get_orientation(self):
        """返回当前四元数。"""
        return self._orientation.copy()


class _Scene:
    """最小场景容器。"""

    def __init__(self, robot, objects):
        self.robots = [robot]
        self.objects = objects


class _Env:
    """最小环境容器。"""

    def __init__(self, scene):
        self.scene = scene


class _Robot:
    """最小机器人：无抓取。"""

    _ag_obj_in_hand = {}


class _Runtime:
    """最小运行时：固定读数、空动作。"""

    trunk_idx = [0, 1, 2, 3]
    arm_idx = {"left": list(range(4, 11)), "right": list(range(11, 18))}
    finger_idx = {"left": [18], "right": [19]}
    kinematic_model = None
    controller_contract = {}

    def read(self):
        """返回固定观测。"""
        return {"T_world_base": np.eye(4),
                "eef": {"left": np.eye(4), "right": np.eye(4)},
                "q": np.zeros(20)}

    def q21(self, reading):
        """返回 21 维关节。"""
        return np.zeros(21)

    def act(self, action):
        """空动作，不终止。"""
        return False, False

    def relative_eef(self, arm):
        """返回单位相对位姿。"""
        return np.eye(4)


def _source(count=7):
    """构造右手目标偏离实测 1 m 的源路径，确保等待逻辑可数。"""
    targets = np.repeat(np.eye(4)[None, None], count, axis=0).repeat(2, axis=1)
    targets[:, 1, 0, 3] = 1.0
    return DecodedSourcePath(
        actions=np.zeros((count, 23)), targets=targets,
        targets_before=targets.copy(), targets_after=targets.copy(),
        measured_eef=np.repeat(np.eye(4)[None, None], count, axis=0).repeat(2, axis=1),
        object_pose=np.repeat(np.eye(4)[None], count, axis=0),
        box_pose=np.repeat(np.eye(4)[None], count, axis=0),
        base_pose=np.repeat(np.eye(4)[None], count, axis=0),
        gripper=np.ones((count, 2)), grasp_step=2, release_step=5,
        close_start=2, release_start=5,
    )


class ControllerContactProbeTest(unittest.TestCase):
    """注入假探针只写只读接触记录，动作与等待步数保持不变。"""

    def setUp(self):
        """打桩 QP 求解与动作映射。"""
        self.original_solve = flow.solve_whole_body_velocity
        self.original_map = flow.map_body_velocity_to_environment_action
        flow.solve_whole_body_velocity = lambda *args, **kwargs: {"status": "SOLVED", "u": np.zeros(21)}
        flow.map_body_velocity_to_environment_action = lambda *args, **kwargs: np.zeros(23)

    def tearDown(self):
        """恢复被替换的 QP 函数。"""
        flow.solve_whole_body_velocity = self.original_solve
        flow.map_body_velocity_to_environment_action = self.original_map

    def _run(self, probe):
        """在临时目录跑一次控制器并返回 record、轨迹与 contacts.json。"""
        env = _Env(_Scene(_Robot(), [_Object("club_sandwich_209"),
                                     _Object("packing_box_210", (1., 0., 0.))]))
        source = _source()
        with tempfile.TemporaryDirectory() as run_dir:
            record = run_controller_trajectory(
                env, _Runtime(), source, source.targets, run_dir,
                "club_sandwich_209", "packing_box_210", cameras=None,
                execution_config=ExecutionConfig(wait_steps=3), contact_probe=probe)
            with np.load(f"{run_dir}/trajectory.npz") as data:
                arrays = {key: data[key].copy() for key in data.files}
            with open(f"{run_dir}/contacts.json", encoding="utf-8") as handle:
                contacts = json.load(handle)
        return record, arrays, contacts

    def test_probe_does_not_change_motion(self):
        """带探针与不带探针的步数、源帧序列、QP 配置逐项一致。"""
        no_probe, base_data, _ = self._run(None)
        probe = lambda: {"available": True, "robot_box": True,
                         "robot_object": False, "object_box": False,
                         "pairs": {"robot_box": [], "robot_object": [], "object_box": []}}
        with_probe, probe_data, contacts = self._run(probe)
        self.assertEqual(with_probe["executed_actions"], no_probe["executed_actions"])
        np.testing.assert_array_equal(probe_data["source_index"], base_data["source_index"])
        self.assertEqual(with_probe["qp_config"], no_probe["qp_config"])
        self.assertTrue(np.all(probe_data["contact_robot_box"]))
        self.assertTrue(np.all(probe_data["contact_robot_object"] == False))
        self.assertTrue(np.all(probe_data["contact_probe_available"]))
        self.assertEqual(contacts["executed_actions"], no_probe["executed_actions"])
        self.assertEqual(len(contacts["events"]), no_probe["executed_actions"])


def _write_run(run_dir, n=10, close=4, grasp=5, release=8,
               box_contact=None, object_contact=None, object_box_contact=None,
               available=True, box_disp=0.0, obj_disp=0.0, measured=None,
               source_index=None, nested_record=False, contacts_events=None,
               box_disp_from=0, identical_poses=False, zero_poses=False,
               record_extra=None):
    """生成离线裁判用的最小 run 目录。

    ``identical_poses=True`` 把目标物与盒子的位姿写成逐元素相等，模拟同体任务
    （ep120020 这类“目标物就是盒子”的录制）；``zero_poses=True`` 写成全零，
    验证同体兜底不会把缺位姿的旧目录误判；``record_extra`` 追加 record.json 键。
    """
    box_contact = np.zeros(n, bool) if box_contact is None else np.asarray(box_contact, bool)
    object_contact = np.zeros(n, bool) if object_contact is None else np.asarray(object_contact, bool)
    object_box_contact = (np.zeros(n, bool) if object_box_contact is None
                          else np.asarray(object_box_contact, bool))
    si = np.arange(n) if source_index is None else np.asarray(source_index)
    box_pose = np.repeat(np.eye(4)[None], n, axis=0)
    box_pose[:, :3, 3] += np.array([box_disp, 0.0, 0.0]) * (
        np.arange(n) >= box_disp_from)[:, None]
    object_pose = np.repeat(_pose([4.2, 0.2, 0.97])[None], n, axis=0)
    object_pose[:, 1, 3] += obj_disp
    if identical_poses:
        object_pose = box_pose.copy()
    if zero_poses:
        box_pose = np.zeros_like(box_pose)
        object_pose = np.zeros_like(object_pose)
    arrays = {
        "source_index": si,
        "box_pose": box_pose,
        "object_pose": object_pose,
        "contact_robot_box": box_contact,
        "contact_robot_object": object_contact,
        "contact_object_box": object_box_contact,
        "contact_probe_available": np.full(n, bool(available)),
    }
    if measured is not None:
        arrays["measured_eef"] = measured
    np.savez_compressed(os.path.join(run_dir, "trajectory.npz"), **arrays)
    if nested_record:
        record = {"wbc": {"start_index": close, "grasp_step": grasp,
                          "release_step": release},
                  "timing": {"candidate_grasp_step": grasp,
                              "candidate_release_step": release}}
    else:
        record = {"close_start": close, "grasp_step": grasp, "release_step": release}
    if record_extra:
        record.update(record_extra)
    with open(os.path.join(run_dir, "record.json"), "w", encoding="utf-8") as handle:
        json.dump(record, handle)
    if contacts_events is not None:
        with open(os.path.join(run_dir, "contacts.json"), "w", encoding="utf-8") as handle:
            json.dump({"contact_probe_available": bool(available),
                       "executed_actions": n, "events": contacts_events}, handle)


class AssessRunCollisionTest(unittest.TestCase):
    """离线裁判覆盖阶段 1/2 碰撞、释放放行、无碰撞与几何回退。"""

    def test_stage1_box_contact_fails(self):
        """阶段 1 碰盒则失败。"""
        with tempfile.TemporaryDirectory() as d:
            _write_run(d, box_contact=[True] + [False] * 9)
            result = assess_pnp_run(d)
        self.assertFalse(result["passed"])
        self.assertFalse(result["stage1"]["box_clear"])
        self.assertEqual(result["mode"], "physx_contacts")

    def test_stage1_pre_grasp_object_contact_fails(self):
        """闭爪前碰三明治则失败。"""
        with tempfile.TemporaryDirectory() as d:
            _write_run(d, object_contact=[False, True] + [False] * 8)
            result = assess_pnp_run(d)
        self.assertFalse(result["passed"])
        self.assertFalse(result["stage1"]["object_clear"])

    def test_stage2_box_contact_fails(self):
        """阶段 2 碰盒则失败。"""
        with tempfile.TemporaryDirectory() as d:
            contact = np.zeros(10, bool)
            contact[6] = True
            _write_run(d, box_contact=contact)
            result = assess_pnp_run(d)
        self.assertFalse(result["passed"])
        self.assertFalse(result["stage2"]["box_clear"])

    def test_post_release_object_box_is_allowed(self):
        """释放后三明治落底接触盒不算碰撞。"""
        with tempfile.TemporaryDirectory() as d:
            contact = np.zeros(10, bool)
            contact[8] = True
            _write_run(d, object_box_contact=contact)
            result = assess_pnp_run(d)
        self.assertTrue(result["passed"])
        self.assertEqual(result["stage2"]["pre_release_object_box_steps"], [])

    def test_all_clear_passes(self):
        """全程无接触且位移为零则通过。"""
        with tempfile.TemporaryDirectory() as d:
            _write_run(d)
            result = assess_pnp_run(d)
        self.assertTrue(result["passed"])
        self.assertIsNone(result["first_collision"])

    def test_pre_release_object_box_is_diagnostic(self):
        """释放前物盒接触记为诊断，盒未被推动时不否决。"""
        with tempfile.TemporaryDirectory() as d:
            contact = np.zeros(10, bool)
            contact[6] = True
            _write_run(d, object_box_contact=contact)
            result = assess_pnp_run(d)
        self.assertTrue(result["passed"])
        self.assertIn(6, result["stage2"]["pre_release_object_box_steps"])

    def test_geometry_fallback_and_missing_geometry(self):
        """无接触记录时用几何回退；无几何则显式报错。"""
        geometry = {
            "packing_box_210": {"aabb_min": [4.08, -0.60, 0.91],
                                "aabb_max": [4.33, -0.30, 1.05]},
            "club_sandwich_209": {"aabb_min": [4.20, 0.05, 0.94],
                                  "aabb_max": [4.34, 0.35, 0.99]},
        }
        count = 10
        measured = np.repeat(_pose([0., 0., 0.])[None, None], count * 2, axis=0).reshape(count, 2, 4, 4)
        with tempfile.TemporaryDirectory() as d:
            _write_run(d, available=False, measured=measured)
            result = assess_pnp_run(d, geometry=geometry)
            self.assertTrue(result["passed"])
            self.assertEqual(result["mode"], "offline_geometry_fallback")
            with self.assertRaises(ValueError):
                assess_pnp_run(d)


class RegressionBugFixTest(unittest.TestCase):
    """覆盖二次验收提出的 record 解析、阶段切分与诊断字段回归。"""

    def test_nested_record_and_nonzero_first_source_index(self):
        """嵌套 record 的首等待帧按 source_index 切阶段，阶段 1 不可空转。"""
        with tempfile.TemporaryDirectory() as d:
            source_index = np.array([4, 4, 4, 4, 5, 5, 6, 6, 7, 7])
            box_contact = np.zeros(10, bool)
            box_contact[2] = True
            _write_run(d, n=10, close=5, grasp=6, release=8,
                       source_index=source_index, nested_record=True,
                       box_contact=box_contact)
            result = assess_pnp_run(d)
        self.assertEqual(result["phases"]["close_start"], 5)
        self.assertEqual(result["phases"]["grasp_step"], 6)
        self.assertGreater(result["phases"]["stage1"]["steps"], 0)
        self.assertFalse(result["stage1"]["box_clear"])
        self.assertFalse(result["passed"])

    def test_stage1_box_at_close_start_minus_ten(self):
        """close_start-10 且 source_index 仍小于 close_start 的盒接触必须拦截。"""
        with tempfile.TemporaryDirectory() as d:
            source_index = np.arange(270, 280)
            contact = np.zeros(10, bool)
            contact[5] = True
            _write_run(d, n=10, close=279, grasp=8, release=9,
                       source_index=source_index, box_contact=contact)
            result = assess_pnp_run(d)
        self.assertFalse(result["stage1"]["box_clear"])
        self.assertFalse(result["passed"])

    def test_first_collision_pairs_backfilled(self):
        """first_collision.pairs 来自 contacts.json 中对应 step 的真实事件。"""
        with tempfile.TemporaryDirectory() as d:
            contact = np.zeros(10, bool)
            contact[2] = True
            events = [{"step": 2, "source_index": 2,
                       "pairs": {"right_gripper": ["box"]}}]
            _write_run(d, box_contact=contact, contacts_events=events)
            result = assess_pnp_run(d)
        self.assertEqual(result["first_collision"]["step"], 2)
        self.assertEqual(result["first_collision"]["pairs"],
                         {"right_gripper": ["box"]})

    def test_pre_release_diagnostic_does_not_pollute_first_collision(self):
        """释放前物盒诊断不写 first_collision，后续真实失败仍可记录。"""
        with tempfile.TemporaryDirectory() as d:
            object_box = np.zeros(10, bool)
            object_box[6] = True
            box_contact = np.zeros(10, bool)
            box_contact[7] = True
            _write_run(d, object_box_contact=object_box, box_contact=box_contact)
            result = assess_pnp_run(d)
        self.assertFalse(result["passed"])
        self.assertIn(6, result["stage2"]["pre_release_object_box_steps"])
        self.assertEqual(result["first_collision"]["step"], 7)
        self.assertIn("box", result["first_collision"]["reason"])

    def test_physx_displacement_only_fills_first_collision(self):
        """接触标志全 False 但盒位移超限：passed=False 且 first_collision 定位首超限执行步。"""
        with tempfile.TemporaryDirectory() as d:
            # box_disp_from=4 起每步固定 0.03 m，stage2 阈值 0.020，step 4 首次严格超过。
            _write_run(d, n=10, close=279, grasp=2, release=9,
                       box_disp=0.03, box_disp_from=4)
            result = assess_pnp_run(d)
        self.assertFalse(result["passed"])
        self.assertIsNotNone(result["first_collision"])
        self.assertEqual(result["first_collision"]["step"], 4)
        self.assertIn("displacement", result["first_collision"]["reason"])

    def test_geometry_fallback_displacement_fails(self):
        """几何回退位移超限时顶层 passed=False 且补出 first_collision。"""
        geometry = {
            "packing_box_210": {"aabb_min": [4.08, -0.60, 0.91],
                                 "aabb_max": [4.33, -0.30, 1.05]},
            "club_sandwich_209": {"aabb_min": [4.20, 0.05, 0.94],
                                  "aabb_max": [4.34, 0.35, 0.99]},
        }
        count = 10
        measured = np.repeat(_pose([4.21, -0.45, 1.25])[None, None],
                             count * 2, axis=0).reshape(count, 2, 4, 4)
        with tempfile.TemporaryDirectory() as d:
            _write_run(d, available=False, measured=measured, box_disp=0.02, box_disp_from=1)
            result = assess_pnp_run(d, geometry=geometry)
        self.assertFalse(result["passed"])
        self.assertFalse(result["stage1"]["box_clear"])
        self.assertIsNotNone(result["first_collision"])
        self.assertIn("displacement", result["first_collision"]["reason"])

    def test_base_tilt_exceeded_fails_and_backfills_earliest_step(self):
        """底盘倾角超过红线时判失败并定位首个超限步号，且同步带出 warnings 字段。"""
        with tempfile.TemporaryDirectory() as d:
            _write_run(d, n=10, close=4, grasp=5, release=8, obj_disp=0.0)
            path = os.path.join(d, "trajectory.npz")
            with np.load(path) as loaded:
                arrays = {k: loaded[k].copy() for k in loaded.files}
            base_pose = np.repeat(np.eye(4)[None], 10, axis=0)
            angle = np.deg2rad(30.0)
            rot_x = np.array([
                [1.0, 0.0, 0.0],
                [0.0, np.cos(angle), -np.sin(angle)],
                [0.0, np.sin(angle), np.cos(angle)],
            ])
            base_pose[3:, :3, :3] = rot_x
            arrays["base_pose"] = base_pose
            np.savez_compressed(path, **arrays)
            result = assess_pnp_run(d)
        self.assertFalse(result["passed"])
        self.assertFalse(result["base"]["tilt_clear"])
        self.assertGreater(result["base"]["max_tilt_deg"], 29.0)
        self.assertEqual(result["first_collision"]["reason"], "base_tilt_exceeded")
        self.assertEqual(result["first_collision"]["step"], 3)
        self.assertEqual(result["warnings"], [])


class ScreenNoObjectPoseTest(unittest.TestCase):
    """无 object_pose 的筛查不得把候选偏移重复叠加两次。"""

    def test_no_object_pose_no_double_dxy(self):
        """缺失 object_pose 时随动三明治只应用一次 dxy 平移。"""
        geometry, source = _screening_fixture()
        source.pop("object_pose")
        dxy = np.array([0.0, -0.55])
        tvec = delta_profile(dxy, 130, 110, 120)
        hit = _two_stage_hit(geometry, source, dxy, tvec)
        # 单加 dxy：随动三明治中心到 y≈-0.35，撞 y_max 壁；双加则到 y≈-0.90，
        # 反而离开所有盒壁，不会有 stage2:object_hits。
        self.assertIsNotNone(hit)
        self.assertIn("stage2:object_hits", hit)


class SameBodyAssessTest(unittest.TestCase):
    """同体任务（目标物与支撑盒是同一刚体）的判定与三档同体识别。"""

    def test_identical_poses_auto_detect_and_box_contact_allowed(self):
        """目标物与盒子位姿逐元素重合时零参数自动识别同体，盒接触不再判撞。"""
        with tempfile.TemporaryDirectory() as d:
            _write_run(d, identical_poses=True,
                       box_contact=[False, True] + [False] * 8,
                       contacts_events=[{"step": 1, "pairs": {
                           "robot_box": [{"part": "right_gripper"}]}}])
            result = assess_pnp_run(d)
        self.assertTrue(result["body_roles"]["same_body"])
        self.assertEqual(result["body_roles"]["same_body_source"], "identical_poses")
        self.assertTrue(result["passed"])
        self.assertTrue(result["stage1"]["box_clear"])
        self.assertEqual(result["stage1"]["active_gripper_touch_steps"], [1])

    def test_distinct_poses_keep_three_body_judgement(self):
        """异体（位姿不同、无名字）保持旧口径：盒接触仍判撞。"""
        with tempfile.TemporaryDirectory() as d:
            _write_run(d, box_contact=[False, True] + [False] * 8)
            result = assess_pnp_run(d)
        self.assertFalse(result["body_roles"]["same_body"])
        self.assertEqual(result["body_roles"]["same_body_source"], "default")
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_collision"]["reason"], "robot_box_contact")

    def test_zero_poses_are_not_treated_as_same_body(self):
        """两个位姿全零时不得判同体（缺位姿的旧目录不能因此放行）。"""
        with tempfile.TemporaryDirectory() as d:
            _write_run(d, zero_poses=True, box_contact=[True] + [False] * 9)
            result = assess_pnp_run(d)
        self.assertFalse(result["body_roles"]["same_body"])
        self.assertFalse(result["passed"])

    def test_explicit_same_body_and_names_from_record_metadata(self):
        """显式开关优先；record.json 里两个名字相等时同样识别为同体。"""
        events = [{"step": 0, "pairs": {"robot_box": [{"part": "right_gripper"}]}}]
        with tempfile.TemporaryDirectory() as d:
            _write_run(d, box_contact=[True] + [False] * 9, contacts_events=events)
            explicit = assess_pnp_run(d, same_body=True)
        self.assertTrue(explicit["body_roles"]["same_body"])
        self.assertEqual(explicit["body_roles"]["same_body_source"], "explicit")
        self.assertTrue(explicit["passed"])

        with tempfile.TemporaryDirectory() as d:
            _write_run(d, box_contact=[True] + [False] * 9, contacts_events=events,
                       record_extra={"object": "target_0", "box": "target_0"})
            named = assess_pnp_run(d)
        self.assertTrue(named["body_roles"]["same_body"])
        self.assertEqual(named["body_roles"]["same_body_source"], "names")
        self.assertEqual(named["body_roles"]["manipulated_body"], "target_0")

    def test_explicit_same_body_false_overrides_identical_poses(self):
        """显式 same_body=False 时即使位姿重合也按异体判定。"""
        with tempfile.TemporaryDirectory() as d:
            _write_run(d, identical_poses=True, box_contact=[True] + [False] * 9)
            result = assess_pnp_run(d, same_body=False)
        self.assertFalse(result["body_roles"]["same_body"])
        self.assertFalse(result["passed"])

    def test_same_body_displacement_backfill_skips_box(self):
        """同体时 first_collision 补齐不得报盒子位移超限，只报物体位移。"""
        with tempfile.TemporaryDirectory() as d:
            _write_run(d, identical_poses=True, box_disp=0.5, box_disp_from=1)
            result = assess_pnp_run(d)
        self.assertTrue(result["body_roles"]["same_body"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_collision"]["reason"],
                         "stage1_object_displacement_exceeded")

    def test_cli_arguments_are_forwarded(self):
        """--object-name/--box-name/--same-body 能透传到判定结果。"""
        from wbog.evaluation.collision_assessment import assess_with_overrides
        with tempfile.TemporaryDirectory() as d:
            _write_run(d, box_contact=[True] + [False] * 9,
                       contacts_events=[{"step": 0, "pairs": {
                           "robot_box": [{"part": "right_gripper"}]}}])
            outcome = assess_with_overrides(
                d, ["--object-name", "target_0", "--box-name", "target_0"])
        self.assertTrue(outcome.payload["body_roles"]["same_body"])
        self.assertEqual(outcome.payload["body_roles"]["same_body_source"], "names")
        self.assertTrue(outcome.passed)

    def test_geometry_fallback_honours_same_body(self):
        """无 PhysX 接触时几何回退也跳过盒子侧壁与盒子位移判定。"""
        geometry = {
            "club_sandwich_209": {"aabb_min": [-0.05, -0.05, -0.05],
                                  "aabb_max": [0.05, 0.05, 0.05]},
            "packing_box_210": {"aabb_min": [-0.2, -0.2, 0.0],
                                "aabb_max": [0.2, 0.2, 0.3]},
        }
        with tempfile.TemporaryDirectory() as d:
            _write_run(d, identical_poses=True, available=False, measured=np.zeros((10, 2, 4, 4)))
            result = assess_pnp_run(d, geometry=geometry)
        self.assertEqual(result["mode"], "offline_geometry_fallback")
        self.assertTrue(result["same_body"])
        self.assertTrue(result["passed"])


if __name__ == "__main__":
    unittest.main()
