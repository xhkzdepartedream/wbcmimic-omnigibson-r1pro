"""``wbog.evaluation.contact_semantics`` 的单元测试。

覆盖判定口径：活动夹爪贴合允许、非活动部位撞物判撞、接触明细缺失时 fail-closed、
盒子接触与位移容差判定、阶段二释放前物体-盒子接触只登记不判撞。
"""
from __future__ import annotations

import unittest

import numpy as np

from wbog.evaluation.contact_semantics import (
    evaluate_two_stage_contact_semantics,
    step_contact_parts,
    summarize_contact_parts,
)


def _flags(count: int, steps) -> np.ndarray:
    """构造形状 (count,) 的布尔接触标志，指定步号置 True。"""
    arr = np.zeros(count, dtype=bool)
    for step in steps:
        arr[step] = True
    return arr


def _pairs(**parts_by_kind) -> dict:
    """构造单步接触明细，关键字为接触类名，值为部位名列表。"""
    return {"pairs": {kind: [{"part": part, "robot_prim": f"/robot/{part}", "other_prim": "/obj"}
                             for part in parts] for kind, parts in parts_by_kind.items()}}


class ContactSemanticsTests(unittest.TestCase):
    """两阶段接触语义判定的行为测试。"""

    def _evaluate(self, *, robot_box=(), robot_object=(), object_box=(), pairs=None,
                  active=("right_gripper",), count=20, release_step=15,
                  stage1_obj_disp=0.0, stage1_box_disp=0.0, stage2_box_disp=0.0,
                  max_base_tilt_deg=None):
        """按给定接触步号调用裁判，阶段一为 [0,10)、阶段二为 [10,20)。"""
        return evaluate_two_stage_contact_semantics(
            robot_box_contact=_flags(count, robot_box),
            robot_object_contact=_flags(count, robot_object),
            object_box_contact=_flags(count, object_box),
            stage1_indices=list(range(0, 10)),
            stage2_indices=list(range(10, count)),
            source_index=list(range(count)),
            contact_pairs_by_step=pairs or {},
            active_gripper_parts=active,
            release_step=release_step,
            stage1_box_displacement_m=stage1_box_disp,
            stage1_object_displacement_m=stage1_obj_disp,
            stage2_box_displacement_m=stage2_box_disp,
            max_base_tilt_deg=max_base_tilt_deg,
        )

    def test_no_contact_passes(self):
        """无任何接触且位移为零时判定通过。"""
        result = self._evaluate()
        self.assertTrue(result["passed"])
        self.assertIsNone(result["first_collision"])
        self.assertEqual(result["stage1"]["active_gripper_touch_steps"], [])

    def test_active_gripper_touch_is_allowed(self):
        """只有活动夹爪贴合物体时允许通过，并记录贴合步。"""
        result = self._evaluate(
            robot_object=[0, 1, 2],
            pairs={0: _pairs(robot_object=["right_gripper"]),
                   1: _pairs(robot_object=["right_gripper"]),
                   2: _pairs(robot_object=["right_gripper"])})
        self.assertTrue(result["passed"])
        self.assertEqual(result["stage1"]["active_gripper_touch_steps"], [0, 1, 2])
        self.assertEqual(result["stage1"]["blocked_object_contact_steps"], [])

    def test_inactive_part_hitting_object_fails(self):
        """非活动部位（如前臂）撞物体时判撞并给出部位。"""
        result = self._evaluate(
            robot_object=[4],
            pairs={4: _pairs(robot_object=["other_robot"])})
        self.assertFalse(result["passed"])
        first = result["first_collision"]
        self.assertEqual(first["reason"], "inactive_part_hits_object")
        self.assertEqual(first["step"], 4)
        self.assertEqual(first["contact_parts"], ["other_robot"])
        self.assertEqual(result["stage1"]["blocked_object_contact_steps"], [4])

    def test_missing_pairs_fail_closed(self):
        """物体接触但缺接触明细时按撞物处理，不静默放行。"""
        result = self._evaluate(robot_object=[3])
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_collision"]["reason"], "inactive_part_hits_object")

    def test_active_gripper_hitting_box_still_fails(self):
        """盒子接触与部位无关，活动夹爪碰盒同样判撞。"""
        result = self._evaluate(
            robot_box=[2], pairs={2: _pairs(robot_box=["right_gripper"])})
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_collision"]["reason"], "robot_box_contact")

    def test_stage1_object_minor_displacement_warns_and_passes(self):
        """阶段一物体位移落在 (10 mm, 30 mm] 区间且无非法接触时记告警并放行。"""
        result = self._evaluate(stage1_obj_disp=0.020)
        self.assertTrue(result["passed"])
        self.assertIsNone(result["first_collision"])
        self.assertEqual(len(result["warnings"]), 1)
        self.assertEqual(result["warnings"][0]["reason"], "stage1_object_minor_displacement")
        self.assertAlmostEqual(result["warnings"][0]["displacement_m"], 0.020)

    def test_stage1_object_displacement_exceeded(self):
        """物体位移超过 30 mm 硬容差时判撞，步号交由调用方补齐。"""
        result = self._evaluate(stage1_obj_disp=0.035)
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_collision"]["reason"], "stage1_object_displacement_exceeded")
        self.assertEqual(result["first_collision"]["step"], -1)
        self.assertEqual(result["warnings"], [])

    def test_base_tilt_threshold_blocks_tipover_and_allows_small_tilt(self):
        """底盘倾角超过 15° 判失稳失败，小倾角与未传倾角时通过。"""
        ok = self._evaluate(max_base_tilt_deg=5.0)
        self.assertTrue(ok["passed"])
        self.assertTrue(ok["base"]["tilt_clear"])
        self.assertAlmostEqual(ok["base"]["max_tilt_deg"], 5.0)

        tipped = self._evaluate(max_base_tilt_deg=20.0)
        self.assertFalse(tipped["passed"])
        self.assertFalse(tipped["base"]["tilt_clear"])
        self.assertEqual(tipped["first_collision"]["reason"], "base_tilt_exceeded")
        self.assertEqual(tipped["first_collision"]["stage"], "base")

    def test_stage1_box_displacement_exceeded(self):
        """盒子位移超过容差时判撞。"""
        result = self._evaluate(stage1_box_disp=0.02)
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_collision"]["reason"], "stage1_box_displacement_exceeded")

    def test_stage2_box_contact_fails_and_prerelease_object_box_logged(self):
        """阶段二盒子接触判撞；释放前物体-盒子接触只登记步号。"""
        result = self._evaluate(robot_box=[17], object_box=[12, 13, 16])
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_collision"]["reason"], "robot_box_contact")
        self.assertEqual(result["first_collision"]["stage"], "stage2")
        self.assertEqual(result["stage2"]["pre_release_object_box_steps"], [12, 13])

    def test_left_gripper_is_inactive_by_default(self):
        """默认只有右手夹爪是活动部位，左手夹爪贴物按撞物处理。"""
        result = self._evaluate(
            robot_object=[5], pairs={5: _pairs(robot_object=["left_gripper"])})
        self.assertFalse(result["passed"])

    def test_helper_functions(self):
        """部位汇总与单步取用辅助函数按 contact 明细返回集合。"""
        self.assertEqual(summarize_contact_parts([{"part": "right_gripper"}, {}]), {"right_gripper", "unknown"})
        pairs = {7: _pairs(robot_object=["right_gripper"])}
        self.assertEqual(step_contact_parts(pairs, 7, "robot_object"), {"right_gripper"})
        self.assertEqual(step_contact_parts(pairs, 7, "robot_box"), set())
        self.assertEqual(step_contact_parts(pairs, 8, "robot_object"), set())


if __name__ == "__main__":
    unittest.main()
