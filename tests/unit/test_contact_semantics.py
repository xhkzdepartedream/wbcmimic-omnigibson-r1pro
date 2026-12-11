"""``wbog.evaluation.contact_semantics`` 的单元测试。

覆盖判定口径：活动夹爪贴合允许、非活动部位撞物判撞、接触明细缺失时 fail-closed、
盒子接触与位移容差判定、阶段二释放前物体-盒子接触只登记不判撞。
"""
from __future__ import annotations

import unittest

import numpy as np

from wbog.evaluation.contact_semantics import (
    classify_run_verdict,
    evaluate_two_stage_contact_semantics,
    step_contact_parts,
    summarize_contact_parts,
)
from wbog.runtime.sim.scene_probe import (
    evaluate_support_contacts,
    resolve_required_supports,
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
                  max_base_tilt_deg=None, same_body=False, manipulated_body=None,
                  support_body=None):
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
            same_body=same_body,
            manipulated_body=manipulated_body,
            support_body=support_body,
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
        """底盘倾角达到/超过 15° 判失稳失败，小倾角与未传倾角时通过。"""
        ok = self._evaluate(max_base_tilt_deg=5.0)
        self.assertTrue(ok["passed"])
        self.assertTrue(ok["base"]["tilt_clear"])
        self.assertAlmostEqual(ok["base"]["max_tilt_deg"], 5.0)

        boundary = self._evaluate(max_base_tilt_deg=15.0)
        self.assertFalse(boundary["passed"])
        self.assertFalse(boundary["base"]["tilt_clear"])
        self.assertEqual(boundary["first_collision"]["reason"], "base_tilt_exceeded")

        tipped = self._evaluate(max_base_tilt_deg=20.0)
        self.assertFalse(tipped["passed"])
        self.assertFalse(tipped["base"]["tilt_clear"])
        self.assertEqual(tipped["first_collision"]["reason"], "base_tilt_exceeded")
        self.assertEqual(tipped["first_collision"]["stage"], "base")

    def test_stage1_first_collision_uses_execution_order(self):
        """阶段一首次判撞按执行先后：早步物体非法接触压过晚步盒子接触。"""
        result = self._evaluate(
            robot_box=[7],
            robot_object=[3],
            pairs={3: _pairs(robot_object=["other_robot"]),
                   7: _pairs(robot_box=["right_gripper"])})
        self.assertFalse(result["passed"])
        first = result["first_collision"]
        self.assertEqual(first["reason"], "inactive_part_hits_object")
        self.assertEqual(first["step"], 3)
        self.assertEqual(result["stage1"]["contact_steps"], 2)
        self.assertEqual(result["stage1"]["blocked_object_contact_steps"], [3])

    def test_stage1_same_step_box_contact_takes_priority(self):
        """同一步盒子与非法物体接触并存时，首次原因固定为 robot_box_contact。"""
        result = self._evaluate(
            robot_box=[4],
            robot_object=[4],
            pairs={4: _pairs(robot_box=["other_robot"]),
                   })
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_collision"]["reason"], "robot_box_contact")
        self.assertEqual(result["first_collision"]["step"], 4)
        self.assertEqual(result["stage1"]["blocked_object_contact_steps"], [4])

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


class SameBodySemanticsTests(unittest.TestCase):
    """同体模式：目标物与支撑盒是同一刚体时的阶段一/阶段二豁免口径。"""

    def _evaluate(self, **kwargs):
        """复用 ContactSemanticsTests 的参数化入口并默认开同体。"""
        kwargs.setdefault("same_body", True)
        return ContactSemanticsTests._evaluate(self, **kwargs)

    def test_box_contact_by_active_gripper_is_allowed(self):
        """同体时活动夹爪与盒子的接触等于贴合目标物，放行并记入贴合步。"""
        result = self._evaluate(
            robot_box=[0, 1], pairs={0: _pairs(robot_box=["right_gripper"]),
                                     1: _pairs(robot_box=["right_gripper"])})
        self.assertTrue(result["passed"])
        self.assertTrue(result["stage1"]["box_clear"])
        self.assertEqual(result["stage1"]["active_gripper_touch_steps"], [0, 1])
        self.assertTrue(result["same_body"])

    def test_inactive_part_hitting_box_still_fails(self):
        """同体不豁免部位语义：前臂撞上目标体仍判撞。"""
        result = self._evaluate(
            robot_box=[3], pairs={3: _pairs(robot_box=["other_robot"])})
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_collision"]["reason"], "inactive_part_hits_object")
        self.assertTrue(result["first_collision"]["same_body"])

    def test_mixed_parts_are_merged_and_fail_closed(self):
        """两类接触对合并后含非活动部位即判撞；缺明细同样 fail-closed。"""
        mixed = self._evaluate(
            robot_box=[2], robot_object=[2],
            pairs={2: {"pairs": {"robot_box": [{"part": "right_gripper"}],
                                 "robot_object": [{"part": "other_robot"}]}}})
        self.assertFalse(mixed["passed"])
        self.assertEqual(mixed["first_collision"]["contact_parts"], ["other_robot", "right_gripper"])

        missing = self._evaluate(robot_box=[4])
        self.assertFalse(missing["passed"])
        self.assertEqual(missing["first_collision"]["reason"], "inactive_part_hits_object")

    def test_box_displacements_are_skipped_in_both_stages(self):
        """同体时阶段一/阶段二的盒子位移容差都不参与判定。"""
        result = self._evaluate(stage1_box_disp=0.5, stage2_box_disp=0.5)
        self.assertTrue(result["passed"])
        self.assertTrue(result["stage1"]["box_clear"])
        self.assertTrue(result["stage2"]["box_clear"])

    def test_stage2_box_contact_is_ignored_when_same_body(self):
        """同体搬运中夹爪与盒子接触不再是撞撞；但仍保留可审计的忽略步号。"""
        result = self._evaluate(robot_box=[17], object_box=[12, 13, 16])
        self.assertTrue(result["passed"])
        self.assertEqual(result["stage2"]["box_contact_steps_ignored"], [17])
        self.assertEqual(result["stage2"]["pre_release_object_box_steps"], [12, 13])

    def test_same_body_via_matching_role_names(self):
        """角色名相同即视为同体；不同名仍走旧三体假设。"""
        same = self._evaluate(
            same_body=False, manipulated_body="target_0", support_body="target_0",
            robot_box=[0], pairs={0: _pairs(robot_box=["right_gripper"])})
        self.assertTrue(same["passed"])
        self.assertTrue(same["same_body"])
        self.assertEqual(same["body_roles"], {"manipulated_body": "target_0",
                                              "support_body": "target_0"})

        different = self._evaluate(
            same_body=False, manipulated_body="target_0", support_body="bin_0",
            robot_box=[0], pairs={0: _pairs(robot_box=["right_gripper"])})
        self.assertFalse(different["passed"])
        self.assertFalse(different["same_body"])
        self.assertEqual(different["body_roles"]["support_body"], "bin_0")

    def test_default_path_unchanged_and_object_displacement_still_checked(self):
        """默认三体路径与旧行为一致；同体下物体位移硬容差仍生效。"""
        off = self._evaluate(same_body=False,
                             robot_box=[0], pairs={0: _pairs(robot_box=["right_gripper"])})
        self.assertFalse(off["passed"])
        self.assertFalse(off["same_body"])
        self.assertEqual(off["body_roles"], {"manipulated_body": None, "support_body": None})
        self.assertEqual(off["stage2"]["box_contact_steps_ignored"], [])

        drifted = self._evaluate(stage1_obj_disp=0.05)
        self.assertFalse(drifted["passed"])
        self.assertEqual(drifted["first_collision"]["reason"],
                         "stage1_object_displacement_exceeded")


class ClassifyRunVerdictTests(unittest.TestCase):
    """统一裁决入口：碰撞评估缺失时与旧口径逐条一致，失败时压过普通成败。"""

    def test_collision_absent_keeps_legacy_verdicts(self):
        """无 collision_passed 时按旧门槛得出三层结论。"""
        base = {"status": "EXECUTED", "executed_actions": 10, "grasp_step": 3,
                "base_tilt_max_deg": 2.0, "final_error_vs_goal_m": 0.01}
        self.assertEqual(classify_run_verdict(dict(base)), "passed")
        self.assertEqual(classify_run_verdict(dict(base, final_error_vs_goal_m=0.06)),
                         "boundary")
        self.assertEqual(classify_run_verdict(dict(base, base_tilt_max_deg=15.0)), "failed")

    def test_physical_grasping_skips_grasp_gate(self):
        """纯物理模式无辅助抓取边沿时不再被误判 failed。"""
        row = {"status": "EXECUTED", "executed_actions": 10, "grasp_step": None,
               "grasp_triggered": None, "grasping_mode": "physical",
               "final_error_vs_goal_m": 0.01}
        self.assertEqual(classify_run_verdict(row), "passed")
        self.assertEqual(classify_run_verdict(dict(row, grasping_mode="assisted",
                                                   grasp_triggered=False)), "failed")

    def test_collision_failure_forces_failed(self):
        """碰撞裁判 failed 时即使精度与倾角都达标也判 failed。"""
        row = {"status": "EXECUTED", "executed_actions": 10, "grasp_step": 3,
               "base_tilt_max_deg": 2.0, "final_error_vs_goal_m": 0.01,
               "collision_passed": False}
        self.assertEqual(classify_run_verdict(row), "failed")
        self.assertEqual(classify_run_verdict(dict(row, collision_passed=None)), "passed")
        self.assertEqual(classify_run_verdict(dict(row, collision_passed=True)), "passed")

    def test_hard_failures_take_precedence(self):
        """初态非法、执行中止、零步执行仍是硬失败。"""
        self.assertEqual(classify_run_verdict({"initial_state_legal": False}), "failed")
        self.assertEqual(classify_run_verdict({"failure": "boom"}), "failed")
        self.assertEqual(classify_run_verdict({"status": "EXECUTED", "executed_actions": 0}),
                         "failed")


class SettleCheckSupportTest(unittest.TestCase):
    """核验允许支撑面、禁用接触与必含支撑面（防止落到低台面被误判合法）三条规则。"""

    def test_required_support_blocks_fallback_to_countertop(self):
        """显式要求落砧板时，仅接触主台面必须判 supported=False。"""
        res = evaluate_support_contacts(
            contacts=["countertop_kelker_0"],
            allowed_supports=["chopping_board_211", "countertop_kelker_0"],
            required_supports=["chopping_board_211"],
        )
        self.assertFalse(res["required_support_matched"])
        self.assertFalse(res["supported"])
        self.assertTrue(res["no_forbidden_contact"])

    def test_required_support_passes_when_matched(self):
        """接触命中必含砧板且无禁用接触时判合法。"""
        res = evaluate_support_contacts(
            contacts=["chopping_board_211"],
            allowed_supports=["chopping_board_211", "countertop_kelker_0"],
            required_supports=["chopping_board_211"],
        )
        self.assertTrue(res["required_support_matched"])
        self.assertTrue(res["supported"])
        self.assertTrue(res["no_forbidden_contact"])

    def test_forbidden_contact_still_fails_even_if_supported(self):
        """同时碰到合法支撑与障碍物时 no_forbidden_contact 必须为 False。"""
        res = evaluate_support_contacts(
            contacts=["chopping_board_211", "packing_box_210"],
            allowed_supports=["chopping_board_211", "countertop_kelker_0"],
            required_supports=["chopping_board_211"],
        )
        self.assertTrue(res["supported"])
        self.assertFalse(res["no_forbidden_contact"])
        self.assertEqual(res["forbidden"], ["packing_box_210"])

    def test_resolve_required_supports_priority_and_legacy_fallback(self):
        """显式传参优先；候选带 start_surface 时自动启用；旧候选缺字段时退回空列表。"""
        allowed = ["chopping_board_211", "countertop_kelker_0"]
        self.assertEqual(
            resolve_required_supports({"start_surface": "countertop_kelker_0"}, allowed,
                                      required_supports=["chopping_board_211"]),
            ["chopping_board_211"],
        )
        self.assertEqual(
            resolve_required_supports({"start_surface": "chopping_board_211"}, allowed),
            ["chopping_board_211"],
        )
        self.assertEqual(resolve_required_supports({"tag": "legacy_00"}, allowed), [])


if __name__ == "__main__":
    unittest.main()
