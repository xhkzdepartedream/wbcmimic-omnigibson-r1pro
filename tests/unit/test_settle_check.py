"""候选沉降支撑面校验的离线纯逻辑单测（不依赖 omnigibson）。"""
from __future__ import annotations

import unittest

from wbog.tasks.pnp_lunchbox.settle_check import (
    evaluate_support_contacts,
    resolve_required_supports,
)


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
