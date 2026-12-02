"""速度 QP 的 `base_yaw_multiplier` 别名与 YAML 覆盖链路单测。

覆盖别名规整、别名与正式名冲突、未知键仍被拒、顶层直写别名、以及经 `overrides`
把降偏航权重与偏航上限覆盖到转向候选值（用临时 YAML，不在仓内落预设文件）；
并确认既有 `pink_t11_upright.yaml` 的默认降偏航权重未被改动。
本文件只依赖配置层，不需要求解器 osqp。
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from wbog.core.control.qp_config import (
    QP_OVERRIDE_ALIASES,
    WholeBodyQpConfig,
    apply_qp_overrides,
    normalize_qp_override_keys,
)
from wbog.data.config.qp_config_loader import load_qp_config_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
UPRIGHT_CONFIG = REPO_ROOT / "configs/control/pink_t11_upright.yaml"

#: 转向候选值只在测试里内联，避免把未实测的预设 YAML 提前落盘：
#: 以直立预设的 overrides 为底座，只把偏航权重降到 20、偏航上限提到 0.35。
TURN_OVERRIDES_YAML = (
    "preset: pink_t11\n"
    "overrides:\n"
    "  cap_base_linear: 0.35\n"
    "  cap_joint_revolute: 1.2\n"
    "  trunk_posture_cost: 0.03\n"
    "  base_yaw_multiplier: 20.0\n"
    "  cap_base_yaw: 0.35\n"
)


class OverrideAliasTests(unittest.TestCase):
    """`base_yaw_multiplier` 到 `yaw_extra_weight` 的映射。"""

    def test_alias_maps_to_formal_field(self):
        """别名与正式字段写出同一生效值，其余字段不变。"""
        base = WholeBodyQpConfig()
        aliased = apply_qp_overrides(base, {"base_yaw_multiplier": 7.5})
        formal = apply_qp_overrides(base, {"yaw_extra_weight": 7.5})
        self.assertEqual(aliased.yaw_extra_weight, 7.5)
        self.assertEqual(aliased, formal)
        self.assertEqual(base.yaw_extra_weight, 200.0)  # 原配置不被就地修改

    def test_alias_and_formal_conflict_rejected(self):
        """同一次覆盖里同时给出别名与正式名，语义歧义必须报错。"""
        with self.assertRaises(ValueError):
            apply_qp_overrides(WholeBodyQpConfig(), {
                "base_yaw_multiplier": 10.0, "yaw_extra_weight": 10.0})

    def test_unknown_key_still_rejected(self):
        """别名支持不放宽未知键校验。"""
        with self.assertRaises(ValueError):
            apply_qp_overrides(WholeBodyQpConfig(), {"base_yaw_weights": 10.0})

    def test_normalize_maps_and_preserves(self):
        """规整只改别名键，其余键与值原样保留。"""
        normalized = normalize_qp_override_keys({"base_yaw_multiplier": 3.0, "cap_base_yaw": 0.4})
        self.assertEqual(normalized, {"yaw_extra_weight": 3.0, "cap_base_yaw": 0.4})

    def test_normalize_requires_mapping(self):
        """非映射输入直接报错。"""
        with self.assertRaises(ValueError):
            normalize_qp_override_keys([("base_yaw_multiplier", 1.0)])

    def test_alias_table_contains_single_entry(self):
        """别名表恒定映射到 `yaw_extra_weight`，避免上游静默改名。"""
        self.assertEqual(dict(QP_OVERRIDE_ALIASES), {"base_yaw_multiplier": "yaw_extra_weight"})


class YamlOverrideTests(unittest.TestCase):
    """转向候选值经 YAML overrides 生效，既有直立预设零回归。"""

    def test_turn_candidate_values_via_overrides(self):
        """别名写进 overrides 即得转向候选值，其余字段沿用直立预设。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "turn_candidate.yaml"
            path.write_text(TURN_OVERRIDES_YAML, encoding="utf-8")
            bundle = load_qp_config_yaml(path)
        config = bundle.config
        self.assertEqual(bundle.preset, "pink_t11")
        self.assertEqual(bundle.frozen, ())
        self.assertEqual(bundle.overrides, {
            "yaw_extra_weight": 20.0,
            "cap_base_yaw": 0.35,
            "cap_base_linear": 0.35,
            "cap_joint_revolute": 1.2,
            "trunk_posture_cost": 0.03,
        })
        self.assertEqual(config.yaw_extra_weight, 20.0)
        self.assertEqual(config.cap_base_yaw, 0.35)
        self.assertEqual(config.base_face_gain, 0.5)
        upright = load_qp_config_yaml(UPRIGHT_CONFIG).config
        self.assertEqual(config.cap_base_linear, upright.cap_base_linear)
        self.assertEqual(config.cap_joint_revolute, upright.cap_joint_revolute)
        self.assertEqual(config.trunk_posture_cost, upright.trunk_posture_cost)

    def test_upright_config_yaw_weight_unchanged(self):
        """既有直立预设的偏航权重仍是默认 200，本次改动不动既有默认值。"""
        self.assertEqual(load_qp_config_yaml(UPRIGHT_CONFIG).config.yaw_extra_weight, 200.0)

    def test_top_level_alias_accepted(self):
        """YAML 顶层直写 `base_yaw_multiplier` 也被接受并映射为正式字段。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "alias.yaml"
            path.write_text("preset: pink_t11\nbase_yaw_multiplier: 5.0\n", encoding="utf-8")
            bundle = load_qp_config_yaml(path)
        self.assertEqual(bundle.config.yaw_extra_weight, 5.0)
        self.assertEqual(bundle.overrides, {"yaw_extra_weight": 5.0})

    def test_top_level_alias_conflicts_with_overrides(self):
        """顶层别名与 overrides 里的正式名指向同一字段时报错。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "conflict.yaml"
            path.write_text(
                "preset: pink_t11\nbase_yaw_multiplier: 5.0\noverrides:\n  yaw_extra_weight: 6.0\n",
                encoding="utf-8")
            with self.assertRaises(ValueError):
                load_qp_config_yaml(path)


if __name__ == "__main__":
    unittest.main()
