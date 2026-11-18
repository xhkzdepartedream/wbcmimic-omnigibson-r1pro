"""关抽屉任务离线评估的 7+7 逐字段对照测试。

测试只用已保存的轨迹数组，与目录里已保存的 ``contact_assessment.json`` 逐字段比对，
不启动仿真、不导入 OmniGibson 或 torch。轨迹来自基线工作区副本，按运行目录逐个
读取；对照值是旧实现当年写下的结果文件，不是把新函数换个名字再自比，逐字段（含九项检查、接受区间、
末点与关闭结论）计算最大绝对差并要求为 0。
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from wbog.config.task_manifest import load_task_manifest
from wbog.contracts.trajectory_records import TrajectoryArrays
from wbog.tasks.close_drawer.scene_binding import CloseDrawerArtifactLayout
from wbog.tasks.close_drawer.trajectory_assessment import CloseDrawerEvaluator

PROJECT = Path(__file__).resolve().parents[2]
WORKSPACE = (
    PROJECT
    / "outputs/runs/wbog_package_refactor/baseline/offline_workspace"
)
RUN_NAMES = (
    "ep543_xminus5cm",
    "ep543_xminus5cm_yplus5cm",
    "ep543_yminus2cm",
    "ep543_yminus5cm",
    "ep543_yplus5cm",
    "ep577_xminus2cm",
    "ep577_yminus2cm",
)
RUN_KINDS = ("generation", "replay")


def deep_differences(old: object, new: object, path: str = "") -> list[tuple[str, object]]:
    """递归比较两个字典/列表/数值结构，返回差异列表。

    输入:
      · old: 旧实现的输出片段。
      · new: 新实现的输出片段。
      · path: 当前比较路径，用于错误信息。
    输出:
      · 返回 ``(路径, 差异值)`` 元组列表；数值差用绝对差表示。
    失败行为:
      · 本函数不做 I/O，正常路径不抛异常。
    """
    diffs: list[tuple[str, object]] = []
    if isinstance(old, dict) and isinstance(new, dict):
        for key in set(old) | set(new):
            child = f"{path}/{key}"
            if key not in old or key not in new:
                diffs.append((child, "MISSING"))
            else:
                diffs.extend(deep_differences(old[key], new[key], child))
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            diffs.append((f"{path}/len", (len(old), len(new))))
        for index, (a, b) in enumerate(zip(old, new)):
            diffs.extend(deep_differences(a, b, f"{path}[{index}]"))
    elif (
        isinstance(old, (int, float))
        and isinstance(new, (int, float))
        and not isinstance(old, bool)
        and not isinstance(new, bool)
    ):
        delta = abs(float(old) - float(new))
        if delta != 0:
            diffs.append((path, delta))
    elif old != new:
        diffs.append((path, (old, new)))
    return diffs


class CloseDrawerAssessmentTest(unittest.TestCase):
    """7+7 离线对照与报告指标测试。"""

    @classmethod
    def setUpClass(cls):
        """加载任务清单并初始化判定器与布局。

        输入:
          · 无外部输入。
        输出:
          · 设置本类共享的清单、判定器与布局。
        失败行为:
          · 任务清单加载失败时抛出异常并终止本类测试。
        """
        cls.manifest = load_task_manifest(PROJECT / "configs/tasks/close_drawer_r05.yaml")
        cls.evaluator = CloseDrawerEvaluator()
        cls.layout = CloseDrawerArtifactLayout()

    def compare_run(self, run_kind: str, run_name: str) -> tuple[list, float, dict, dict]:
        """逐字段对照一条轨迹的旧新判定。

        输入:
          · run_kind: ``generation`` 或 ``replay``。
          · run_name: 运行目录名。
        输出:
          · 返回差异列表、最大绝对差、旧判定与新详情字典。
        失败行为:
          · 轨迹文件缺失或字段不齐时抛出异常。
        """
        directory = WORKSPACE / run_kind / run_name
        with np.load(directory / "trajectory.npz") as npz:
            dt = float(np.median(np.diff(npz["time"]))) if "time" in npz.files else 1 / 30
            old = json.loads((directory / "contact_assessment.json").read_text())
            arrays = {name: np.asarray(npz[name]) for name in npz.files}
        assessment = self.evaluator.assess_task_trajectory(
            TrajectoryArrays(arrays=arrays), self.manifest.acceptance_config
        )
        new_detail = dict(self.layout.encode_task_assessment(assessment))
        diffs: list[tuple[str, object]] = []
        for key in old:
            if key == "recorded_execution_status":
                # 该字段由 CLI 在写出时补入，评估函数本身不产出，逐字段对照时跳过。
                continue
            diffs.extend(deep_differences(old[key], new_detail.get(key), f"/{key}"))
        numeric = [d for _, d in diffs if isinstance(d, (int, float)) and not isinstance(d, bool)]
        max_abs = max(numeric, default=0.0)
        return diffs, float(max_abs), old, new_detail

    def test_generation_runs_match_legacy_field_by_field(self):
        """七条生成轨迹逐字段与旧实现一致。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言七条轨迹各字段最大绝对差为 0。
        失败行为:
          · 任一字段不一致时断言失败并给出路径。
        """
        for run_name in RUN_NAMES:
            with self.subTest(run=run_name):
                diffs, max_abs, _, _ = self.compare_run("generation", run_name)
                self.assertEqual(diffs, [], f"{run_name}: {diffs[:5]}")
                self.assertEqual(max_abs, 0.0)

    def test_replay_runs_match_legacy_field_by_field(self):
        """七次回放轨迹逐字段与旧实现一致。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言七条轨迹各字段最大绝对差为 0。
        失败行为:
          · 任一字段不一致时断言失败并给出路径。
        """
        for run_name in RUN_NAMES:
            with self.subTest(run=run_name):
                diffs, max_abs, _, _ = self.compare_run("replay", run_name)
                self.assertEqual(diffs, [], f"{run_name}: {diffs[:5]}")
                self.assertEqual(max_abs, 0.0)

    def test_encoded_assessment_matches_baseline_report(self):
        """编码后的判定与基线 contact_assessment.json 一致。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言编码结果与基线逐字段一致。
        失败行为:
          · 字段不一致时断言失败。
        """
        for run_kind in RUN_KINDS:
            for run_name in RUN_NAMES:
                with self.subTest(kind=run_kind, run=run_name):
                    directory = WORKSPACE / run_kind / run_name
                    with np.load(directory / "trajectory.npz") as npz:
                        arrays = {k: np.asarray(npz[k]) for k in npz.files}
                    assessment = self.evaluator.assess_task_trajectory(
                        TrajectoryArrays(arrays=arrays), self.manifest.acceptance_config
                    )
                    report = dict(self.layout.encode_task_assessment(assessment))
                    baseline = json.loads((directory / "contact_assessment.json").read_text())
                    report.pop("recorded_execution_status", None)
                    for key in baseline:
                        if key == "recorded_execution_status":
                            continue
                        self.assertEqual(
                            report.get(key), baseline[key], f"{run_kind}/{run_name}/{key}"
                        )

    def test_thresholds_read_from_config_not_hardcoded(self):
        """九项阈值全部来自配置，不写死在实现里。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言判定结果里的阈值与清单逐项相等。
        失败行为:
          · 阈值不一致时断言失败。
        """
        directory = WORKSPACE / "generation" / RUN_NAMES[0]
        with np.load(directory / "trajectory.npz") as npz:
            arrays = {k: np.asarray(npz[k]) for k in npz.files}
        assessment = self.evaluator.assess_task_trajectory(
            TrajectoryArrays(arrays=arrays), self.manifest.acceptance_config
        )
        expected = {k: v for k, v in self.manifest.acceptance_config.items() if k != "criterion_id"}
        self.assertEqual(dict(assessment.thresholds), expected)

    def test_missing_threshold_raises_format_error(self):
        """判据配置缺阈值时抛格式错误，不使用默认值。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言缺阈值时抛出 ``TrajectoryFormatError``。
        失败行为:
          · 未抛异常或异常类型不符时断言失败。
        """
        from wbog.contracts.trajectory_records import TrajectoryFormatError

        directory = WORKSPACE / "generation" / RUN_NAMES[0]
        with np.load(directory / "trajectory.npz") as npz:
            arrays = {k: np.asarray(npz[k]) for k in npz.files}
        incomplete = dict(self.manifest.acceptance_config)
        incomplete.pop("min_contact_duration_s")
        with self.assertRaises(TrajectoryFormatError):
            self.evaluator.assess_task_trajectory(TrajectoryArrays(arrays=arrays), incomplete)

    def test_report_metrics_match_sweep_columns(self):
        """指标列与旧扫描汇总一致。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言五列的列名与顺序一致。
        失败行为:
          · 列名或顺序不一致时断言失败。
        """
        columns = self.evaluator.describe_report_metrics()
        self.assertEqual(
            [c.column for c in columns],
            [
                "contact_duration_s", "base_net_m", "drawer_progress_m",
                "arm_net_rad", "hand_drawer_drift_m",
            ],
        )
        self.assertEqual(
            [c.metric_key for c in columns], [c.column for c in columns]
        )

    def test_common_conclusion_cannot_be_rewritten(self):
        """任务编码器不得改写通用结论。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言改写 ``overall`` 时抛格式错误。
        失败行为:
          · 未抛异常或异常类型不符时断言失败。
        """
        from wbog.contracts.trajectory_records import TrajectoryFormatError

        task_report = {
            "assessment_criterion": "r05_contact_following_v1",
            "assessment_profile": {}, "thresholds": {}, "passed": True,
            "accepted_interval": {}, "contact_spans": [], "final_drawer_q_m": 0.0,
            "closed": True, "reference_link": "left_drawer", "active_arm": "left",
            "control_dt": 1 / 30,
        }
        common = {"overall": "PASS", "checks": {"a": True}}
        tampered = dict(task_report, overall="FAIL")
        with self.assertRaises(TrajectoryFormatError):
            self.layout.encode_run_acceptance(common, tampered)
        merged = self.layout.encode_run_acceptance(common, task_report)
        self.assertEqual(merged["overall"], "PASS")
        self.assertEqual(merged["checks"], {"a": True})


if __name__ == "__main__":
    unittest.main()
