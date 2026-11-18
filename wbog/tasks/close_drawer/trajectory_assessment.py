"""R05 关抽屉任务的纯离线判定。

本模块完整承接旧 ``wbog.contact_metrics.push_metrics`` 的算法：接触连续段检测、
0.1 s 窗口推进、可接受子窗口搜索、手相对抽屉漂移、底盘与机构同步推进以及关闭检查。
默认边界比较、迭代顺序、首个接受窗口选择逐字保持一致，九项阈值全部从
``acceptance_config`` 读取，本模块不写死任何数值阈值。

本模块只依赖标准库与 NumPy，不导入 OmniGibson、torch、``wbog.sim`` 或具体任务实现；
输入是已解码的只读任务视图，判定过程不做任何 I/O。
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from wbog.contracts.task_hooks import (
    MetricColumn,
    TaskAssessment,
)
from wbog.contracts.trajectory_records import TrajectoryFormatError

#: 与旧实现一致的判据标识。
CRITERION = "r05_contact_following_v1"

#: 与旧实现一致的判据画像。
ASSESSMENT_PROFILE = {
    "reference_task_family": "R05",
    "behavior": "close_drawer_contact_following",
    "definition_source": "20261105_移动操作L3任务分类.md",
}

#: 九项阈值的键名，顺序与旧实现及任务清单一致。
_THRESHOLD_KEYS = (
    "min_contact_duration_s",
    "min_base_displacement_m",
    "min_drawer_progress_m",
    "max_hand_drawer_drift_m",
    "min_base_drawer_simultaneous_s",
    "motion_window_s",
    "min_window_base_displacement_m",
    "min_window_drawer_progress_m",
    "closed_drawer_max_q_m",
)

#: 五项逐段检查的键名。
_CHECK_KEYS = (
    "continuous_contact",
    "base_repositioning",
    "drawer_progress",
    "hand_follows_drawer",
    "base_drawer_overlap",
)

#: 旧输出要求原样保留的字段。
_LEGACY_METRIC_FIELDS = (
    "assessment_criterion",
    "assessment_profile",
    "thresholds",
    "passed",
    "accepted_interval",
    "contact_spans",
    "final_drawer_q_m",
    "closed",
    "reference_link",
    "active_arm",
    "control_dt",
)


def _load_thresholds(acceptance_config: Mapping[str, object]) -> dict[str, float]:
    """从判据配置读取九项阈值。

    输入:
      · acceptance_config: 任务清单中的判据参数映射。
    输出:
      · 返回阈值名到 float 值的字典，顺序与旧实现一致。
    失败行为:
      · 任一阈值缺失、非数值或非有限时抛 ``TrajectoryFormatError``。
    """
    thresholds: dict[str, float] = {}
    for key in _THRESHOLD_KEYS:
        if key not in acceptance_config:
            raise TrajectoryFormatError(f"判据配置缺阈值: {key}")
        value = acceptance_config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TrajectoryFormatError(f"阈值不是数值: {key}")
        number = float(value)
        if not np.isfinite(number):
            raise TrajectoryFormatError(f"阈值非有限: {key}")
        thresholds[key] = number
    return thresholds


def _trace_array(trace: object, name: str) -> np.ndarray:
    """从任务视图读取必需数组。

    输入:
      · trace: 已解码的任务视图，支持映射式按名取值。
      · name: 数组字段名。
    输出:
      · 返回转换后的 NumPy 数组。
    失败行为:
      · 字段缺失时抛 ``TrajectoryFormatError``，不用零数组填补。
    """
    try:
        return np.asarray(trace[name])  # type: ignore[index]
    except (KeyError, TypeError, AttributeError) as exc:
        raise TrajectoryFormatError(f"轨迹视图缺字段: {name}") from exc


def _trace_dt(trace: object) -> float:
    """解析轨迹的控制周期。

    输入:
      · trace: 任务视图；可含 ``time`` 数组，也可在 ``control_dt`` 键直接给出周期。
    输出:
      · 返回 float 控制周期；无时间字段时回退到 1/30 s。
    失败行为:
      · 时间数组不足两帧或非有限时抛 ``TrajectoryFormatError``。
    """
    try:
        values = trace["time"]  # type: ignore[index]
    except (TrajectoryFormatError, KeyError, TypeError, AttributeError):
        values = None
    if values is None:
        try:
            direct = trace["control_dt"]  # type: ignore[index]
        except (TrajectoryFormatError, KeyError, TypeError, AttributeError):
            return 1 / 30
        return float(direct)
    times = np.asarray(values, dtype=np.float64)
    if times.ndim != 1 or times.size < 2 or not np.isfinite(times).all():
        raise TrajectoryFormatError("time 数组不足两帧或含非有限值")
    return float(np.median(np.diff(times)))


class CloseDrawerEvaluator:
    """R05 关抽屉任务的离线判定器。"""

    def assess_task_trajectory(
        self, trace: object, acceptance_config: Mapping[str, object]
    ) -> TaskAssessment:
        """判定一段已保存轨迹是否满足 R05 接触跟随判据。

        输入:
          · trace: 由任务布局解码出的只读任务视图，含 base/q/cabinet_q/eef/
            drawer_pose/contact/time 等旧字段。
          · acceptance_config: 判据参数，必须含九项阈值。
        输出:
          · 返回含旧字段详情的 ``TaskAssessment``，不写文件。
        失败行为:
          · 轨迹缺字段、长度不齐、时间周期与窗口不匹配或阈值缺失时抛
            ``TrajectoryFormatError``。
        """
        thresholds = _load_thresholds(acceptance_config)
        base = _trace_array(trace, "base")
        q = _trace_array(trace, "q")
        drawer = _trace_array(trace, "cabinet_q")[:, 0]
        eef = _trace_array(trace, "eef")[:, 0]
        drawer_pose = _trace_array(trace, "drawer_pose")
        contact = _trace_array(trace, "contact").astype(bool)[:, 0]
        dt = _trace_dt(trace)
        n = len(base)
        if not all(len(x) == n for x in (q, drawer, eef, drawer_pose, contact)):
            raise TrajectoryFormatError("状态/接触数组长度不一致")

        starts = np.flatnonzero(contact & ~np.r_[False, contact[:-1]])
        ends = np.flatnonzero(contact & ~np.r_[contact[1:], False])
        relative = np.linalg.solve(drawer_pose, eef)[:, :3, 3]
        spans: list[dict[str, object]] = []
        accepted: dict[str, object] | None = None
        window_s = thresholds["motion_window_s"]
        stride = int(round(window_s / dt))
        if stride < 1 or abs(stride * dt - window_s) > 1e-8:
            raise TrajectoryFormatError("判定窗口需要精确的 0.1 s 采样间隔")

        for start, end in zip(starts, ends):
            windows: list[dict[str, object]] = []
            for a in range(int(start), int(end) - stride + 1, stride):
                b = a + stride
                bd = float(np.linalg.norm(base[b, :2, 3] - base[a, :2, 3]))
                dd = float(drawer[a] - drawer[b])
                ad = float(np.linalg.norm(q[b, 4:11] - q[a, 4:11]))
                windows.append(dict(
                    start=a, end=b, base_m=bd, drawer_m=dd, arm_rad=ad,
                    simultaneous=(
                        bd > thresholds["min_window_base_displacement_m"]
                        and dd > thresholds["min_window_drawer_progress_m"]
                        and ad > 0.002
                    ),
                    base_drawer_simultaneous=(
                        bd > thresholds["min_window_base_displacement_m"]
                        and dd > thresholds["min_window_drawer_progress_m"]
                    ),
                ))

            def measure(a: int, b: int) -> dict[str, object]:
                """量测一个接触区间的五项判据。

                输入:
                  · a: 区间首帧。
                  · b: 区间末帧。
                输出:
                  · 返回该区间的检查、指标与是否通过的字典。
                失败行为:
                  · 本闭包不做 I/O，正常路径不抛异常。
                """
                duration = float((b - a) * dt)
                bd = float(np.linalg.norm(base[b, :2, 3] - base[a, :2, 3]))
                dd = float(drawer[a] - drawer[b])
                ad = float(np.linalg.norm(q[b, 4:11] - q[a, 4:11]))
                drift = float(np.max(np.linalg.norm(relative[a:b + 1] - relative[a], axis=1)))
                sync = sum(
                    w["simultaneous"] for w in windows
                    if w["start"] >= a and w["end"] <= b
                ) * stride * dt
                sync_follow = sum(
                    w["base_drawer_simultaneous"] for w in windows
                    if w["start"] >= a and w["end"] <= b
                ) * stride * dt
                checks = {
                    "continuous_contact": duration >= thresholds["min_contact_duration_s"],
                    "base_repositioning": bd >= thresholds["min_base_displacement_m"],
                    "drawer_progress": dd >= thresholds["min_drawer_progress_m"],
                    "hand_follows_drawer": drift <= thresholds["max_hand_drawer_drift_m"],
                    "base_drawer_overlap": (
                        sync_follow >= thresholds["min_base_drawer_simultaneous_s"]
                    ),
                }
                ok = all(checks.values())
                return dict(
                    start=int(a), end=int(b), duration_s=duration, base_net_m=bd,
                    drawer_progress_m=dd, arm_net_rad=ad, hand_drawer_drift_m=drift,
                    simultaneous_s=sync, base_drawer_simultaneous_s=sync_follow,
                    checks=checks, passed=bool(ok),
                )

            span = measure(int(start), int(end))
            span["windows"] = windows
            spans.append(span)
            if accepted is None and span["passed"]:
                accepted = {k: v for k, v in span.items() if k != "windows"}
            if accepted is None:
                # 同时检查子区间：回程运动不得抵消掉一次有效的推动。
                min_steps = int(round(thresholds["min_contact_duration_s"] / dt))
                for a in range(int(start), int(end) - min_steps + 1, stride):
                    for b in range(int(end), a + min_steps - 1, -stride):
                        candidate = measure(a, b)
                        if candidate["passed"]:
                            accepted = candidate
                            break
                    if accepted is not None:
                        break

        final_q = float(drawer[-1])
        detail: dict[str, object] = {
            "assessment_criterion": CRITERION,
            "assessment_profile": dict(ASSESSMENT_PROFILE),
            "thresholds": dict(thresholds),
            "passed": accepted is not None,
            "accepted_interval": accepted,
            "contact_spans": spans,
            "final_drawer_q_m": final_q,
            "closed": bool(final_q <= thresholds["closed_drawer_max_q_m"]),
            "reference_link": "left_drawer",
            "active_arm": "left",
            "control_dt": dt,
        }
        return TaskAssessment(
            criterion_id=CRITERION,
            passed=accepted is not None,
            subtask_success=bool(detail["closed"]),
            checks={
                "continuous_contact": accepted["checks"]["continuous_contact"] if accepted else False,
                "base_repositioning": accepted["checks"]["base_repositioning"] if accepted else False,
                "drawer_progress": accepted["checks"]["drawer_progress"] if accepted else False,
                "hand_follows_drawer": accepted["checks"]["hand_follows_drawer"] if accepted else False,
                "base_drawer_overlap": accepted["checks"]["base_drawer_overlap"] if accepted else False,
            },
            thresholds=thresholds,
            metrics={
                "contact_duration_s": accepted["duration_s"] if accepted else 0.0,
                "base_net_m": accepted["base_net_m"] if accepted else 0.0,
                "drawer_progress_m": accepted["drawer_progress_m"] if accepted else 0.0,
                "arm_net_rad": accepted["arm_net_rad"] if accepted else 0.0,
                "hand_drawer_drift_m": accepted["hand_drawer_drift_m"] if accepted else 0.0,
            },
            detail=detail,
        )

    def compare_replay_task_state(
        self,
        reference: object,
        replay: object,
        replay_config: Mapping[str, object],
    ) -> Mapping[str, object]:
        """比较回放任务末点与生成末点的一致性。

        输入:
          · reference: 生成侧任务视图。
          · replay: 回放侧任务视图。
          · replay_config: 含底盘位置、朝向与机构关节容差的配置。
        输出:
          · 返回可 JSON 序列化的末点误差与检查结果字典。
        失败行为:
          · 任一侧缺字段或阈值缺失时抛 ``TrajectoryFormatError``。
        """
        required_thresholds = (
            "max_base_position_error_m",
            "max_base_orientation_error_rad",
            "max_progress_joint_error",
        )
        thresholds: dict[str, float] = {}
        for key in required_thresholds:
            if key not in replay_config:
                raise TrajectoryFormatError(f"回放配置缺阈值: {key}")
            thresholds[key] = float(replay_config[key])

        ref_base = _trace_array(reference, "base")[-1]
        rep_base = _trace_array(replay, "base")[-1]
        position_error = float(np.linalg.norm(ref_base[:3, 3] - rep_base[:3, 3]))
        ref_rot = ref_base[:3, :3].T @ rep_base[:3, :3]
        orientation_error = float(
            np.arccos(np.clip((np.trace(ref_rot) - 1.0) / 2.0, -1.0, 1.0))
        )
        ref_progress = _trace_array(reference, "cabinet_q")[-1, 0]
        rep_progress = _trace_array(replay, "cabinet_q")[-1, 0]
        progress_error = float(abs(float(ref_progress) - float(rep_progress)))

        results = {
            "base_position_error_m": position_error,
            "base_orientation_error_rad": orientation_error,
            "progress_joint_error": progress_error,
        }
        checks = {
            "base_position": position_error <= thresholds["max_base_position_error_m"],
            "base_orientation": orientation_error <= thresholds["max_base_orientation_error_rad"],
            "progress_joint": progress_error <= thresholds["max_progress_joint_error"],
        }
        result: dict[str, object] = dict(results)
        result["checks"] = checks
        result["passed"] = all(checks.values())
        return result

    def describe_report_metrics(self) -> tuple[MetricColumn, ...]:
        """声明扫描汇总需要的指标列。

        输入:
          · 无外部输入。
        输出:
          · 返回五个指标列，列名、单位与旧扫描汇总一致。
        失败行为:
          · 本方法不做 I/O，正常路径不抛异常。
        """
        return (
            MetricColumn("contact_duration_s", "s", "contact_duration_s", "连续接触时长"),
            MetricColumn("base_net_m", "m", "base_net_m", "底盘净位移"),
            MetricColumn("drawer_progress_m", "m", "drawer_progress_m", "抽屉关闭行程"),
            MetricColumn("arm_net_rad", "rad", "arm_net_rad", "机械臂关节净变化"),
            MetricColumn("hand_drawer_drift_m", "m", "hand_drawer_drift_m", "手相对抽屉漂移"),
        )
