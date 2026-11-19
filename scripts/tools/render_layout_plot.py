"""二维约束采样布局图：从正式初态计划回读，标出支撑区、障碍和角色足迹。

只依赖 JSON、NumPy 与 matplotlib，不导入任务和仿真。图像用于发现世界坐标、足迹朝向和排斥关系的错误，不作为验收证据。
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from wbog.geometry.room_layout_sampling import Rect2D


def _draw_rect(axis, rect: Rect2D, **kwargs):
    """在 Matplotlib 轴上画一个有向矩形。"""
    corners = np.vstack([rect.corners(), rect.corners()[:1]])
    axis.plot(corners[:, 0], corners[:, 1], **kwargs)


def render_layout_plot(
    layout_context: Mapping[str, object],
    plans: Sequence[Mapping[str, object]],
    output_path: str | Path,
) -> Path:
    """把一批已执行计划画成俯视图。

    输入:
      · layout_context: 批筛落盘的 ``layout_context.json``。
      · plans: 候选 ``initialization.json`` 列表，元素可含 ``valid``、``reason`` 与采样元数据。
      · output_path: PNG 输出路径。
    输出:
      · 返回 PNG 路径。
    失败行为:
      · 数据缺字段或无法写图时抛异常，不生成半张图。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    context = dict(layout_context)
    object_support = np.asarray(context["object_support_xy_m"], dtype=np.float64)
    robot_support = np.asarray(context["robot_support_xy_m"], dtype=np.float64)
    obstacles = tuple(
        Rect2D(
            np.asarray(item["center_world_m"], dtype=np.float64),
            np.asarray(item["half_extents_m"], dtype=np.float64),
            float(item.get("yaw_rad", 0.0)),
        )
        for item in context["obstacles"]
    )
    object_half = np.asarray(context["object_footprint_half_m"], dtype=np.float64)
    robot_half = np.asarray(context["robot_footprint_half_m"], dtype=np.float64)

    figure, axis = plt.subplots(figsize=(10, 10))
    axis.scatter(object_support[:, 0], object_support[:, 1], s=2, c="#7aa6c2", label="object support")
    axis.scatter(robot_support[:, 0], robot_support[:, 1], s=2, c="#b9d7a8", alpha=0.4, label="robot support")
    for index, obstacle in enumerate(obstacles):
        _draw_rect(
            axis, obstacle, color="#b0b0b0", linewidth=0.35,
            label="static obstacle" if index == 0 else None,
        )

    for index, plan in enumerate(plans):
        sample = dict(plan.get("sampled_offsets", {}).get("constrained_room_sampling", {}))
        if not sample:
            continue
        object_xy = np.asarray(sample["object_xy_world_m"], dtype=np.float64)
        robot_xy = np.asarray(sample["robot_xy_world_m"], dtype=np.float64)
        object_rect = Rect2D(object_xy, object_half, float(sample["object_yaw_world_rad"]))
        robot_rect = Rect2D(robot_xy, robot_half, float(sample["robot_yaw_world_rad"]))
        valid = bool(plan.get("valid", False))
        color = "#1b8f2a" if valid else "#c43b3b"
        _draw_rect(axis, object_rect, color=color, linewidth=1.0, alpha=0.7)
        _draw_rect(axis, robot_rect, color=color, linewidth=1.0, alpha=0.7)
        axis.plot([object_xy[0], robot_xy[0]], [object_xy[1], robot_xy[1]], color=color, linewidth=0.5, alpha=0.5)
        axis.text(object_xy[0], object_xy[1], str(plan.get("candidate_id", index)), fontsize=6, color=color)

    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("world x (m)")
    axis.set_ylabel("world y (m)")
    axis.set_title("2D constrained room layouts (green valid, red rejected)")
    axis.legend(loc="upper left", fontsize=8)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140, bbox_inches="tight")
    plt.close(figure)
    return output
