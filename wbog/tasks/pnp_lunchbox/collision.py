"""PnP 午餐盒的碰撞评估外壳：通用实现已下沉到 ``wbog.evaluation.collision_assessment``。

链路位置：PhysX 只读接触采样、两阶段阶段切分、几何回退、同体识别与 CLI 参数全部由
``wbog.evaluation.collision_assessment`` 提供；本模块只保留 PnP 的默认实体名与向后兼容
的 re-export / 命令行薄壳，保持既有 ``from wbog.tasks.pnp_lunchbox.collision import ...``
调用逐位不变。新增代码请直接使用通用模块。
"""
from __future__ import annotations

import argparse
from typing import Any, Iterable, Mapping, Sequence

from wbog.core.geometry.oriented_boxes import (
    Obb,
    obb_from_aabb,
    obb_from_pose,
    obb_intersects,
    obb_sweep_intersects,
    open_top_box_walls,
)
from wbog.data.storage.json_files import write_json
from wbog.evaluation.collision_assessment import (
    BASE_TILT_TOL_DEG,
    BOX_WALL_THICKNESS_M,
    GRIPPER_HALF_EXTENTS_M,
    GRIPPER_LOCAL_OFFSET_M,
    PRE_GRASP_EXEMPT_FRAMES,
    SAME_BODY_POSE_ATOL,
    STAGE1_BOX_DISP_TOL_M,
    STAGE1_OBJECT_DISP_TOL_M,
    STAGE1_OBJECT_DISP_WARN_M,
    STAGE2_BOX_DISP_TOL_M,
    _add_assess_arguments,
    _assess_from_args,
    _base_tilt_series_deg,
    _first_displacement_step,
    _first_tilt_step,
    _geometry_assess,
    _load_record,
    _max_displacement,
    _phase_indices,
    _phase_report,
    _read_npz,
    _resolve_active_gripper_parts,
    _resolve_same_body,
    assess_with_overrides as _assess_with_overrides,
    main as _main,
)
from wbog.evaluation.contact_semantics import evaluate_two_stage_contact_semantics
from wbog.runtime.sim.scene_probe import sample_body_contacts
from wbog.tasks.task_registry import AssessmentOutcome

OBJECT_NAME = "club_sandwich_209"
"""PnP 默认被搬运物（三明治）的实体名，同时用作几何回退时 ``geometry`` 的键名。"""
BOX_NAME = "packing_box_210"
"""PnP 默认支撑盒的实体名，同时用作几何回退时 ``geometry`` 的键名。"""


def sample_pnp_contacts(env: Any, robot: Any, sand: Any, box: Any,
                        link_map: Mapping[str, str] | None = None) -> dict[str, Any]:
    """向后兼容转发：按 PnP 三组（机器人／被搬运物／放置容器）采样当前步接触对。

    输入: link_map: 可选的 ``link_object_map(env)`` 缓存；单轨迹内复用一次构建结果。
    失败行为: 无 omnigibson 或 API 异常时返回 ``available=False``，不伪装为通过。
    """
    return sample_body_contacts(env, robot, sand, box, link_map=link_map)


def assess_run_collisions(
    run_dir: str,
    *,
    geometry: Mapping[str, Any] | None = None,
    close_start: int | None = None,
    grasp_step: int | None = None,
    release_step: int | None = None,
    stage1_box_disp_tol_m: float = STAGE1_BOX_DISP_TOL_M,
    stage1_obj_disp_warn_m: float = STAGE1_OBJECT_DISP_WARN_M,
    stage1_obj_disp_tol_m: float = STAGE1_OBJECT_DISP_TOL_M,
    stage2_box_disp_tol_m: float = STAGE2_BOX_DISP_TOL_M,
    base_tilt_tol_deg: float = BASE_TILT_TOL_DEG,
    active_gripper_parts: Iterable[str] = ("right_gripper",),
    object_name: str | None = None,
    box_name: str | None = None,
    same_body: bool | None = None,
    geometry_object_name: str | None = None,
    geometry_box_name: str | None = None,
) -> dict[str, Any]:
    """以 PnP 默认实体名调用通用两阶段碰撞判定（几何回退键名默认三明治／开口盒）。

    输入与输出语义同 ``wbog.evaluation.collision_assessment.assess_run_collisions``，
    额外约定：未显式给出 ``geometry_object_name`` / ``geometry_box_name`` 时，
    几何回退使用 ``club_sandwich_209`` / ``packing_box_210``，与历史行为一致。
    失败行为: 同通用实现（无接触记录且未给 geometry、几何缺键时抛 ValueError）。
    """
    from wbog.evaluation.collision_assessment import (
        assess_run_collisions as _assess_run_collisions,
    )

    return _assess_run_collisions(
        run_dir,
        geometry=geometry,
        close_start=close_start,
        grasp_step=grasp_step,
        release_step=release_step,
        stage1_box_disp_tol_m=stage1_box_disp_tol_m,
        stage1_obj_disp_warn_m=stage1_obj_disp_warn_m,
        stage1_obj_disp_tol_m=stage1_obj_disp_tol_m,
        stage2_box_disp_tol_m=stage2_box_disp_tol_m,
        base_tilt_tol_deg=base_tilt_tol_deg,
        active_gripper_parts=active_gripper_parts,
        object_name=object_name,
        box_name=box_name,
        same_body=same_body,
        geometry_object_name=geometry_object_name or OBJECT_NAME,
        geometry_box_name=geometry_box_name or BOX_NAME,
    )


def assess_with_overrides(run_dir: str, argv: Sequence[str] = ()) -> AssessmentOutcome:
    """接受透传参数执行离线判定，供 ``scripts/eval/assess_run.py`` 经注册表调用。

    输入: run_dir: 待评估运行目录；argv: 评估专属参数，与 ``main`` 同名选项一致。
    输出: ``AssessmentOutcome``，``passed`` 取自判定字典。
    失败行为: 参数不认识、几何文件不可读或轨迹字段缺失时抛 ``SystemExit`` / ``OSError`` / ``ValueError``。
    """
    return _assess_with_overrides(
        run_dir, argv, default_object_name=OBJECT_NAME, default_box_name=BOX_NAME,
        prog="pnp_lunchbox assess")


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：对单个 PnP run 做两阶段碰撞判定并打印摘要。"""
    return _main(argv, default_object_name=OBJECT_NAME, default_box_name=BOX_NAME,
                 prog="pnp_lunchbox-collision",
                 description="PnP 运行碰撞离线裁判")


__all__ = [
    "BASE_TILT_TOL_DEG",
    "BOX_NAME",
    "BOX_WALL_THICKNESS_M",
    "GRIPPER_HALF_EXTENTS_M",
    "GRIPPER_LOCAL_OFFSET_M",
    "OBJECT_NAME",
    "Obb",
    "obb_from_aabb",
    "obb_from_pose",
    "obb_intersects",
    "obb_sweep_intersects",
    "open_top_box_walls",
    "PRE_GRASP_EXEMPT_FRAMES",
    "SAME_BODY_POSE_ATOL",
    "STAGE1_BOX_DISP_TOL_M",
    "STAGE1_OBJECT_DISP_TOL_M",
    "STAGE1_OBJECT_DISP_WARN_M",
    "STAGE2_BOX_DISP_TOL_M",
    "_add_assess_arguments",
    "_assess_from_args",
    "_base_tilt_series_deg",
    "_first_displacement_step",
    "_first_tilt_step",
    "_geometry_assess",
    "_load_record",
    "_max_displacement",
    "_phase_indices",
    "_phase_report",
    "_read_npz",
    "_resolve_active_gripper_parts",
    "_resolve_same_body",
    "assess_run_collisions",
    "assess_with_overrides",
    "evaluate_two_stage_contact_semantics",
    "main",
    "sample_pnp_contacts",
    "write_json",
]


if __name__ == "__main__":
    raise SystemExit(main())
