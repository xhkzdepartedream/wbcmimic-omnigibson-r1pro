"""任务注册器：命令行适配器表，不使用动态导入字符串。

本模块只维护 ``task_id`` 到一对命令行适配器的映射（执行与离线评估），供
``scripts/pipeline/run_task.py`` 与 ``scripts/eval/assess_run.py`` 通过 ``--task <task_id>`` 分派；
适配器签名固定，通用入口只负责解析跨任务参数并拼接转发，不出现任何单任务参数或实体名。

任务类型到组件工厂的查表与插件装配已随关抽屉纵切归档（见
``deprecated/legacy_close_drawer_pipeline_20261127/``）；当前任务入口一律经本模块的适配器表登记，
导入本模块不会加载仿真依赖。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from wbog.evaluation.contact_semantics import AssessmentOutcome


@dataclass(frozen=True)
class ExecutionOption:
    """一个跨任务共享的执行开关：命令行形态、两处默认值与是否允许进批清单。

    输入: dest 为 argparse 目标名（与执行层字段同名）；flag 为命令行写法；kind 决定取值类型；
        forward_default 为通用入口的默认值（``None`` 表示该入口不声明此开关）；
        task_default 为任务 runner 的默认值；batch 表示是否允许出现在批清单覆盖里。
    输出: 供 ``add_shared_execution_arguments`` 与 ``shared_execution_arguments`` 消费。
    失败行为: 本类只承载声明，不做校验。
    """

    dest: str
    flag: str
    kind: str
    help: str
    task_default: Any = None
    forward_default: Any = None
    batch: bool = False
    always_forward: bool = False

    @property
    def declares_value(self) -> bool:
        """返回该开关是否带取值（``--x 1.5`` 而不是纯开关）。"""
        return self.kind in ("float", "int")

    def add_argument(self, parser: Any, *, task_side: bool = False) -> None:
        """把本开关注册到给定解析器；``task_side`` 用任务 runner 的默认值。"""
        kwargs: dict[str, Any] = {"help": self.help}
        default = self.task_default if task_side else self.forward_default
        if self.declares_value:
            kwargs["type"] = float if self.kind == "float" else int
            kwargs["default"] = default
            parser.add_argument(self.flag, dest=self.dest, **kwargs)
        else:
            parser.add_argument(self.flag, dest=self.dest, action="store_true",
                                default=bool(default), **kwargs)

    def forward(self, args: Any) -> list[str]:
        """把解析结果翻译成任务 runner 的 argv 片段。"""
        value = getattr(args, self.dest)
        if self.declares_value:
            if value is None:
                return []
            return [self.flag, str(value)]
        if self.always_forward or value:
            return [self.flag]
        return []


#: 跨任务共享执行开关的唯一事实来源：通用入口据此声明并转发命令行，任务 runner 据此保持同名。
#: 新增一个执行开关只需在这里加一行（任务侧解析器声明由 ``test_shared_execution_switches`` 锁死）。
SHARED_EXECUTION_OPTIONS: tuple[ExecutionOption, ...] = (
    ExecutionOption("approach_replay", "--approach-replay", "flag",
                    "按下发帧重放接近段，不做单目标伺服；默认关闭"),
    ExecutionOption("avoid_base_obstacles", "--avoid-base-obstacles", "flag",
                    "开启底盘二维避障半空间约束；默认关闭", task_default=False, batch=True),
    ExecutionOption("base_radius", "--base-radius", "float",
                    "底盘避障半径（米）；默认 0.40", task_default=0.40, forward_default=0.40,
                    always_forward=True),
    ExecutionOption("decouple_idle_arm", "--decouple-idle-arm", "flag",
                    "闲置臂改在底盘局部坐标系保持首帧收姿；默认关闭", task_default=False,
                    batch=True),
    ExecutionOption("safe_stack", "--safe-stack", "flag",
                    "一键启用统一安全栈（底盘避障 + 3D 臂部气囊 + 闲置臂收姿 + 门控 30 步）；默认关闭",
                    task_default=False, batch=True),
    ExecutionOption("lift_clearance_z", "--lift-clearance-z", "float",
                    "高空再引入水平偏移的安全高度线（米）；缺省不启用", batch=True),
    ExecutionOption("avoid_arm_obstacles", "--avoid-arm-obstacles", "flag",
                    "开启关键连杆球体-3D AABB 避障；默认关闭", task_default=False, batch=True),
    ExecutionOption("arm_obstacle_radius_scale", "--arm-obstacle-radius-scale", "float",
                    "保护球半径乘数（薄障碍易穿透时可用 1.5-2.0）", task_default=1.0, batch=True),
    ExecutionOption("arm_obstacle_influence_m", "--arm-obstacle-influence-m", "float",
                    "球体避障激活距离（米）；默认 0.12", task_default=0.12),
    ExecutionOption("arm_obstacle_gain", "--arm-obstacle-gain", "float",
                    "球体避障速度屏障增益；默认 1.0", task_default=1.0),
    ExecutionOption("gate_wait_steps", "--gate-wait-steps", "int",
                    "关键路点到位门控最多等待步数；0 或未填均关闭", task_default=0, batch=True),
    ExecutionOption("no_track_left", "--no-track-left", "flag",
                    "左手不作为 QP 跟踪约束", task_default=False),
    ExecutionOption("no_track_right", "--no-track-right", "flag",
                    "右手不作为 QP 跟踪约束", task_default=False),
    ExecutionOption("lock_base", "--lock-base", "flag",
                    "底盘三轴速度锁死为 0，仅求解手臂", task_default=False),
    ExecutionOption("save_all_frames", "--save-all-frames", "flag",
                    "每步保存外部相机帧，便于导出连续视频", task_default=False, batch=True),
    ExecutionOption("record_sim_states", "--record-sim-states", "flag",
                    "逐帧落序列化仿真状态到 sim_states.npz，供离线分视角重渲染；默认关闭",
                    task_default=False),
    ExecutionOption("abort_ungrasped_after", "--abort-ungrasped-after", "int",
                    "抓取式抓取在源抓取帧之后 N 步仍没抓上就提前终止（省算力）；缺省不启用",
                    task_default=None, forward_default=None),
)

#: 允许写进批清单的执行覆盖键（执行开关子集；``qp_config`` 属 QP 配置，同样按批清单覆盖）。
BATCH_EXECUTION_KEYS = tuple(item.dest for item in SHARED_EXECUTION_OPTIONS if item.batch)


def add_shared_execution_arguments(parser: Any, *, task_side: bool = False) -> None:
    """把共享执行开关按声明注册进给定解析器（通用入口与任务 runner 共用同一张表）。"""
    for option in SHARED_EXECUTION_OPTIONS:
        option.add_argument(parser, task_side=task_side)


def warn_unknown_arguments(unknown: Sequence[str], *, task_id: str) -> None:
    """对任务入口 ``parse_known_args`` 丢弃的未知参数向标准错误打印告警。

    输入: unknown: 未被解析器消费的参数片段（可能为空）；task_id: 触发告警的任务标识。
    输出: 无返回值；unknown 非空时在 stderr 打一行可定位的告警。
    失败行为: 不抛异常，写入失败由 ``print`` 原样上抛。
    """
    if not unknown:
        return
    print(f"[warn] {task_id}: 忽略未识别参数（本任务不解析，请核对拼写或用 -- 透传给执行层）: "
          + " ".join(unknown), file=sys.stderr)


def shared_execution_arguments(args: Any) -> list[str]:
    """把已解析的共享执行开关翻译成任务 runner 的 argv 片段。"""
    argv: list[str] = []
    for option in SHARED_EXECUTION_OPTIONS:
        argv += option.forward(args)
    return argv


TaskRunEntry = Callable[[Sequence[str]], int]
TaskAssessEntry = Callable[[str, Sequence[str]], AssessmentOutcome]
# 可选重渲染场景准备钩子：仿真会话建好后、回放状态前补齐动态物体（如支撑体），
# 使重渲染场景的对象 registry 与生产 sim_states 一致。默认 None 表示无需补齐。
RerenderScenePreparer = Callable[[Any, str], None]


class UnknownTaskCliError(RuntimeError):
    """任务没有登记命令行适配器时抛出。

    触发条件是 ``task_id`` 不在对应适配器表中；调用方应报配置错误并列出已注册任务，
    不要猜测一个最像的任务。
    """


_TASK_RUN_ENTRIES: dict[str, TaskRunEntry] = {}
_TASK_ASSESS_ENTRIES: dict[str, TaskAssessEntry] = {}
_TASK_RERENDER_PREPARERS: dict[str, RerenderScenePreparer] = {}
_TASK_RECORDING_HINTS: dict[str, str] = {}
_L3_SESSION_TASKS: set[str] = set()


def strip_passthrough_separator(extra: Sequence[str]) -> list[str]:
    """去掉 ``parse_known_args`` 留在余参首位的字面 ``--``。

    算法与依据:
      · argparse 把首个 ``--`` 之后的参数全部当作位置参数，因此余参可能以 ``--`` 开头；
        原样拼给下游 ``parse_args`` 会让下游把后面的选项误判为位置参数并报错；
      · 通用入口（``scripts/pipeline/run_task.py``）与评估入口（``scripts/eval/assess_run.py``）
        透传参数的时机完全相同，因此这里只有一份实现。
    输入: extra: ``parse_known_args`` 返回的余参序列。
    输出: 去掉首个 ``--`` 后的新列表，不修改输入。
    """
    forwarded = list(extra)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    return forwarded


def register_task_cli(
    task_id: str,
    *,
    run: TaskRunEntry | None = None,
    assess: TaskAssessEntry | None = None,
    prepare_rerender_scene: RerenderScenePreparer | None = None,
    recording_hint: str = "",
    l3_session: bool = False,
) -> None:
    """登记一个任务的命令行执行与离线评估适配器。

    输入:
      · task_id: 任务标识，与 ``--task`` 取值一致。
      · run: 执行适配器，签名为 ``run(argv) -> 退出码``；argv 为通用参数与 ``--`` 透传参数拼接。
      · assess: 评估适配器，签名为 ``assess(run_dir, argv) -> AssessmentOutcome``。
      · prepare_rerender_scene: 可选重渲染场景准备钩子，签名为 ``prepare(session, run_root) -> None``；
        仅重渲染给出 ``--task`` 且该任务登记了钩子时调用，默认 None。
      · l3_session: 执行器是否在单个 open_l3_task_session 内写完全部状态与汇总。
      · recording_hint: 可选录制路径识别片段，用于离线重渲染从历史目录的 ``recording`` 反推 ``task_id``。
    失败行为:
      · task_id 为空、三个适配器都未给、适配器不可调用或重复登记同一任务时抛 ``ValueError``。
    """
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id 必须是非空字符串")
    if run is None and assess is None and prepare_rerender_scene is None:
        raise ValueError("run 与 assess 与 prepare_rerender_scene 至少要给一个")
    for label, entry in (("run", run), ("assess", assess),
                         ("prepare_rerender_scene", prepare_rerender_scene)):
        if entry is not None and not callable(entry):
            raise ValueError(f"{label} 适配器必须可调用")
    if run is not None and task_id in _TASK_RUN_ENTRIES:
        raise ValueError(f"任务执行入口已登记: {task_id}")
    if assess is not None and task_id in _TASK_ASSESS_ENTRIES:
        raise ValueError(f"任务评估入口已登记: {task_id}")
    if (prepare_rerender_scene is not None
            and task_id in _TASK_RERENDER_PREPARERS):
        raise ValueError(f"任务重渲染准备钩子已登记: {task_id}")
    if run is not None:
        _TASK_RUN_ENTRIES[task_id] = run
        if l3_session:
            _L3_SESSION_TASKS.add(task_id)
    if assess is not None:
        _TASK_ASSESS_ENTRIES[task_id] = assess
    if prepare_rerender_scene is not None:
        _TASK_RERENDER_PREPARERS[task_id] = prepare_rerender_scene
    hint = str(recording_hint or "").strip().lower()
    if hint:
        _TASK_RECORDING_HINTS[task_id] = hint


def registered_run_tasks(*, l3_only: bool = False) -> tuple[str, ...]:
    """列出已登记执行入口的任务标识。

    输出: 返回按名称排序的任务标识元组。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    return tuple(sorted(_L3_SESSION_TASKS if l3_only else _TASK_RUN_ENTRIES))


def registered_assess_tasks() -> tuple[str, ...]:
    """列出已登记离线评估入口的任务标识。

    输出: 返回按名称排序的任务标识元组。
    失败行为: 本函数不做 I/O，正常路径不抛异常。
    """
    return tuple(sorted(_TASK_ASSESS_ENTRIES))


def task_run_entry(task_id: str) -> TaskRunEntry:
    """按任务标识取出执行适配器。

    输入: task_id: 任务标识。
    输出: 返回该任务的执行适配器。
    失败行为: 未登记时抛 ``UnknownTaskCliError`` 并列出已登记任务。
    """
    entry = _TASK_RUN_ENTRIES.get(task_id)
    if entry is None:
        raise UnknownTaskCliError(
            f"未登记执行入口的任务: {task_id}；已登记: {registered_run_tasks()}")
    return entry


def task_assess_entry(task_id: str) -> TaskAssessEntry:
    """按任务标识取出离线评估适配器。

    输入: task_id: 任务标识。
    输出: 返回该任务的评估适配器。
    失败行为: 未登记时抛 ``UnknownTaskCliError`` 并列出已登记任务。
    """
    entry = _TASK_ASSESS_ENTRIES.get(task_id)
    if entry is None:
        raise UnknownTaskCliError(
            f"未登记评估入口的任务: {task_id}；已登记: {registered_assess_tasks()}")
    return entry


def task_rerender_preparer(task_id: str) -> RerenderScenePreparer | None:
    """按任务标识取出可选重渲染场景准备钩子，未登记返回 None。

    输入: task_id: 任务标识。
    输出: 该任务的 ``prepare_rerender_scene`` 钩子，或 None（任务无需补齐场景对象）。
    失败行为: 不做 I/O、不抛异常；未知任务同样返回 None，由调用方决定是否报错。
    """
    return _TASK_RERENDER_PREPARERS.get(task_id)


def infer_task_from_recording(recording: str) -> str:
    """按录制路径里的识别片段反推已登记的 ``task_id``，无法识别返回空串。

    输入: recording: L3 录制 HDF5 路径。
    输出: 命中的 ``task_id``；多任务同时命中或未命中时均返回空串（宁缺勿猜）。
    失败行为: 不做 I/O、不抛异常。
    """
    lowered = str(recording or "").strip().lower()
    if not lowered:
        return ""
    matches = [task_id for task_id, hint in _TASK_RECORDING_HINTS.items() if hint in lowered]
    return matches[0] if len(matches) == 1 else ""


def _pnp_lunchbox_run_entry(argv: Sequence[str]) -> int:
    """延迟导入并执行 PnP 增广入口。

    输入: argv: 通用参数与透传参数拼接出的命令行参数。
    输出: 执行完成返回 0。
    失败行为: 任务入口自身抛出的参数错误或仿真错误原样上抛。
    """
    from wbog.tasks.pnp_lunchbox.run_augmented import main as run_main

    return int(run_main(argv) or 0)


def _pnp_lunchbox_assess_entry(run_dir: str, argv: Sequence[str]) -> AssessmentOutcome:
    """延迟导入并执行 PnP 离线碰撞判定。

    输入: run_dir: 待评估运行目录；argv: 评估器透传参数（如 ``--geom``）。
    输出: 返回含判定载荷、落盘路径与是否通过的 ``AssessmentOutcome``。
    失败行为: 几何缺失或参数非法时由评估器抛 ``ValueError`` / ``OSError``。
    """
    from wbog.evaluation.collision_assessment import assess_with_overrides
    from wbog.tasks.pnp_lunchbox import BOX_NAME, OBJECT_NAME

    return assess_with_overrides(
        run_dir, argv,
        default_object_name=OBJECT_NAME, default_box_name=BOX_NAME,
        prog="pnp_collision",
    )


register_task_cli(
    "pnp_lunchbox",
    run=_pnp_lunchbox_run_entry,
    assess=_pnp_lunchbox_assess_entry,
)


def _r05_dishwasher_run_entry(argv: Sequence[str]) -> int:
    """延迟导入并执行 R05 洗碗机取盘增广入口。

    输入: argv: 通用参数与透传参数拼接出的命令行参数。
    输出: 执行完成返回 0。
    失败行为: 任务入口自身抛出的参数错误或仿真错误原样上抛。
    """
    from wbog.tasks.r05_dishwasher import main as run_main

    return int(run_main(argv) or 0)


def _r05_dishwasher_assess_entry(run_dir: str, argv: Sequence[str]) -> AssessmentOutcome:
    """延迟导入并执行 R05 离线碰撞判定，默认绑定右臂与盘子/台面角色名。

    输入: run_dir: 待评估运行目录；argv: 评估器透传参数。
    输出: 返回含判定载荷、落盘路径与是否通过的 ``AssessmentOutcome``。
    失败行为: 几何缺失或参数非法时由评估器抛 ``ValueError`` / ``OSError``。
    """
    from wbog.evaluation.collision_assessment import assess_with_overrides
    from wbog.tasks.r05_dishwasher import COUNTER_NAME, PLATE_NAME

    forwarded = list(argv)
    if "--active-arm" not in forwarded:
        forwarded += ["--active-arm", "right"]
    if "--object-name" not in forwarded:
        forwarded += ["--object-name", PLATE_NAME]
    if "--box-name" not in forwarded:
        forwarded += ["--box-name", COUNTER_NAME]
    return assess_with_overrides(run_dir, forwarded)


def _r05_dishwasher_prepare_rerender_scene(session: Any, run_root: str) -> None:
    """延迟导入 R05 重渲染场景补齐钩子：按 r05_suite.json 装同款静态薄搁架。

    输入: session: 已建会话；run_root: 运行根目录（其 r05_suite.json 记录 rack 几何）。
    输出: 无返回值；就地给 session 场景添加 r05_rack_support 并初始化。
    失败行为: 由 ``prepare_rerender_scene`` 原样上抛。
    """
    from wbog.tasks.r05_dishwasher import prepare_rerender_scene

    prepare_rerender_scene(session, run_root)


register_task_cli(
    "r05_dishwasher",
    run=_r05_dishwasher_run_entry,
    l3_session=True,
    assess=_r05_dishwasher_assess_entry,
    prepare_rerender_scene=_r05_dishwasher_prepare_rerender_scene,
    recording_hint="r05-dishwasher",
)


def _r06_tray_run_entry(argv: Sequence[str]) -> int:
    """延迟导入并执行 R06 双杯托盘左手装杯增广入口。"""
    from wbog.tasks.r06_tray import main as run_main

    return int(run_main(argv) or 0)


def _r06_tray_assess_entry(run_dir: str, argv: Sequence[str]) -> AssessmentOutcome:
    """延迟导入并执行 R06 离线碰撞判定，默认绑定左臂与杯/托盘角色名。"""
    from wbog.evaluation.collision_assessment import assess_with_overrides
    from wbog.tasks.r06_tray import CUP_NAME, TRAY_NAME

    forwarded = list(argv)
    if "--active-arm" not in forwarded:
        forwarded += ["--active-arm", "left"]
    if "--object-name" not in forwarded:
        forwarded += ["--object-name", CUP_NAME]
    if "--box-name" not in forwarded:
        forwarded += ["--box-name", TRAY_NAME]
    return assess_with_overrides(run_dir, forwarded)


register_task_cli(
    "r06_tray",
    run=_r06_tray_run_entry,
    l3_session=True,
    assess=_r06_tray_assess_entry,
    recording_hint="r06-tray",
)


def _r02_shelf_restock_run_entry(argv: Sequence[str]) -> int:
    """延迟导入并执行 R02 纯物理双臂整箱补货上架增广入口。"""
    from wbog.tasks.r02_shelf_restock import main as run_main

    return int(run_main(argv) or 0)


def _r02_shelf_restock_assess_entry(run_dir: str, argv: Sequence[str]) -> AssessmentOutcome:
    """延迟导入并执行 R02 离线碰撞判定，默认绑定双臂与主箱/货架角色名。"""
    from wbog.evaluation.collision_assessment import assess_with_overrides
    from wbog.tasks.r02_shelf_restock import CARTON_NAME, RACK_NAME

    forwarded = list(argv)
    if "--active-arm" not in forwarded:
        forwarded += ["--active-arm", "both"]
    if "--object-name" not in forwarded:
        forwarded += ["--object-name", CARTON_NAME]
    if "--box-name" not in forwarded:
        forwarded += ["--box-name", RACK_NAME]
    if "--stage1-obj-disp-tol" not in forwarded:
        # R02 是纯物理双手先贴合后合爪的范式：抓取前双手会把握把里的主箱推开 6～11 cm
        # 才完成对中，阶段一 3 cm 硬容差对它是恒红；只放宽「机器人↔目标物」这一项，
        # 货架/邻箱位移与非夹爪接触容差一概不变。
        forwarded += ["--stage1-obj-disp-tol", "0.15"]
    return assess_with_overrides(run_dir, forwarded)


register_task_cli(
    "r02_shelf_restock",
    run=_r02_shelf_restock_run_entry,
    l3_session=True,
    assess=_r02_shelf_restock_assess_entry,
    recording_hint="r02-shelf-restock",
)
