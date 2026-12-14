"""OmniGibson 环境装配与会话生命周期的唯一入口。

本模块把「按配置建环境、推进物理步、刷新渲染、安全关停」与两条活数据源
（BEHAVIOR 示范 HDF5 装配、L3 遥操作录制内嵌场景装配）收口在一处，供任务执行层直接调用；
后者另经 ``open_l3_task_session`` 上下文管理器交付，任务层不再自己拼装配顺序与关停。
相机规格与视角数学在同级 ``camera_specs.py``。

设计口径:
  · 导入不碰仿真：``omnigibson`` 与 BEHAVIOR-1K 官方 learning 脚本一律在函数内惰性导入，
    离线单测可直接导入本模块。
  · 不含单任务实体名、不读任务 YAML、不写死平台安装路径；平台根优先取 ``BEHAVIOR_1K_ROOT``
    环境变量，未设置时从已安装的 ``omnigibson`` 包位置反推，均失败才报错。
  · 关闭仿真一律走 ``safe_simulation_shutdown``，避免 OmniGibson 关停的零退出码掩盖异常。
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import h5py

from wbog.core.observability.phase_profile import phase
from wbog.runtime.sim.camera_specs import _resolve_mount_prim_path

BEHAVIOR_LEARNING_RELATIVE = os.path.join("OmniGibson", "scripts", "learning")
"""BEHAVIOR-1K 官方 learning 脚本相对 ``behavior_root`` 的路径；``replay_obs`` 在其中的目录。"""


def _learning_dir_of(root: str) -> str:
    """拼接某个 BEHAVIOR-1K 安装根下的官方 learning 脚本目录。"""
    return os.path.join(os.path.abspath(root), BEHAVIOR_LEARNING_RELATIVE)


def _replay_obs_root_from_env() -> str | None:
    """按 ``BEHAVIOR_1K_ROOT`` 环境变量解析 learning 目录。

    输出: 环境变量已设置且其下 ``replay_obs.py`` 存在时返回目录绝对路径，否则 None。
    """
    root = os.environ.get("BEHAVIOR_1K_ROOT")
    if not root:
        return None
    candidate = _learning_dir_of(root)
    return candidate if _has_replay_obs(candidate) else None


def _replay_obs_root_from_installed_package() -> str | None:
    """从已安装的 ``omnigibson`` 包位置反推官方 learning 目录。

    过程: 只用 ``importlib.util.find_spec`` 定位包目录，不导入引擎；取包目录的上级
        作为 BEHAVIOR-1K 根（``<root>/OmniGibson/omnigibson`` → ``<root>``），
        再拼 ``OmniGibson/scripts/learning`` 并校验 ``replay_obs.py``。
    输出: 命中时返回目录绝对路径；未安装或结构不符时返回 None。
    """
    try:
        spec = importlib.util.find_spec("omnigibson")
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    locations = list(spec.submodule_search_locations or [])
    package_dir = locations[0] if locations else spec.origin
    if not package_dir:
        return None
    root = os.path.dirname(os.path.abspath(os.path.dirname(package_dir)))
    candidate = _learning_dir_of(root)
    return candidate if _has_replay_obs(candidate) else None


def _has_replay_obs(directory: str) -> bool:
    """判断给定目录是否含官方 ``replay_obs.py``。"""
    return os.path.isfile(os.path.join(directory, "replay_obs.py"))


def behavior_learning_root() -> str | None:
    """返回 BEHAVIOR-1K 官方 learning 脚本目录（内含 ``replay_obs.py``）。

    输入: 无。解析顺序为 ``BEHAVIOR_1K_ROOT`` 环境变量 → 已安装 ``omnigibson`` 包位置。
    过程: 每个候选根取 ``<root>/OmniGibson/scripts/learning`` 并要求其中存在 ``replay_obs.py``；
        环境变量显式设置时以它为准，不存在的候选继续向下探测。
    输出: 命中目录的绝对路径；全部候选不成立时返回 None。
    失败行为: 不抛异常，由 ``_load_replay_obs`` 汇总成可操作的错误。
    """
    detected = _replay_obs_root_from_env()
    if detected:
        return detected
    return _replay_obs_root_from_installed_package()


def _load_replay_obs():
    """导入 BEHAVIOR-1K 官方 ``replay_obs``（示范 HDF5 到场景装配的辅助函数集合）。

    输出: 返回已导入的模块对象。
    失败行为: 已安装但导入失败时原样抛出；缺失时先尝试把 ``behavior_learning_root()``
        并入 ``sys.path`` 再导入一次，仍缺失则抛 ``RuntimeError`` 并给出可操作提示。
    """
    try:
        import replay_obs  # noqa: PLC0415 - 官方脚本不在包搜索路径内，按需解析
        return replay_obs
    except ImportError:
        root = behavior_learning_root()
        if root and root not in sys.path:
            sys.path.insert(0, root)
            try:
                import replay_obs  # noqa: PLC0415 - 重试一次
                return replay_obs
            except ImportError:
                pass
        raise RuntimeError(
            "找不到 BEHAVIOR-1K 官方 ``replay_obs`` 模块：请安装 BEHAVIOR-1K/OmniGibson，"
            "或设置环境变量 BEHAVIOR_1K_ROOT 指向 BEHAVIOR-1K 安装根（其下应有 "
            f"{os.path.join(BEHAVIOR_LEARNING_RELATIVE, 'replay_obs.py')}）"
        ) from None

@dataclass
class SimulationSession:
    """一次 OmniGibson 会话持有的重量级句柄。

    ``og`` 是 omnigibson 模块，``env`` 是 ``og.Environment`` 实例，``robot`` 是环境中第一
    个机器人，``torch`` 是惰性导入的 torch 模块，``config`` 是创建环境时传入的配置。
    本类只是句柄容器，不在构造时创建任何资源，资源由 ``create_omnigibson_session`` 建立。
    """

    og: Any
    env: Any
    robot: Any
    torch: Any
    config: dict


def create_omnigibson_session(config: dict) -> SimulationSession:
    """按给定配置创建一个只含已声明机器人与环境的 OmniGibson 会话。

    输入: config: 直接传给 ``og.Environment`` 的完整环境配置字典。
    输出: 返回持有 og/env/robot/torch 的 ``SimulationSession``。
    失败行为: OmniGibson 导入失败或 ``Environment`` 构造失败时异常原样抛出，不吞掉错误。
    """
    import omnigibson as og
    from omnigibson.macros import gm

    gm.USE_GPU_DYNAMICS = False
    torch = __import__("torch")
    env = og.Environment(configs=config)
    robot = env.scene.robots[0]
    return SimulationSession(og=og, env=env, robot=robot, torch=torch, config=config)


def step_environment_action(session: SimulationSession, action: Any, n_steps: int = 1) -> tuple[bool, bool]:
    """把一个动作送入环境并推进若干个控制周期。

    输入:
      · session: 已创建的会话。
      · action: 形如机器人 action_dim 的一维数组或张量，按 float32 送入环境。
      · n_steps: 重复步数，必须为正整数。
    输出: 返回 ``(terminated, truncated)`` 两个布尔值；任一步为真即提前结束。
    失败行为: n_steps 小于 1、动作维度不符或环境.step 抛错时异常原样抛出。
    """
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    tensor = session.torch.tensor(
        __import__("numpy").asarray(action, dtype="float32") if not hasattr(action, "dtype") else action,
        dtype=session.torch.float32,
    )
    terminated = truncated = False
    for _ in range(n_steps):
        result = session.env.step(tensor)
        if len(result) >= 5:
            terminated = bool(__import__("numpy").asarray(result[2]).any())
            truncated = bool(__import__("numpy").asarray(result[3]).any())
        elif len(result) >= 4:
            terminated = bool(__import__("numpy").asarray(result[2]).any())
    return terminated, truncated


def flush_render_pipeline(og: Any, *, passes: int = 2) -> int:
    """恢复仿真状态后冲刷一次渲染管线，让摄像头不再拿到上一条轨迹的残帧。

    输入:
      · og: 已启动的 OmniGibson 模块（``og.sim`` 提供 ``render``）。
      · passes: 冲刷次数，0 或负数时不做任何事。
    输出: 实际调用 ``render`` 的次数；后端没有渲染接口时返回 0。
    失败行为: ``render`` 自身抛错时异常原样抛出，不静默跳过。
    """
    count = max(0, int(passes))
    if count == 0:
        return 0
    render = getattr(getattr(og, "sim", None), "render", None)
    if not callable(render):
        return 0
    for _ in range(count):
        render()
    return count


@dataclass(frozen=True)
class FastStatePlan:
    """单个活动对象在扁平状态向量里的精确切片下标。

    输入: name 为场景内对象名；pos/ori/joint_pos/joint_vel 为扁平向量内的下标元组。
    输出: 不可变计划，供 ``FlatStateFastInjector`` 逐帧按位取值。
    失败行为: 本类只做数据承载，不做校验。
    """

    name: str
    pos: tuple[int, ...]
    ori: tuple[int, ...]
    joint_pos: tuple[int, ...] = ()
    joint_vel: tuple[int, ...] = ()


@dataclass(frozen=True)
class FastStateLayout:
    """按状态向量长度缓存的注入布局。

    输入: width 为扁平状态长度；plans 为需要逐帧写入的活动对象计划。
    输出: 不可变布局；同一长度直接复用，长度变化（如吸附态切换）触发重建。
    失败行为: 本类只做数据承载，不做校验。
    """

    width: int
    plans: tuple[FastStatePlan, ...]


def _is_sub_registry(node: Any) -> bool:
    """判断注册表子项是嵌套注册表而不是实体：只有 ``Registry`` 暴露 ``objects`` 与 ``hash_key``。

    输入: node: 注册表内的一个子项。
    输出: True 表示应递归展开成更多叶子。
    失败行为: 本函数只读属性，不抛异常。
    """
    return hasattr(node, "objects") and hasattr(node, "hash_key")


class FlatStateFastInjector:
    """把扁平仿真状态直接写成位姿/关节，绕开全量 ``og.sim.load_state``。

    算法与依据:
      · 实测 ``og.sim.load_state`` 单帧约 81 ms，其中 ``registry.load_state`` 占 98%；
        离线纯重渲染只依赖活动对象（机器人 + 非 fixed 或含关节的物体）的位姿与关节。
      · 布局口径取自 OmniGibson 真源：``Scene.serialize`` 为 ``pos(3)+ori(4)+registry``，
        ``Registry.serialize`` 为 ``条目数(1)`` + 每项 ``hash_key(1)`` + 子状态，
        ``EntityPrim._dump_state`` 把位姿放在 ``root_link`` 子字典里（**不在对象顶层**）。
      · 注入动作与 ``EntityPrim._load_state`` 对齐：``root_link.set_position_orientation``
        + ``set_joint_positions`` + 关节速度清零 + ``wake``，随后 ``sync_physx_to_fabric``。
      · 绝不在外层再包 ``editing_usd()``：这些 setter 内部自己开，嵌套会断言失败。
    输入: og 为已启动的 OmniGibson 模块；scene 为 ``env.scene``；sync 控制是否推 Fabric。
    输出: ``inject`` 返回 True 表示本帧已按扁平状态写入；False 表示调用方必须回落全量加载。
    失败行为: 布局校验不通过或任一对象写入异常时返回 False 并记录 ``reason``，不抛异常。
    """

    def __init__(self, og: Any, scene: Any, *, sync: bool = True) -> None:
        self._og = og
        self._scene = scene
        self._sync = bool(sync)
        self._layout: FastStateLayout | None = None
        self._objects: dict[str, Any] = {}
        self.fast_injects = 0
        self.unchanged_objects = 0
        self.layout_builds = 0
        self.fallbacks = 0
        self.reason = ""
        self.reason_detail = ""

    # ---------------------------------------------------------------- 统计
    def stats(self) -> dict[str, Any]:
        """返回注入器运行计数，供 manifest 记录与验收比对。"""
        return {
            "fast_injects": self.fast_injects,
            "unchanged_objects": self.unchanged_objects,
            "layout_builds": self.layout_builds,
            "full_loads": self.layout_builds,
            "fallbacks": self.fallbacks,
            "reason": self.reason,
            "last_fallback_reason": self.reason,
            "reason_detail": self.reason_detail,
            "layout_width": None if self._layout is None else self._layout.width,
            "n_active_objects": None if self._layout is None else len(self._layout.plans),
        }

    # ---------------------------------------------------------------- 布局
    def _walk(self, node: Any, flat: Any, off: int, plans: list[FastStatePlan]) -> int:
        """递归走一遍注册表树，收集活动对象的切片下标并返回消耗的长度。

        算法与依据:
          · ``Registry.serialize`` 写的是 ``条目数(1)`` + 每个被 dump 到的条目
            ``hash_key(1) + 状态``，条目集合由 ``_dump_filter`` 决定，可能少于
            ``registry.objects``，所以只能按 ``hash_key`` 回查对象，不能按位置对齐；
          · 场景注册表本身的 ``system_registry`` / ``object_registry`` 也是注册表，
            用 ``objects`` + ``hash_key`` 两个属性把实体与子注册表分开。
        输入: node: 当前注册表；flat: 扁平状态；off: 当前位置；plans: 收集器。
        输出: 走完子项后的新偏移。
        失败行为: hash 回查不到对象或状态长度不足时抛 ``ValueError``。
        """
        import torch

        n_entries = int(flat[off])
        off += 1
        for _ in range(n_entries):
            hash_value = int(round(float(flat[off])))
            off += 1
            child = node(node.hash_key, hash_value)
            if child is None:
                raise ValueError(f"注册表 {getattr(node, 'name', '?')!r} 找不到 hash={hash_value}")
            if _is_sub_registry(child):
                off = self._walk(child, flat, off, plans)
                continue
            _state, used = child.deserialize(torch.as_tensor(flat[off:], dtype=torch.float32))
            used = int(used)
            n_joints = int(getattr(child, "n_joints", 0) or 0)
            is_static = bool(getattr(child, "fixed_base", False)) and n_joints == 0
            if not is_static:
                canary = torch.arange(1.0, float(used + 1), dtype=torch.float32)
                probe, _probe_used = child.deserialize(canary)
                root = probe.get("root_link", {}) if isinstance(probe, dict) else {}
                pos = root.get("pos") if isinstance(root, dict) else None
                ori = root.get("ori") if isinstance(root, dict) else None
                joint = probe.get("joint_pos") if isinstance(probe, dict) else None
                joint_vel = probe.get("joint_vel") if isinstance(probe, dict) else None
                if pos is None or ori is None:
                    raise ValueError(f"对象 {getattr(child, 'name', '?')!r} 缺少 root_link.pos/ori")
                def _idx(values: Any) -> tuple[int, ...]:
                    return tuple(int(x) - 1 + off for x in values.reshape(-1).tolist())
                plans.append(FastStatePlan(
                    name=str(getattr(child, "name", "")),
                    pos=_idx(pos),
                    ori=_idx(ori),
                    joint_pos=() if joint is None else _idx(joint),
                    joint_vel=() if joint_vel is None else _idx(joint_vel),
                ))
                self._objects[str(getattr(child, "name", ""))] = child
            off += used
        return off

    def _build_layout(self, flat: Any) -> FastStateLayout | None:
        """按给定扁平状态建一份布局；结构对不上时置 ``reason`` 并返回 None。"""
        width = int(len(flat))
        plans: list[FastStatePlan] = []
        self._objects = {}
        try:
            end = self._walk(self._scene._registry, flat, 7, plans)
        except Exception as exc:  # noqa: BLE001 - 布局不匹配一律回落，不中断导出
            self.reason = "width_mismatch" if width < 7 else "layout_mismatch"
            self.reason_detail = f"{type(exc).__name__}: {exc}"
            return None
        if end != width:
            self.reason = "width_mismatch"
            self.reason_detail = f"computed={end} width={width}"
            return None
        if not plans:
            self.reason = "empty_layout"
            self.reason_detail = "没有可写的活动对象"
            return None
        self.layout_builds += 1
        self.reason = ""
        self.reason_detail = ""
        return FastStateLayout(width=width, plans=tuple(plans))

    def layout_for(self, width: int, flat: Any = None) -> FastStateLayout | None:
        """取长度 ``width`` 的布局；已缓存则直接复用，否则用 ``flat`` 重建。"""
        if self._layout is not None and self._layout.width == int(width):
            return self._layout
        if flat is None:
            self.reason = "layout_missing_sample"
            self.reason_detail = f"width={int(width)}"
            return None
        self._layout = self._build_layout(flat)
        return self._layout

    # ---------------------------------------------------------------- 注入
    def inject(self, flat: Any, *, previous: Any = None) -> bool:
        """把一帧扁平状态写进场景，返回是否成功（False 时调用方须回落全量加载）。

        输入: flat: 一维 numpy/序列，长度为当帧 ``state_size``。
        仅连续回放或解码可传 previous（上一次成功直写的原始帧）；物理步进或全量恢复后不可传。
        输出: True 表示已写入位姿/关节并推过 Fabric；False 表示未写入。
        失败行为: 布局不符或写入异常时累加 ``fallbacks`` 并写 ``reason``，不抛异常。
        """
        array = flat
        layout = self.layout_for(int(len(array)), array)
        if layout is None:
            self.fallbacks += 1
            return False
        import torch

        self.reason = ""
        self.reason_detail = ""
        device = self._og.sim.device
        try:
            for plan in layout.plans:
                obj = self._objects.get(plan.name)
                if obj is None:
                    self.reason = "layout_mismatch"
                    self.reason_detail = f"对象 {plan.name!r} 不在场景内"
                    raise ValueError(self.reason_detail)
                if int(getattr(obj, "n_joints", 0) or 0) != len(plan.joint_pos):
                    self.reason = "layout_mismatch"
                    self.reason_detail = (f"{plan.name!r} 关节数 "
                                          f"{int(getattr(obj, 'n_joints', 0) or 0)} "
                                          f"与布局 {len(plan.joint_pos)} 不符")
                    raise ValueError(self.reason_detail)
                if previous is not None and len(previous) == layout.width:
                    fields = plan.pos + plan.ori + plan.joint_pos + plan.joint_vel
                    if all(array[i] == previous[i] for i in fields):
                        self.unchanged_objects += 1
                        continue
                obj.root_link.set_position_orientation(
                    position=torch.tensor([float(array[i]) for i in plan.pos],
                                          dtype=torch.float32, device=device),
                    orientation=torch.tensor([float(array[i]) for i in plan.ori],
                                             dtype=torch.float32, device=device))
                if plan.joint_pos:
                    positions = torch.tensor([float(array[i]) for i in plan.joint_pos],
                                             dtype=torch.float32, device=device)
                    obj.set_joint_positions(positions)
                    velocities = (
                        torch.tensor([float(array[i]) for i in plan.joint_vel],
                                     dtype=torch.float32, device=device)
                        if plan.joint_vel else torch.zeros_like(positions))
                    obj.set_joint_velocities(velocities)
                obj.wake()
        except Exception as exc:  # noqa: BLE001 - 单帧写入失败即整体回落
            if not self.reason:
                self.reason = "write_error"
                self.reason_detail = f"{type(exc).__name__}: {exc}"
            self.fallbacks += 1
            return False
        if self._sync:
            try:
                self._og.sim.sync_physx_to_fabric()
            except Exception as exc:  # noqa: BLE001 - 同步失败同样回落
                self.reason = "sync_error"
                self.reason_detail = f"{type(exc).__name__}: {exc}"
                self.fallbacks += 1
                return False
        self.fast_injects += 1
        return True


def _call_shutdown_without_zero_exit(og: Any) -> None:
    """异常退出时关闭仿真，并阻止 shutdown 把失败吞成零退出。

    算法与依据:
      · 远端 OmniGibson 无 Isaac app 时直接 ``exit(0)``；另有后端可能用
        ``os._exit(0)``。前者用 ``SystemExit`` 捕获，后者在调用期间临时替换
        ``os._exit``，把零码改写成 ``SystemExit(1)`` 后仍正常恢复原函数。
      · 仅用于异常分支；正常退出必须直接调用 ``og.shutdown()``，保留既有
        ``exit(0)`` 的零退出语义。
    输入: og: 提供 ``shutdown()`` 的对象。
    输出: shutdown 未触发零退出时返回。
    失败行为: shutdown 抛错时异常原样抛出；静默零退出改为 ``SystemExit(1)``。
    """
    original_os_exit = os._exit

    def guarded_os_exit(code: int) -> None:
        """拦截关闭期间的零码硬退出，非零码仍按原语义退出。"""
        if code in (None, 0):
            raise SystemExit(1)
        original_os_exit(code)

    os._exit = guarded_os_exit
    try:
        og.shutdown()
    except SystemExit as exc:
        if exc.code in (None, 0):
            raise SystemExit(1) from exc
        raise
    finally:
        os._exit = original_os_exit


@contextmanager
def safe_simulation_shutdown(og: Any) -> Iterator[None]:
    """把 ``og.shutdown()`` 包成异常安全的通用关闭上下文。

    算法与依据:
      · 正常退出调用 ``og.shutdown()``，保留后端原有的 ``exit(0)`` 正常收尾语义。
      · 异常退出不再调用 ``og.shutdown()``：实测远端 Isaac Sim Kit 在 ``og.shutdown()``
        内部经 C++ 层直接 ``_exit(0)``/``exit(0)``，会绕过 Python 对 ``os._exit`` 的替换，
        把未捕获异常与 0 帧失败静默吞成 ``RC=0`` 并绕过 ``wbog-guard`` 熔断器。
        改为刷出完整 traceback 到 stderr 后直接 ``os._exit(1)``，由操作系统内核立即回收
        显存与文件描述符，并保证进程一定以非零码退出。
    输入: og: omnigibson 模块或提供 ``shutdown()`` 的等价对象。
    输出: 上下文管理器；退出时按正常/异常路径分别处理。
    失败行为: 正常路径下保留后端零退出语义；异常路径下保证 traceback 已刷出且进程以
      非零码（1）退出，不被 C++ shutdown 劫持为 0。
    """
    import sys
    import traceback

    try:
        yield
    except BaseException:
        traceback.print_exception(*sys.exc_info(), file=sys.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    else:
        og.shutdown()


def close_simulation_session(session: SimulationSession) -> None:
    """关闭会话持有的 OmniGibson 仿真并释放后端资源。

    输入: session: 已创建的会话。
    失败行为: ``og.shutdown`` 抛错时异常原样抛出，不吞掉错误；
      正常 ``exit(0)`` 保留后端原有零退出语义。
    """
    session.og.shutdown()


SCENE_ATTR = "scene_file"
CONFIG_ATTR = "config"

# 整理内嵌 scene 前必须存在的顶层键。
_REQUIRED_SCENE_KEYS: tuple[str, ...] = ("metadata", "init_info", "objects_info", "state")


@dataclass(frozen=True)
class L3RecordingScene:
    """一段 L3 录制自带的环境声明与形状信息（只读快照）。

    属性:
      · recording_path: 录制 HDF5 绝对路径。
      · demo: 读取的演示组名（通常 ``demo_0``）。
      · frames / action_dim / state_dim: 动作与状态的逐帧形状。
      · state_size_values: 录制里出现过的全部 ``state_size`` 取值（升序去重）。
      · scene_model: 内嵌 scene 声明的场景模型名。
      · legacy_scene_file: 配置里记录的旧场景 JSON 绝对路径（仅诊断用，可能已不存在）。
      · robot_models: 配置声明的机器人 model 名元组。
      · scene_object_names / config_objects: 内嵌 scene 的物体名与配置自带物体名。
      · scene / config: 内嵌 scene 序列化字典与录制配置的深拷贝。
    """

    recording_path: str
    demo: str
    frames: int
    action_dim: int
    state_dim: int
    state_size_values: tuple[int, ...]
    scene_model: str
    legacy_scene_file: str | None
    robot_models: tuple[str, ...]
    scene_object_names: tuple[str, ...]
    config_objects: tuple[str, ...]
    scene: Mapping[str, Any]
    config: Mapping[str, Any]

    def summary(self) -> dict[str, Any]:
        """返回可 JSON 序列化的概要（不含 scene/config 全文）。

        输出: 含路径、形状、state_size 取值、场景模型与物体计数的字典。
        """
        return {
            "recording_path": self.recording_path,
            "demo": self.demo,
            "frames": self.frames,
            "action_dim": self.action_dim,
            "state_dim": self.state_dim,
            "state_size_values": list(self.state_size_values),
            "scene_model": self.scene_model,
            "legacy_scene_file": self.legacy_scene_file,
            "robot_models": list(self.robot_models),
            "scene_objects": len(self.scene_object_names),
            "config_objects": list(self.config_objects),
        }


def read_l3_recording_scene(recording_path: str, demo: str = "demo_0") -> L3RecordingScene:
    """从录制 HDF5 读出内嵌 scene 声明、录制配置与逐帧形状。

    算法与依据:
      · ``attrs["scene_file"]`` 是 InteractiveTraversableScene 的序列化字典，含 ``init_info``/``objects_info``/``state``；
      · ``attrs["config"]`` 是录制时的 env 配置，其中 ``scene.scene_file`` 往往指向录制机的旧绝对路径，不可直接复用。
    输入: recording_path: 录制 HDF5 路径；demo: 演示组名。
    输出: ``L3RecordingScene``，其中 ``scene``/``config`` 为深拷贝，后续改写不会污染原对象。
    失败行为: 文件或属性缺失、scene 属性不是映射、动作/状态不是二维数组时抛 ``ValueError``。
    """
    import h5py

    with h5py.File(recording_path, "r") as handle:
        # 录制结构为根组 ``data``：属性在 ``data.attrs``，演示组为 ``data/<demo>``。
        data_group = handle["data"] if "data" in handle else handle
        if demo not in data_group:
            raise ValueError(f"录制中缺少演示组 {demo!r}：{recording_path}")
        group = data_group[demo]
        for name in ("action", "state"):
            if name not in group:
                raise ValueError(f"演示组 {demo!r} 缺少数据集 {name!r}")
        action = group["action"]
        state = group["state"]
        if action.ndim != 2 or state.ndim != 2:
            raise ValueError(f"action/state 需为二维数组，收到 {action.shape} / {state.shape}")
        if SCENE_ATTR not in data_group.attrs:
            raise ValueError(f"录制缺少 attrs[{SCENE_ATTR!r}]，无法重建场景")
        if CONFIG_ATTR not in data_group.attrs:
            raise ValueError(f"录制缺少 attrs[{CONFIG_ATTR!r}]")
        scene = data_group.attrs[SCENE_ATTR]
        config = data_group.attrs[CONFIG_ATTR]
        state_size = (list(group["state_size"][:]) if "state_size" in group
                      else [int(state.shape[1])] * int(state.shape[0]))
        frames, action_dim, state_dim = int(action.shape[0]), int(action.shape[1]), int(state.shape[1])

    if isinstance(scene, (str, bytes)):
        scene = json.loads(scene)
    if isinstance(config, (str, bytes)):
        config = json.loads(config)
    if not isinstance(scene, Mapping) or not isinstance(config, Mapping):
        raise ValueError("内嵌 scene 与 config 必须是映射（序列化字典或其 JSON 文本）")
    init_info = scene.get("init_info", {})
    args = init_info.get("args", {}) if isinstance(init_info, Mapping) else {}
    objects_info = scene.get("objects_info", {})
    object_inits = objects_info.get("init_info", {}) if isinstance(objects_info, Mapping) else {}
    scene_cfg = config.get("scene", {}) if isinstance(config.get("scene"), Mapping) else {}
    robots = config.get("robots") or []
    robot_models = tuple(str(item.get("model") or item.get("type") or "")
                         for item in robots if isinstance(item, Mapping))
    raw_objects = config.get("objects") or {}
    if isinstance(raw_objects, Mapping):  # 真实录制里是 {物体名: 参数} 映射
        config_objects = tuple(sorted(str(name) for name in raw_objects))
    else:  # 某些导出写成 [{name, type, ...}, ...]
        config_objects = tuple(str(item.get("name", "")) for item in raw_objects
                               if isinstance(item, Mapping))
        config_objects = tuple(name for name in config_objects if name)
    legacy = scene_cfg.get("scene_file")
    return L3RecordingScene(
        recording_path=recording_path,
        demo=demo,
        frames=frames,
        action_dim=action_dim,
        state_dim=state_dim,
        state_size_values=tuple(sorted({int(value) for value in state_size})),
        scene_model=str(args.get("scene_model") or scene_cfg.get("scene_model") or ""),
        legacy_scene_file=(str(legacy) if isinstance(legacy, str) else None),
        robot_models=tuple(name for name in robot_models if name),
        scene_object_names=tuple(sorted(object_inits)) if isinstance(object_inits, Mapping) else (),
        config_objects=config_objects,
        scene=copy.deepcopy(scene),
        config=copy.deepcopy(config),
    )


_ROBOT_CLASS_MODULE_PREFIX = "omnigibson.robots"
_ROBOT_CLASS_NAME = "Robot"
DATASET_OBJECT_CLASS_MODULE = "omnigibson.objects.dataset_object"
DATASET_OBJECT_CLASS_NAME = "DatasetObject"
INTERACTIVE_SCENE_CLASS_MODULE = "omnigibson.scenes.interactive_traversable_scene"
INTERACTIVE_SCENE_CLASS_NAME = "InteractiveTraversableScene"
FLAT_FLOOR_SCENE_CLASS_NAME = "FlatFloorTraversableScene"


def _module_importable(module: str) -> bool:
    """判断模块是否能在当前解释器里被导入（不真的执行导入）。

    输入: module: 形如 ``mmb_sim.scenes.dishwasher`` 的点分模块名。
    输出: 可导入为 True；父包缺失或名字非法为 False。
    失败行为: 不抛异常，导入探测本身的异常一律视为不可导入。
    """
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def missing_scene_class(scene: Mapping[str, Any]) -> str | None:
    """检查内嵌 scene 的场景类模块在本机是否缺失。

    输入: 内嵌 scene 序列化字典。
    输出: ``init_info.class_module`` 不可导入时返回该模块名，否则返回 None。
    失败行为: 不抛异常；缺 ``init_info`` 时返回 None。
    """
    init_info = scene.get("init_info") or {}
    if not isinstance(init_info, Mapping):
        return None
    module = str(init_info.get("class_module") or "")
    if module and not _module_importable(module):
        return module
    return None


def needs_flat_ground_plane(recording: L3RecordingScene) -> bool:
    """判断录制原场景是否依赖平地碰撞面（如 ``FlatFloorTraversableScene``）。

    输入: ``L3RecordingScene`` 快照。
    输出: 录制配置或内嵌 ``init_info`` 声明为 ``FlatFloorTraversableScene`` 时返回 True。
    失败行为: 纯字段检查，不抛异常。
    """
    raw_cfg = getattr(recording, "config", None)
    scene_cfg = raw_cfg.get("scene") if isinstance(raw_cfg, Mapping) else {}
    scene_type = str((scene_cfg or {}).get("type") or "")
    raw_scene = getattr(recording, "scene", None)
    init_info = raw_scene.get("init_info") if isinstance(raw_scene, Mapping) else {}
    class_name = str((init_info or {}).get("class_name") or "")
    return FLAT_FLOOR_SCENE_CLASS_NAME in (scene_type, class_name)


def ensure_invisible_ground_plane(og: Any) -> dict[str, Any]:
    """为缺失实体碰撞地板的场景补充不可见零高度平地碰撞（不改变 ``dump_state`` 维度）。

    算法与依据:
      · ``InteractiveTraversableScene`` 初始化阶段断言 ``not og.sim.floor_plane``，
        因此只能在会话创建后再在 ``stop → add_ground_plane(floor_plane_visible=False) → play``
        中挂接不可见 USD GroundPlane；该平地不进 ``object_registry``，序列化状态维度零变化。
    输入: og: 已初始化的 OmniGibson 模块。
    输出: 含 ``added``/``already_present``/``floor_plane_exists`` 的摘要字典。
    失败行为: ``og.sim`` 缺少 ``add_ground_plane`` 或调用失败时恢复播放态并原样抛出。
    """
    sim = og.sim
    if getattr(sim, "floor_plane", None) is not None:
        return {"added": False, "already_present": True, "floor_plane_exists": True}
    add_fn = getattr(sim, "add_ground_plane", None)
    if not callable(add_fn):
        raise RuntimeError("当前 OmniGibson 仿真对象缺少 add_ground_plane 接口，无法补建平地碰撞")
    was_playing = bool(getattr(sim, "is_playing", lambda: False)())
    try:
        if was_playing:
            sim.stop()
        add_fn(floor_plane_visible=False)
    finally:
        if was_playing and not sim.is_playing():
            sim.play()
    return {
        "added": True,
        "already_present": False,
        "floor_plane_exists": getattr(sim, "floor_plane", None) is not None,
    }


def missing_object_classes(scene: Mapping[str, Any]) -> dict[str, str]:
    """列出内嵌 scene 里 class_module 在本机无法导入的物体。

    输入: 内嵌 scene 序列化字典。
    输出: ``{物体名: class_module}``，按物体名校验；全部可导入时为空字典。
    失败行为: 不抛异常；缺 ``objects_info`` 时返回空字典。
    """
    entries = (scene.get("objects_info") or {}).get("init_info") or {}
    missing: dict[str, str] = {}
    for name, entry in entries.items():
        module = str(entry.get("class_module") or "")
        if module and not _module_importable(module):
            missing[name] = module
    return missing


def _is_robot_entry(entry: Mapping[str, Any]) -> bool:
    """判断序列化 scene 里的物体条目是不是机器人。

    输入: ``objects_info.init_info`` 的单条物体声明。
    输出: 是否属于机器人（``class_module`` 落在 ``omnigibson.robots`` 下，或 ``class_name`` 为 ``Robot``）。
    失败行为: 不抛异常；缺键按非机器人处理。
    """
    class_module = str(entry.get("class_module") or "")
    class_name = str(entry.get("class_name") or "")
    return class_module.startswith(_ROBOT_CLASS_MODULE_PREFIX) or class_name == _ROBOT_CLASS_NAME


def _sanitize_scene_file(
    scene: Mapping[str, Any],
    *,
    include_robots: bool,
    substitute_missing_classes: bool = False,
) -> dict[str, Any]:
    """把录制自带的序列化 scene 整理成可安全重建的版本。

    算法与依据:
      · 语义等价于 ``omnigibson.utils.data_utils.merge_scene_files(scene, scene)`` 的单场景版本：
        保留 ``metadata``/``objects_info``，清空 ``init_info.args`` 的房间过滤参数，``state.pos/ori`` 归零；
      · 不复用 ``merge_scene_files`` 是因为它对「两侧同一物体」调用
        ``sanity_check_object_compatibility``，强制要求 ``args`` 里含 ``category``/``model``/``in_rooms``，
        而真实录制中 ``task_plate``、``r1pro`` 等条目缺这些键，自合并必然 ``KeyError``；
      · 机器人条目按 ``class_module``/``class_name`` 识别，并把 ``class_name`` 归一成 ``Robot``（OG 的约定）。
      · ``substitute_missing_classes=True`` 时，把本机无法导入的 ``class_module`` 换成
        ``omnigibson.objects.dataset_object.DatasetObject``（资产同名同 hash 时关节结构不变），
        默认关闭，保持「照录制原样重建」的语义。
    输入: 内嵌 scene 序列化字典；``include_robots`` 是否保留机器人；
      ``substitute_missing_classes`` 是否替换本机缺失的物体类。
    输出: 新的场景字典（入参不被修改）。
    失败行为: 缺 ``objects_info.init_info`` 时抛 ``ValueError``。
    """
    clean = copy.deepcopy(dict(scene))
    init_info = dict(clean.get("init_info") or {})
    args = dict(init_info.get("args") or {})
    args["load_room_types"] = None
    args["load_room_instances"] = None
    args["include_robots"] = bool(include_robots)
    init_info["args"] = args
    scene_module = str(init_info.get("class_module") or "")
    if substitute_missing_classes and scene_module and not _module_importable(scene_module):
        init_info["class_module"] = INTERACTIVE_SCENE_CLASS_MODULE
        init_info["class_name"] = INTERACTIVE_SCENE_CLASS_NAME
    clean["init_info"] = init_info

    if substitute_missing_classes and not _module_importable(DATASET_OBJECT_CLASS_MODULE):
        raise ValueError(
            f"请求替换缺失的物体类，但回退目标 {DATASET_OBJECT_CLASS_MODULE} 在本机也不可导入"
        )
    objects_info = dict(clean.get("objects_info") or {})
    entries = dict(objects_info.get("init_info") or {})
    if not entries:
        raise ValueError("内嵌 scene 缺少 objects_info.init_info，无法重建环境")
    state = dict(clean.get("state") or {})
    registry = dict(state.get("registry") or {})
    object_registry = dict(registry.get("object_registry") or {})

    kept_entries: dict[str, Any] = {}
    kept_registry: dict[str, Any] = {}
    for name, entry in entries.items():
        is_robot = _is_robot_entry(entry)
        if is_robot and not include_robots:
            continue
        item = dict(entry)
        if is_robot:
            item["class_name"] = _ROBOT_CLASS_NAME
        elif substitute_missing_classes and not _module_importable(str(item.get("class_module") or "")):
            item["class_module"] = DATASET_OBJECT_CLASS_MODULE
            item["class_name"] = DATASET_OBJECT_CLASS_NAME
        kept_entries[name] = item
        if name in object_registry:
            kept_registry[name] = object_registry[name]

    clean["objects_info"] = {**objects_info, "init_info": kept_entries}
    clean["state"] = {
        "pos": [0.0, 0.0, 0.0],
        "ori": [0.0, 0.0, 0.0, 1.0],
        "registry": {
            "system_registry": dict(registry.get("system_registry") or {}),
            "object_registry": kept_registry,
        },
    }
    return clean


def _robot_observation_settings(
    robot_obs_modalities: Sequence[str] | None,
    robot_sensor_resolution: tuple[int, int] | None,
) -> tuple[list[str] | None, dict | None]:
    """把观测模态与传感器分辨率规整成可写入机器人配置的两项设置。

    输入:
      · robot_obs_modalities: 观测模态序列（如 ``["rgb", "seg_instance"]``），``None`` 表示不改原声明。
      · robot_sensor_resolution: ``(width, height)``，``None`` 表示不改原声明。
    输出: ``(modalities, sensor_config)``，未给定的那一项为 ``None``。
    失败行为: 分辨率含非整数时抛 ``ValueError``/``TypeError``。
    """
    modalities = [str(item) for item in robot_obs_modalities] if robot_obs_modalities else None
    sensor_config = None
    if robot_sensor_resolution:
        width, height = (int(value) for value in robot_sensor_resolution)
        sensor_config = {"VisionSensor": {"sensor_kwargs": {"image_width": width, "image_height": height}}}
    return modalities, sensor_config


def _apply_robot_observation_settings(
    targets: Iterable[dict],
    *,
    modalities: list[str] | None,
    sensor_config: dict | None,
) -> None:
    """把观测设置写进一组机器人配置字典，``None`` 项表示不碰该字段。"""
    for entry in targets:
        if modalities is not None:
            entry["obs_modalities"] = list(modalities)
        if sensor_config is not None:
            entry["sensor_config"] = dict(sensor_config)


def build_l3_environment_config(
    recording: L3RecordingScene,
    *,
    keep_scene_robots: bool = True,
    camera_specs: Sequence[Mapping[str, Any]] | None = None,
    object_names: Sequence[str] | None = None,
    substitute_missing_classes: bool = False,
    robot_obs_modalities: Sequence[str] | None = None,
    robot_sensor_resolution: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """把录制声明改写成可直接交给 ``og.Environment`` 的配置字典。

    算法与依据:
      · 内嵌 scene 经 ``_sanitize_scene_file`` 整理：保留全部物体，把 ``init_info.args`` 里的
        房间过滤参数清成 ``None``、``state.pos/ori`` 归零，机器人 ``class_name`` 归一成 ``Robot``；
      · ``keep_scene_robots=True`` 时把 scene 里的机器人一并载入（录制状态的维度按含机器人计），
        ``False`` 时改由 ``config["robots"]`` 创建机器人；
      · ``config["objects"]`` 置空，避免与内嵌 scene 已声明的同名物体重复创建；
      · 旧 ``scene.scene_file`` 绝对路径不再使用，只保留在 ``L3RecordingScene.legacy_scene_file`` 里供诊断。
    输入:
      · recording: ``read_l3_recording_scene`` 的结果。
      · keep_scene_robots: 是否使用内嵌 scene 自带的机器人。
      · camera_specs: 可选相机列表；``None`` 表示保持配置原样，空序列表示关闭相机
        （同时清空 ``env.external_sensors``）。
      · object_names: 可选，只保留这些物体名（用于轻量探针），``None`` 表示全部保留。
      · substitute_missing_classes: 是否把本机缺失的物体类换成 ``DatasetObject``（默认关）。
      · robot_obs_modalities: 要开启的机器人观测模态（如 ``["rgb", "seg_instance"]``）。
        ``None`` 表示不动原声明（零改旧行为）；非空时同步写进内嵌 scene 机器人条目的
        ``init_info[name]["args"]`` 与 ``config["robots"]``——两处都要写，因为机器人由
        scene_file 创建时 ``config["robots"]`` 不参与，而 ``obs_modalities`` 为空会让
        ``_load_sensors`` 一个相机都不建。
      · robot_sensor_resolution: 机器人相机 ``(width, height)``，``None`` 表示不动；
        给定则写 ``sensor_config["VisionSensor"]["sensor_kwargs"]``。
    输出: 新的环境配置字典（原 ``recording.config`` 不被修改），含 ``scene.scene_file`` 序列化字典。
    失败行为: 内嵌 scene 缺 ``metadata``/``init_info``/``objects_info``/``state`` 之一、
      物体筛选名不存在时抛 ``ValueError``。
    """
    missing_keys = [key for key in _REQUIRED_SCENE_KEYS if key not in recording.scene]
    if missing_keys:
        raise ValueError(f"内嵌 scene 缺少 {missing_keys}，无法重建环境")
    modalities, sensor_config = _robot_observation_settings(robot_obs_modalities, robot_sensor_resolution)
    merged = _sanitize_scene_file(
        recording.scene,
        include_robots=keep_scene_robots,
        substitute_missing_classes=substitute_missing_classes,
    )
    if object_names is not None:
        known = set(merged.get("objects_info", {}).get("init_info", {}))
        missing = sorted(set(object_names) - known)
        if missing:
            raise ValueError(f"内嵌 scene 中不存在这些物体：{missing}")
        merged["objects_info"]["init_info"] = {
            name: info for name, info in merged["objects_info"]["init_info"].items()
            if name in set(object_names)
        }
        registry = merged.get("state", {}).get("registry", {}).get("object_registry", {})
        if isinstance(registry, dict):
            merged["state"]["registry"]["object_registry"] = {
                name: info for name, info in registry.items() if name in set(object_names)
            }
    config = copy.deepcopy(dict(recording.config))
    scene_cfg = dict(config.get("scene") or {})
    if substitute_missing_classes and (
        missing_scene_class(recording.scene) is not None
        or str(scene_cfg.get("type") or "") == FLAT_FLOOR_SCENE_CLASS_NAME
    ):
        scene_cfg["type"] = INTERACTIVE_SCENE_CLASS_NAME
    scene_cfg["scene_file"] = merged
    scene_cfg["scene_model"] = recording.scene_model
    config["scene"] = scene_cfg
    config["objects"] = []
    if not keep_scene_robots:
        config["robots"] = [dict(item) for item in config.get("robots") or []]
    if modalities is not None or sensor_config is not None:
        robot_args = [info.setdefault("args", {})
                      for info in merged.get("objects_info", {}).get("init_info", {}).values()
                      if str((info or {}).get("class_name")) == "Robot"]
        _apply_robot_observation_settings(robot_args, modalities=modalities, sensor_config=sensor_config)
        _apply_robot_observation_settings(
            config.get("robots") or [], modalities=modalities, sensor_config=sensor_config)
    if camera_specs is not None:
        env_cfg = dict(config.get("env") or {})
        # 与 HDF5 装配分支同口径：项目 YAML 的相机写进 env.external_sensors，
        # 并解析 /base_link/ 挂载路径；空序列即「完全关相机」（RTX 传感器一个都不建）。
        cameras = [dict(spec) for spec in camera_specs]
        for spec in cameras:
            relative = str(spec.get("relative_prim_path") or "")
            if relative.startswith("/base_link/"):
                spec["relative_prim_path"] = _resolve_mount_prim_path(
                    config.get("robots") or [], "base_link", relative.split("/")[-1])
            if not spec.get("modalities"):
                spec["modalities"] = ["rgb"]
        env_cfg["external_sensors"] = cameras
        config["env"] = env_cfg
    return config


@dataclass(frozen=True)
class L3TaskSession:
    """一次 L3 回放任务会话：仿真句柄 + 录制场景声明与替身清单。

    属性:
      · simulation: ``create_omnigibson_session`` 建出的句柄容器（og/env/robot/torch）。
      · runtime: 已按会话句柄装配好的 ``R1ProRobotRuntime``，与句柄同生命周期。
      · recording_scene: 该会话读出的录制场景声明（只读快照）。
      · missing_classes: 录制里本机缺失、已按替身替换的类名映射。
      · config: 实际传给 ``og.Environment`` 的配置字典。
    """

    simulation: "SimulationSession"
    runtime: Any
    recording_scene: L3RecordingScene
    missing_classes: dict[str, str]
    config: dict[str, Any]

    @property
    def og(self) -> Any:
        """OmniGibson 模块句柄。"""
        return self.simulation.og

    @property
    def env(self) -> Any:
        """``og.Environment`` 实例。"""
        return self.simulation.env

    @property
    def robot(self) -> Any:
        """环境里的第一个机器人。"""
        return self.simulation.robot

    @property
    def torch(self) -> Any:
        """会话创建的 torch 模块。"""
        return self.simulation.torch


# 由入口在本次任务范围内绑定，避免运行时反向依赖脚本或持有跨批次会话。
L3_REVIEW: ContextVar[tuple[dict[str, Any], Callable[[SimulationSession], int]] | None] = (
    ContextVar("l3_review", default=None)
)


@contextmanager
def open_l3_task_session(
    recording: str,
    *,
    camera_specs: Sequence[Mapping[str, Any]] = (),
    substitute_missing_classes: bool | None = None,
    demo: str = "demo_0",
) -> Iterator[L3TaskSession]:
    """建好 L3 回放会话（录制场景 → 环境配置 → 仿真 → 机器人运行时）并保证安全关停。

    算法与依据:
      · ``read_l3_recording_scene`` 读内嵌场景声明与逐帧形状；``missing_object_classes`` 找出本机
        没有的物体类（采集端自定义类），不替换成替身的话 ``og.Environment`` 建场景会直接失败；
      · 装配顺序固定为「读录制 → 找缺失 → 改配置 → 建会话 → 装配运行时」，与历史实现逐字一致；
      · 会话创建包在 ``safe_simulation_shutdown`` 内，正常与异常退出都不掩 traceback；
        上下文退出时才关停，所以调用方可以在 ``with`` 块里反复 ``sim.load_state``。
    输入:
      · recording: L3 录制 HDF5 路径；demo: 读取的演示组名。
      · camera_specs: 执行时的外部相机；L3_REVIEW 只允许在此为空时预挂独立审阅相机。
      · substitute_missing_classes: 缺失类是否换替身；``None`` 表示有缺失就换（历史口径）。
    输出: 产出 ``L3TaskSession`` 的上下文管理器。
    失败行为: 录制不可读、替身无法替换或环境创建失败时异常原样抛出，且仍走安全关停。
    """
    review = L3_REVIEW.get()
    if review and camera_specs:
        raise ValueError("同会话出片不能同时启用执行相机")
    fast = not camera_specs and (review is not None or os.environ.get("WBOG_FAST_L3") == "1")
    if review:
        # 只供末尾回放使用，不让 env.step 每步为该相机取观测。
        camera_specs = [dict(review[0], include_in_obs=False)]
    if fast:
        os.environ.setdefault("OMNIGIBSON_HEADLESS", "1")
    import omnigibson as og

    if fast:
        from omnigibson.macros import gm

        gm.RENDER_VIEWER_CAMERA = False

    from wbog.runtime.sim.r1pro_robot_runtime import R1ProRobotRuntime

    recording_scene = read_l3_recording_scene(recording, demo=demo)
    missing = dict(missing_object_classes(recording_scene.scene))
    missing_scene = missing_scene_class(recording_scene.scene)
    if missing_scene is not None:
        missing["__scene__"] = missing_scene
    flat_ground = needs_flat_ground_plane(recording_scene)
    substitute = (
        bool(missing) or flat_ground
        if substitute_missing_classes is None
        else bool(substitute_missing_classes)
    )
    config = build_l3_environment_config(
        recording_scene,
        keep_scene_robots=True,
        camera_specs=list(camera_specs),
        substitute_missing_classes=substitute,
    )
    with safe_simulation_shutdown(og):
        simulation = create_omnigibson_session(config)
        if flat_ground and substitute:
            ensure_invisible_ground_plane(simulation.og)
        # 随车相机挂到错误 prim（如缺 controllable__ 前缀）会停在世界原点拍空墙；
        # 会话建好后、load_state 之前即时校验挂载距离，装配错立即抛错而非产出废片。
        assert_cameras_mounted_near_robot(simulation.env, simulation.robot)
        runtime = R1ProRobotRuntime(
            simulation.og, simulation.env, simulation.robot, simulation.torch)
        # 录制可自带机载传感器，不能仅凭外置相机为空就停止刷新。
        skip_render = fast and not getattr(simulation.robot, "sensors", None)
        with og.sim.render_on_step(False) if skip_render else nullcontext():
            yield L3TaskSession(
                simulation=simulation,
                runtime=runtime,
                recording_scene=recording_scene,
                missing_classes=missing,
                config=config,
            )
        # 物理作用域正常退出后才回放；由本层统一关停，不能在回调里退出 Kit。
        if review and review[1](simulation) != 0:
            raise RuntimeError("审阅视频未完整导出，请查看 export_manifest.json")


@dataclass(frozen=True)
class EnvironmentSpec:
    """建环境所需的配置与派生标识。

    字段:
      · config: 已改写好、可直接传给 ``Environment(configs=...)`` 的字典。
      · task_id: 由 HDF5 demo id 反推的任务标识。
      · task_name: 任务名。
      · recorded_scene: HDF5 里记录的原始场景字典，供 schema 对齐使用。
    """

    config: dict
    task_id: str
    task_name: str
    recorded_scene: dict


def build_behavior_environment_config(
    hdf5_path: str,
    review_camera: dict | None = None,
    camera_specs: list[dict] | None = None,
    *,
    robot_obs_modalities: Sequence[str] | None = None,
    robot_sensor_resolution: tuple[int, int] | None = None,
):
    """按 HDF5 自带 config 与官方 schema 装配好建环境配置（不创建仿真）。

    输入:
      · hdf5_path: BEHAVIOR 示范 HDF5，含 ``data`` 的 config 与 scene_file 属性。
      · review_camera: 旧式单个/多个相机配置，``camera_specs`` 为 None 时生效。
      · camera_specs: 项目 YAML 解析出的相机列表；``[]`` 表示纯物理零渲染。
      · robot_obs_modalities: 机器人观测模态，``None`` 保持官方声明的空列表。
      · robot_sensor_resolution: 机器人相机 ``(width, height)``，``None`` 保持空 ``sensor_config``。
    输出:
      · ``EnvironmentSpec``，含 config 字典、任务标识、任务名与录制场景字典。
    失败行为:
      · HDF5 缺字段或场景合并失败时向上抛出。
    说明:
      · 拆出本函数是为了让配置装配可离线单测，也便于分段实测冷启动耗时。
    """
    replay_obs = _load_replay_obs()
    with phase("env.hdf5_config"):
        with h5py.File(hdf5_path, "r") as f:
            config = json.loads(f["data"].attrs["config"])
            recorded_scene = json.loads(f["data"].attrs["scene_file"])
    demo_id = int(os.path.basename(hdf5_path).split("_")[-1].split(".")[0])
    task_id = replay_obs._infer_task_id_from_demo_id(demo_id)
    task_name = replay_obs._get_task_name_from_task_id(task_id)
    scene_model = replay_obs._load_challenge_available_tasks()[task_name][0]["scene_model"]
    full_scene = replay_obs._find_full_scene_file(task_name, scene_model)
    rooms = replay_obs._load_room_instances(task_name)

    from omnigibson.utils.data_utils import merge_scene_files
    from omnigibson.envs.data_wrapper import _add_recorded_non_kin_states_to_scene_file

    with phase("env.scene_merge"):
        merged = merge_scene_files(
            scene_a=json.load(open(full_scene, encoding="utf-8")),
            scene_b=recorded_scene,
            keep_robot_from="b",
        )
        _add_recorded_non_kin_states_to_scene_file(scene_file=merged, recorded_scene_files=[recorded_scene])

    with phase("env.config_rewrite"):
        config = _rewrite_config_for_environment(
            config, merged=merged, rooms=rooms, review_camera=review_camera, camera_specs=camera_specs,
            robot_obs_modalities=robot_obs_modalities, robot_sensor_resolution=robot_sensor_resolution)
    return EnvironmentSpec(
        config=config, task_id=task_id, task_name=task_name, recorded_scene=recorded_scene)


def _rewrite_config_for_environment(
    config: dict,
    *,
    merged: dict,
    rooms: list,
    review_camera: dict | None,
    camera_specs: list[dict] | None,
    robot_obs_modalities: Sequence[str] | None = None,
    robot_sensor_resolution: tuple[int, int] | None = None,
) -> dict:
    """把官方 config 改写成本仓的纯物理/相机口径（原地修改后返回）。

    输入:
      · config: HDF5 自带 config 字典。
      · merged: 合并后的场景字典。
      · rooms: 需要加载的房间实例列表。
      · review_camera: 旧式相机配置。
      · camera_specs: 项目 YAML 相机列表；``[]`` 表示不挂任何相机。
      · robot_obs_modalities: 机器人观测模态；``None`` 保持官方声明的空列表。
      · robot_sensor_resolution: 机器人相机 ``(width, height)``；``None`` 保持空 ``sensor_config``。
    输出:
      · 同一个 config 字典（原地修改）。
    失败行为:
      · 相机挂载路径解析失败时向上抛出 ``ValueError``。
    """
    config["scene"]["scene_file"] = merged
    config["scene"]["load_room_types"] = None
    config["scene"]["load_room_instances"] = rooms
    config["objects"] = []
    config["env"]["flatten_obs_space"] = True
    config["task"]["include_obs"] = False
    if config["task"]["type"] == "BehaviorTask":
        config["task"]["online_object_sampling"] = False
        config["task"]["use_presampled_robot_pose"] = False
    for robot_cfg in config["robots"]:
        robot_cfg["obs_modalities"] = []
        robot_cfg["sensor_config"] = {}
    modalities, sensor_config = _robot_observation_settings(robot_obs_modalities, robot_sensor_resolution)
    _apply_robot_observation_settings(
        config["robots"], modalities=modalities, sensor_config=sensor_config)
    # 外部相机默认 modalities=[]，显式打开 rgb 以便导出关键帧。
    # camera_specs=[] 是纯物理零渲染模式，必须清空 HDF5 config 中的相机配置。
    if camera_specs == []:
        config["env"]["external_sensors"] = []
    for sensor_cfg in config["env"].get("external_sensors") or []:
        if not sensor_cfg.get("modalities"):
            sensor_cfg["modalities"] = ["rgb"]
    if camera_specs:
        # 项目 YAML 的相机优先；按 HDF5 实际机器人类型与名字改写挂载路径。
        cameras = [dict(spec) for spec in camera_specs]
        for spec in cameras:
            relative = spec.get("relative_prim_path", "")
            if relative.startswith("/base_link/"):
                spec["relative_prim_path"] = _resolve_mount_prim_path(
                    config.get("robots") or [], "base_link", relative.split("/")[-1])
        config["env"]["external_sensors"] = cameras
    elif review_camera is not None:
        cameras = review_camera if isinstance(review_camera, list) else [review_camera]
        config["env"]["external_sensors"] = cameras
    return config


def build_behavior_environment(
    hdf5_path: str,
    review_camera: dict | None = None,
    camera_specs: list[dict] | None = None,
    *,
    robot_obs_modalities: Sequence[str] | None = None,
    robot_sensor_resolution: tuple[int, int] | None = None,
):
    """按 HDF5 自带 config + 官方 schema 对齐建物理环境（控制器启用，30/120 Hz）。

    输入:
      · hdf5_path: BEHAVIOR 示范 HDF5，含 ``data`` 的 config 与 scene_file 属性。
      · review_camera: 旧式单个/多个相机配置，``camera_specs`` 为 None 时生效。
      · camera_specs: 项目 YAML 解析出的相机列表；``[]`` 表示纯物理零渲染。
      · robot_obs_modalities: 机器人观测模态，``None`` 保持官方声明的空列表。
      · robot_sensor_resolution: 机器人相机 ``(width, height)``，``None`` 保持空 ``sensor_config``。
    输出:
      · (env, task_id, task_name, recorded_scene)。
    失败行为:
      · HDF5 缺字段或场景合并失败时向上抛出；仿真内部异常原样透传。
    说明:
      · 分段计时由 ``WBOG_PHASE_PROFILE`` 开关控制，关闭时无额外开销。
    """
    from omnigibson.envs import Environment
    from omnigibson.envs.data_wrapper import _align_scene_object_states_with_recorded_schema

    built = build_behavior_environment_config(
        hdf5_path, review_camera=review_camera, camera_specs=camera_specs,
        robot_obs_modalities=robot_obs_modalities,
        robot_sensor_resolution=robot_sensor_resolution)
    with phase("env.environment_init"):
        env = Environment(configs=built.config)
    with phase("env.schema_align"):
        _align_scene_object_states_with_recorded_schema(
            scene=env.scene, recorded_scene_file=built.recorded_scene)
    return env, built.task_id, built.task_name, built.recorded_scene


def external_cameras(env):
    """返回全部可用外部相机（名称 -> 传感器），失败返回空字典。"""
    try:
        return {n: s for n, s in env._external_sensors[0].items() if s is not None}
    except Exception:  # noqa: BLE001 - 相机是可选诊断能力
        return {}


#: 随车相机与机器人基座的合理挂载距离上限（米）。R1Pro 机位相对 base_link 偏移约 2 m，
#: 挂到错误空 prim 时会停在世界原点、离机器人 6 m 以上；4 m 阈值可两者分开。
CAMERA_MOUNT_MAX_DISTANCE_M = 4.0


def camera_mount_distance(camera_world_pos, robot_world_pos) -> float:
    """纯函数：算相机到机器人基座的三维距离，供挂载防呆与离线单测共用。

    输入: camera_world_pos / robot_world_pos 为长度 3 的位置序列。
    输出: 欧氏距离（米）。
    失败行为: 位置非三维或含非有限数时抛 ``ValueError``。
    """
    import math

    import numpy as np

    camera = np.asarray(camera_world_pos, dtype=float).reshape(-1)
    robot = np.asarray(robot_world_pos, dtype=float).reshape(-1)
    if camera.shape != (3,) or robot.shape != (3,):
        raise ValueError("相机与机器人位置都必须是 3 维")
    if not (np.all(np.isfinite(camera)) and np.all(np.isfinite(robot))):
        raise ValueError("相机与机器人位置必须全部有限")
    return math.sqrt(float(np.sum((camera - robot) ** 2)))


def assert_cameras_mounted_near_robot(
    env, robot, *, max_distance_m: float = CAMERA_MOUNT_MAX_DISTANCE_M
) -> dict[str, float]:
    """运行时防呆：逐个外部相机核对与机器人的距离，挂偏时立即抛错。

    算法与依据:
      · 随车相机相对 base_link 偏移约 2 m；若挂载路径拼错（例如缺 ``controllable__`` 前缀），
        相机会停在世界原点，距机器人 6 m 以上，拍到的全是空墙；
      · 在会话刚建好、尚未 load_state 时检查一次即可拦下装配错误，不依赖渲染内容。
    输入: env/robot 为会话句柄；max_distance_m 为允许的最大挂载距离。
    输出: 相机名到实测距离的字典。
    失败行为: 任一相机距离超过阈值（或位姿读取失败）时抛 ``RuntimeError``，列出相机名与距离。
    """
    cameras = external_cameras(env)
    if not cameras:
        return {}
    robot_pos, _ = robot.get_position_orientation()
    distances: dict[str, float] = {}
    far: list[str] = []
    for name, sensor in cameras.items():
        try:
            cam_pos, _ = sensor.get_position_orientation()
            distance = camera_mount_distance(cam_pos, robot_pos)
        except Exception as exc:  # noqa: BLE001 - 读不到位姿同样视为挂载异常
            raise RuntimeError(f"相机 {name!r} 挂载校验失败：无法读取世界位姿：{exc}") from exc
        distances[str(name)] = distance
        if distance > float(max_distance_m):
            far.append(f"{name}={distance:.2f}m")
    if far:
        raise RuntimeError(
            "随车相机挂载距离超过 "
            f"{float(max_distance_m):.1f}m（疑似挂到空 prim / 世界原点）：{', '.join(far)}")
    return distances
