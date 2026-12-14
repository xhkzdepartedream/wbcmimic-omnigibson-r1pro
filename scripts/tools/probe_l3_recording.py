#!/usr/bin/env python3
"""L3 遥操作录制的单次实跑探针：环境装载、状态恢复、解码与障碍预览。

用途：对一段 L3 录制只跑一次 GPU 仿真，回答四个问题并落盘一个 JSON：内嵌场景能否直接建环境、
录制状态能否跳帧恢复、核心运动段的解码与真实时间轴、该初态下的平面/空间障碍预览；顺带给出
纯离线紧凑化统计，供后续截取窗口选参。脚本不写死任何任务实体名：场景、物体、机器人全部来自
录制自带的 ``attrs["scene_file"]`` 与 ``attrs["config"]``。

用法示例:
  python scripts/tools/probe_l3_recording.py --recording data/behavior/l3_recordings/x/recording.hdf5 --dry-run
  python scripts/tools/probe_l3_recording.py --recording ... --out out/probes/l3_probe.json \\
      --window 3800:7700 --restore-frames 3800,5800 --focus-objects a,b --camera none

``--dry-run`` 只读 HDF5 元信息并打印计划，不导入 omnigibson、不建仿真、不耗 GPU。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def _json_ready(value: Any) -> Any:
    """把 numpy/torch/容器递归转成可 JSON 序列化的原生对象。

    输入: value: 任意数值、张量、映射或序列。
    输出: 原生 ``dict``/``list``/``float``/``int``/``str``/``bool``/``None`` 结构。
    失败行为: 无法识别的对象退化为 ``repr`` 字符串，不抛错。
    """
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return _json_ready(tolist())
        except Exception:  # noqa: BLE001 - 张量转列表失败时退回 repr
            return repr(value)
    return repr(value)


def _parse_window(text: str, frames: int) -> tuple[int, int]:
    """解析 ``A:B`` 形式的闭区间窗口并裁剪到合法帧范围。

    输入: text: ``"start:end"`` 或 ``"start:"``/``":end"``；frames: 总帧数。
    输出: ``(start, end)`` 闭区间，满足 ``0 <= start <= end < frames``。
    失败行为: 格式非法或窗口为空时抛 ``ValueError``。
    """
    parts = str(text).split(":")
    if len(parts) != 2:
        raise ValueError(f"窗口需为 start:end，收到 {text!r}")
    start = int(parts[0]) if parts[0].strip() else 0
    end = int(parts[1]) if parts[1].strip() else frames - 1
    start, end = max(0, start), min(frames - 1, end)
    if start > end:
        raise ValueError(f"窗口为空：{text!r} → ({start}, {end})")
    return start, end


def _parse_frames(text: str | None, frames: int) -> list[int]:
    """解析逗号分隔的帧号列表，缺省取中段与末帧。

    输入: text: ``"3800,5800"`` 或 ``None``；frames: 总帧数。
    输出: 去重升序的合法帧号列表。
    失败行为: 帧号越界或非整数时抛 ``ValueError``。
    """
    if not text:
        candidates = [frames // 2, frames - 1]
    else:
        candidates = [int(item) for item in str(text).split(",") if item.strip()]
    out: list[int] = []
    for frame in candidates:
        if not 0 <= frame < frames:
            raise ValueError(f"恢复帧号越界：{frame} 不在 0..{frames - 1}")
        if frame not in out:
            out.append(frame)
    return sorted(out)


def _pose_summary(matrix: Any) -> dict[str, Any]:
    """把 4x4 位姿压成位置、四元数与偏航角。

    输入: matrix: 形状 ``(4, 4)`` 的齐次变换（numpy 或 torch）。
    输出: 含 ``translation``/``quaternion_xyzw``/``yaw_deg`` 的字典。
    失败行为: 形状非法时抛 ``ValueError``。
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    array = np.asarray(_json_ready(matrix) if not hasattr(matrix, "shape") else matrix, dtype=float)
    if array.shape != (4, 4):
        raise ValueError(f"位姿需为 4x4，收到 {array.shape}")
    quat = Rotation.from_matrix(array[:3, :3]).as_quat()
    return {
        "translation": array[:3, 3].tolist(),
        "quaternion_xyzw": quat.tolist(),
        "yaw_deg": math.degrees(math.atan2(array[1, 0], array[0, 0])),
    }


def _entity_pose(env: Any, name: str) -> dict[str, Any] | None:
    """读取场景中某个物体的世界位姿（不存在时返回 ``None``）。

    输入: env: 已创建的 ``og.Environment``；name: 物体名。
    输出: ``_pose_summary`` 结果附加 ``joints`` 关节位置字典；物体不存在时返回 ``None``。
    失败行为: 位姿读取异常原样抛出，不伪造单位阵。内含关节的容器同时兼容字典与列表两种形态。
    """
    import numpy as np

    try:
        obj = env.scene.object_registry("name", name)
    except Exception:  # noqa: BLE001 - 注册表查不到即视为不存在
        return None
    if obj is None:
        return None
    pos, quat = obj.get_position_orientation()
    pos = np.asarray(pos.tolist() if hasattr(pos, "tolist") else pos, dtype=float).reshape(-1)[:3]
    quat = np.asarray(quat.tolist() if hasattr(quat, "tolist") else quat, dtype=float).reshape(-1)[:4]
    matrix = np.eye(4)
    from scipy.spatial.transform import Rotation

    matrix[:3, :3] = Rotation.from_quat(quat).as_matrix()
    matrix[:3, 3] = pos
    out = _pose_summary(matrix)
    joints: dict[str, float] = {}
    raw_joints = getattr(obj, "joints", None) or ()
    if isinstance(raw_joints, Mapping):
        pairs = list(raw_joints.items())
    else:
        pairs = [(getattr(joint, "joint_name", f"joint_{index}"), joint)
                 for index, joint in enumerate(raw_joints)]
    for joint_name, joint in pairs:
        try:
            position = joint.get_state()[0]
            joints[str(joint_name)] = float(np.asarray(position).reshape(-1)[0])
        except Exception:  # noqa: BLE001 - 无状态的关节直接跳过
            continue
    out["joints"] = joints
    return out


def _aabb_bounds(obj: Any) -> tuple[Sequence[float], Sequence[float]]:
    """取出物体的 AABB 上下界，兼容 ``(low, high)`` 元组与 ``.low/.high`` 属性。

    输入: obj: 场景物体。
    输出: ``(low, high)`` 两个三维序列。
    失败行为: 两者都拿不到时抛 ``AttributeError``，不返回伪造边界。
    """
    bounds = getattr(obj, "aabb", None)
    if bounds is None:
        raise AttributeError(f"{getattr(obj, 'name', obj)} 没有 aabb")
    if isinstance(bounds, (tuple, list)) and len(bounds) == 2:
        low, high = bounds
    else:
        low, high = getattr(bounds, "low"), getattr(bounds, "high")
    return ([float(item) for item in low], [float(item) for item in high])


def _aabb_of(obj: Any) -> dict[str, Any] | None:
    """取物体世界 AABB 的上下界。

    输入: obj: 已解析的场景物体。
    输出: ``{"low": [x, y, z], "high": [x, y, z]}``；无 AABB 时返回 ``None``。
    失败行为: 无 AABB 属性时返回 ``None``，不抛错。
    """
    import numpy as np

    bounds = getattr(obj, "aabb", None)
    if bounds is None:
        return None
    if hasattr(bounds, "low") and hasattr(bounds, "high"):
        raw_low, raw_high = bounds.low, bounds.high
    elif isinstance(bounds, (tuple, list)) and len(bounds) == 2:
        raw_low, raw_high = bounds
    else:
        return None
    low = np.asarray(raw_low.tolist() if hasattr(raw_low, "tolist") else raw_low, dtype=float).reshape(-1)[:3]
    high = np.asarray(raw_high.tolist() if hasattr(raw_high, "tolist") else raw_high, dtype=float).reshape(-1)[:3]
    return {"low": low.tolist(), "high": high.tolist()}


def _build_arg_parser() -> argparse.ArgumentParser:
    """构造探针命令行参数解析器。

    输出: 已注册全部参数的 ``ArgumentParser``。
    """
    parser = argparse.ArgumentParser(
        description="L3 录制单次实跑探针：环境装载 / 状态恢复 / 解码 / 障碍预览 / 紧凑化统计")
    parser.add_argument("--recording", required=True, help="录制 HDF5 路径（相对远端仓库根或绝对路径）")
    parser.add_argument("--out", default="out/probes/l3_recording_probe.json", help="JSON 产物路径")
    parser.add_argument("--demo", default="demo_0", help="演示组名")
    parser.add_argument("--window", default=":", help="解码窗口 start:end（闭区间，缺省全段）")
    parser.add_argument("--restore-frames", default=None,
                        help="状态恢复对比帧号，逗号分隔；缺省取中段与末帧")
    parser.add_argument("--obstacle-frame", type=int, default=0, help="障碍预览用的帧号")
    parser.add_argument("--decode-stride", type=int, default=50, help="解码采样步长（事件帧另加）")
    parser.add_argument("--replay-stride", type=int, default=1, help="顺序恢复时逐帧回放的最小步长")
    parser.add_argument("--replay-window", type=int, default=200,
                        help="顺序恢复只从目标帧前 N 帧起算（0 = 从第 0 帧全量回放）")
    parser.add_argument("--focus-objects", default=None,
                        help="需要报 AABB 的物体名，逗号分隔；缺省用录制配置里的物体")
    parser.add_argument("--relation", default=None, help="额外计算水平距离的物体对，如 a:b")
    parser.add_argument("--camera", default="none", choices=("none", "head"), help="相机方案")
    parser.add_argument("--no-decode", action="store_true", help="跳过解码段")
    parser.add_argument("--no-restore", action="store_true", help="跳过状态恢复对比")
    parser.add_argument("--no-obstacles", action="store_true", help="跳过障碍预览")
    parser.add_argument("--allow-class-substitution", action="store_true",
                        help="本机缺失的物体类替换为 DatasetObject（默认照原样重建）")
    parser.add_argument("--dry-run", action="store_true", help="只读元信息并打印计划，不建仿真")
    return parser


def _plan(args: argparse.Namespace, meta: Any) -> dict[str, Any]:
    """根据参数与录制元信息生成执行计划（不建仿真）。

    输入: args: 已解析参数；meta: ``L3RecordingScene``。
    输出: 含窗口、恢复帧、采样帧数与输出路径的计划字典。
    """
    start, end = _parse_window(args.window, meta.frames)
    restore = _parse_frames(args.restore_frames, meta.frames)
    return {
        "recording": meta.summary(),
        "window": [start, end],
        "restore_frames": restore,
        "obstacle_frame": int(args.obstacle_frame),
        "decode_stride": max(1, int(args.decode_stride)),
        "replay_stride": max(1, int(args.replay_stride)),
        "replay_window": max(0, int(args.replay_window)),
        "sections": {
            "decode": not args.no_decode,
            "state_restore": not args.no_restore,
            "obstacles": not args.no_obstacles,
        },
        "out": str(Path(args.out).resolve()),
        "camera": args.camera,
        "allow_class_substitution": bool(args.allow_class_substitution),
    }


def _write_report(out_path: Path, report: Mapping[str, Any]) -> None:
    """把当前报告落盘，使分段执行中途失败也留下已得数据。

    输入: out_path: 输出 JSON 路径；report: 已填充的报告字典。
    输出: 无返回值，副作用是覆盖写出 JSON。
    失败行为: 磁盘写入异常原样抛出（写不出产物视为失败）。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_json_ready(report), ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """执行探针并把 JSON 写入 ``--out``。

    输入: argv: 命令行参数（缺省用 ``sys.argv[1:]``）。
    输出: 进程退出码，0 表示产物已落盘。
    失败行为: 任何异常都会打印 traceback 并返回 1；``--dry-run`` 不建仿真。
    """
    args = _build_arg_parser().parse_args(argv)
    from wbog.runtime.sim.environment import read_l3_recording_scene

    meta = read_l3_recording_scene(args.recording, demo=args.demo)
    plan = _plan(args, meta)
    if args.dry_run:
        print(json.dumps(_json_ready(plan), ensure_ascii=False, indent=2))
        return 0

    report: dict[str, Any] = {"plan": plan, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        _run_probe(args, meta, plan, report)
    except BaseException:
        report["error"] = traceback.format_exc()
        out_path.write_text(json.dumps(_json_ready(report), ensure_ascii=False, indent=2), encoding="utf-8")
        raise
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out_path.write_text(json.dumps(_json_ready(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[probe] 产物已写入 {out_path}")
    return 0


def _run_probe(args: argparse.Namespace, meta: Any, plan: Mapping[str, Any], report: dict[str, Any]) -> None:
    """在已建环境上依次执行各测量段并把结果写进 ``report``。

    输入: args/plan/meta 为参数与计划；report 为待写出的报告字典。
    输出: 原地填充 ``report``（环境、恢复、解码、障碍、紧凑化各段）。
    失败行为: 任一环节异常向上抛出，由 ``main`` 记录 traceback；已获得的段落保留。
    """
    import numpy as np

    from wbog.data.storage.behavior_hdf5_demonstrations import load_hdf5_episode_states
    from wbog.runtime.sim.environment import (
        build_l3_environment_config,
        missing_object_classes,
    )
    from wbog.runtime.sim.environment import create_omnigibson_session, safe_simulation_shutdown
    from wbog.runtime.sim.r1pro_robot_runtime import R1ProRobotRuntime

    # 逐帧状态按 state_size 截断：R05 的 1930/1949 两种维度都只能按当时维度回灌。
    actions, states = load_hdf5_episode_states(args.recording, 0, meta.frames, demo=args.demo)
    camera_specs = [] if args.camera == "none" else None
    missing_classes = missing_object_classes(meta.scene)
    started = time.time()
    config = build_l3_environment_config(
        meta,
        camera_specs=camera_specs,
        substitute_missing_classes=bool(args.allow_class_substitution),
    )
    session = create_omnigibson_session(config)
    report["environment"] = {
        "build_seconds": round(time.time() - started, 3),
        "robot_count": len(getattr(session.env.scene, "robots", []) or []),
        "robot_models": [getattr(item, "model", None) or getattr(item, "model_name", None)
                         for item in (getattr(session.env.scene, "robots", []) or [])],
        "scene_objects_loaded": len(getattr(session.env.scene, "objects", []) or []),
        "config_robots": [dict(item) for item in config.get("robots") or []],
        "missing_object_classes": dict(sorted(missing_classes.items())),
        "class_substitution": bool(args.allow_class_substitution),
        "substituted_objects": sorted(missing_classes) if args.allow_class_substitution else [],
        "config_compat": {
            "robot_has_type_key": ["type" in item for item in config.get("robots") or []],
            "scene_file_is_embedded": isinstance(config.get("scene", {}).get("scene_file"), Mapping),
            "legacy_scene_file": meta.legacy_scene_file,
            "config_objects_cleared": config.get("objects") == [],
        },
    }
    _write_report(Path(plan["out"]), report)
    runtime = R1ProRobotRuntime(session.og, session.env, session.robot, session.torch)
    og, env = session.og, session.env
    env_state_dim = int(np.asarray(og.sim.dump_state(serialized=True).tolist()).reshape(-1).size)
    report["environment"]["state_dim_env"] = env_state_dim

    with safe_simulation_shutdown(og):
        start, end = plan["window"]
        focus = _resolve_focus(args, meta)

        def read_frame(frame: int) -> dict[str, Any]:
            """把第 ``frame`` 帧状态灌进仿真并读出机器人实测。

            输入: frame: 原录制帧号。
            输出: ``(reading, robot_state)`` 组成的字典，含底盘位姿与各关注物体位姿。
            """
            from wbog.runtime.robots.r1pro_state import capture_robot_state

            og.sim.load_state(session.torch.tensor(np.asarray(states[frame], dtype=np.float32),
                                                  dtype=session.torch.float32), serialized=True)
            reading = runtime.read()
            robot_state = capture_robot_state(runtime, reading=reading)
            objects = {name: _entity_pose(env, name) for name in focus}
            return {"reading": reading, "robot_state": robot_state, "objects": objects}

        out_path = Path(plan["out"])

        def run_section(name: str, measure: Any) -> None:
            """执行一个测量段：失败只记录 traceback 与已得数据，不中断后续段落。

            输入: name: 报告字段名；measure: 无参可调用对象。
            输出: 无返回值，副作用是填充 ``report[name]`` 并落盘。
            失败行为: 段内异常被捕获成 ``{"error": traceback}`` 后继续。
            """
            started = time.time()
            try:
                result = measure()
            except Exception:  # noqa: BLE001 - 单段失败不能丢掉已得数据
                result = {"error": traceback.format_exc()}
                print(f"[probe] 段落 {name} 失败，已记录 traceback")
            if isinstance(result, dict) and "seconds" not in result:
                result["seconds"] = round(time.time() - started, 2)
            report[name] = result
            _write_report(out_path, report)

        run_section("state_restore", lambda: _measure_state_restore(
            og, session, runtime, states, plan["restore_frames"], plan["replay_stride"],
            plan["replay_window"], focus, read_frame, env_state_dim)
            if not args.no_restore else {"skipped": True})

        run_section("obstacles", lambda: {"skipped": True} if args.no_obstacles else _measure_obstacles(
            env, session.robot, focus, int(args.obstacle_frame), read_frame, args.relation))

        def decode_and_compact() -> dict[str, Any]:
            """解码窗口动作并顺带算出紧凑化窗口与压缩后帧数。

            输入: 无。
            输出: 解码段结果字典（并在报告里写入 ``compaction``）。
            失败行为: 解码异常向上抛出，由 ``run_section`` 记录。
            """
            if args.no_decode:
                return {"skipped": True}
            decoded = _measure_decode(actions, states, runtime, session, og, start, end,
                                      int(args.decode_stride), focus, read_frame)
            report["compaction"] = _measure_compaction(
                actions, start, end, decoded.get("events", {}), meta)
            return decoded

        run_section("decode", decode_and_compact)

        _ = env  # 保留句柄，供调试时观察；不额外做关闭动作。
    return


def _resolve_focus(args: argparse.Namespace, meta: Any) -> list[str]:
    """解析需要报告位姿与 AABB 的物体名列表。

    输入: args: 命令行参数；meta: 录制元信息。
    输出: 去重保序的物体名列表（缺省取录制配置里的物体）。
    """
    if args.focus_objects:
        return [item.strip() for item in args.focus_objects.split(",") if item.strip()]
    return [name for name in meta.config_objects if name]


def _measure_state_restore(og: Any, session: Any, runtime: Any, states: Any, frames: Iterable[int],
                           replay_stride: int, replay_window: int, focus: Sequence[str],
                           read_frame: Any, env_state_dim: int) -> dict[str, Any]:
    """对比直接跳帧恢复与顺序回放恢复后的关键实体位姿差。

    算法与依据:
      · 参考解 ``reference``：从目标帧前 ``replay_window`` 帧起按 ``replay_stride`` 逐帧 ``load_state`` 到目标帧
        （``replay_window=0`` 表示从第 0 帧全量回放；全量版本已在 R05 上验证与直接跳帧逐位一致，日常跑短窗口省时）；
      · ``direct``：只 ``load_state(states[k])`` 后立即读；
      · ``direct_step``：``load_state`` 后再推进一个物理步，检验相对量是否需要一步仿真才准确；
      · 三者对同一批实体（机器人底盘/关节 + 关注物体）做位姿差比较；
      · ``state_alignment`` 另把 ``dump_state`` 与录制状态逐元素比对，并把「0/1 布尔标志差 1.0」
        与「连续量差异」（``numeric_max_abs_diff``）分开统计，后者非零才意味着状态向量错位。

    输入: og/session/runtime/states/frames/replay_stride/focus/read_frame/env_state_dim。
    输出: 每个目标帧的三种变体位姿差与参考解位姿。
    失败行为: 状态长度与环境不匹配时异常原样抛出。
    """
    import numpy as np

    out: dict[str, Any] = {"env_state_dim": env_state_dim, "replay_stride": replay_stride, "frames": {}}
    for frame in frames:
        entry: dict[str, Any] = {}
        reading = read_frame(int(frame))
        entry["direct"] = _summarize_reading(reading, focus)
        dumped = np.asarray(og.sim.dump_state(serialized=True).tolist(), dtype=float).reshape(-1)
        recorded = np.asarray(states[frame], dtype=float).reshape(-1)
        common = min(dumped.size, recorded.size)
        entry["state_alignment"] = {
            "recorded_len": int(recorded.size),
            "env_len": int(dumped.size),
            "common_prefix_max_abs_diff": (float(np.max(np.abs(dumped[:common] - recorded[:common])))
                                          if common else None),
            "recorded_only_tail_abs_sum": (float(np.abs(recorded[common:]).sum())
                                          if recorded.size > common else 0.0),
            "env_only_tail_abs_sum": (float(np.abs(dumped[common:]).sum())
                                      if dumped.size > common else 0.0),
            "mismatch_count": (int(np.count_nonzero(np.abs(dumped[:common] - recorded[:common]) > 1e-6))
                               if common else 0),
            "max_diff_index": (int(np.argmax(np.abs(dumped[:common] - recorded[:common])))
                               if common else None),
            "max_diff_recorded": (float(recorded[np.argmax(np.abs(dumped[:common] - recorded[:common]))])
                                  if common else None),
            "max_diff_dumped": (float(dumped[np.argmax(np.abs(dumped[:common] - recorded[:common]))])
                                if common else None),
        }
        if common:
            diff = np.abs(dumped[:common] - recorded[:common])
            binary_mask = (((np.abs(recorded[:common]) < 1e-9) | (np.abs(recorded[:common] - 1.0) < 1e-9))
                           & ((np.abs(dumped[:common]) < 1e-9) | (np.abs(dumped[:common] - 1.0) < 1e-9)))
            mismatch = diff > 1e-6
            entry["state_alignment"]["binary_flag_mismatches"] = int(
                np.count_nonzero(mismatch & binary_mask))
            entry["state_alignment"]["numeric_max_abs_diff"] = (
                float(np.max(diff[~binary_mask])) if np.any(~binary_mask) else 0.0)
            numeric_idx = np.where(mismatch & ~binary_mask)[0][:5]
            entry["state_alignment"]["numeric_mismatches"] = [
                {"index": int(idx), "recorded": float(recorded[idx]), "dumped": float(dumped[idx])}
                for idx in numeric_idx
            ]
        session.og.sim.step()
        stepped_objects = {name: _entity_pose(session.env, name) for name in focus}
        entry["direct_step"] = _summarize_reading(
            {"reading": runtime.read(), "objects": stepped_objects}, focus)

        first = max(0, int(frame) - int(replay_window))
        entry["replay_start_frame"] = first
        og.sim.load_state(session.torch.tensor(np.asarray(states[first], dtype=np.float32),
                                              dtype=session.torch.float32), serialized=True)
        for index in range(first + 1, int(frame) + 1, max(1, replay_stride)):
            og.sim.load_state(session.torch.tensor(np.asarray(states[index], dtype=np.float32),
                                                  dtype=session.torch.float32), serialized=True)
        reference = read_frame(int(frame))
        entry["reference"] = _summarize_reading(reference, focus)
        entry["diff_vs_reference"] = _pose_diffs(entry["direct"], entry["reference"], focus)
        entry["diff_direct_step_vs_reference"] = _pose_diffs(
            entry["direct_step"], entry["reference"], focus)
        out["frames"][str(frame)] = entry
        print(f"[probe] 状态恢复对比完成 frame={frame}")
    return out


def _yaw_gap_deg(left_deg: float, right_deg: float) -> float:
    """计算两个偏航角的圆周最短夹角。

    输入: left_deg/right_deg: 度制偏航角。
    输出: 落在 [0, 180] 的绝对夹角，跨 ±180 时不会放大成 300 多度。
    失败行为: 非数值输入按 float() 原生异常抛出。
    """
    delta = (float(left_deg) - float(right_deg) + 180.0) % 360.0 - 180.0
    return abs(delta)


def _held_names(held: Any) -> list[str]:
    """把 ``robot._ag_obj_in_hand`` 的不同形态统一成抓取中的物体名列表。

    输入: held: 可能是 ``None``、物体对象、物体名或它们组成的容器（列表/字典）。
    输出: 去重排序后的物体名字符串列表；无抓取时为空列表。
    失败行为: 不抛异常；无法识别的值退化成其 ``str`` 形式。
    """
    names: list[str] = []

    def collect(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, str):
            names.append(value)
            return
        if isinstance(value, Mapping):
            for item in value.values():
                collect(item)
            return
        name = getattr(value, "name", None)
        if isinstance(name, str):
            names.append(name)
            return
        if isinstance(value, (list, tuple, set)):
            for item in value:
                collect(item)
            return
        names.append(str(value))

    collect(held)
    return sorted(set(names))


def _summarize_reading(reading: Mapping[str, Any], focus: Sequence[str]) -> dict[str, Any]:
    """把一次 ``read_frame`` 结果压成底盘位姿、关节角与关注物体位姿。

    输入: reading: 含 ``reading``/``robot_state`` 的字典；focus: 关注物体名。
    输出: 可 JSON 序列化的摘要字典。
    """
    robot_state = reading.get("robot_state")
    base = _pose_summary(reading["reading"]["T_world_base"])
    out = {"base": base, "q_deg": [], "objects": {}}
    import numpy as np

    q = getattr(robot_state, "q", None) if robot_state is not None else None
    if q is None:
        q = reading["reading"].get("q")
    if q is not None:
        out["q_deg"] = np.degrees(np.asarray(q, dtype=float)).reshape(-1).round(4).tolist()
    for name in focus:
        out["objects"][name] = reading.get("objects", {}).get(name)
    return out


def _pose_diffs(left: Mapping[str, Any], right: Mapping[str, Any],
                focus: Sequence[str]) -> dict[str, Any]:
    """计算两组摘要之间的底盘平移/偏航差与关注物体平移差。

    输入: left/right: 两次 ``_summarize_reading`` 结果；focus: 关注物体名。
    输出: ``{"base_translation_m": ..., "base_yaw_deg": ..., "objects": {name: {"translation_m": ...}}}``。
    """
    import numpy as np

    a, b = np.asarray(left["base"]["translation"], dtype=float), np.asarray(right["base"]["translation"], dtype=float)
    diff = {
        "base_translation_m": float(np.linalg.norm(a - b)),
        "base_yaw_deg": _yaw_gap_deg(left["base"]["yaw_deg"], right["base"]["yaw_deg"]),
        "q_max_deg": float(np.max(np.abs(np.asarray(left.get("q_deg", []), dtype=float)
                                         - np.asarray(right.get("q_deg", []), dtype=float)))) if left.get("q_deg") else None,
        "objects": {},
    }
    for name in focus:
        first, second = left["objects"].get(name), right["objects"].get(name)
        if first is None or second is None:
            continue
        pa = np.asarray(first["translation"], dtype=float)
        pb = np.asarray(second["translation"], dtype=float)
        diff["objects"][name] = {
            "translation_m": float(np.linalg.norm(pa - pb)),
            "yaw_deg": abs(float(first["yaw_deg"]) - float(second["yaw_deg"])),
        }
    return diff


def _measure_obstacles(env: Any, robot: Any, focus: Sequence[str], frame: int,
                       read_frame: Any, relation: str | None) -> dict[str, Any]:
    """在指定初态下导出平面与空间障碍，并记录关注物体的 AABB。

    输入: env/robot: 场景与机器人句柄；focus: 关注物体名；frame: 目标帧号；
          read_frame: 把某帧状态灌进仿真的回调；relation: 可选 ``a:b`` 水平距离对。
    输出: 含 ``planar``/``spatial`` 计数与清单、关注物体 AABB、可选水平距离的字典。
    失败行为: 障碍提取异常原样抛出，不返回空清单冒充成功。
    """
    import numpy as np

    from wbog.runtime.sim.scene_probe import (
        aabb_xy_surface_distance,
        extract_planar_obstacles,
        extract_spatial_obstacles,
    )

    read_frame(int(frame))
    planar = extract_planar_obstacles(env, robot=robot)
    spatial = extract_spatial_obstacles(env, robot=robot)
    focus_aabbs: dict[str, Any] = {}
    for name in focus:
        try:
            obj = env.scene.object_registry("name", name)
        except Exception:  # noqa: BLE001 - 物体不存在记为 None
            obj = None
        focus_aabbs[name] = None if obj is None else _aabb_of(obj)
    result: dict[str, Any] = {
        "frame": int(frame),
        "planar": {
            "count": int(planar.get("counts", {}).get("kept", 0)),
            "counts": _json_ready(planar.get("counts", {})),
            "aabbs": [{"name": str(getattr(item, "name", "")),
                       "min_xy": _json_ready(getattr(item, "min_xy", None)),
                       "max_xy": _json_ready(getattr(item, "max_xy", None))}
                      for item in planar.get("obstacles", [])],
            "base_xy": _json_ready(planar.get("base_xy")),
        },
        "spatial": {
            "count": len(spatial.get("obstacles", [])),
            "counts": _json_ready(spatial.get("counts", {})),
            "aabbs": [
                {"name": str(item.get("name", "")),
                 "low": _json_ready(item.get("low")),
                 "high": _json_ready(item.get("high"))}
                if isinstance(item, dict) else
                {"name": str(getattr(item, "name", "")),
                 "low": _json_ready(getattr(item, "low", None)),
                 "high": _json_ready(getattr(item, "high", None))}
                for item in spatial.get("obstacles", [])
            ],
        },
        "focus_aabb": focus_aabbs,
    }
    if relation and ":" in relation:
        first, second = [item.strip() for item in relation.split(":", 1)]
        try:
            obj_a = env.scene.object_registry("name", first)
            obj_b = env.scene.object_registry("name", second)
            low_a, high_a = _aabb_bounds(obj_a)
            low_b, high_b = _aabb_bounds(obj_b)
            center = (np.asarray(low_a, dtype=float) + np.asarray(high_a, dtype=float)) / 2.0
            result["relation"] = {
                "pair": [first, second],
                "xy_surface_distance_m": float(aabb_xy_surface_distance(
                    center[:2], np.asarray(low_b, dtype=float)[:2], np.asarray(high_b, dtype=float)[:2])),
            }
        except Exception as exc:  # noqa: BLE001 - 关系计算失败只记录原因
            result["relation"] = {"pair": [first, second], "error": repr(exc)}
    return result


def _phase_events(series: Sequence[float], tol: float = 0.5) -> dict[str, Any]:
    """从逐帧夹爪命令里找闭合/张开状态切换帧（相对窗口起点）。

    算法与依据: 手指命令正值代表张开、负值代表闭合；越过 ``±tol`` 即为状态切换，
    只记录每次穿越后的第一个帧号，用于给解码段定位事件窗口。
    输入: series: 逐帧夹爪命令；tol: 判定阈值。
    输出: ``{"close_starts": [...], "release_starts": [...]}`` 两个升序帧号列表，窗口起点不算事件。
    失败行为: 序列为空时返回空列表。
    """
    close_starts: list[int] = []
    release_starts: list[int] = []
    state = None
    for index, value in enumerate(series):
        if value <= -tol:
            if state == "open":  # 只把真正的状态翻转记成事件，窗口起点不算
                close_starts.append(index)
            state = "closed"
        elif value >= tol:
            if state == "closed":
                release_starts.append(index)
            state = "open"
    return {"close_starts": close_starts, "release_starts": release_starts}


def _measure_decode(actions: Any, states: Any, runtime: Any, session: Any, og: Any, start: int,
                    end: int, stride: int, focus: Sequence[str], read_frame: Any) -> dict[str, Any]:
    """解码核心运动段：夹爪事件、命令跟踪误差、底盘转向与关注物体起止位姿。

    输入: actions/states: 全段数组；runtime/og/session: 仿真句柄；start/end/stride: 窗口与采样步长；
          focus: 关注物体名；read_frame: 灌帧回调。
    输出: 含夹爪事件、采样误差、底盘偏航序列与起止位姿的字典。
    失败行为: 仿真状态长度不匹配或解码异常时原样抛出。
    """
    import numpy as np

    from wbog.core.geometry.rigid_transforms import end_effector_error
    from wbog.runtime.robots.r1pro_state import (
        capture_robot_state,
        command_eef_targets,
        finger_command_from_action,
    )

    arms = ("left", "right")
    contract = runtime.controller_contract["action_idx"]
    gripper = {arm: [float(finger_command_from_action(actions[frame], runtime, arm))
                     for frame in range(start, end + 1)] for arm in arms}
    events: dict[str, Any] = {
        "window": [int(start), int(end)],
        "gripper_columns": {arm: int(contract[f"gripper_{arm}"]) for arm in arms},
        "gripper_range": {arm: [min(gripper[arm]), max(gripper[arm])] for arm in arms},
    }
    if "base" in contract and contract["base"] is not None:
        events["base_columns"] = [int(i) for i in np.asarray(contract["base"], dtype=int).reshape(-1)]
    for arm in arms:
        events[arm] = _phase_events(gripper[arm])

    sampled = list(range(start, end + 1, max(1, stride)))
    for arm in arms:
        for key in ("close_starts", "release_starts"):
            for offset in events[arm][key]:
                frame = start + offset
                for delta in (-3, 0, 3):
                    candidate = frame + delta
                    if start <= candidate <= end and candidate not in sampled:
                        sampled.append(candidate)
    sampled = sorted(set(sampled))

    errors = {arm: {"translation_m": [], "rotation_deg": []} for arm in arms}
    held_series: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    base_samples: list[dict[str, Any]] = []
    for frame in sampled:
        data = read_frame(int(frame))
        reading = data["reading"]
        robot_state = data["robot_state"]
        targets = command_eef_targets(actions[int(frame)], runtime, robot_state.base_pose_world)
        pose = _pose_summary(reading["T_world_base"])
        for arm in arms:
            if arm not in targets or arm not in reading["eef"]:
                continue
            position_m, rotation_rad = end_effector_error(reading["eef"][arm], targets[arm])
            errors[arm]["translation_m"].append(float(position_m))
            errors[arm]["rotation_deg"].append(float(np.degrees(rotation_rad)))
        held_now = getattr(session.robot, "_ag_obj_in_hand", {}) or {}
        for arm in arms:
            arm_held = held_now.get(arm) if isinstance(held_now, Mapping) else held_now
            names = sorted(_held_names(arm_held))
            if names and (not held_series[arm] or held_series[arm][-1]["held"] != names):
                held_series[arm].append({"frame": int(frame), "held": names})
        base_samples.append({
            "frame": int(frame),
            "x": float(pose["translation"][0]),
            "y": float(pose["translation"][1]),
            "yaw_deg": float(pose["yaw_deg"]),
        })

    base_yaw = [item["yaw_deg"] for item in base_samples]
    unwrapped = np.degrees(np.unwrap(np.radians(np.asarray(base_yaw, dtype=float)))) if base_yaw else []
    yaw_steps = [abs(float(unwrapped[i + 1] - unwrapped[i])) for i in range(len(unwrapped) - 1)]
    summary = {arm: {
        "samples": len(errors[arm]["translation_m"]),
        "translation_m_max": max(errors[arm]["translation_m"]) if errors[arm]["translation_m"] else None,
        "translation_m_mean": float(np.mean(errors[arm]["translation_m"])) if errors[arm]["translation_m"] else None,
        "rotation_deg_max": max(errors[arm]["rotation_deg"]) if errors[arm]["rotation_deg"] else None,
        "rotation_deg_mean": float(np.mean(errors[arm]["rotation_deg"])) if errors[arm]["rotation_deg"] else None,
    } for arm in arms}

    head = read_frame(int(start))
    tail = read_frame(int(end))
    held_scan: dict[str, Any] = {}
    for arm in arms:
        held_scan[arm] = {}
        for key in ("close_starts", "release_starts"):
            for offset in events[arm][key]:
                center = start + offset
                flags = []
                for frame in range(max(start, center - 4), min(end, center + 8) + 1):
                    read_frame(int(frame))
                    held = getattr(session.robot, "_ag_obj_in_hand", {}) or {}
                    arm_held = held.get(arm) if isinstance(held, Mapping) else held
                    flags.append({"frame": int(frame),
                                  "held": sorted(_held_names(arm_held))})
                held_scan[arm][f"{key}@{center}"] = flags
    return {
        "events": events,
        "errors": summary,
        "base_samples": base_samples,
        "base_yaw_delta_deg": (float(unwrapped[-1] - unwrapped[0])) if len(unwrapped) else None,
        "base_yaw_step_max_deg": max(yaw_steps) if yaw_steps else None,
        "start": _summarize_reading(head, focus),
        "end": _summarize_reading(tail, focus),
        "held_scan": held_scan,
        "held_spans": held_series,
    }


def _velocity_action_channels(actions: Any, events: Mapping[str, Any], meta: Any) -> dict[str, Any] | None:
    """从解码事件与录制元信息中识别速度型控制器动作列（如底盘速度）。

    算法与依据:
      · 优先核对 ``meta.config['robots'][*]['controller_config']`` 中 ``motor_type == 'velocity'``
        的组名；若 ``meta.config`` 未声明，则仅当 ``events`` 给出 ``base_columns`` 时按底盘速度处理；
      · 实际动作列索引取自 ``events['velocity_columns']`` 或 ``events['base_columns']``（来自运行时
        ``controller_contract['action_idx']``），绝不硬编码下标。
    输入: actions: 二维动作窗口数组；events: 解码事件字典；meta: 录制元信息。
    输出: 传给 ``compact_trajectory(..., velocity=...)`` 的映射；无可识别速度通道时返回 ``None``。
    """
    import numpy as np

    width = int(np.asarray(actions).shape[1]) if np.asarray(actions).ndim == 2 else 0
    if width <= 0:
        return None
    velocity_groups: set[str] | None = None
    config = getattr(meta, "config", None)
    if isinstance(config, Mapping):
        robots = config.get("robots") or []
        detected: set[str] = set()
        saw_ctrl_cfg = False
        for robot_cfg in robots:
            if not isinstance(robot_cfg, Mapping):
                continue
            ctrl_cfg = robot_cfg.get("controller_config")
            if isinstance(ctrl_cfg, Mapping):
                saw_ctrl_cfg = True
                for group_name, spec in ctrl_cfg.items():
                    if isinstance(spec, Mapping) and str(spec.get("motor_type", "")).lower() == "velocity":
                        detected.add(str(group_name))
        if saw_ctrl_cfg:
            velocity_groups = detected

    raw_mapping = events.get("velocity_columns")
    candidates: dict[str, Any] = {}
    if isinstance(raw_mapping, Mapping):
        for group_name, cols in raw_mapping.items():
            candidates[str(group_name)] = cols
    if "base" not in candidates and events.get("base_columns") is not None:
        candidates["base"] = events.get("base_columns")

    out: dict[str, Any] = {}
    for group_name, raw_cols in candidates.items():
        if velocity_groups is not None and group_name not in velocity_groups:
            continue
        cols = [int(idx) for idx in raw_cols if 0 <= int(idx) < width]
        if cols:
            out[group_name] = np.asarray(actions)[:, cols]
    return out or None


def _measure_compaction(actions: Any, start: int, end: int, events: Mapping[str, Any],
                        meta: Any) -> dict[str, Any]:
    """在窗口动作序列上跑通用紧凑化，给出可用的截取窗口与压缩后帧数。

    输入: actions: 全段动作数组；start/end: 窗口闭区间；events: 解码段的夹爪事件；
          meta: 录制元信息（用于记录源帧数）。
    输出: 压缩统计、建议窗口与压缩后帧数。
    失败行为: 事件结构缺失时退回不带保护帧的压缩，不抛错。
    """
    import numpy as np

    from wbog.data.processing.trajectory_compaction import compact_trajectory

    window = np.asarray(actions[start:end + 1])
    columns = []
    for arm in ("left", "right"):
        index = (events.get("gripper_columns") or {}).get(arm)
        if index is not None and 0 <= int(index) < window.shape[1]:
            columns.append(int(index))
    gripper = window[:, columns] if columns else None
    velocity = _velocity_action_channels(window, events, meta)
    pins: list[int] = []
    for arm in ("left", "right"):
        block = events.get(arm) or {}
        for key in ("close_starts", "release_starts"):
            pins.extend(int(offset) for offset in block.get(key, []))
    result = compact_trajectory(len(window), motion={"action": window}, velocity=velocity,
                                gripper=gripper, pin_indices=sorted(set(pins)), still_run_min=3)
    return {
        "source_frames": int(meta.frames),
        "window": [int(start), int(end)],
        "recommended_window": [int(start + result.keep_indices[0]),
                               int(start + result.keep_indices[-1])],
        "compacted_frames": int(result.keep_indices.size),
        "stats": dict(result.stats),
        "keep_head": result.keep_indices[:10].tolist(),
        "keep_tail": result.keep_indices[-10:].tolist(),
    }


if __name__ == "__main__":
    sys.exit(main())
