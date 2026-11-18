"""位置扫描的状态机：推进、中断恢复、结果汇总与媒体调度。

一次扫描把多个柜体平移点串起来，每个点走同一串阶段：生成、离线结构与接触检查、
独立回放、最终验收。串行是必要的，一个 OmniGibson 场景已占掉单张 16 GB 卡的大半。

两类失败刻意分开：

* 初态被拒、路点超时、求解失败、接触不达标，都是正常的科学结论。记下来，继续下一个点。
* 进程超时或被信号杀掉，或者跑完却没有可读的 ``summary.json``，属于基础设施故障。
  记下来并停下，避免把坏掉的环境当成"这个位置不行"。

本模块不改求解器、物理、验收阈值或种子帧，只负责按顺序调用已有入口并收集它们的文件。
已存在的运行只读不重跑、不覆盖，而且要先核对记录里写下的参数与配置点一致。

``scripts.batch.sweep_positions`` 负责命令行参数与退出码，判定规则都在这里。
"""
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from wbog.config.project_paths import PROJECT, OUTPUTS, RUNS

CSV_FIELDS = [
    "order", "tag", "translation", "outcome", "condition",
    "gen_run", "replay_run",
    "generation_status", "generation_rc", "generation_wall_s",
    "initial_valid", "initial_reason", "new_overlaps", "lost_inside",
    "settled_root_error_m", "settled_joint_change",
    "completed_waypoints", "source_waypoints", "executed_actions", "actual_states",
    "check_rc", "check_passed", "closed", "contact_coordination",
    "replay_status", "replay_rc", "replay_wall_s", "replay_actions",
    "final_rc", "final_overall", "final_failed_checks",
    "contact_duration_s", "base_net_m", "drawer_progress_m",
    "arm_net_rad", "hand_drawer_drift_m",
    "video", "error",
]

# 这些结果意味着环境或执行器坏了，不是"这个位置不行"。
INFRASTRUCTURE_PREFIX = "INFRASTRUCTURE_"


class StageTimeout(RuntimeError):
    """某个阶段超出预算，它的进程树已被终止。"""


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def load_object(path):
    """只在解析结果是对象时返回它；列表或标量一律当作不存在。

    ``[]`` 也是合法 JSON，所以"能解析"并不说明文件具备扫描需要的结构。
    需要对象的调用方必须走这里。
    """
    value = load_json(path)
    return value if isinstance(value, dict) else None


def stage_failure(rc):
    """阶段退出码对应的基础设施标签；正常结果返回 None。

    内层 ``run_worker`` 用 GNU ``timeout`` 包住每个阶段，所以超预算会以 124 回来而不
    是抛异常；被信号杀掉的进程则可能是负码或 128+信号。这些都不能当成科学层面的失败。
    """
    if rc is None:
        return None
    if rc == 124:
        return "TIMEOUT"
    if rc < 0 or rc >= 128:
        return "SIGNAL"
    return None


def stage_rc_path(sweep_root):
    return Path(sweep_root) / "stage_rcs.json"


def record_stage_rc(sweep_root, tag, field, rc):
    """把某阶段的退出码写进扫描自己的记录（绝不写进运行目录）。"""
    if rc is None:
        return
    path = stage_rc_path(sweep_root)
    data = load_object(path) or {}
    entry = data.get(tag)
    data[tag] = entry if isinstance(entry, dict) else {}
    data[tag][field] = rc
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def recall_stage_rc(sweep_root, tag, field):
    """读回某个阶段记录的退出码；本次扫描没跑过该阶段时返回 None。"""
    data = load_object(stage_rc_path(sweep_root)) or {}
    entry = data.get(tag)
    if not isinstance(entry, dict):
        return None
    value = entry.get(field)
    return value if isinstance(value, int) else None


def rel(path):
    try:
        return str(Path(path).resolve().relative_to(PROJECT))
    except (ValueError, OSError):
        return str(path)


def show(value):
    """把值渲染进报告：0 保持 0，缺数据写成 '-'。"""
    if value is None or value == "":
        return "-"
    return str(value)


def stage_state(directory):
    """判断一个运行目录处于 ABSENT / INCOMPLETE / DONE 哪一种。

    唯一被认可的完成标记是：非空的 ``exit_code`` 加上 ``summary.json``。
    光有一个目录从不被当成跑完。
    """
    directory = Path(directory)
    if not directory.exists():
        return "ABSENT"
    code = directory / "exit_code"
    if code.exists() and code.read_text(encoding="utf-8").strip():
        return "DONE" if (directory / "summary.json").exists() else "INCOMPLETE"
    return "INCOMPLETE"


def recorded_exit_code(directory):
    """运行自己写下的退出码；从未写过时返回 None。"""
    try:
        text = (Path(directory) / "exit_code").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def recorded_state_count(directory):
    """从保存的轨迹读真实状态数；什么都没记录时返回 None。

    第一个动作之前就被拒的生成没有 ``trajectory.npz``；这时报 ``actions + 1``
    等于凭空造出一个从未产生的状态。
    """
    path = Path(directory) / "trajectory.npz"
    if not path.exists():
        return None
    try:
        with np.load(path) as data:
            return int(len(data["base"]))
    except (OSError, ValueError, KeyError):
        return None


def _descendants(pid):
    """通过 /proc 取 ``pid`` 的直接与间接子进程，不碰别人的进程树。"""
    found, stack = [], [pid]
    while stack:
        current = stack.pop()
        try:
            kids = Path(f"/proc/{current}/task/{current}/children").read_text().split()
        except OSError:
            continue
        for kid in kids:
            try:
                kid = int(kid)
            except ValueError:
                continue
            found.append(kid)
            stack.append(kid)
    return found


def terminate_tree(proc, grace_s=5.0):
    """终止本次扫描启动的那棵进程树，有上限，绝不牵连别人的进程。

    内层 GNU ``timeout`` 可能把 worker 放进另一个进程组，所以只按组杀不够：
    还要从 /proc 枚举后代逐个发信号。
    """
    pids = [proc.pid] + _descendants(proc.pid)
    try:
        pgid = os.getpgid(proc.pid)
        if pgid == os.getpgid(0):
            pgid = None
    except OSError:
        pgid = None

    def signal_all(sig):
        for pid in pids:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        if pgid is not None:
            try:
                os.killpg(pgid, sig)
            except OSError:
                pass

    signal_all(signal.SIGTERM)
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass
    for pid in _descendants(proc.pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    signal_all(signal.SIGKILL)
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass


def run_command(cmd, log_path, timeout_s):
    """在自己的会话里同步跑一个阶段；超时就杀掉整棵进程树。"""
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(str(c) for c in cmd)}\n")
        f.flush()
        proc = subprocess.Popen([str(c) for c in cmd], cwd=str(PROJECT),
                                stdin=subprocess.DEVNULL, stdout=f,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            f.write(f"[TIMEOUT after {timeout_s}s; terminating the process tree]\n")
            terminate_tree(proc)
            raise StageTimeout(f"stage exceeded {timeout_s}s: {' '.join(map(str, cmd))}")


def blank_row(point):
    row = {k: "" for k in CSV_FIELDS}
    row["order"] = point["order"]
    row["tag"] = point["tag"]
    row["translation"] = " ".join(f"{v:+.3f}" for v in point["translation"])
    row["condition"] = point["condition"] or ""
    row["outcome"] = "PENDING"
    return row


def describe_geometry(row, geom):
    if geom is None:
        return
    row["initial_valid"] = geom.get("valid")
    row["initial_reason"] = geom.get("reason") or ""
    overlaps = geom.get("new_external_overlaps")
    row["new_overlaps"] = len(overlaps) if overlaps is not None else ""
    lost = geom.get("lost_inside")
    row["lost_inside"] = "|".join(lost) if lost is not None else ""
    for key in ("settled_root_error_m", "settled_joint_change"):
        if geom.get(key) is not None:
            row[key] = geom[key]


def same_translation(recorded, expected):
    try:
        got = [round(float(v), 6) for v in recorded]
        want = [round(float(v), 6) for v in expected]
    except (TypeError, ValueError):
        return False
    return got == want


# 生成与回放的摘要现在只记执行是否完成：COMPLETED 表示每个目标都跑过，不代表质量合格；
# 旧版的 PASS 表示当年那条"执行与检查一起过"的合并路径通过了。
EXECUTED_STATUSES = ("COMPLETED", "PASS", "ACCEPTANCE_FAILED")


def read_quality(gen_dir):
    """从 validator 的离线产物读出结构与接触判定。

    ``validate_trajectory`` 会写 ``artifact_validation.json``、``contact_assessment.json``
    和一个中间态的 ``acceptance.json``；更早的运行还带 ``contact_metrics.json``。
    这里不重算任何判定，只读。
    """
    validation = load_object(Path(gen_dir) / "artifact_validation.json")
    assessment = load_object(Path(gen_dir) / "contact_assessment.json")
    if validation is None and assessment is None:
        legacy = load_object(Path(gen_dir) / "contact_metrics.json")
        if legacy is None:
            return None
        return dict(structure=None,
                    contact=None if legacy.get("passed") is None else bool(legacy["passed"]),
                    closed=None if legacy.get("closed") is None else bool(legacy["closed"]),
                    criterion=legacy.get("assessment_criterion"),
                    interval=legacy.get("accepted_interval") or {})
    validation = validation or {}
    if not assessment:
        inner = validation.get("contact_assessment")
        assessment = inner if isinstance(inner, dict) else {}
    if not assessment:
        legacy = load_object(Path(gen_dir) / "contact_metrics.json")
        assessment = legacy or {}

    def pick(key, fallback_key=None):
        value = validation.get(key)
        if value is None and assessment:
            value = assessment.get(fallback_key or key)
        return None if value is None else bool(value)

    return dict(structure=None if validation.get("structure_and_mapping_passed") is None
                else bool(validation["structure_and_mapping_passed"]),
                contact=pick("strict_contact_coordination", "passed"),
                closed=pick("subtask_closed"),
                criterion=validation.get("assessment_criterion") or assessment.get("assessment_criterion"),
                interval=assessment.get("accepted_interval") or {})


def apply_quality(row, quality):
    if quality is None:
        return
    if quality["closed"] is not None:
        row["closed"] = quality["closed"]
    if quality["contact"] is not None:
        row["contact_coordination"] = quality["contact"]
    interval = quality["interval"] or {}
    for source, field in (("duration_s", "contact_duration_s"),
                          ("base_net_m", "base_net_m"),
                          ("drawer_progress_m", "drawer_progress_m"),
                          ("arm_net_rad", "arm_net_rad"),
                          ("hand_drawer_drift_m", "hand_drawer_drift_m")):
        if interval.get(source) is not None:
            row[field] = interval[source]


def acceptance_pending(acceptance):
    """validator 留下"最终验收还没跑"的显式标记时为真。"""
    return (acceptance is not None
            and acceptance.get("overall") == "INCOMPLETE"
            and acceptance.get("independent_replay") == "PENDING")


def reuse_problems(point, cfg, out, summary, geom):
    """列出既有运行不能被复用的原因；返回空列表表示核实通过。

    第一个动作之前就被拒的运行没有产生 ``wbc_config.json``，所以只有初态真正通过时
    才要求求解器配置存在。
    """
    problems = []
    recorded = summary.get("translation")
    if recorded is None:
        problems.append("missing recorded translation")
    elif not same_translation(recorded, point["translation"]):
        problems.append(f"translation {recorded} != {point['translation']}")

    source = cfg.get("source") or {}
    for key in ("source_start_frame", "source_end_frame"):
        want = source.get("start_frame" if key.endswith("start_frame") else "end_frame")
        got = summary.get(key)
        if got is None:
            problems.append(f"missing {key}")
        elif want is not None and int(got) != int(want):
            problems.append(f"{key} {got} != {want}")

    # 只有"初态就被拒、从没进过求解器"的失败才允许缺求解器配置。判为 PASS 的运行、
    # 已有执行动作的运行、写了求解器配置的运行，以及几何文件缺失的运行，
    # 都算进过求解器。
    rejected_before_solver = (
        geom is not None and geom.get("valid") is False
        and summary.get("status") != "PASS"
        and not (summary.get("executed_actions") or 0)
        and not (summary.get("completed_waypoints") or 0)
        and not (out / "wbc_config.json").exists())
    if not rejected_before_solver:
        solver = load_object(out / "wbc_config.json")
        if not solver:
            problems.append("missing wbc_config.json for a run that reached the solver")
        else:
            cap = solver.get("slack_weight_cap")
            if cap is None:
                problems.append("wbc_config.json has no slack_weight_cap")
            elif abs(float(cap) - float(cfg["slack_weight_cap"])) > 1e-9:
                problems.append(f"slack_weight_cap {cap} != {cfg['slack_weight_cap']}")
    return problems


def run_dirs(cfg, point, runs_root, retained_seed=None, outputs_root=None):
    """这个点的生成与回放分别落在哪里。

    默认走线上布局 ``outputs/runs/<prefix>_generate_<tag>_scan``；给出
    ``retained_seed`` 时改读提升后的布局 ``outputs/retained/<seed>/<tag>/{generation,replay}``。
    """
    if retained_seed:
        base = Path(outputs_root or OUTPUTS) / "retained" / retained_seed / point["tag"]
        return base / "generation", base / "replay"
    return (runs_root / generation_name(cfg, point),
            runs_root / replay_name(cfg, point))


def rejection_dir(point, outputs_root=None):
    return Path(outputs_root or OUTPUTS) / "retained" / "position_sweep" / "rejections" / point["tag"]


def generation_name(cfg, point):
    return f"{cfg['run_prefix']}_generate_{point['tag']}_scan"


def replay_name(cfg, point):
    return f"{cfg['run_prefix']}_replay_{point['tag']}_scan"


def run_offline_stages(row, point, cfg, runs_root, gen_dir, log, deadline,
                       sweep_root, allow_execute, retained_seed=None, outputs_root=None):
    """离线检查、接触判定、独立回放、最终验收。

    行的结论一旦确定就返回 None；否则返回终态字符串。``allow_execute=False`` 时
    不启动任何阶段，缺的阶段记成 ``ABSENT``——这正是 ``--rebuild`` 需要的。
    """
    tag = point["tag"]
    validation_path = gen_dir / "artifact_validation.json"
    acceptance_path = gen_dir / "acceptance.json"

    # --- 离线检查：直接读 validator 自己写下的结构与接触判定 ---
    if validation_path.exists():
        recorded = recall_stage_rc(sweep_root, tag, "check_rc")
        row["check_rc"] = recorded if recorded is not None else ""
        failure = stage_failure(recorded)
        if failure:
            return INFRASTRUCTURE_PREFIX + failure
    elif not allow_execute:
        return "ABSENT"
    else:
        if time.monotonic() > deadline:
            return "BATCH_TIMEOUT"
        try:
            check_rc = run_command(
                [sys.executable, "-m", "scripts.eval.validate_trajectory", str(gen_dir)],
                log, cfg["timeouts"]["per_task_s"])
        except StageTimeout:
            return INFRASTRUCTURE_PREFIX + "TIMEOUT"
        record_stage_rc(sweep_root, tag, "check_rc", check_rc)
        row["check_rc"] = check_rc
        failure = stage_failure(check_rc)
        if failure:
            return INFRASTRUCTURE_PREFIX + failure

    quality = read_quality(gen_dir)
    if quality is None:
        return INFRASTRUCTURE_PREFIX + "NO_EVIDENCE"
    apply_quality(row, quality)
    row["check_passed"] = quality["structure"]
    # 判定缺失属于证据缺失，不是检查失败：读不出或格式坏掉的校验产物，
    # 不能记成"这条轨迹质量不合格"。
    if quality["structure"] is None:
        return INFRASTRUCTURE_PREFIX + "NO_EVIDENCE"
    if quality["structure"] is not True:
        return "CHECK_STRUCTURE_FAILED"
    if quality["contact"] is None or quality["closed"] is None:
        return INFRASTRUCTURE_PREFIX + "NO_EVIDENCE"
    # 轨迹跑完了但接触判定不过，是质量层面的拒收：运行目录和轨迹都留在磁盘上，
    # 后面的位置照常继续。
    if quality["contact"] is not True or quality["closed"] is not True:
        return "CHECK_CONTACT_FAILED"

    # --- 独立回放 ----------------------------------------------------------------
    _gen_dir, rep_dir = run_dirs(cfg, point, runs_root, retained_seed, outputs_root)
    row["replay_run"] = rel(rep_dir)
    rep_state = stage_state(rep_dir)
    if rep_state == "INCOMPLETE":
        return "REFUSED_INCOMPLETE"
    if rep_state == "DONE":
        rep_rc = recorded_exit_code(rep_dir)
    elif not allow_execute:
        return "ABSENT"
    else:
        if time.monotonic() > deadline:
            return "BATCH_TIMEOUT"
        video = cfg["video"]
        try:
            rep_rc = run_command(
                [sys.executable, "-m", "scripts.tools.launch_generation",
                 "--name", replay_name(cfg, point),
                 "--replay-input", str(gen_dir.resolve()),
                 "--frame-stride", str(video["frame_stride"]),
                 "--video-width", str(video["width"]),
                 "--video-height", str(video["height"]), "--export-video"],
                log, cfg["timeouts"]["per_task_s"])
        except StageTimeout:
            return INFRASTRUCTURE_PREFIX + "TIMEOUT"
    row["replay_rc"] = rep_rc if rep_rc is not None else ""
    failure = stage_failure(rep_rc)
    if failure:
        return INFRASTRUCTURE_PREFIX + failure

    rsummary = load_object(rep_dir / "summary.json")
    if rsummary is None:
        return INFRASTRUCTURE_PREFIX + "NO_SUMMARY"
    if rsummary.get("status") in ("RUNNING", "STARTING"):
        return INFRASTRUCTURE_PREFIX + "INCOMPLETE"
    if rsummary.get("status") not in EXECUTED_STATUSES:
        return "REPLAY_FAILED"
    row["replay_status"] = rsummary.get("status") or ""
    if rsummary.get("executed_actions") is not None:
        row["replay_actions"] = rsummary["executed_actions"]
    if rsummary.get("wall_seconds") is not None:
        row["replay_wall_s"] = round(float(rsummary["wall_seconds"]), 2)
    video_path = rep_dir / "contact_rollout.mp4"
    row["video"] = rel(video_path) if video_path.exists() else ""

    # --- 最终验收 ----------------------------------------------------------------
    # validator 每次都会写一份中间态 acceptance.json：overall=INCOMPLETE、
    # independent_replay=PENDING。这个标记只表示"最终验收还没跑"，必须往下走
    # finalizer，不能当成拒收。
    acceptance = load_object(acceptance_path)
    if acceptance is not None and acceptance.get("overall") in ("PASS", "FAIL"):
        recorded = recall_stage_rc(sweep_root, tag, "final_rc")
        row["final_rc"] = recorded if recorded is not None else ""
        failure = stage_failure(recorded)
        if failure:
            return INFRASTRUCTURE_PREFIX + failure
    elif acceptance is not None and not acceptance_pending(acceptance):
        return INFRASTRUCTURE_PREFIX + "NO_EVIDENCE"
    elif acceptance is None and acceptance_path.exists():
        return INFRASTRUCTURE_PREFIX + "NO_EVIDENCE"
    else:
        if not allow_execute:
            return "ABSENT"
        if time.monotonic() > deadline:
            return "BATCH_TIMEOUT"
        try:
            final_rc = run_command(
                [sys.executable, "-m", "scripts.eval.finalize_acceptance",
                 "--generation", str(gen_dir), "--replay", str(rep_dir)],
                log, cfg["timeouts"]["per_task_s"])
        except StageTimeout:
            return INFRASTRUCTURE_PREFIX + "TIMEOUT"
        record_stage_rc(sweep_root, tag, "final_rc", final_rc)
        row["final_rc"] = final_rc
        failure = stage_failure(final_rc)
        if failure:
            return INFRASTRUCTURE_PREFIX + failure
        acceptance = load_object(acceptance_path)
        if acceptance is None or acceptance.get("overall") not in ("PASS", "FAIL"):
            return INFRASTRUCTURE_PREFIX + "NO_EVIDENCE"

    row["final_overall"] = acceptance.get("overall") or ""
    checks = acceptance.get("checks") or {}
    row["final_failed_checks"] = "|".join(k for k, v in checks.items() if v is False)
    row["outcome"] = "USABLE" if is_usable(row, video_path) else "FINAL_FAILED"
    return None


def load_generation(row, point, cfg, runs_root, log, deadline, sweep_root, allow_execute,
                    retained_seed=None, outputs_root=None):
    """装入（或产出）一个生成，把记录填到几何判定为止。

    返回终态字符串；返回 None 表示继续走离线阶段。
    """
    gen_dir, _rep_dir = run_dirs(cfg, point, runs_root, retained_seed, outputs_root)
    if retained_seed and not gen_dir.exists():
        # 被拒的初态留在扫描目录下，作为位置覆盖的边界证据。
        alt = rejection_dir(point, outputs_root)
        if alt.exists():
            gen_dir = alt
    row["gen_run"] = rel(gen_dir)
    state = stage_state(gen_dir)
    if state == "INCOMPLETE":
        return "REFUSED_INCOMPLETE"
    if state == "DONE":
        gen_rc = recorded_exit_code(gen_dir)
    elif not allow_execute:
        return "ABSENT"
    else:
        if time.monotonic() > deadline:
            return "BATCH_TIMEOUT"
        try:
            gen_rc = run_command(
                [sys.executable, "-m", "scripts.tools.launch_generation",
                 "--name", generation_name(cfg, point),
                 "--slack-weight-cap", str(cfg["slack_weight_cap"]),
                 "--translation", *[str(v) for v in point["translation"]]],
                log, cfg["timeouts"]["per_task_s"])
        except StageTimeout:
            return INFRASTRUCTURE_PREFIX + "TIMEOUT"
    row["generation_rc"] = gen_rc if gen_rc is not None else ""
    failure = stage_failure(gen_rc)
    if failure:
        return INFRASTRUCTURE_PREFIX + failure

    summary = load_object(gen_dir / "summary.json")
    if summary is None:
        return INFRASTRUCTURE_PREFIX + "NO_SUMMARY"
    if summary.get("status") in ("RUNNING", "STARTING"):
        return INFRASTRUCTURE_PREFIX + "INCOMPLETE"
    geom = load_object(gen_dir / "initial_geometry.json")

    if state == "DONE":
        problems = reuse_problems(point, cfg, gen_dir, summary, geom)
        if problems:
            row["error"] = "; ".join(problems)[:300]
            return "REFUSED_UNVERIFIED"

    describe_geometry(row, geom)
    row["generation_status"] = summary.get("status") or ""
    for key in ("completed_waypoints", "source_waypoints", "executed_actions"):
        if summary.get(key) is not None:
            row[key] = summary[key]
    states = recorded_state_count(gen_dir)
    if states is not None:
        row["actual_states"] = states
    if summary.get("wall_seconds") is not None:
        row["generation_wall_s"] = round(float(summary["wall_seconds"]), 2)
    if summary.get("error"):
        row["error"] = str(summary["error"])[:300]

    if geom is not None and geom.get("valid") is not True:
        return "GEOMETRY_REJECTED"
    if summary.get("status") not in EXECUTED_STATUSES:
        return "GENERATION_FAILED"
    return None


def scan_one(point, cfg, runs_root, log, deadline, by_order, sweep_root,
             retained_seed=None, outputs_root=None):
    row = blank_row(point)
    condition = point.get("condition")
    if condition:
        reference = by_order.get(condition["initial_geometry_valid_of_order"], {})
        if reference.get("initial_valid") is not True:
            row["outcome"] = "SKIPPED_CONDITION"
            return row

    failure = load_generation(row, point, cfg, runs_root, log, deadline, sweep_root, True,
                              retained_seed, outputs_root)
    if failure:
        row["outcome"] = failure
        return row

    gen_dir, _rep = run_dirs(cfg, point, runs_root, retained_seed, outputs_root)
    failure = run_offline_stages(row, point, cfg, runs_root, gen_dir, log, deadline,
                                 sweep_root, True, retained_seed, outputs_root)
    if failure:
        row["outcome"] = failure
    return row


def is_usable(row, video_path):
    """可用要求：最终判定通过、检查判定通过、生成与回放都有真实返回码、视频非空，
    并且凡是实际记录到的阶段退出码都必须是 0。

    阶段退出码只会来自真实观测——本次扫描里实跑，或读本次扫描自己的 ``stage_rcs.json``。
    复用来的运行在检查和验收阶段没有历史进程退出码（那两个脚本从来不写），
    所以对应字段留空，证据由写下的 JSON 判定承担。空字段明确表示"没观测到"，
    绝不能当成 0。
    """
    if row["final_overall"] != "PASS" or row["check_passed"] is not True:
        return False
    if row["generation_rc"] != 0 or row["replay_rc"] != 0:
        return False
    if not video_path.exists() or video_path.stat().st_size <= 0:
        return False
    for field in ("check_rc", "final_rc"):
        value = row[field]
        if value == "" or value is None:
            continue
        if value != 0:
            return False
    return True



def summarize(rows, planned):
    skipped = sum(1 for r in rows if r["outcome"] == "SKIPPED_CONDITION")
    attempted = [r for r in rows if r["outcome"] not in ("SKIPPED_CONDITION", "PENDING")]
    valid = [r for r in attempted if r["initial_valid"] is True]
    # 这里只统计执行完成，不看质量：新版 COMPLETED 或旧版 PASS。
    completed = [r for r in valid if r["generation_status"] in EXECUTED_STATUSES]
    usable = [r for r in rows if r["outcome"] == "USABLE"]
    return {
        "planned": planned,
        "attempted": len(attempted),
        "condition_skipped": skipped,
        "initial_valid": len(valid),
        "generation_completed_among_valid": len(completed),
        "final_usable": len(usable),
        "usable_over_attempted": (len(usable) / len(attempted)) if attempted else None,
        "usable_over_initial_valid": (len(usable) / len(valid)) if valid else None,
        "note": ("one run per position; these ratios are coverage checks, not sampled success rates. Execution completion (COMPLETED/legacy PASS) is not a quality verdict."),
    }


def write_outputs(sweep_root, cfg, rows, started, log_path, rebuild=False):
    counts = summarize(rows, len(cfg["points"]))
    results = {
        "sweep_id": cfg["sweep_id"],
        "config": "configs/ep543_position_sweep.json",
        "started_at": started,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "batch_log": rel(log_path),
        "counts": counts,
        "rows": rows,
    }
    (sweep_root / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with open(sweep_root / "results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    lines = [f"# {cfg['sweep_id']}", "",
             f"批次目录：`{rel(sweep_root)}/`；配置 `configs/ep543_position_sweep.json`。", "",
             "## 计数", "",
             f"- 计划 {counts['planned']} 点，尝试 {counts['attempted']}，条件跳过 {counts['condition_skipped']}",
             f"- 初态合法 {counts['initial_valid']}；其中执行完成 {counts['generation_completed_among_valid']}",
             f"- 最终可用 {counts['final_usable']}",
             f"- 可用/已尝试：{counts['usable_over_attempted']}；可用/合法初态：{counts['usable_over_initial_valid']}",
             "",
             ("可用要求：生成与回放的返回码为 0，记录检查 JSON 通过，MP4 存在且非空，"
              "最终验收 JSON 为 PASS；本次重建中检查与验收的退出码未落盘，故以其 JSON 判定为据。"
              if rebuild else
              "可用要求：最终验收 JSON 为 PASS，且生成、记录检查、独立回放、最终验收四个真实返回码均为 0，"
              "且记录检查 JSON 通过、MP4 存在且非空。"),
             "", "## 逐点", "",
             "「执行完成」只表示动作全部跑完，不代表接触合格；「离线检查」来自 validator 的",
             "`artifact_validation.json` 与 `contact_assessment.json`；「最终可用」要求四项俱备。",
             "",
             "| # | 标记 | 平移 | 结果 | 执行完成 | 离线检查 | 最终 | 动作 | 完成路点 | 初态 | 视频 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        check = ("通过" if row["check_passed"] is True
                 else "未通过" if row["check_passed"] is False else "-")
        final = row["final_overall"] or "-"
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {}/{} | {} | {} |".format(
            row["order"], row["tag"], row["translation"], row["outcome"],
            show(row["generation_status"]), check, show(final),
            show(row["executed_actions"]),
            show(row["completed_waypoints"]), show(row["source_waypoints"]),
            show(row["initial_valid"]), show(row["video"])))
    lines += ["", "失败产物原样留存，本轮不清理文件。"]
    if rebuild:
        lines += ["", "重建汇总：检查与最终验收的退出码没有落盘，这两项以 `artifact_validation.json` 的",
                  "`structure_and_mapping_passed` 与 `acceptance.json` 的 `overall` 为证据；",
                  "生成与回放的退出码仍读取各自运行目录里的 `exit_code`。"]
    lines.append("")
    (sweep_root / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return counts


def rebuild_rows(cfg, runs_root, sweep_root, retained_seed=None, outputs_root=None):
    """把每个点从磁盘既有文件重读一遍，什么也不执行。

    阶段顺序与判定和实跑完全一致，只是关掉了执行：缺的阶段记成 ``ABSENT`` 而不是去跑。
    如果 validator 留下的是中间态 ``INCOMPLETE``/``PENDING`` 验收，就记为"等待最终验收"，
    而不是当成被拒的运行。
    """
    rebuilt, by_order = [], {}

    def close(row, point):
        rebuilt.append(row)
        by_order[point["order"]] = row

    for point in sorted(cfg["points"], key=lambda p: p["order"]):
        row = blank_row(point)
        condition = point.get("condition")
        if condition:
            reference = by_order.get(condition["initial_geometry_valid_of_order"], {})
            if reference.get("initial_valid") is not True:
                row["outcome"] = "SKIPPED_CONDITION"
                close(row, point)
                continue

        failure = load_generation(row, point, cfg, runs_root, None, float("inf"),
                                  sweep_root, allow_execute=False,
                                  retained_seed=retained_seed, outputs_root=outputs_root)
        if failure:
            row["outcome"] = failure
            close(row, point)
            continue

        gen_dir, _rep = run_dirs(cfg, point, runs_root, retained_seed, outputs_root)
        failure = run_offline_stages(row, point, cfg, runs_root, gen_dir, None,
                                     float("inf"), sweep_root, allow_execute=False,
                                     retained_seed=retained_seed, outputs_root=outputs_root)
        if failure:
            row["outcome"] = failure
        close(row, point)
    return rebuilt
