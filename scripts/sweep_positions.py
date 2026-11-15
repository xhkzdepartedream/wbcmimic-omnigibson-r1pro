#!/usr/bin/env python3
"""Run one bounded ep543 cabinet-translation sweep through the existing entry points.

Sequential by necessity: one OmniGibson scene already uses several GB of the single
16 GB GPU. Each point is one generation run; every generation that reaches PASS is
structurally checked, independently replayed at 30 fps from a new process, and finally
accepted.

Two failure families are kept apart on purpose:

* A rejected initial placement, a waypoint timeout, a solver failure or a failed contact
  acceptance is a normal scientific outcome. The sweep records it and continues.
* A timed-out or signalled process, or a run that produced no readable ``summary.json``,
  is an infrastructure failure. The sweep records it and stops, so a broken environment
  cannot be mistaken for a rejected position.

Nothing here changes solver, physics, acceptance thresholds or the seed frames; it only
sequences the existing ``scripts.*`` entries and collects their files. Existing runs are
read, never re-run and never overwritten, and only after their recorded parameters match
the configured point.
"""
import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from wbog.project_paths import PROJECT, OUTPUTS, RUNS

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

# Outcomes that mean "the environment or the runner broke", not "this position failed".
INFRASTRUCTURE_PREFIX = "INFRASTRUCTURE_"


class StageTimeout(RuntimeError):
    """A stage exceeded its budget and its process tree was terminated."""


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def load_object(path):
    """Parsed JSON only when it is an object; a list or scalar counts as absent.

    ``[]`` is legal JSON, so parsing successfully says nothing about whether the file
    has the structure the sweep needs. Callers that require an object must use this.
    """
    value = load_json(path)
    return value if isinstance(value, dict) else None


def stage_failure(rc):
    """Infrastructure label for a stage exit code, or None for a normal result.

    The inner ``run_worker`` wraps each stage in GNU ``timeout``, so an exceeded budget
    arrives as 124 rather than an exception, and a signalled process may arrive as a
    negative code or as 128+signal. Neither may be mistaken for a scientific failure.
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
    """Persist a stage exit code in the sweep's own record (never in a run directory)."""
    if rc is None:
        return
    path = stage_rc_path(sweep_root)
    data = load_object(path) or {}
    entry = data.get(tag)
    data[tag] = entry if isinstance(entry, dict) else {}
    data[tag][field] = rc
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def recall_stage_rc(sweep_root, tag, field):
    """A recorded stage exit code, or None when this sweep never ran that stage."""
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
    """Render a value for the report: 0 stays 0, missing data becomes '-'."""
    if value is None or value == "":
        return "-"
    return str(value)


def stage_state(directory):
    """ABSENT / INCOMPLETE / DONE for one run directory.

    A non-empty ``exit_code`` plus ``summary.json`` is the only accepted completion
    marker; a bare directory is never treated as a finished stage.
    """
    directory = Path(directory)
    if not directory.exists():
        return "ABSENT"
    code = directory / "exit_code"
    if code.exists() and code.read_text(encoding="utf-8").strip():
        return "DONE" if (directory / "summary.json").exists() else "INCOMPLETE"
    return "INCOMPLETE"


def recorded_exit_code(directory):
    """The run's own exit code, or None when it was never written."""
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
    """Real state count from the saved trajectory, or None when nothing was recorded.

    A generation rejected before the first action has no ``trajectory.npz``; reporting
    ``actions + 1`` there would invent a state that was never produced.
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
    """Direct and transitive children of ``pid`` via /proc, without touching other trees."""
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
    """Terminate the process tree this sweep started, bounded and never anyone else's.

    The inner GNU ``timeout`` wrapper may put the worker in a different process group,
    so a group kill alone is not sufficient: descendants are enumerated from /proc and
    signalled explicitly as well.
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
    """Run one stage synchronously in its own session; on timeout kill its whole tree."""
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


# A generation/replay summary is a completion record now: COMPLETED means every target
# ran, not that quality passed. Legacy PASS means the old combined path ran and passed.
EXECUTED_STATUSES = ("COMPLETED", "PASS", "ACCEPTANCE_FAILED")


def read_quality(gen_dir):
    """Structure and contact verdicts from the validator's offline products.

    ``validate_trajectory`` writes ``artifact_validation.json``, ``contact_assessment.json``
    and an intermediate ``acceptance.json``; older runs additionally carry
    ``contact_metrics.json``. Nothing here recomputes a verdict.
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
    """True when the validator left its explicit "finalizer not run yet" marker."""
    return (acceptance is not None
            and acceptance.get("overall") == "INCOMPLETE"
            and acceptance.get("independent_replay") == "PENDING")


def reuse_problems(point, cfg, out, summary, geom):
    """Reasons an existing run may not be reused. Empty list means it is verified.

    A run rejected before the first action never produced ``wbc_config.json``, so the
    solver configuration is only required once the initial placement actually passed.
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

    # Solver configuration is only optional for a failure that was rejected in the
    # initial placement and never reached the solver. A PASS run, a run with executed
    # actions, a run with a written solver config, or a run whose geometry file is
    # missing all count as having entered the solver.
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
    """Where this point's generation and replay live.

    Default is the live layout ``outputs/runs/<prefix>_generate_<tag>_scan``. With
    ``retained_seed`` set the point is read from the promoted layout
    ``outputs/retained/<seed>/<tag>/{generation,replay}`` instead.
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
    """Offline check, contact verdict, independent replay, final acceptance.

    Returns None when the row's outcome has been set, otherwise the terminal outcome
    string. With ``allow_execute=False`` nothing is started: a missing stage becomes
    ``ABSENT`` instead of being run, which is what ``--rebuild`` needs.
    """
    tag = point["tag"]
    validation_path = gen_dir / "artifact_validation.json"
    acceptance_path = gen_dir / "acceptance.json"

    # --- offline check: structure plus contact, from the validator's own files ---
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
                [sys.executable, "-m", "scripts.validate_trajectory", str(gen_dir)],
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
    # A missing verdict is missing evidence, not a failed check: an unreadable or
    # malformed validator product must not be reported as a quality rejection.
    if quality["structure"] is None:
        return INFRASTRUCTURE_PREFIX + "NO_EVIDENCE"
    if quality["structure"] is not True:
        return "CHECK_STRUCTURE_FAILED"
    if quality["contact"] is None or quality["closed"] is None:
        return INFRASTRUCTURE_PREFIX + "NO_EVIDENCE"
    # A completed trajectory whose contact assessment fails is a quality rejection:
    # the run directory and its trajectory stay on disk, and later positions continue.
    if quality["contact"] is not True or quality["closed"] is not True:
        return "CHECK_CONTACT_FAILED"

    # --- independent replay ------------------------------------------------------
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
                [sys.executable, "-m", "scripts.launch_generation",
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

    # --- final acceptance --------------------------------------------------------
    # The validator always writes an intermediate acceptance.json with
    # overall=INCOMPLETE / independent_replay=PENDING. That marker means "finalizer not
    # run yet" and must lead to the finalizer, not to a rejection.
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
                [sys.executable, "-m", "scripts.finalize_acceptance",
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
    """Load (or produce) one generation and fill the record fields up to the geometry
    verdict. Returns a terminal outcome string, or None to continue to the offline stages.
    """
    gen_dir, _rep_dir = run_dirs(cfg, point, runs_root, retained_seed, outputs_root)
    if retained_seed and not gen_dir.exists():
        # A rejected placement is kept under the sweep folder as boundary evidence.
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
                [sys.executable, "-m", "scripts.launch_generation",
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
    """Usable needs the final verdict, the check verdict, real generation and replay
    codes, a non-empty video, and every stage code that was actually recorded must be 0.

    A stage code is only ever filled in from a real observation (a live run in this
    sweep) or from this sweep's own ``stage_rcs.json``. A reused run has no historical
    process exit code for the check or acceptance stage - those scripts never wrote one
    - so that field stays empty and the written JSON verdict carries the evidence. An
    empty field is an explicit "not observed", never a stand-in zero.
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
    # Execution completion, not quality: COMPLETED (new) or legacy PASS.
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
    """Re-read every point from the files already on disk, executing nothing.

    Uses the same stage sequence and the same verdicts as a live sweep, with execution
    disabled: a missing stage becomes ``ABSENT`` rather than being run. Points whose
    validator left the intermediate ``INCOMPLETE``/``PENDING`` acceptance are reported as
    waiting for the finalizer, not as rejected runs.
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--sweep-root", type=Path, default=None)
    ap.add_argument("--runs-root", type=Path, default=None,
                    help="override outputs/runs (isolated tests only)")
    ap.add_argument("--only", nargs="*", default=None, help="limit to these tags")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, touch nothing")
    ap.add_argument("--rebuild", action="store_true",
                    help="re-read existing files only; start no stage and rewrite no run")
    ap.add_argument("--retained-seed", default=None,
                    help="read the promoted layout outputs/retained/<seed>/<tag>/...")
    ap.add_argument("--outputs-root", type=Path, default=None)
    args = ap.parse_args()
    if args.retained_seed and not args.rebuild:
        ap.error("--retained-seed requires --rebuild; new experiments use outputs/runs")

    cfg = load_json(args.config)
    if not cfg or "points" not in cfg:
        sys.exit(f"Invalid config: {args.config}")
    sweep_root = args.sweep_root or (RUNS / cfg["sweep_id"])
    runs_root = args.runs_root or RUNS
    points = sorted(cfg["points"], key=lambda p: p["order"])
    if args.only:
        points = [p for p in points if p["tag"] in set(args.only)]

    if args.dry_run:
        for p in points:
            print(p["order"], p["tag"], p["translation"], p["condition"])
        return 0

    sweep_root.mkdir(parents=True, exist_ok=True)
    (sweep_root / "config_snapshot.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    log_path = sweep_root / "batch.log"
    started = time.strftime("%Y-%m-%dT%H:%M:%S")

    if args.rebuild:
        rows = rebuild_rows(cfg, runs_root, sweep_root,
                            retained_seed=args.retained_seed,
                            outputs_root=args.outputs_root)
        counts = write_outputs(sweep_root, cfg, rows, started, log_path, rebuild=True)
        print(json.dumps({"mode": "rebuild", "counts": counts,
                          "sweep_root": rel(sweep_root)}, indent=2), flush=True)
        return 0

    (sweep_root / "batch.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    deadline = time.monotonic() + cfg["timeouts"]["batch_s"]

    rows, by_order = [], {}
    batch_failure = ""
    for point in points:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"\n=== point {point['order']} {point['tag']} {point['translation']}\n")
        row = scan_one(point, cfg, runs_root, log_path, deadline, by_order, sweep_root,
                       retained_seed=args.retained_seed, outputs_root=args.outputs_root)
        rows.append(row)
        by_order[point["order"]] = row
        # Stop on infrastructure problems and on refusal to reuse an existing run:
        # neither may be silently reported as a position result.
        if row["outcome"].startswith(INFRASTRUCTURE_PREFIX) or \
                row["outcome"] in ("REFUSED_INCOMPLETE", "REFUSED_UNVERIFIED", "BATCH_TIMEOUT"):
            batch_failure = row["outcome"]
            break
        write_outputs(sweep_root, cfg, rows, started, log_path)

    counts = write_outputs(sweep_root, cfg, rows, started, log_path)
    (sweep_root / "exit_code").write_text(("1" if batch_failure else "0") + "\n", encoding="utf-8")
    print(json.dumps({"counts": counts, "batch_failure": batch_failure,
                      "sweep_root": rel(sweep_root)}, indent=2), flush=True)
    return 1 if batch_failure else 0


if __name__ == "__main__":
    sys.exit(main())
