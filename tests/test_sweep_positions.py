"""Sweep orchestration tests: classification, sequencing, resume and process cleanup.

Every simulation stage is replaced by a fake runner that fabricates exactly the files the
real script would leave behind. This exercises what the sweep decides, not the
simulator. The one test that really spawns processes only runs a short sleep worker, so
no OmniGibson instance is ever created.
"""
import contextlib
import io as _io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from scripts import sweep_positions as sweep  # noqa: E402

BASE = {
    "sweep_id": "test_sweep",
    "run_prefix": "20261114_ep543_drawer",
    "slack_weight_cap": 1000.0,
    "timeouts": {"per_task_s": 60, "batch_s": 600},
    "video": {"frame_stride": 1, "width": 1024, "height": 768},
    "source": {"episode": 543, "instance": 188, "start_frame": 4451, "end_frame": 4919,
               "waypoints": 468},
    "points": [
        {"order": 1, "tag": "xplus2cm", "translation": [0.02, 0, 0], "condition": None},
        {"order": 2, "tag": "yminus2cm", "translation": [0, -0.02, 0], "condition": None},
        {"order": 3, "tag": "yplus5cm", "translation": [0, 0.05, 0], "condition": None},
        {"order": 4, "tag": "xminus8cm", "translation": [-0.08, 0, 0], "condition": None},
        {"order": 5, "tag": "xminus10cm", "translation": [-0.1, 0, 0], "condition": None},
        {"order": 6, "tag": "xminus5cm_yplus5cm", "translation": [-0.05, 0.05, 0], "condition": None},
        {"order": 7, "tag": "xplus3p5cm", "translation": [0.035, 0, 0],
         "condition": {"initial_geometry_valid_of_order": 1}},
        {"order": 8, "tag": "yminus5cm", "translation": [0, -0.05, 0],
         "condition": {"initial_geometry_valid_of_order": 2}},
    ],
}

GEOM_REJECT = dict(valid=False, reason="NEW_EXTERNAL_OVERLAP", gen_rc=1, status="FAILED", actions=0)
REL_REJECT = dict(valid=False, reason="INITIAL_RELATION_OR_STATE_CHANGED", gen_rc=1,
                  status="FAILED", actions=0)
# New interface: COMPLETED means every target ran; quality comes from the offline check.
FULL_PASS = dict(valid=True, gen_rc=0, status="COMPLETED", actions=777, waypoints=468,
                 structure=True, contact=True, closed=True, final="PASS")
GEN_FAIL = dict(valid=True, gen_rc=1, status="FAILED", actions=12, waypoints=3,
                error="RuntimeError('WAYPOINT_TIME_LIMIT')")
CHECK_FAIL = dict(valid=True, gen_rc=0, status="COMPLETED", actions=777, waypoints=468,
                  structure=False, contact=True, closed=True)
CONTACT_FAIL = dict(valid=True, gen_rc=0, status="COMPLETED", actions=777, waypoints=468,
                    structure=True, contact=False, closed=True)
FINAL_FAIL = dict(valid=True, gen_rc=0, status="COMPLETED", actions=777, waypoints=468,
                  structure=True, contact=True, closed=True, final="FAIL")


def tag_of(directory):
    return Path(directory).name.split("_generate_")[1].rsplit("_scan", 1)[0]


CONTACT_METRICS = {"assessment_criterion": "r05_contact_following_v1",
                   "accepted_interval": {"duration_s": 1.07, "base_net_m": 0.074,
                                         "drawer_progress_m": 0.065, "arm_net_rad": 0.054,
                                         "hand_drawer_drift_m": 0.0099,
                                         "base_drawer_simultaneous_s": 1.0}}


def make_runner(scenario, runs_root, calls):
    """Fabricate exactly the files the current real stages leave behind.

    The generator and replay write only completion records: status=COMPLETED, no contact
    metrics and no contact_coordination. The validator owns the contact verdict and the
    intermediate acceptance.json (INCOMPLETE / PENDING). The finalizer writes the final
    PASS/FAIL.
    """

    def fake_run_command(cmd, log_path, timeout_s):
        argv = [str(c) for c in cmd]
        calls.append(argv)
        module = argv[argv.index("-m") + 1]

        def arg(flag):
            return argv[argv.index(flag) + 1]

        if module == "scripts.launch_generation":
            name = arg("--name")
            out = runs_root / name
            out.mkdir(parents=True, exist_ok=True)
            if "--replay-input" in argv:
                gen_dir = Path(arg("--replay-input"))
                spec = scenario[tag_of(gen_dir)]
                summary = json.loads((gen_dir / "summary.json").read_text())
                (out / "summary.json").write_text(json.dumps({
                    "status": spec.get("replay_status", "COMPLETED"), "input": str(gen_dir),
                    "executed_actions": summary["executed_actions"], "wall_seconds": 188.0,
                    "samples": [{"base_position_error_m": 0.001,
                                 "base_orientation_error_rad": 0.001,
                                 "cabinet_joint_max_error_m": 0.001}]}))
                if not spec.get("no_video"):
                    (out / "contact_rollout.mp4").write_bytes(b"fake-mp4")
                rc = spec.get("replay_rc", 0)
                (out / "exit_code").write_text(f"{rc}\n")
                return rc
            spec = scenario[tag_of(out)]
            (out / "initial_geometry.json").write_text(json.dumps({
                "valid": spec["valid"], "reason": spec.get("reason"),
                "translation": spec.get("translation", [0.0, 0.0, 0.0]),
                "new_external_overlaps": [["a", "b"]] * (2 if spec.get("reason") ==
                                                        "NEW_EXTERNAL_OVERLAP" else 0),
                "lost_inside": [], "settled_root_error_m": 1e-7,
                "settled_joint_change": 0.0007}))
            if spec.get("non_object_summary"):
                (out / "summary.json").write_text("[]")
            elif not spec.get("no_summary"):
                (out / "summary.json").write_text(json.dumps({
                    "status": spec["status"], "executed_actions": spec["actions"],
                    "completed_waypoints": spec.get("waypoints", 0), "source_waypoints": 468,
                    "wall_seconds": 109.5 if spec["actions"] == 0 else 247.7,
                    "stage": "WBC_AUGMENTATION",
                    "closed_predicate": bool(spec.get("closed")),
                    "translation": spec.get("translation", [0.0, 0.0, 0.0]),
                    "source_start_frame": 4451, "source_end_frame": 4919,
                    "error": spec.get("error")}))
            if spec["actions"] > 0:
                np.savez(out / "trajectory.npz",
                         base=np.zeros((spec["actions"] + 1, 4, 4)))
            if spec.get("wbc_config", True) and spec["valid"]:
                (out / "wbc_config.json").write_text(json.dumps(
                    {"slack_weight_cap": spec.get("slack_weight_cap", 1000.0),
                     "dt": 1 / 30}))
            (out / "exit_code").write_text(f"{spec['gen_rc']}\n")
            return spec["gen_rc"]

        if module == "scripts.validate_trajectory":
            spec = scenario[tag_of(argv[-1])]
            run = Path(argv[-1])
            if spec.get("non_object_validation"):
                (run / "artifact_validation.json").write_text("[]")
                (run / "acceptance.json").write_text(json.dumps(
                    {"overall": "INCOMPLETE", "independent_replay": "PENDING"}))
                return spec.get("check_rc", 0)
            metrics = dict(CONTACT_METRICS, passed=bool(spec.get("contact")),
                           subtask_closed=bool(spec.get("closed")))
            (run / "contact_assessment.json").write_text(json.dumps(metrics))
            (run / "artifact_validation.json").write_text(json.dumps({
                "structure_and_mapping_passed": bool(spec.get("structure")),
                "subtask_closed": bool(spec.get("closed")),
                "strict_contact_coordination": bool(spec.get("contact")),
                "assessment_criterion": "r05_contact_following_v1",
                "contact_assessment": metrics}))
            # The real validator always leaves this intermediate verdict.
            (run / "acceptance.json").write_text(json.dumps({
                "artifact": bool(spec.get("structure")),
                "subtask_closed": bool(spec.get("closed")),
                "strict_contact": bool(spec.get("contact")),
                "independent_replay": "PENDING", "overall": "INCOMPLETE"}))
            return spec.get("check_rc", 0)

        if module == "scripts.finalize_acceptance":
            spec = scenario[tag_of(arg("--generation"))]
            overall = spec.get("final", "FAIL")
            (Path(arg("--generation")) / "acceptance.json").write_text(json.dumps({
                "overall": overall,
                "checks": {"structure_and_action_mapping": bool(spec.get("structure")),
                           "independent_action_replay": overall == "PASS",
                           "strict_contact_coordination": overall == "PASS"}}))
            return spec.get("final_rc", 0 if overall == "PASS" else 1)

        raise AssertionError(f"unexpected stage: {module}")

    return fake_run_command


def run_sweep(tmp, scenario, only=None):
    runs_root = tmp / "runs"
    sweep_root = tmp / "sweep"
    runs_root.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp / "cfg.json"
    cfg_path.write_text(json.dumps(BASE))
    calls = []
    fake = make_runner(scenario, runs_root, calls)
    argv = ["sweep_positions", "--config", str(cfg_path),
            "--sweep-root", str(sweep_root), "--runs-root", str(runs_root)]
    if only:
        argv += ["--only", *only]
    buffer = _io.StringIO()
    with mock.patch.object(sys, "argv", argv), \
         mock.patch.object(sweep, "run_command", side_effect=fake), \
         contextlib.redirect_stdout(buffer):
        rc = sweep.main()
    results = json.loads((sweep_root / "results.json").read_text())
    return rc, results, calls, runs_root, sweep_root


def pid_alive(pid):
    """Alive and not a zombie."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1][0]
    except OSError:
        return False
    return state != "Z"


SLOW_WORKER = """
import os, subprocess, sys, time
from pathlib import Path
grand = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
Path(sys.argv[1]).write_text(f"{os.getpid()} {grand.pid}")
time.sleep(120)
"""


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="wbog_sweep_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    # --- classification and statistics -------------------------------------------

    def test_full_classification_and_statistics(self):
        scenario = {"xplus2cm": GEOM_REJECT, "yminus2cm": REL_REJECT, "yplus5cm": FULL_PASS,
                    "xminus8cm": GEN_FAIL, "xminus10cm": CHECK_FAIL,
                    "xminus5cm_yplus5cm": FINAL_FAIL}
        rc, results, _calls, _runs, sweep_root = run_sweep(self.tmp, scenario)
        self.assertEqual(rc, 0)
        rows = {r["tag"]: r for r in results["rows"]}
        self.assertEqual(rows["xplus2cm"]["outcome"], "GEOMETRY_REJECTED")
        self.assertEqual(rows["xplus2cm"]["new_overlaps"], 2)
        self.assertEqual(rows["yminus2cm"]["initial_reason"], "INITIAL_RELATION_OR_STATE_CHANGED")
        self.assertEqual(rows["yplus5cm"]["outcome"], "USABLE")
        self.assertEqual(rows["xminus8cm"]["outcome"], "GENERATION_FAILED")
        self.assertEqual(rows["xminus10cm"]["outcome"], "CHECK_STRUCTURE_FAILED")
        self.assertEqual(rows["xminus5cm_yplus5cm"]["outcome"], "FINAL_FAILED")

        counts = results["counts"]
        self.assertEqual(counts["planned"], 8)
        self.assertEqual(counts["attempted"], 6)
        self.assertEqual(counts["condition_skipped"], 2)
        self.assertEqual(counts["initial_valid"], 4)
        self.assertEqual(counts["generation_completed_among_valid"], 3)
        self.assertEqual(counts["final_usable"], 1)
        self.assertAlmostEqual(counts["usable_over_attempted"], 1 / 6)
        self.assertAlmostEqual(counts["usable_over_initial_valid"], 1 / 4)

        for name in ("results.json", "results.csv", "report.md", "batch.log",
                     "config_snapshot.json", "batch.pid", "exit_code"):
            self.assertTrue((sweep_root / name).exists(), name)

    def test_no_trajectory_means_null_states_not_one(self):
        scenario = {"xplus2cm": GEOM_REJECT, "yminus2cm": REL_REJECT, "yplus5cm": FULL_PASS,
                    "xminus8cm": GEOM_REJECT, "xminus10cm": GEOM_REJECT,
                    "xminus5cm_yplus5cm": GEOM_REJECT}
        _rc, results, _c, _r, _s = run_sweep(self.tmp, scenario)
        rows = {r["tag"]: r for r in results["rows"]}
        for tag in ("xplus2cm", "xminus8cm", "xminus10cm"):
            self.assertEqual(rows[tag]["actual_states"], "",
                             f"{tag} executed no action and has no trajectory")
            self.assertEqual(rows[tag]["executed_actions"], 0)
        self.assertEqual(rows["yplus5cm"]["actual_states"], 778)

    def test_report_keeps_zero_values_visible(self):
        scenario = {"xplus2cm": GEOM_REJECT, "yminus2cm": REL_REJECT, "yplus5cm": FULL_PASS,
                    "xminus8cm": GEOM_REJECT, "xminus10cm": GEOM_REJECT,
                    "xminus5cm_yplus5cm": GEOM_REJECT}
        _rc, _results, _c, _r, sweep_root = run_sweep(self.tmp, scenario)
        report = (sweep_root / "report.md").read_text()
        rejected = [line for line in report.splitlines() if "| xplus2cm |" in line][0]
        self.assertIn("| 0 |", rejected, "a zero action count must print as 0")

    # --- reuse verification -------------------------------------------------------

    def _seed_done(self, runs_root, tag, summary_extra, geom=None, wbc=True, exit_code=1):
        out = runs_root / f"20261114_ep543_drawer_generate_{tag}_scan"
        out.mkdir(parents=True, exist_ok=True)
        base = {"status": "FAILED", "translation": [0.02, 0.0, 0.0],
                "source_start_frame": 4451, "source_end_frame": 4919,
                "executed_actions": 0, "completed_waypoints": 0, "source_waypoints": 468,
                "wall_seconds": 109.5}
        base.update(summary_extra)
        (out / "summary.json").write_text(json.dumps(base))
        if geom is not None:
            (out / "initial_geometry.json").write_text(json.dumps(geom))
        if wbc:
            (out / "wbc_config.json").write_text(json.dumps({"slack_weight_cap": 1000.0}))
        (out / "exit_code").write_text(f"{exit_code}\n")
        return out

    def test_reused_run_reports_its_real_exit_code(self):
        runs_root = self.tmp / "runs"
        self._seed_done(runs_root, "xplus2cm", {},
                        geom={"valid": False, "reason": "NEW_EXTERNAL_OVERLAP",
                              "new_external_overlaps": [["a", "b"]], "lost_inside": []},
                        wbc=False, exit_code=1)
        scenario = {"xplus2cm": GEOM_REJECT}
        _rc, results, calls, _r, _s = run_sweep(self.tmp, scenario, only=["xplus2cm"])
        row = results["rows"][0]
        self.assertEqual(row["outcome"], "GEOMETRY_REJECTED")
        self.assertEqual(row["generation_rc"], 1, "the run's own exit_code must be read")
        self.assertEqual(calls, [], "a completed run must not be executed again")

    def test_geometry_rejected_reuse_does_not_require_wbc_config(self):
        runs_root = self.tmp / "runs"
        self._seed_done(runs_root, "xplus2cm", {},
                        geom={"valid": False, "reason": "NEW_EXTERNAL_OVERLAP",
                              "new_external_overlaps": [], "lost_inside": []},
                        wbc=False)
        scenario = {"xplus2cm": GEOM_REJECT}
        _rc, results, _c, _r, _s = run_sweep(self.tmp, scenario, only=["xplus2cm"])
        self.assertEqual(results["rows"][0]["outcome"], "GEOMETRY_REJECTED")

    def test_missing_translation_refuses_reuse(self):
        runs_root = self.tmp / "runs"
        out = runs_root / "20261114_ep543_drawer_generate_xplus2cm_scan"
        out.mkdir(parents=True)
        (out / "summary.json").write_text(json.dumps(
            {"status": "FAILED", "source_start_frame": 4451, "source_end_frame": 4919}))
        (out / "exit_code").write_text("1\n")
        scenario = {"xplus2cm": GEOM_REJECT}
        rc, results, calls, _r, _s = run_sweep(self.tmp, scenario, only=["xplus2cm"])
        self.assertEqual(results["rows"][0]["outcome"], "REFUSED_UNVERIFIED")
        self.assertIn("translation", results["rows"][0]["error"])
        self.assertEqual(rc, 1)
        self.assertEqual(calls, [])

    def test_solver_run_without_wbc_config_refuses_reuse(self):
        runs_root = self.tmp / "runs"
        self._seed_done(runs_root, "yplus5cm",
                        {"status": "PASS", "executed_actions": 777, "translation": [0, 0.05, 0]},
                        geom={"valid": True, "new_external_overlaps": [], "lost_inside": []},
                        wbc=False, exit_code=0)
        scenario = {"yplus5cm": FULL_PASS}
        rc, results, calls, _r, _s = run_sweep(self.tmp, scenario, only=["yplus5cm"])
        self.assertEqual(results["rows"][0]["outcome"], "REFUSED_UNVERIFIED")
        self.assertIn("wbc_config", results["rows"][0]["error"])
        self.assertEqual(rc, 1)
        self.assertEqual(calls, [])

    def test_different_slack_weight_cap_refuses_reuse(self):
        runs_root = self.tmp / "runs"
        self._seed_done(runs_root, "yplus5cm",
                        {"status": "PASS", "executed_actions": 777, "translation": [0, 0.05, 0]},
                        geom={"valid": True, "new_external_overlaps": [], "lost_inside": []},
                        exit_code=0)
        (runs_root / "20261114_ep543_drawer_generate_yplus5cm_scan" /
         "wbc_config.json").write_text(json.dumps({"slack_weight_cap": 10.0}))
        scenario = {"yplus5cm": FULL_PASS}
        _rc, results, _c, _r, _s = run_sweep(self.tmp, scenario, only=["yplus5cm"])
        self.assertEqual(results["rows"][0]["outcome"], "REFUSED_UNVERIFIED")
        self.assertIn("slack_weight_cap", results["rows"][0]["error"])

    # --- infrastructure failures --------------------------------------------------

    def test_missing_summary_stops_the_batch(self):
        scenario = {"xplus2cm": GEOM_REJECT,
                    "yminus2cm": dict(valid=True, gen_rc=0, status="PASS", actions=0,
                                      no_summary=True)}
        rc, results, calls, _r, sweep_root = run_sweep(self.tmp, scenario)
        rows = results["rows"]
        self.assertEqual(rows[-1]["outcome"], "INFRASTRUCTURE_NO_SUMMARY")
        self.assertEqual(rc, 1)
        self.assertEqual((sweep_root / "exit_code").read_text().strip(), "1")
        # No point after the broken one may have been started.
        started = [c[c.index("--name") + 1] for c in calls if "--name" in c]
        self.assertNotIn("20261114_ep543_drawer_generate_yplus5cm_scan", started)

    def test_nonzero_replay_exit_code_blocks_usable(self):
        scenario = {"xplus2cm": GEOM_REJECT, "yminus2cm": GEOM_REJECT,
                    "yplus5cm": dict(FULL_PASS, replay_rc=1)}
        _rc, results, _c, _r, _s = run_sweep(self.tmp, scenario, only=["yplus5cm"])
        row = {r["tag"]: r for r in results["rows"]}["yplus5cm"]
        self.assertEqual(row["final_overall"], "PASS")
        self.assertEqual(row["replay_rc"], 1)
        self.assertEqual(row["outcome"], "FINAL_FAILED")

    def test_missing_video_blocks_usable(self):
        scenario = {"xplus2cm": GEOM_REJECT, "yminus2cm": GEOM_REJECT,
                    "yplus5cm": dict(FULL_PASS, no_video=True)}
        _rc, results, _c, _r, _s = run_sweep(self.tmp, scenario, only=["yplus5cm"])
        row = {r["tag"]: r for r in results["rows"]}["yplus5cm"]
        self.assertEqual(row["final_overall"], "PASS")
        self.assertEqual(row["video"], "")
        self.assertEqual(row["outcome"], "FINAL_FAILED")

    def test_generation_failure_continues_to_next_point(self):
        scenario = {"xplus2cm": GEN_FAIL, "yminus2cm": FULL_PASS}
        rc, results, calls, _r, _s = run_sweep(self.tmp, scenario, only=["xplus2cm", "yminus2cm"])
        self.assertEqual(rc, 0, "a normal generation failure is not an infrastructure stop")
        rows = {r["tag"]: r for r in results["rows"]}
        self.assertEqual(rows["xplus2cm"]["outcome"], "GENERATION_FAILED")
        self.assertEqual(rows["yminus2cm"]["outcome"], "USABLE")

    def test_incomplete_directory_is_refused_not_overwritten(self):
        runs_root = self.tmp / "runs"
        stale = runs_root / "20261114_ep543_drawer_generate_yplus5cm_scan"
        stale.mkdir(parents=True)
        marker = stale / "partial.txt"
        marker.write_text("keep me")
        scenario = {"xplus2cm": GEOM_REJECT, "yminus2cm": GEOM_REJECT,
                    "yplus5cm": FULL_PASS}
        rc, results, calls, _runs, sweep_root = run_sweep(self.tmp, scenario, only=["yplus5cm"])
        self.assertEqual(rc, 1)
        self.assertEqual(results["rows"][0]["outcome"], "REFUSED_INCOMPLETE")
        self.assertEqual(marker.read_text(), "keep me")
        self.assertEqual((sweep_root / "exit_code").read_text().strip(), "1")
        self.assertFalse(any("--replay-input" in c for c in calls))


    # --- second review: no fabricated stage codes, stricter reuse, rc classification ---

    def _seed_reusable_pass(self, runs_root, tag="yplus5cm", *, geometry=True, wbc=True):
        gen = runs_root / f"20261114_ep543_drawer_generate_{tag}_scan"
        rep = runs_root / f"20261114_ep543_drawer_replay_{tag}_scan"
        gen.mkdir(parents=True)
        rep.mkdir(parents=True)
        (gen / "summary.json").write_text(json.dumps({
            "status": "PASS", "translation": [0.0, 0.05, 0.0],
            "source_start_frame": 4451, "source_end_frame": 4919,
            "executed_actions": 777, "completed_waypoints": 468,
            "source_waypoints": 468, "wall_seconds": 247.7}))
        if geometry:
            (gen / "initial_geometry.json").write_text(json.dumps(
                {"valid": True, "new_external_overlaps": [], "lost_inside": []}))
        if wbc:
            (gen / "wbc_config.json").write_text(json.dumps({"slack_weight_cap": 1000.0}))
        np.savez(gen / "trajectory.npz", base=np.zeros((778, 4, 4)))
        (gen / "contact_assessment.json").write_text(json.dumps(
            dict(CONTACT_METRICS, passed=True, subtask_closed=True)))
        (gen / "artifact_validation.json").write_text(json.dumps(
            {"structure_and_mapping_passed": True, "subtask_closed": True,
             "strict_contact_coordination": True,
             "assessment_criterion": "r05_contact_following_v1"}))
        (gen / "acceptance.json").write_text(json.dumps(
            {"overall": "PASS", "checks": {"structure_and_action_mapping": True}}))
        (gen / "exit_code").write_text("0\n")
        (rep / "summary.json").write_text(json.dumps(
            {"status": "PASS", "input": str(gen), "executed_actions": 777,
             "wall_seconds": 188.0}))
        (rep / "contact_rollout.mp4").write_bytes(b"fake-mp4")
        (rep / "exit_code").write_text("0\n")
        return gen, rep

    def test_reuse_without_stage_codes_does_not_invent_zero(self):
        runs_root = self.tmp / "runs"
        self._seed_reusable_pass(runs_root)
        scenario = {"yplus5cm": FULL_PASS}
        rc, results, calls, _r, _s = run_sweep(self.tmp, scenario, only=["yplus5cm"])
        row = results["rows"][0]
        self.assertEqual(row["outcome"], "USABLE",
                         "the four accepted trajectories must stay valid")
        self.assertEqual(row["check_rc"], "", "no historical check code may be invented")
        self.assertEqual(row["final_rc"], "", "no historical acceptance code may be invented")
        self.assertNotEqual(row["check_rc"], 0)
        self.assertNotEqual(row["final_rc"], 0)
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [], "nothing may be re-run to fill the gap")

    def test_reused_stage_codes_come_from_this_sweeps_own_record(self):
        runs_root = self.tmp / "runs"
        self._seed_reusable_pass(runs_root)
        sweep_root = self.tmp / "sweep"
        sweep_root.mkdir(parents=True, exist_ok=True)
        (sweep_root / "stage_rcs.json").write_text(json.dumps(
            {"yplus5cm": {"check_rc": 0, "final_rc": 7}}))
        scenario = {"yplus5cm": FULL_PASS}
        rc, results, _c, _r, _s = run_sweep(self.tmp, scenario, only=["yplus5cm"])
        row = results["rows"][0]
        self.assertEqual(row["check_rc"], 0)
        self.assertEqual(row["final_rc"], 7)
        self.assertEqual(row["outcome"], "FINAL_FAILED",
                         "a recorded non-zero acceptance code disqualifies the run")
        self.assertEqual(rc, 0)

    def test_pass_run_without_geometry_file_still_needs_solver_config(self):
        runs_root = self.tmp / "runs"
        self._seed_reusable_pass(runs_root, geometry=False, wbc=False)
        scenario = {"yplus5cm": FULL_PASS}
        rc, results, calls, _r, _s = run_sweep(self.tmp, scenario, only=["yplus5cm"])
        row = results["rows"][0]
        self.assertEqual(row["outcome"], "REFUSED_UNVERIFIED")
        self.assertIn("wbc_config", row["error"])
        self.assertEqual(rc, 1)
        self.assertEqual(calls, [])

    def test_inner_timeout_code_124_stops_the_batch(self):
        scenario = {"xplus2cm": GEOM_REJECT,
                    "yminus2cm": dict(valid=True, gen_rc=124, status="FAILED", actions=40,
                                      waypoints=2, error="intermediate")}
        rc, results, calls, _r, sweep_root = run_sweep(self.tmp, scenario)
        self.assertEqual(results["rows"][-1]["outcome"], "INFRASTRUCTURE_TIMEOUT")
        self.assertEqual(rc, 1)
        self.assertEqual((sweep_root / "exit_code").read_text().strip(), "1")
        started = [c[c.index("--name") + 1] for c in calls if "--name" in c]
        self.assertNotIn("20261114_ep543_drawer_generate_yplus5cm_scan", started)

    def test_signal_exit_on_replay_stops_the_batch(self):
        scenario = {"xplus2cm": GEOM_REJECT, "yminus2cm": GEOM_REJECT,
                    "yplus5cm": dict(FULL_PASS, replay_rc=-15), "xminus8cm": FULL_PASS}
        rc, results, calls, _r, _s = run_sweep(self.tmp, scenario,
                                               only=["yplus5cm", "xminus8cm"])
        row = {r["tag"]: r for r in results["rows"]}["yplus5cm"]
        self.assertEqual(row["outcome"], "INFRASTRUCTURE_SIGNAL")
        self.assertEqual(rc, 1)
        started = [c[c.index("--name") + 1] for c in calls if "--name" in c]
        self.assertFalse(any("xminus8cm" in name for name in started))

    def test_non_object_summary_is_not_accepted(self):
        scenario = {"xplus2cm": dict(valid=True, gen_rc=0, non_object_summary=True,
                                     status="PASS", actions=0)}
        rc, results, _c, _r, _s = run_sweep(self.tmp, scenario, only=["xplus2cm"])
        self.assertEqual(results["rows"][0]["outcome"], "INFRASTRUCTURE_NO_SUMMARY")
        self.assertEqual(rc, 1)

    def test_non_object_validation_is_not_evidence(self):
        scenario = {"xplus2cm": dict(valid=True, gen_rc=0, status="PASS", actions=777,
                                     waypoints=468, check_passed=True,
                                     non_object_validation=True)}
        rc, results, _c, _r, _s = run_sweep(self.tmp, scenario, only=["xplus2cm"])
        self.assertEqual(results["rows"][0]["outcome"], "INFRASTRUCTURE_NO_EVIDENCE")
        self.assertEqual(rc, 1)

    def test_malformed_validation_with_contact_evidence_is_infrastructure_failure(self):
        gen, _rep = self._seed_reusable_pass(self.tmp / "runs")
        (gen / "artifact_validation.json").write_text("[]")
        before = (gen / "trajectory.npz").read_bytes()
        rc, results, calls, _r, _s = run_sweep(self.tmp, {"yplus5cm": FULL_PASS},
                                               only=["yplus5cm"])
        self.assertEqual(results["rows"][0]["outcome"], "INFRASTRUCTURE_NO_EVIDENCE")
        self.assertEqual(rc, 1)
        self.assertEqual(calls, [])
        self.assertEqual((gen / "trajectory.npz").read_bytes(), before)

    def test_running_summary_is_incomplete_not_a_normal_failure(self):
        scenario = {"xplus2cm": dict(valid=True, gen_rc=0, status="RUNNING", actions=0)}
        rc, results, _c, _r, _s = run_sweep(self.tmp, scenario, only=["xplus2cm"])
        self.assertEqual(results["rows"][0]["outcome"], "INFRASTRUCTURE_INCOMPLETE")
        self.assertEqual(rc, 1)


    # --- third/fourth review: validator intermediate state, COMPLETED contract -------

    def test_first_run_reaches_finalizer_in_order(self):
        scenario = {"xplus2cm": FULL_PASS}
        rc, results, calls, runs_root, _s = run_sweep(self.tmp, scenario, only=["xplus2cm"])
        modules = [c[c.index("-m") + 1] for c in calls]
        self.assertEqual(modules, ["scripts.launch_generation",
                                   "scripts.validate_trajectory",
                                   "scripts.launch_generation",
                                   "scripts.finalize_acceptance"],
                         "the intermediate INCOMPLETE acceptance must not block the finalizer")
        self.assertEqual(results["rows"][0]["outcome"], "USABLE")
        self.assertEqual(rc, 0)
        gen = runs_root / "20261114_ep543_drawer_generate_xplus2cm_scan"
        self.assertEqual(json.loads((gen / "acceptance.json").read_text())["overall"], "PASS")

    def test_completed_but_contact_failed_keeps_trajectory(self):
        scenario = {"xplus2cm": CONTACT_FAIL, "yminus2cm": FULL_PASS}
        rc, results, calls, runs_root, _s = run_sweep(
            self.tmp, scenario, only=["xplus2cm", "yminus2cm"])
        row = {r["tag"]: r for r in results["rows"]}["xplus2cm"]
        self.assertEqual(row["outcome"], "CHECK_CONTACT_FAILED")
        self.assertEqual(row["generation_status"], "COMPLETED")
        gen = runs_root / "20261114_ep543_drawer_generate_xplus2cm_scan"
        self.assertTrue((gen / "trajectory.npz").exists(),
                        "a quality rejection must keep the saved trajectory")
        own = [c for c in calls if "xplus2cm" in " ".join(c)]
        modules = [c[c.index("-m") + 1] for c in own]
        self.assertNotIn("scripts.finalize_acceptance", modules)
        self.assertFalse(any("--replay-input" in c for c in own),
                         "a contact rejection must not trigger the independent replay")
        self.assertEqual(rc, 0, "a quality rejection continues with later positions")
        self.assertEqual({r["tag"]: r for r in results["rows"]}["yminus2cm"]["outcome"],
                         "USABLE")

    def test_resume_after_validator_intermediate_acceptance(self):
        runs_root = self.tmp / "runs"
        gen = runs_root / "20261114_ep543_drawer_generate_xplus2cm_scan"
        gen.mkdir(parents=True)
        (gen / "summary.json").write_text(json.dumps({
            "status": "COMPLETED", "executed_actions": 777, "completed_waypoints": 468,
            "source_waypoints": 468, "wall_seconds": 247.7, "stage": "WBC_AUGMENTATION",
            "translation": [0.02, 0.0, 0.0], "source_start_frame": 4451,
            "source_end_frame": 4919}))
        (gen / "initial_geometry.json").write_text(json.dumps(
            {"valid": True, "new_external_overlaps": [], "lost_inside": []}))
        (gen / "wbc_config.json").write_text(json.dumps({"slack_weight_cap": 1000.0}))
        np.savez(gen / "trajectory.npz", base=np.zeros((778, 4, 4)))
        (gen / "contact_assessment.json").write_text(json.dumps(
            dict(CONTACT_METRICS, passed=True, subtask_closed=True)))
        (gen / "artifact_validation.json").write_text(json.dumps(
            {"structure_and_mapping_passed": True, "subtask_closed": True,
             "strict_contact_coordination": True}))
        # The validator ran but the finalizer never did.
        (gen / "acceptance.json").write_text(json.dumps(
            {"artifact": True, "subtask_closed": True, "strict_contact": True,
             "independent_replay": "PENDING", "overall": "INCOMPLETE"}))
        (gen / "exit_code").write_text("0\n")
        before = (gen / "acceptance.json").read_text()

        scenario = {"xplus2cm": FULL_PASS}
        rc, results, calls, _r, _s = run_sweep(self.tmp, scenario, only=["xplus2cm"])
        modules = [c[c.index("-m") + 1] for c in calls]
        self.assertEqual(modules, ["scripts.launch_generation", "scripts.finalize_acceptance"],
                         "resume must not regenerate or re-check")
        self.assertFalse(any("--replay-input" not in c and "generate" in " ".join(c)
                             for c in calls if "finalize" not in " ".join(c)),
                         "the completed generation must not be re-run")
        self.assertEqual(results["rows"][0]["outcome"], "USABLE")
        self.assertEqual(rc, 0)
        self.assertNotEqual((gen / "acceptance.json").read_text(), before,
                            "the finalizer must replace the intermediate verdict")

    def test_historical_timeout_stage_code_stops_batch(self):
        runs_root = self.tmp / "runs"
        gen = runs_root / "20261114_ep543_drawer_generate_xplus2cm_scan"
        gen.mkdir(parents=True)
        (gen / "summary.json").write_text(json.dumps({
            "status": "COMPLETED", "executed_actions": 777, "completed_waypoints": 468,
            "source_waypoints": 468, "translation": [0.02, 0.0, 0.0],
            "source_start_frame": 4451, "source_end_frame": 4919}))
        (gen / "initial_geometry.json").write_text(json.dumps(
            {"valid": True, "new_external_overlaps": [], "lost_inside": []}))
        (gen / "wbc_config.json").write_text(json.dumps({"slack_weight_cap": 1000.0}))
        np.savez(gen / "trajectory.npz", base=np.zeros((778, 4, 4)))
        (gen / "artifact_validation.json").write_text(json.dumps(
            {"structure_and_mapping_passed": True}))
        (gen / "exit_code").write_text("0\n")
        sweep_root = self.tmp / "sweep"
        sweep_root.mkdir(parents=True, exist_ok=True)
        (sweep_root / "stage_rcs.json").write_text(json.dumps(
            {"xplus2cm": {"check_rc": 124}}))

        scenario = {"xplus2cm": FULL_PASS, "yminus2cm": FULL_PASS}
        rc, results, calls, _r, _s = run_sweep(self.tmp, scenario,
                                               only=["xplus2cm", "yminus2cm"])
        self.assertEqual(results["rows"][0]["outcome"], "INFRASTRUCTURE_TIMEOUT")
        self.assertEqual(rc, 1)
        started = [c[c.index("--name") + 1] for c in calls if "--name" in c]
        self.assertFalse(any("yminus2cm" in name for name in started))

    # --- process tree cleanup -----------------------------------------------------

    def test_timeout_terminates_whole_process_tree(self):
        marker = self.tmp / "tree.pids"
        worker = self.tmp / "slow_worker.py"
        worker.write_text(SLOW_WORKER)
        log = self.tmp / "tree.log"
        with self.assertRaises(sweep.StageTimeout):
            sweep.run_command([sys.executable, str(worker), str(marker)], log, timeout_s=3)
        self.assertTrue(marker.exists(), "the worker should have started")
        pids = [int(p) for p in marker.read_text().split()]
        self.assertEqual(len(pids), 2)
        deadline = time.time() + 15
        alive = pids
        while time.time() < deadline and alive:
            alive = [p for p in pids if pid_alive(p)]
            if not alive:
                break
            time.sleep(0.1)
        self.assertEqual(alive, [], "the timeout must leave no worker or grandchild behind")


class RetainedSweepModeTests(unittest.TestCase):
    def test_retained_mode_requires_rebuild_before_writing_or_starting_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "must_not_exist"
            argv = ["sweep_positions", "--config", "unused.json", "--sweep-root", str(out),
                    "--retained-seed", "ep543"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(sweep, "run_command") as run:
                with contextlib.redirect_stderr(_io.StringIO()), self.assertRaises(SystemExit) as err:
                    sweep.main()
            self.assertEqual(err.exception.code, 2)
            self.assertFalse(out.exists())
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
