"""Launcher tests: real parent -> detached child -> worker, against an isolated runs root.

These exercise the actual process path (no ``Popen`` mocking): the test process starts
``scripts.launch_generation``/``launch_source_replay`` with ``--detach``, that process starts
a new session and re-runs itself, and that child starts a lightweight fake worker. Only the
worker is substituted, through ``WBOG_WORKER_MODULE``.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
FAKE_WORKER = PROJECT / "tests" / "fake_worker.py"


def launcher_env(runs_root, status="PASS"):
    env = os.environ.copy()
    env["WBOG_RUNS_ROOT"] = str(runs_root)
    env["WBOG_WORKER_MODULE"] = str(FAKE_WORKER)
    env["FAKE_WORKER_STATUS"] = status
    env.pop("WBOG_RUN_RESERVATION", None)  # an outer call never carries a token
    return env


def run_launcher(module, args, env):
    return subprocess.run([sys.executable, "-m", module, *args], cwd=str(PROJECT),
                          env=env, capture_output=True, text=True, timeout=180)


def wait_for_text(path, timeout=120.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            text = path.read_text().strip()
        except OSError:
            text = ""
        if text:
            return text
        time.sleep(0.05)
    return None


def snapshot(directory):
    return {p.name: (p.stat().st_mtime_ns, p.read_bytes())
            for p in Path(directory).iterdir() if p.is_file()}


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.runs_root = Path(tempfile.mkdtemp(prefix="wbog_launcher_"))

    def tearDown(self):
        shutil.rmtree(self.runs_root, ignore_errors=True)

    def _detach(self, module, name, env, extra=()):
        result = run_launcher(module, ["--detach", "--name", name, *extra], env)
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        out = Path(payload["run"])
        self.assertEqual(out.parent, self.runs_root, "run must land under the isolated root")
        return payload, out

    def test_generation_detach_reaches_worker_and_exits_zero(self):
        env = launcher_env(self.runs_root)
        payload, out = self._detach("scripts.launch_generation", "gen_detach_ok", env)
        self.assertEqual(wait_for_text(out / "exit_code"), "0",
                         (out / "launcher.log").read_text(errors="replace"))
        seen = json.loads((out / "fake_worker_seen.json").read_text())
        self.assertNotEqual(seen["pid"], os.getpid(), "worker must be a separate process")
        self.assertNotEqual(seen["pid"], payload["launcher_pid"],
                            "worker must be started by the detached child, not the caller")
        self.assertTrue((out / "run_reservation.json").is_file())
        self.assertTrue((out / "launch.pid").is_file(), "PID must be recorded in the run dir")
        self.assertTrue((out / "launch.log").is_file())
        self.assertEqual(json.loads((out / "summary.json").read_text())["status"], "PASS")

    def test_generation_source_and_frame_options_reach_detached_worker(self):
        env = launcher_env(self.runs_root)
        options = ["--source", str(self.runs_root / "ep577_source"),
                   "--start-frame", "6690", "--end-frame", "7198",
                   "--waypoint-position-tolerance", "0.003"]
        _payload, out = self._detach("scripts.launch_generation", "gen_ep577_options", env, options)
        self.assertEqual(wait_for_text(out / "exit_code"), "0",
                         (out / "launcher.log").read_text(errors="replace"))
        argv = json.loads((out / "fake_worker_seen.json").read_text())["argv"]
        for flag, value in zip(options[::2], options[1::2]):
            self.assertEqual(argv[argv.index(flag) + 1], value)

    def test_completed_execution_exits_zero_without_quality_verdict(self):
        env = launcher_env(self.runs_root, status="COMPLETED")
        _payload, out = self._detach("scripts.launch_generation", "gen_completed", env)
        self.assertEqual(wait_for_text(out / "exit_code"), "0")
        self.assertEqual(json.loads((out / "summary.json").read_text())["status"], "COMPLETED")
        self.assertFalse((out / "acceptance.json").exists())

    def test_generation_worker_failure_records_nonzero_exit(self):
        env = launcher_env(self.runs_root, status="FAIL")
        _payload, out = self._detach("scripts.launch_generation", "gen_detach_fail", env)
        code = wait_for_text(out / "exit_code")
        self.assertIsNotNone(code, "exit_code must be written even on failure")
        self.assertNotEqual(code, "0")
        self.assertEqual(json.loads((out / "summary.json").read_text())["status"], "FAIL")

    def test_source_replay_detach_reaches_worker_and_exits_zero(self):
        env = launcher_env(self.runs_root)
        payload, out = self._detach("scripts.launch_source_replay", "src_detach_ok", env)
        self.assertEqual(wait_for_text(out / "exit_code"), "0",
                         (out / "launcher.log").read_text(errors="replace"))
        seen = json.loads((out / "fake_worker_seen.json").read_text())
        self.assertNotEqual(seen["pid"], payload["launcher_pid"])
        self.assertTrue((out / "launch.pid").is_file())
        argv = seen["argv"]
        for flag, value in (("--episode", "543"), ("--steps", "5000"),
                            ("--snapshot-start", "4400"), ("--resolution", "256")):
            self.assertEqual(argv[argv.index(flag) + 1], value)

    def test_source_episode_options_reach_detached_worker(self):
        env = launcher_env(self.runs_root)
        options = ["--episode", "577", "--steps", "7250",
                   "--snapshot-start", "6600", "--resolution", "256"]
        _payload, out = self._detach("scripts.launch_source_replay", "src_ep577", env, options)
        self.assertEqual(wait_for_text(out / "exit_code"), "0",
                         (out / "launcher.log").read_text(errors="replace"))
        argv = json.loads((out / "fake_worker_seen.json").read_text())["argv"]
        for flag, value in zip(options[::2], options[1::2]):
            self.assertEqual(argv[argv.index(flag) + 1], value)

    def test_source_zero_exit_with_incomplete_summary_is_rejected(self):
        env = launcher_env(self.runs_root, status="INCOMPLETE_ZERO")
        _payload, out = self._detach("scripts.launch_source_replay", "src_incomplete_zero", env)
        self.assertEqual(wait_for_text(out / "exit_code"), "1")
        self.assertEqual(json.loads((out / "summary.json").read_text())["status"], "STARTING")

    def test_source_replay_worker_failure_records_nonzero_exit(self):
        env = launcher_env(self.runs_root, status="FAIL")
        _payload, out = self._detach("scripts.launch_source_replay", "src_detach_fail", env)
        code = wait_for_text(out / "exit_code")
        self.assertIsNotNone(code)
        self.assertNotEqual(code, "0")

    def test_duplicate_name_refused_and_files_untouched(self):
        env = launcher_env(self.runs_root)
        _payload, out = self._detach("scripts.launch_generation", "dup_name", env)
        self.assertEqual(wait_for_text(out / "exit_code"), "0")
        before = snapshot(out)
        again = run_launcher("scripts.launch_generation", ["--detach", "--name", "dup_name"], env)
        self.assertNotEqual(again.returncode, 0, "a second external call must be refused")
        self.assertIn("already exists", again.stderr + again.stdout)
        self.assertEqual(snapshot(out), before, "existing run files must not be modified")

    def test_preexisting_directory_without_reservation_is_refused(self):
        out = self.runs_root / "legacy_run"
        out.mkdir(parents=True)
        (out / "summary.json").write_text('{"status":"PASS"}')
        for module in ("scripts.launch_generation", "scripts.launch_source_replay"):
            result = run_launcher(module, ["--detach", "--name", "legacy_run"],
                                  launcher_env(self.runs_root))
            self.assertNotEqual(result.returncode, 0, module)
            self.assertIn("already exists", result.stderr + result.stdout, module)
        self.assertEqual((out / "summary.json").read_text(), '{"status":"PASS"}',
                         "an unowned directory must never be adopted or touched")

    def test_forged_reservation_token_is_rejected(self):
        out = self.runs_root / "forged"
        out.mkdir(parents=True)
        (out / "run_reservation.json").write_text(json.dumps({"token": "a" * 32, "name": "forged"}))
        env = launcher_env(self.runs_root)
        env["WBOG_RUN_RESERVATION"] = "b" * 32
        result = run_launcher("scripts.launch_generation", ["--name", "forged"], env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not match", result.stderr + result.stdout)


if __name__ == "__main__":
    unittest.main()
