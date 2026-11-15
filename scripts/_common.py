"""Shared run-directory reservation and process spawning for the two launchers.

Problem this solves: the parent reserves ``outputs/runs/<name>`` before detaching, so a
detached child that simply re-ran the entry point found the directory already present and
aborted. A *new* external call with the same name must still be refused, and an arbitrary
pre-existing directory must never be adopted.

Mechanism: the parent creates the directory atomically (``mkdir(exist_ok=False)``) and
writes a random token into ``run_reservation.json``. It passes the token to the detached
child through ``WBOG_RUN_RESERVATION``. The child is allowed to use that exact directory
only if the recorded token matches; any other invocation sees the directory already
present and exits non-zero without touching it.

``WBOG_RUNS_ROOT`` and ``WBOG_WORKER_MODULE`` exist only so tests can isolate a temporary
runs root and substitute a lightweight worker; production never sets them.
"""
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

RESERVATION_FILE = "run_reservation.json"
ENV_TOKEN = "WBOG_RUN_RESERVATION"
ENV_RUNS_ROOT = "WBOG_RUNS_ROOT"
ENV_WORKER_MODULE = "WBOG_WORKER_MODULE"
WORKER_TIMEOUT_S = 1800

# Detached children and workers need the same headless/thread settings as before.
CHILD_ENV_OVERRIDES = {
    "OMNIGIBSON_HEADLESS": "True",
    "OMNI_KIT_ACCEPT_EULA": "YES",
    "PYTHONUNBUFFERED": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "4",
}


def project_root():
    from wbog.project_paths import PROJECT

    return PROJECT


def runs_root():
    override = os.environ.get(ENV_RUNS_ROOT)
    if override:
        return Path(override).expanduser().resolve()
    from wbog.project_paths import RUNS

    return RUNS


def reserve(name):
    """Atomically reserve ``<runs_root>/<name>``; return ``(path, token)``.

    Raises ``SystemExit`` (non-zero) when the name is already taken by someone else,
    when a token is presented without a matching reservation, or on token mismatch.
    """
    out = runs_root() / name
    marker = out / RESERVATION_FILE
    inherited = os.environ.get(ENV_TOKEN)

    if inherited:
        try:
            recorded = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise SystemExit(f"Reservation token supplied but {marker} is missing or invalid")
        if recorded.get("token") != inherited or recorded.get("name") != name:
            raise SystemExit(f"Reservation token does not match {out}; refusing to reuse it")
        return out, inherited

    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"Run already exists; refusing to reuse or overwrite: {out}")
    token = secrets.token_hex(16)
    marker.write_text(json.dumps({"token": token, "name": name}), encoding="utf-8")
    return out, token


def worker_spec(default_module):
    return os.environ.get(ENV_WORKER_MODULE) or default_module


def _worker_argv(spec):
    if spec.endswith(".py"):
        return [sys.executable, "-u", str(Path(spec).resolve())]
    return [sys.executable, "-u", "-m", spec]


def launch_child(module, argv, log_path, token):
    """Start this launcher again in a new session (the ``--detach`` path)."""
    env = os.environ.copy()
    env[ENV_TOKEN] = token
    with open(log_path, "x", encoding="utf-8") as f:
        return subprocess.Popen(
            [sys.executable, "-m", module, *argv],
            cwd=str(project_root()), env=env, start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
        )


def run_worker(spec, argv, out, token):
    """Run the worker bounded by ``WORKER_TIMEOUT_S``; record PID; return its exit code."""
    env = os.environ.copy()
    env.update(CHILD_ENV_OVERRIDES)
    env[ENV_TOKEN] = token
    log_path = out / "launch.log"
    with open(log_path, "x", encoding="utf-8") as f:
        proc = subprocess.Popen(
            ["timeout", str(WORKER_TIMEOUT_S), *_worker_argv(spec), *argv],
            cwd=str(project_root()), env=env,
            stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
        )
        (out / "launch.pid").write_text(f"{proc.pid}\n", encoding="utf-8")
        return proc.wait()


def run_export_video(out, token):
    """Export the MP4 for a passing replay run, bounded at 180 s."""
    env = os.environ.copy()
    env.update(CHILD_ENV_OVERRIDES)
    env[ENV_TOKEN] = token
    with open(out / "launch.log", "a", encoding="utf-8") as f:
        video = subprocess.run(
            ["timeout", "180", sys.executable, "-m", "scripts.export_video", str(out)],
            cwd=str(project_root()), env=env,
            stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
        )
    return video.returncode
