"""Lightweight stand-in for a real worker, used only by tests/test_launchers.py.

Not named ``test*`` so ``unittest discover`` never imports it. It writes the two files the
launchers inspect and exits according to ``FAKE_WORKER_STATUS``.
"""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episode", type=int)
    ap.add_argument("--steps", type=int, default=5000)
    args, _unknown = ap.parse_known_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    status = os.environ.get("FAKE_WORKER_STATUS", "PASS")
    summary = {"status": status, "stage": "FAKE_WORKER"}
    if args.episode is not None:
        summary.update(requested_actions=args.steps, completed_actions=args.steps)
        if status == "PASS":
            summary['status'] = 'SOURCE_PREFIX_EXECUTED'
        elif status == "INCOMPLETE_ZERO":
            summary.update(status='STARTING', completed_actions=args.steps - 1)
    (out / "summary.json").write_text(json.dumps(summary))
    (out / "fake_worker_seen.json").write_text(
        json.dumps({"pid": os.getpid(), "argv": sys.argv, "cwd": os.getcwd()}))
    return 0 if status in ("PASS", "COMPLETED", "INCOMPLETE_ZERO") else 1


if __name__ == "__main__":
    sys.exit(main())
