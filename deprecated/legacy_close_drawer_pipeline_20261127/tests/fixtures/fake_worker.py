"""供启动器测试使用的轻量假 worker：伪造启动器需要检查的那几个文件，然后按状态退出。

不是真实生成任务，也不加载 OmniGibson。文件名不以 ``test`` 开头，所以 ``unittest discover``
不会把它当测试导入。行为由环境变量 ``FAKE_WORKER_STATUS`` 决定：写出 ``summary.json`` 和
记录自身 pid/argv/cwd 的 ``fake_worker_seen.json``，并按状态返回 0 或 1。
"""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    """解析启动器透传的参数，伪造 summary 与「被看到」记录，返回进程退出码。"""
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
