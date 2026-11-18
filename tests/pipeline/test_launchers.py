"""启动器测试：真实父进程 → 分离子进程 → worker 的完整进程链路，跑在隔离的 runs 根目录下。

测试进程用 ``--detach`` 启动 ``scripts.tools.launch_generation``／
``scripts.tools.launch_source_replay``，该进程
新建 session 后重跑自己，再由它拉起一个轻量假 worker；只有 worker 被替换，通过
``WBOG_WORKER_MODULE`` 指向 fake worker。测试不启动 OmniGibson 仿真，但会真实派生进程，
因此每个用例都设有超时。夹具即 ``launcher_env()``、``run_launcher()`` 和
``tests/fixtures`` 下的假 worker。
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

PROJECT = Path(__file__).resolve().parents[2]
FAKE_WORKER = PROJECT / "tests" / "fixtures" / "fake_worker.py"


def launcher_env(runs_root, status="PASS"):
    """组装启动器环境：隔离 runs 根、替换 worker 模块、设定假 worker 状态。"""
    env = os.environ.copy()
    env["WBOG_RUNS_ROOT"] = str(runs_root)
    env["WBOG_WORKER_MODULE"] = str(FAKE_WORKER)
    env["FAKE_WORKER_STATUS"] = status
    env.pop("WBOG_RUN_RESERVATION", None)  # 外层调用不会带预约 token
    return env


def run_launcher(module, args, env):
    """以子进程运行一个启动器模块，捕获输出，超时 180 s。"""
    return subprocess.run([sys.executable, "-m", module, *args], cwd=str(PROJECT),
                          env=env, capture_output=True, text=True, timeout=180)


def wait_for_text(path, timeout=120.0):
    """轮询文件直到出现非空文本；超时返回 None。"""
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
    """记录目录内每个普通文件的 (mtime_ns, 内容)，用于断言文件未被改动。"""
    return {p.name: (p.stat().st_mtime_ns, p.read_bytes())
            for p in Path(directory).iterdir() if p.is_file()}


class LauncherTests(unittest.TestCase):
    """启动器的分离链路、参数透传与 run 目录归属规则测试；全部走真实子进程。"""

    def setUp(self):
        """为每个用例建一个隔离的 runs 根目录，避免写到真实运行目录。"""
        self.runs_root = Path(tempfile.mkdtemp(prefix="wbog_launcher_"))

    def tearDown(self):
        """递归删除临时 runs 根目录，忽略已有错误。"""
        shutil.rmtree(self.runs_root, ignore_errors=True)

    def _detach(self, module, name, env, extra=()):
        """以 ``--detach`` 起一次启动，校验退出码与 run 目录位置，返回 (载荷, 目录)。"""
        result = run_launcher(module, ["--detach", "--name", name, *extra], env)
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        out = Path(payload["run"])
        self.assertEqual(out.parent, self.runs_root, "run must land under the isolated root")
        return payload, out

    def test_generation_detach_reaches_worker_and_exits_zero(self):
        """生成任务必须经分离子进程才到达 worker，防止把 worker 直接跑在调用者进程里造成 PID 相同。"""
        env = launcher_env(self.runs_root)
        payload, out = self._detach("scripts.tools.launch_generation", "gen_detach_ok", env)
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
        """``--source``/帧区间/容差等选项必须原样出现在最终 worker 的 argv 里，防止分离时丢参数。"""
        env = launcher_env(self.runs_root)
        options = ["--source", str(self.runs_root / "ep577_source"),
                   "--start-frame", "6690", "--end-frame", "7198",
                   "--waypoint-position-tolerance", "0.003"]
        _payload, out = self._detach("scripts.tools.launch_generation", "gen_ep577_options", env, options)
        self.assertEqual(wait_for_text(out / "exit_code"), "0",
                         (out / "launcher.log").read_text(errors="replace"))
        argv = json.loads((out / "fake_worker_seen.json").read_text())["argv"]
        for flag, value in zip(options[::2], options[1::2]):
            self.assertEqual(argv[argv.index(flag) + 1], value)

    def test_initialization_request_and_task_config_reach_worker(self):
        """新初始化请求与任务清单必须原样出现在 worker 的 argv 里。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言两个参数与其取值都透传。
        失败行为:
          · 参数丢失时断言失败。
        """
        env = launcher_env(self.runs_root)
        request = self.runs_root / "request.json"
        request.write_text('{"strategy_id": "identity"}')
        options = [
            "--initialization-request", str(request),
            "--task-config", str(self.runs_root / "task.yaml"),
        ]
        _payload, out = self._detach(
            "scripts.tools.launch_generation", "gen_init_request", env, options)
        self.assertEqual(wait_for_text(out / "exit_code"), "0",
                         (out / "launcher.log").read_text(errors="replace"))
        argv = json.loads((out / "fake_worker_seen.json").read_text())["argv"]
        for flag, value in zip(options[::2], options[1::2]):
            self.assertEqual(argv[argv.index(flag) + 1], value)

    def test_replay_forwards_task_config_to_replay_worker(self):
        """独立回放必须能带上新任务清单，否则 task_id 与新生成不符会被拒。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言回放 worker 的 argv 含该清单路径。
        失败行为:
          · 参数被丢弃或启动器报错时断言失败。
        """
        env = launcher_env(self.runs_root)
        replay_input = self.runs_root / "generation_run"
        replay_input.mkdir()
        options = ["--replay-input", str(replay_input),
                   "--task-config", "configs/tasks/close_drawer_random_placement.yaml"]
        _payload, out = self._detach(
            "scripts.tools.launch_generation", "gen_replay_task_config", env, options)
        self.assertEqual(wait_for_text(out / "exit_code"), "0",
                         (out / "launcher.log").read_text(errors="replace"))
        argv = json.loads((out / "fake_worker_seen.json").read_text())["argv"]
        self.assertEqual(
            argv[argv.index("--task-config") + 1],
            "configs/tasks/close_drawer_random_placement.yaml")

    def test_replay_rejects_initialization_request(self):
        """回放不得携带初始化请求（禁止重新采样初态）。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言退出码非零且未建运行目录。
        失败行为:
          · 启动器接受该组合时断言失败。
        """
        env = launcher_env(self.runs_root)
        replay_input = self.runs_root / "generation_run"
        replay_input.mkdir()
        result = run_launcher(
            "scripts.tools.launch_generation",
            ["--detach", "--name", "gen_replay_request", "--replay-input", str(replay_input),
             "--initialization-request", str(self.runs_root / "request.json")],
            env,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.runs_root / "gen_replay_request").exists())

    def test_translation_conflicts_with_initialization_request(self):
        """旧 ``--translation`` 与新请求同时给出时启动器直接报错。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言退出码非零且没有建运行目录。
        失败行为:
          · 启动器接受冲突参数时断言失败。
        """
        env = launcher_env(self.runs_root)
        result = run_launcher(
            "scripts.tools.launch_generation",
            ["--detach", "--name", "gen_conflict", "--translation", "0", "0", "0",
             "--initialization-request", str(self.runs_root / "request.json")],
            env,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.runs_root / "gen_conflict").exists())

    def test_completed_execution_exits_zero_without_quality_verdict(self):
        """COMPLETED 时启动器退出 0 且不写 acceptance.json，防止把执行与质量判定混成一步。"""
        env = launcher_env(self.runs_root, status="COMPLETED")
        _payload, out = self._detach("scripts.tools.launch_generation", "gen_completed", env)
        self.assertEqual(wait_for_text(out / "exit_code"), "0")
        self.assertEqual(json.loads((out / "summary.json").read_text())["status"], "COMPLETED")
        self.assertFalse((out / "acceptance.json").exists())

    def test_generation_worker_failure_records_nonzero_exit(self):
        """worker 失败时 run 目录仍必须留下非 0 的 exit_code，防止失败被记成成功或干脆无记录。"""
        env = launcher_env(self.runs_root, status="FAIL")
        _payload, out = self._detach("scripts.tools.launch_generation", "gen_detach_fail", env)
        code = wait_for_text(out / "exit_code")
        self.assertIsNotNone(code, "exit_code must be written even on failure")
        self.assertNotEqual(code, "0")
        self.assertEqual(json.loads((out / "summary.json").read_text())["status"], "FAIL")

    def test_source_replay_detach_reaches_worker_and_exits_zero(self):
        """源回放的分离链路与默认参数（543/5000 步/snapshot 4400/256）必须保持不变，防止默认值被悄悄改动。"""
        env = launcher_env(self.runs_root)
        payload, out = self._detach("scripts.tools.launch_source_replay", "src_detach_ok", env)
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
        """src 回放的 episode/步数/snapshot/分辨率选项必须透传到 worker，防止换 episode 时参数落在启动器层。"""
        env = launcher_env(self.runs_root)
        options = ["--episode", "577", "--steps", "7250",
                   "--snapshot-start", "6600", "--resolution", "256"]
        _payload, out = self._detach("scripts.tools.launch_source_replay", "src_ep577", env, options)
        self.assertEqual(wait_for_text(out / "exit_code"), "0",
                         (out / "launcher.log").read_text(errors="replace"))
        argv = json.loads((out / "fake_worker_seen.json").read_text())["argv"]
        for flag, value in zip(options[::2], options[1::2]):
            self.assertEqual(argv[argv.index(flag) + 1], value)

    def test_source_zero_exit_with_incomplete_summary_is_rejected(self):
        """子进程退出 0 但 summary 仍停在 STARTING 时必须改判为非 0，防止未跑完源回放被当作成功。"""
        env = launcher_env(self.runs_root, status="INCOMPLETE_ZERO")
        _payload, out = self._detach("scripts.tools.launch_source_replay", "src_incomplete_zero", env)
        self.assertEqual(wait_for_text(out / "exit_code"), "1")
        self.assertEqual(json.loads((out / "summary.json").read_text())["status"], "STARTING")

    def test_source_replay_worker_failure_records_nonzero_exit(self):
        """源回放 worker 失败也要写出非 0 退出码，防止失败在分离路径上被吞掉。"""
        env = launcher_env(self.runs_root, status="FAIL")
        _payload, out = self._detach("scripts.tools.launch_source_replay", "src_detach_fail", env)
        code = wait_for_text(out / "exit_code")
        self.assertIsNotNone(code)
        self.assertNotEqual(code, "0")

    def test_duplicate_name_refused_and_files_untouched(self):
        """同名 run 的第二次外部调用必须被拒且不改动已有文件，防止两批任务写进同一个目录。"""
        env = launcher_env(self.runs_root)
        _payload, out = self._detach("scripts.tools.launch_generation", "dup_name", env)
        self.assertEqual(wait_for_text(out / "exit_code"), "0")
        before = snapshot(out)
        again = run_launcher("scripts.tools.launch_generation", ["--detach", "--name", "dup_name"], env)
        self.assertNotEqual(again.returncode, 0, "a second external call must be refused")
        self.assertIn("already exists", again.stderr + again.stdout)
        self.assertEqual(snapshot(out), before, "existing run files must not be modified")

    def test_preexisting_directory_without_reservation_is_refused(self):
        """没有预约记录的既有目录不得被接管或改写，防止旧批次产物被新启动覆盖。"""
        out = self.runs_root / "legacy_run"
        out.mkdir(parents=True)
        (out / "summary.json").write_text('{"status":"PASS"}')
        for module in ("scripts.tools.launch_generation", "scripts.tools.launch_source_replay"):
            result = run_launcher(module, ["--detach", "--name", "legacy_run"],
                                  launcher_env(self.runs_root))
            self.assertNotEqual(result.returncode, 0, module)
            self.assertIn("already exists", result.stderr + result.stdout, module)
        self.assertEqual((out / "summary.json").read_text(), '{"status":"PASS"}',
                         "an unowned directory must never be adopted or touched")

    def test_forged_reservation_token_is_rejected(self):
        """环境里带着与目录记录不符的 token 必须拒绝启动，防止跨批次抢占别人的 run 目录。"""
        out = self.runs_root / "forged"
        out.mkdir(parents=True)
        (out / "run_reservation.json").write_text(json.dumps({"token": "a" * 32, "name": "forged"}))
        env = launcher_env(self.runs_root)
        env["WBOG_RUN_RESERVATION"] = "b" * 32
        result = run_launcher("scripts.tools.launch_generation", ["--name", "forged"], env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not match", result.stderr + result.stdout)


if __name__ == "__main__":
    unittest.main()
