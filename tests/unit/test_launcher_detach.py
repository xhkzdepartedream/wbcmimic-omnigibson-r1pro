"""启动器 detach 保护的测试：加密挂载拒绝、普通目录放行、拒绝前不建目录。

挂载表用测试内联文本注入，不读真实 ``/proc``，也不触碰加密设施。运行根用环境变量隔离
到临时目录，因此断言"没创建运行目录"是在只有测试可见的路径上进行。
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.tools import _common

ENCRYPTED = "/dev/fuse /home/binjie/yyl fuse.gocryptfs rw,nosuid,nodev 0 0"
PLAIN = "/dev/sda1 / rw,relatime 0 0"


def mountinfo(mount_point: str, filesystem: str = "fuse.gocryptfs") -> str:
    """拼一条最小 mountinfo 行。

    输入:
      · mount_point: 挂载点路径。
      · filesystem: 文件系统类型。
    输出:
      · 返回单行文本，字段顺序与 ``/proc/self/mountinfo`` 一致。
    失败行为:
      · 本函数不做 I/O。
    """
    return f"36 25 0:32 / {mount_point} rw,nosuid,nodev shared:1 - {filesystem} cipher rw\n"


class DetachGuardTests(unittest.TestCase):
    """``find_encrypted_mount`` 与 ``ensure_detach_allowed``。"""

    def test_detects_encrypted_mount_containing_path(self):
        """加密挂载覆盖工程路径时返回该挂载点。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "yyl" / "proj"
            root.mkdir(parents=True)
            info = mountinfo(str(Path(directory) / "yyl"))
            self.assertEqual(
                _common.find_encrypted_mount(root, info), str(Path(directory) / "yyl")
            )

    def test_plain_mount_is_allowed(self):
        """普通目录不触发拒绝。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(_common.find_encrypted_mount(directory, PLAIN))

    def test_longest_prefix_wins(self):
        """多层挂载取最长前缀，避免误判成上层普通挂载。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            inner = base / "yyl"
            deep = inner / "wm"
            deep.mkdir(parents=True)
            info = mountinfo(str(base), "ext4") + mountinfo(str(inner))
            self.assertEqual(_common.find_encrypted_mount(deep, info), str(inner))

    def test_ensure_detach_allowed_raises_on_encrypted(self):
        """加密挂载下调用时抛 ``SystemExit``，消息要求改用前台。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as directory:
            info = mountinfo(directory)
            with self.assertRaises(SystemExit) as raised:
                _common.ensure_detach_allowed(directory, info)
            self.assertIn("前台", str(raised.exception))

    def test_launcher_refuses_before_creating_run_directory(self):
        """被拒绝时运行目录不会被创建。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        with tempfile.TemporaryDirectory() as directory:
            runs_root = Path(directory) / "runs"
            runs_root.mkdir()
            info = mountinfo(directory)
            with mock.patch.dict(os.environ, {_common.ENV_RUNS_ROOT: str(runs_root)}):
                with mock.patch.object(_common, "find_encrypted_mount", return_value=directory):
                    with self.assertRaises(SystemExit):
                        _common.ensure_detach_allowed(runs_root, "")
            self.assertEqual(list(runs_root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()