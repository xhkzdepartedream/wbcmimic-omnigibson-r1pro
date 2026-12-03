"""BEHAVIOR-1K 官方 learning 目录探测：环境变量优先、安装位置回退与缺失报错。

全部用例纯离线：``importlib.util.find_spec`` 被替换为桩，不导入 omnigibson 引擎。
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from wbog.runtime.sim import environment


def _make_learning_dir(root: Path, *, with_replay_obs: bool = True) -> Path:
    """在给定 BEHAVIOR-1K 根下造出官方 learning 目录，可选放入 ``replay_obs.py``。"""
    learning = root / "OmniGibson" / "scripts" / "learning"
    learning.mkdir(parents=True, exist_ok=True)
    if with_replay_obs:
        (learning / "replay_obs.py").write_text("VALUE = 1\n", encoding="utf-8")
    return learning


def _fake_spec(package_dir: Path) -> types.SimpleNamespace:
    """构造只带包目录信息的 ``find_spec`` 返回值替身。"""
    return types.SimpleNamespace(
        submodule_search_locations=[str(package_dir)],
        origin=str(package_dir / "__init__.py"),
    )


class BehaviorLearningRootTests(unittest.TestCase):
    """验证 ``behavior_learning_root`` 的三级解析顺序与失败语义。"""

    def test_env_var_takes_priority(self):
        """环境变量已设置且目录完整时直接采用，不回退到包位置探测。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            learning = _make_learning_dir(root)
            with mock.patch.dict(os.environ, {"BEHAVIOR_1K_ROOT": str(root)}):
                with mock.patch.object(
                    environment.importlib.util,
                    "find_spec",
                    side_effect=AssertionError("env 命中时不应探测已安装包"),
                ):
                    self.assertEqual(environment.behavior_learning_root(), str(learning))

    def test_falls_back_to_installed_package(self):
        """环境变量缺失时从已安装的 omnigibson 包目录反推 BEHAVIOR-1K 根。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            learning = _make_learning_dir(root)
            package_dir = root / "OmniGibson" / "omnigibson"
            package_dir.mkdir(parents=True, exist_ok=True)
            with mock.patch.dict(os.environ, {}, clear=True):
                with mock.patch.object(
                    environment.importlib.util,
                    "find_spec",
                    return_value=_fake_spec(package_dir),
                ):
                    self.assertEqual(environment.behavior_learning_root(), str(learning))

    def test_returns_none_when_nothing_is_found(self):
        """环境变量与已安装包都不成立时返回 None，由上层报错。"""
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(environment.importlib.util, "find_spec", return_value=None):
                self.assertIsNone(environment.behavior_learning_root())

    def test_rejects_learning_dir_without_replay_obs(self):
        """目录存在但缺 ``replay_obs.py`` 时不算命中。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_learning_dir(root, with_replay_obs=False)
            with mock.patch.dict(os.environ, {"BEHAVIOR_1K_ROOT": str(root)}):
                with mock.patch.object(environment.importlib.util, "find_spec", return_value=None):
                    self.assertIsNone(environment.behavior_learning_root())

    def test_load_replay_obs_reports_actionable_error(self):
        """两级探测都失败时，``_load_replay_obs`` 抛带 BEHAVIOR_1K_ROOT 提示的 RuntimeError。"""
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(environment.importlib.util, "find_spec", return_value=None):
                with mock.patch.dict(sys.modules, {"replay_obs": None}):
                    with self.assertRaises(RuntimeError) as caught:
                        environment._load_replay_obs()
        message = str(caught.exception)
        self.assertIn("BEHAVIOR_1K_ROOT", message)
        self.assertIn("replay_obs.py", message)


if __name__ == "__main__":
    unittest.main()
