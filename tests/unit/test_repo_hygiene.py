"""仓库治理门禁：检查目录分层、导入边界、配置可解析性与单测命名。"""

from __future__ import annotations

import ast
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_SCRIPT_DIRS = {"pipeline", "eval", "batch", "tools"}


class TestRepoHygiene:
    """以纯静态检查守护仓库分层与测试文件命名。"""

    def test_scripts_has_only_task_agnostic_subdirs(self):
        """scripts/ 的直接子目录只能是任务无关的通用入口目录。

        输入:
          · scripts/ 下除 __pycache__ 外的直接子目录。
        输出:
          · 无返回值；出现任务名目录或非白名单目录时断言失败。
        """
        scripts_dir = REPO_ROOT / "scripts"
        actual = {
            entry.name
            for entry in scripts_dir.iterdir()
            if entry.is_dir() and entry.name != "__pycache__"
        }
        assert actual <= ALLOWED_SCRIPT_DIRS, f"unexpected scripts/ subdirs: {sorted(actual - ALLOWED_SCRIPT_DIRS)}"

    def test_tasks_never_import_flows_or_scripts(self):
        """任务包不得导入 flows 编排层、scripts 入口层或其子模块。

        输入:
          · wbog/tasks/ 下全部 .py 文件。
        输出:
          · 无返回值；发现 wbog.flows 或 scripts 导入时断言失败。
        """
        violations: list[str] = []
        for path in (REPO_ROOT / "wbog" / "tasks").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = [alias.name.split(".", 1)[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    roots = [(node.module or "").split(".", 1)[0]]
                else:
                    continue
                if any(root in {"wbog.flows", "scripts"} or root.startswith("scripts.") for root in roots):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")

        assert not violations, f"forbidden imports in wbog/tasks/: {violations}"

    def test_all_config_yamls_parse_cleanly(self):
        """所有配置 YAML 必须能被 yaml.safe_load 解析为非空 dict。

        输入:
          · configs/ 下全部 .yaml 文件。
        输出:
          · 无返回值；解析失败或结果不是非空 dict 时断言失败。
        """
        failures: list[str] = []
        yaml_files = sorted((REPO_ROOT / "configs").rglob("*.yaml"))
        assert yaml_files, "no YAML files found under configs/"
        for path in yaml_files:
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
            except yaml.YAMLError as exc:
                failures.append(f"{path.relative_to(REPO_ROOT)}: {exc}")
                continue
            if not isinstance(data, dict) or not data:
                failures.append(f"{path.relative_to(REPO_ROOT)}: expected non-empty dict, got {type(data).__name__}")

        assert not failures, f"invalid YAML configs: {failures}"

    def test_unit_test_files_follow_test_prefix(self):
        """含 TestCase 子类或 test_* 函数的单测文件必须以 test_ 开头。

        输入:
          · tests/unit/ 下全部 .py 文件（排除 __init__.py 与 conftest.py）。
        输出:
          · 无返回值；测试定义所在文件名不符合前缀时断言失败。
        """
        violations: list[str] = []
        for path in (REPO_ROOT / "tests" / "unit").glob("*.py"):
            if path.name in {"__init__.py", "conftest.py"}:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            defines_test = any(
                isinstance(node, ast.ClassDef)
                and any(
                    isinstance(base, ast.Attribute) and base.attr == "TestCase"
                    or isinstance(base, ast.Name) and base.id == "TestCase"
                    for base in node.bases
                )
                for node in ast.walk(tree)
            ) or any(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name.startswith("test_")
                for node in ast.walk(tree)
            )
            if defines_test and not path.name.startswith("test_"):
                violations.append(path.name)

        assert not violations, f"unit test files missing test_ prefix: {violations}"
