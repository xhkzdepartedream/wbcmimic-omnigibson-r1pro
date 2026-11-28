"""仓库治理门禁：检查目录分层、导入边界、配置可解析性与单测命名。"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_SCRIPT_DIRS = {"pipeline", "eval", "tools"}
FORBIDDEN_IMPORT_PREFIXES = ("wbog.flows", "scripts")


def forbidden_imports_in_source(source: str) -> list[str]:
    """返回源码中指向禁用前缀的绝对导入模块名。

    输入:
      · source: 待解析的 Python 源码字符串。
    过程:
      · 用 ast.walk 遍历 Import 与 ImportFrom，仅检查绝对导入（node.level == 0），
        保留完整模块名，按前缀全段匹配（name == prefix 或 name.startswith(prefix + ".")）。
    输出:
      · 命中的完整模块名列表；相对导入与无关模块不命中。
    """
    names: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            candidates = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            candidates = [node.module or ""]
        else:
            continue
        for name in candidates:
            if any(name == prefix or name.startswith(prefix + ".") for prefix in FORBIDDEN_IMPORT_PREFIXES):
                names.append(name)
    return names


def imported_names(source: str) -> dict[str, set[str]]:
    """返回源码里每个被导入模块及其导入名字集合，相对导入的模块名保留前导点。"""
    table: dict[str, set[str]] = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                table.setdefault(alias.name, set()).add(alias.asname or "")
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            table.setdefault(module, set()).update(alias.name for alias in node.names)
    return table


class TestRepoHygiene(unittest.TestCase):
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
        过程:
          · 先自测检查器：确认 from wbog.flows.pipelines 与 import wbog.flows 均能命中，
            再遍历任务包源码，逐文件收集违规模块名。
        输出:
          · 无返回值；发现 wbog.flows 或 scripts 导入时断言失败。
        """
        self.assertEqual(
            sorted(set(forbidden_imports_in_source("from wbog.flows.pipelines import x"))),
            ["wbog.flows.pipelines"],
        )
        self.assertEqual(
            sorted(set(forbidden_imports_in_source("import wbog.flows"))),
            ["wbog.flows"],
        )

        violations: list[str] = []
        for path in (REPO_ROOT / "wbog" / "tasks").rglob("*.py"):
            for name in forbidden_imports_in_source(path.read_text(encoding="utf-8")):
                violations.append(f"{path.relative_to(REPO_ROOT)}: {name}")

        assert not violations, f"forbidden imports in wbog/tasks/: {violations}"

    def test_behavior_scene_restore_uses_new_joint_module(self):
        """恢复模块的关节常量必须来自 r1pro_kinematics，且不得再导入已删除的旧 robot_model。

        输入:
          · wbog/runtime/sim/behavior_scene_restore.py 源码。
        过程:
          · 用 ast 解析出 {模块名: 导入名字集合}，检查关节常量来源与禁用模块前缀。
        输出:
          · 无返回值；关节常量另有出处或旧模块回流时断言失败。
        """
        source = (REPO_ROOT / "wbog" / "runtime" / "sim" / "behavior_scene_restore.py").read_text(
            encoding="utf-8")
        imported = imported_names(source)
        self.assertLessEqual({"ARM_JOINT_NAMES", "TRUNK_JOINT_NAMES"},
                             imported.get("wbog.runtime.robots.r1pro_kinematics", set()))
        self.assertEqual([module for module in imported if module.startswith("wbog.robot_model")], [])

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
