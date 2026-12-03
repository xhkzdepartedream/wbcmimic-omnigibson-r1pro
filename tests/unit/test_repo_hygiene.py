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


def cross_task_imports(source: str, own_task: str) -> list[str]:
    """返回源码中跨任务包的绝对导入模块名。

    输入:
      · source: 待解析源码；own_task: 该文件所属任务包名（``wbog/tasks/<own_task>/``）。
    过程:
      · 只看绝对导入；模块名形如 ``wbog.tasks.<name>...`` 时取 ``<name>``，
        同任务与共享注册表 ``wbog.tasks.task_registry`` 放行，其余即为跨任务依赖。
    输出:
      · 命中的完整模块名列表；相对导入不参与判定。
    """
    hits: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module or ""]
        else:
            continue
        for name in names:
            parts = name.split(".")
            if len(parts) < 3 or parts[0] != "wbog" or parts[1] != "tasks":
                continue
            if parts[2] == own_task or parts[2] == "task_registry":
                continue
            hits.append(name)
    return hits


def assessment_imports(source: str) -> list[str]:
    """返回源码中指向同任务评估层（``assessment``）的导入模块名。

    输入: source: 待解析源码（调用方限定为 ``wbog/tasks/*/execution/**``）。
    过程:
      · 绝对导入：模块名含 ``wbog.tasks.<task>.assessment`` 前缀即命中。
      · 相对导入：``level >= 2`` 且模块名首段为 ``assessment``（即 ``..assessment`` 或更深）命中；
        ``level == 1`` 指向执行包自身，不算。
    输出: 命中的模块名（相对导入保留前导点）；无命中返回空列表。
    """
    hits: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            parts = module.split(".")
            if node.level >= 2 and parts and parts[0] == "assessment":
                hits.append("." * node.level + module)
                continue
            if node.level != 0:
                continue
            names = [module]
        else:
            continue
        for name in names:
            parts = name.split(".")
            if len(parts) >= 4 and parts[:2] == ["wbog", "tasks"] and parts[3] == "assessment":
                hits.append(name)
    return hits


def runtime_task_imports(source: str) -> list[str]:
    """返回源码中导入任务层（``wbog.tasks``）的模块名。"""
    hits: list[str] = []
    for name in imported_names(source):
        bare = name.lstrip(".")
        if bare == "wbog.tasks" or bare.startswith("wbog.tasks."):
            hits.append(name)
    return hits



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

    def test_tasks_never_cross_import_other_tasks(self):
        """任务包之间不得互相导入，只能依赖通用层与共享注册表。

        输入:
          · ``wbog/tasks/<task>/**/*.py`` 全部源码，按路径取所属任务名。
        过程:
          · 先自测检查器（跨任务命中、同任务与 ``task_registry`` 放行、相对导入不参与），
            再逐文件收集跨任务绝对导入。
        输出:
          · 无返回值；发现跨任务导入时断言失败。
        """
        self.assertEqual(
            cross_task_imports("from wbog.tasks.other_task.setup import x", "pnp_lunchbox"),
            ["wbog.tasks.other_task.setup"],
        )
        self.assertEqual(
            cross_task_imports("from wbog.tasks.task_registry import X", "pnp_lunchbox"), [])
        self.assertEqual(
            cross_task_imports("from wbog.tasks.pnp_lunchbox.setup import x", "pnp_lunchbox"), [])
        self.assertEqual(cross_task_imports("from . import sibling", "pnp_lunchbox"), [])

        violations: list[str] = []
        tasks_dir = REPO_ROOT / "wbog" / "tasks"
        for path in tasks_dir.rglob("*.py"):
            relative = path.relative_to(tasks_dir)
            if len(relative.parts) < 2:
                continue
            for name in cross_task_imports(path.read_text(encoding="utf-8"), relative.parts[0]):
                violations.append(f"{path.relative_to(REPO_ROOT)}: {name}")

        assert not violations, f"cross-task imports in wbog/tasks/: {violations}"

    def test_execution_never_imports_assessment(self):
        """执行层不得反向依赖同任务评估层，评估只能由外层编排调用。

        输入:
          · ``wbog/tasks/*/execution/**/*.py`` 全部源码。
        过程:
          · 先自测检查器（``..assessment`` / ``...assessment`` / 绝对路径命中，
            ``.._common`` 与通用层导入放行），再逐文件收集评估层导入。
        输出:
          · 无返回值；执行层导入 assessment 时断言失败。
        """
        self.assertEqual(
            assessment_imports("from ..assessment.collision import x"),
            ["..assessment.collision"],
        )
        self.assertEqual(assessment_imports("from ...assessment import y"), ["...assessment"])
        self.assertEqual(
            assessment_imports("from wbog.tasks.pnp_lunchbox.assessment.collision import x"),
            ["wbog.tasks.pnp_lunchbox.assessment.collision"],
        )
        self.assertEqual(assessment_imports("from .._common import ARMS"), [])
        self.assertEqual(assessment_imports("from . import helper"), [])
        self.assertEqual(
            assessment_imports("from wbog.runtime.sim.contact_sampling import x"), [])

        violations: list[str] = []
        for path in (REPO_ROOT / "wbog" / "tasks").glob("*/execution/**/*.py"):
            for name in assessment_imports(path.read_text(encoding="utf-8")):
                violations.append(f"{path.relative_to(REPO_ROOT)}: {name}")

        assert not violations, f"execution imports assessment: {violations}"

    def test_runtime_never_imports_tasks(self):
        """仿真接入层不得反向依赖任务层（依赖方向固定为 core → data → runtime）。

        输入:
          · ``wbog/runtime/**/*.py`` 全部源码。
        输出:
          · 无返回值；发现 ``wbog.tasks`` 导入时断言失败。
        """
        self.assertEqual(runtime_task_imports("from wbog.tasks.x import y"), ["wbog.tasks.x"])
        self.assertEqual(runtime_task_imports("from wbog.sim.contact_sampling import y"), [])

        violations: list[str] = []
        for path in (REPO_ROOT / "wbog" / "runtime").rglob("*.py"):
            for name in runtime_task_imports(path.read_text(encoding="utf-8")):
                violations.append(f"{path.relative_to(REPO_ROOT)}: {name}")

        assert not violations, f"runtime imports tasks: {violations}"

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
