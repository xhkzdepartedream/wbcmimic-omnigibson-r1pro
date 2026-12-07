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


EXECUTION_ROLE_STEMS = frozenset({"controller", "orchestration", "run_augmented"})
ASSESSMENT_ROLE_STEMS = frozenset({"collision"})


def _import_targets(source: str) -> list[tuple[int, str]]:
    """返回源码中所有导入目标的 ``(level, module)`` 对。

    输入: source: 待解析源码。
    输出: 导入目标列表；``from . import x`` 额外展开为 ``(level, "x")``，
      使同目录模块名可参与角色判定。
    """
    targets: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets.extend((0, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            targets.append((node.level, module))
            if node.level and module == "":
                for alias in node.names:
                    targets.append((node.level, alias.name))
    return targets


def assessment_imports(source: str, own_task: str = "") -> list[str]:
    """返回源码中指向同任务评估角色的导入模块名。

    输入: source: 待解析源码（调用方限定为执行角色文件）；
      own_task: 所属任务目录名，仅用于限定绝对导入的任务归属。
    过程:
      · 子包布局：模块路径含 ``assessment`` 段即命中（绝对
        ``wbog.tasks.<task>.assessment...`` 或相对 ``..assessment`` 及更深）。
      · 平铺布局：模块末段（或 ``from . import X`` 的 ``X``）属于
        ``ASSESSMENT_ROLE_STEMS`` 即命中，与目录层级无关。
      · 其余相对导入（如 ``from .controller import ...``）与通用层导入放行。
    输出: 命中的模块名（相对导入保留前导点）；无命中返回空列表。
    """
    hits: list[str] = []
    for level, module in _import_targets(source):
        if module == "":
            continue
        parts = module.split(".")
        if level >= 2 and parts and parts[0] == "assessment":
            hits.append("." * level + module)
            continue
        if level:
            if parts[-1] in ASSESSMENT_ROLE_STEMS:
                hits.append("." * level + module)
            continue
        if len(parts) >= 4 and parts[:2] == ["wbog", "tasks"] and parts[3] == "assessment":
            hits.append(module)
            continue
        if len(parts) >= 3 and parts[:2] == ["wbog", "tasks"] and parts[-1] in ASSESSMENT_ROLE_STEMS:
            hits.append(module)
    return hits


def execution_role_files(tasks_root: Path) -> list[tuple[Path, str]]:
    """返回执行角色文件及其所属任务名。

    输入: tasks_root: ``wbog/tasks`` 目录。
    过程:
      · 子包布局：路径的中间目录含 ``execution`` 的文件视为执行角色。
      · 平铺布局：文件名（不含后缀）属于 ``EXECUTION_ROLE_STEMS`` 的文件视为执行角色。
    输出: ``(路径, 任务名)`` 列表，按路径排序。
    """
    files: list[tuple[Path, str]] = []
    for path in sorted(tasks_root.glob("*/**/*.py")):
        parts = path.relative_to(tasks_root).parts
        if len(parts) < 2:
            continue
        if "execution" in parts[:-1] or path.stem in EXECUTION_ROLE_STEMS:
            files.append((path, parts[0]))
    return files


def runtime_task_imports(source: str) -> list[str]:
    """返回源码中导入任务层（``wbog.tasks``）的模块名。"""
    hits: list[str] = []
    for name in imported_names(source):
        bare = name.lstrip(".")
        if bare == "wbog.tasks" or bare.startswith("wbog.tasks."):
            hits.append(name)
    return hits


LAYER_IMPORT_RULES: dict[str, tuple[str, ...]] = {
    "core": ("wbog.data", "wbog.runtime", "wbog.evaluation", "wbog.tasks",
             "omnigibson", "torch"),
    "evaluation": ("omnigibson", "torch", "wbog.tasks"),
    "data": ("wbog.runtime", "wbog.tasks"),
}
"""各层禁止导入的绝对模块前缀：依赖方向固定为 core → data → runtime。"""

KNOWN_CROSS_TASK_DEBT: dict[str, tuple[str, ...]] = {
    "wbog/tasks/r05_dishwasher.py": (
        "wbog.tasks.pnp_lunchbox.controller", "wbog.tasks.pnp_lunchbox.orchestration"),
    "wbog/tasks/r06_tray.py": (
        "wbog.tasks.pnp_lunchbox.controller", "wbog.tasks.pnp_lunchbox.orchestration"),
}
"""已登记的跨任务导入债务：单文件任务复用参照任务的控制器/编排模块。

Step 2 把 controller/orchestration 下沉到公共层后必须清空本表；
表外任何新增跨任务导入一律判失败，债务消除后未清表同样判失败。
"""


def _resolved_module(level: int, module: str, module_parts: tuple[str, ...]) -> str:
    """把导入目标解析为 ``wbog.`` 前缀的绝对模块名。

    输入: level/module: ``ast.ImportFrom`` 的层级与模块名（``ast.Import`` 传 0）；
      module_parts: 当前模块相对 ``wbog/`` 的路径分段（含文件名，无后缀）。
    输出: 绝对模块名；相对层级越界或无法解析时返回空串。
    """
    if not level:
        return module
    package = list(module_parts[:-1])
    ascend = level - 1
    if ascend > len(package):
        return ""
    resolved = package[: len(package) - ascend]
    if module:
        resolved = resolved + module.split(".")
    return "wbog." + ".".join(resolved) if resolved else "wbog"


def layer_import_violations(source: str, module_parts: tuple[str, ...],
                            forbidden: tuple[str, ...]) -> list[str]:
    """返回源码中越过分层边界导入的模块名。

    输入: source: 待解析源码；module_parts: 当前模块相对 ``wbog/`` 的路径分段；
      forbidden: 该层禁止导入的绝对模块前缀。
    过程:
      · 绝对导入直接比较前缀；相对导入先按所在包与 level 解析成绝对名再比较，
        避免 ``from ...data import x`` 绕过检查。
    输出: 命中的模块名（保留原始写法）；无命中返回空列表。
    """
    hits: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            candidates = [(0, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            candidates = [(node.level, node.module or "")]
        else:
            continue
        for level, module in candidates:
            resolved = _resolved_module(level, module, module_parts)
            if not resolved:
                continue
            if any(resolved == prefix or resolved.startswith(prefix + ".")
                   for prefix in forbidden):
                hits.append("." * level + module if level else module)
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
            cross_task_imports("from wbog.tasks.pnp_lunchbox import x", "pnp_lunchbox"), [])
        self.assertEqual(cross_task_imports("from . import sibling", "pnp_lunchbox"), [])

        violations: dict[str, list[str]] = {}
        tasks_dir = REPO_ROOT / "wbog" / "tasks"
        single_file_tasks = {
            path.stem for path in tasks_dir.glob("*.py")
            if path.name not in {"__init__.py", "task_registry.py"}
        }
        assert single_file_tasks, "no single-file tasks found under wbog/tasks/"
        for path in tasks_dir.rglob("*.py"):
            relative = path.relative_to(tasks_dir)
            if len(relative.parts) == 1 and relative.name in {"__init__.py", "task_registry.py"}:
                continue
            own_task = relative.parts[0] if len(relative.parts) > 1 else path.stem
            for name in cross_task_imports(path.read_text(encoding="utf-8"), own_task):
                violations.setdefault(str(path.relative_to(REPO_ROOT)), []).append(name)

        expected = {path: sorted(set(names)) for path, names in KNOWN_CROSS_TASK_DEBT.items()}
        actual = {path: sorted(set(names)) for path, names in violations.items()}
        assert actual == expected, (
            "跨任务导入与已知债务表不一致（新增违规或债务已消除待清表）: "
            f"actual={actual} expected={expected}")

    def test_execution_never_imports_assessment(self):
        """执行角色不得反向依赖同任务评估角色，评估只能由外层编排调用。

        输入:
          · ``wbog/tasks/*/execution/**/*.py``（子包布局）；
          · ``wbog/tasks/*/{controller,orchestration,run_augmented}.py``（平铺布局）。
        过程:
          · 先自测检查器（子包相对/绝对路径、平铺模块名、``from . import collision`` 均命中，
            同层非评估模块与通用层导入放行），再逐文件收集评估角色导入。
        输出:
          · 无返回值；执行角色导入评估角色时断言失败。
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
        self.assertEqual(assessment_imports("from .collision import judge"), [".collision"])
        self.assertEqual(
            assessment_imports("from wbog.tasks.pnp_lunchbox.collision import judge"),
            ["wbog.tasks.pnp_lunchbox.collision"],
        )
        self.assertEqual(assessment_imports("from . import collision"), [".collision"])
        self.assertEqual(assessment_imports("from .controller import build_delta_profile"), [])
        self.assertEqual(assessment_imports("from . import helper"), [])
        self.assertEqual(
            assessment_imports("from wbog.runtime.sim.scene_probe import x"), [])

        tasks_dir = REPO_ROOT / "wbog" / "tasks"
        files = execution_role_files(tasks_dir)
        stems = {path.stem for path, _ in files}
        assert "orchestration" in stems, f"role guard found no execution files: {sorted(stems)}"

        violations: list[str] = []
        for path, task in files:
            for name in assessment_imports(path.read_text(encoding="utf-8"), task):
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
        self.assertEqual(runtime_task_imports("from wbog.sim.scene_probe import y"), [])

        violations: list[str] = []
        for path in (REPO_ROOT / "wbog" / "runtime").rglob("*.py"):
            for name in runtime_task_imports(path.read_text(encoding="utf-8")):
                violations.append(f"{path.relative_to(REPO_ROOT)}: {name}")

        assert not violations, f"runtime imports tasks: {violations}"

    def test_layer_dependencies_stay_one_way(self):
        """分层依赖单向：core 不依赖 data/runtime/evaluation/tasks，evaluation/data 不反向依赖。

        输入:
          · ``wbog/core``、``wbog/evaluation``、``wbog/data`` 下全部 .py 源码与相对路径。
        过程:
          · 先自测检查器（绝对与相对越界均命中，同层与允许方向放行），
            再逐文件收集越层导入与仿真依赖（omnigibson/torch）。
        输出:
          · 无返回值；发现越层导入时断言失败。
        """
        core_forbidden = LAYER_IMPORT_RULES["core"]
        self.assertEqual(
            layer_import_violations("import torch", ("core", "x"), core_forbidden), ["torch"])
        self.assertEqual(
            layer_import_violations("from wbog.data.storage import y", ("core", "x"),
                                    core_forbidden),
            ["wbog.data.storage"])
        self.assertEqual(
            layer_import_violations("from ...data import y", ("core", "geometry", "x"),
                                    core_forbidden),
            ["...data"])
        self.assertEqual(
            layer_import_violations("from wbog.core.geometry import y", ("core", "x"),
                                    core_forbidden), [])
        self.assertEqual(
            layer_import_violations("from .rigid_transforms import y", ("core", "geometry", "x"),
                                    core_forbidden), [])
        self.assertEqual(
            layer_import_violations("import omnigibson", ("evaluation", "x"),
                                    LAYER_IMPORT_RULES["evaluation"]),
            ["omnigibson"])
        self.assertEqual(
            layer_import_violations("from wbog.runtime.sim import y", ("data", "x"),
                                    LAYER_IMPORT_RULES["data"]),
            ["wbog.runtime.sim"])

        violations: list[str] = []
        for layer, forbidden in LAYER_IMPORT_RULES.items():
            for path in sorted((REPO_ROOT / "wbog" / layer).rglob("*.py")):
                parts = path.relative_to(REPO_ROOT / "wbog").with_suffix("").parts
                for name in layer_import_violations(
                        path.read_text(encoding="utf-8"), parts, forbidden):
                    violations.append(f"{path.relative_to(REPO_ROOT)}: {name}")

        assert not violations, f"layer boundary violations: {violations}"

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
