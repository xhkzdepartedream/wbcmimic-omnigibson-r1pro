"""工程基础设施路径的唯一来源。

本模块只保留与工程布局相关的通用根路径（``PROJECT`` / ``DATA`` / ``OUTPUTS`` /
``RUNS`` / ``CONFIGS`` / ``TESTS`` / ``DOCS`` / ``RETAINED`` / ``CHECK_*``）以及一个
``make_run_dir`` 预留入口；根目录由本文件位置推导，不依赖进程工作目录。

episode 数据文件、视频文件、视频起始秒与保留区成果入口不再由 Python 常量给出，
统一由 ``configs/seeds/*.yaml`` 与调用方显式默认值承载，见
``wbog.config.seed_manifest.load_seed_manifest``。显式平台根可通过
``resolve_project_paths`` 的 ``project_root`` 参数覆盖，便于数据集挂载到其它位置。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

#: 本文件位于 ``<project>/wbog/config/``，向上两级即工程根。
PROJECT = Path(__file__).resolve().parents[2]

DATA = PROJECT / "data" / "behavior"
OUTPUTS = PROJECT / "outputs"
RUNS = OUTPUTS / "runs"
CHECKS = OUTPUTS / "checks"
MAINTENANCE = OUTPUTS / "maintenance"
RETAINED = OUTPUTS / "retained"

CONFIGS = PROJECT / "configs"
TESTS = PROJECT / "tests"
DOCS = PROJECT / "docs"

#: 已验收运行的保留区成果入口，仅标识路径，不负责读取内容。
RUN_SOURCE_REPLAY = RETAINED / "ep543" / "source"
RUN_GENERATE_IDENTITY = RETAINED / "ep543" / "identity" / "generation"
RUN_GENERATE_XMINUS5CM = RETAINED / "ep543" / "xminus5cm" / "generation"
RUN_REPLAY_30FPS = RETAINED / "ep543" / "xminus5cm" / "replay"
RUN_EP577_SOURCE = RETAINED / "ep577" / "source"

CHECK_MODEL = RETAINED / "checks" / "robot_model"
CHECK_WHOLEBODY = RETAINED / "checks" / "wholebody_control"


@dataclass(frozen=True)
class ProjectPaths:
    """一组已解析的工程基础设施路径。

    属性:
      · project: 工程根。
      · data: BEHAVIOR 数据根。
      · outputs: 输出根。
      · runs: 运行输出根。
      · checks: 检查输出根。
      · configs: 配置根。
      · tests: 测试根。
      · docs: 文档根。
      · retained: 已验收结果根。
      · check_model: 机器人模型检查成果目录。
      · check_wholebody: 全身控制检查成果目录。

    不保留任何 episode 专名；这些由种子清单负责。
    """

    project: Path
    data: Path
    outputs: Path
    runs: Path
    checks: Path
    configs: Path
    tests: Path
    docs: Path
    retained: Path
    check_model: Path
    check_wholebody: Path


def resolve_project_paths(project_root: str | Path | None = None) -> ProjectPaths:
    """按工程根或显式平台根解析基础设施路径。

    输入:
      · project_root: 显式工程根；None 时使用本模块推导的 ``PROJECT``。
    输出:
      · 返回一组绝对路径，结果与调用方的工作目录无关。
    失败行为:
      · 传入相对路径或非目录时抛 ``ValueError``。
    """
    root = Path(project_root) if project_root is not None else PROJECT
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Project root is not a directory: {root}")
    return ProjectPaths(
        project=root,
        data=root / "data" / "behavior",
        outputs=root / "outputs",
        runs=root / "outputs" / "runs",
        checks=root / "outputs" / "checks",
        configs=root / "configs",
        tests=root / "tests",
        docs=root / "docs",
        retained=root / "outputs" / "retained",
        check_model=root / "outputs" / "retained" / "checks" / "robot_model",
        check_wholebody=root / "outputs" / "retained" / "checks" / "wholebody_control",
    )


def make_run_dir(root: str | Path, tag: str) -> Path:
    """按 ``<tag>_<时间戳>`` 建运行目录并预建 ``evidence`` 子目录。

    输入:
      · root: 运行输出根，不存在时创建。
      · tag: 运行目录名前缀。
    输出:
      · 返回新目录的绝对路径。
    失败行为:
      · ``root`` 下同名目录已存在时抛 ``FileExistsError``，不复用也不清空。
    """
    base = Path(root).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    (path / "evidence").mkdir(parents=True, exist_ok=False)
    return path


def ensure_directory(path: str | Path) -> Path:
    """确保目录存在并返回绝对路径。

    输入:
      · path: 目录路径。
    输出:
      · 返回已存在的目录绝对路径。
    失败行为:
      · 路径已存在但不是目录时抛 ``NotADirectoryError``。
    """
    resolved = Path(path).expanduser().resolve()
    if resolved.exists() and not resolved.is_dir():
        raise NotADirectoryError(str(resolved))
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def project_file(root: str | Path, relative_path: str | Path) -> Path:
    """把工程内相对路径拼到显式根下，拒绝越界路径。

    输入:
      · root: 工程根或平台根。
      · relative_path: 相对工程根的路径。
    输出:
      · 返回根的绝对路径与相对路径拼接后的绝对路径。
    失败行为:
      · ``relative_path`` 为绝对路径或解析后越出根时抛 ``ValueError``。
    """
    base = Path(root).expanduser().resolve()
    candidate = (base / relative_path).resolve()
    if base not in candidate.parents and candidate != base:
        raise ValueError(f"Path escapes project root: {relative_path}")
    return candidate


def environment_marker() -> str:
    """返回当前运行工程根的短标识，供报告使用。

    输入:
      · 无外部输入。
    输出:
      · 返回 ``<project-name>:<absolute-root>`` 字符串。
    失败行为:
      · 本函数不做 I/O，正常路径不抛异常。
    """
    return f"{PROJECT.name}:{PROJECT}"
