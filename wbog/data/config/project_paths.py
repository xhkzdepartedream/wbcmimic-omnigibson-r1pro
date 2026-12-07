"""工程根与防越界路径工具。

本模块只回答一件事：把"工程根"解析成绝对路径，并保证由它拼出的路径不会逃出该根。
根目录由本文件位置推导（``<project>/wbog/data/config/`` 向上三级），不依赖进程工作
目录；显式平台根可通过 ``project_root`` 参数覆盖，便于把数据集挂到别处。

它不再声明 ``outputs/runs``、``outputs/retained/ep543`` 之类的具体布局常量：那些是各
调用点自己的约定（例如 CLI 的 ``--out`` 默认值），写在这里只会变成没人读的第二份真源。
"""
from __future__ import annotations

from pathlib import Path

#: 本文件位于 ``<project>/wbog/data/config/``，向上三级即工程根。
PROJECT = Path(__file__).resolve().parents[3]


def resolve_project_root(project_root: str | Path | None = None) -> Path:
    """解析工程根为绝对路径。

    输入: project_root: 显式工程根；None 时使用本模块推导的 ``PROJECT``。
    输出: 返回解析后的绝对路径，结果与调用方的工作目录无关。
    失败行为: 路径不存在或不是目录时抛 ``ValueError``。
    """
    root = Path(project_root) if project_root is not None else PROJECT
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Project root is not a directory: {root}")
    return root


def resolve_run_root(project_root: str | Path | None = None) -> Path:
    """解析运行输出根 ``<project>/outputs/runs``。

    输入: project_root: 显式工程根；None 时使用本模块推导的 ``PROJECT``。
    输出: 返回 ``outputs/runs`` 的绝对路径；本函数不创建目录。
    失败行为: 工程根不存在时由 ``resolve_project_root`` 抛 ``ValueError``。
    """
    return resolve_project_root(project_root) / "outputs" / "runs"


def ensure_directory(path: str | Path) -> Path:
    """确保目录存在并返回绝对路径。

    输入: path: 目录路径。
    输出: 返回已存在的目录绝对路径。
    失败行为: 路径已存在但不是目录时抛 ``NotADirectoryError``。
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
    输出: 返回根的绝对路径与相对路径拼接后的绝对路径。
    失败行为: ``relative_path`` 为绝对路径或解析后越出根时抛 ``ValueError``。
    """
    base = Path(root).expanduser().resolve()
    candidate = (base / relative_path).resolve()
    if base not in candidate.parents and candidate != base:
        raise ValueError(f"Path escapes project root: {relative_path}")
    return candidate
