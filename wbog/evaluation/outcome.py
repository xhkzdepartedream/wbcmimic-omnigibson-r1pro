"""任务离线评估器的返回物：判定载荷、落盘路径与是否通过。

链路位置：``wbog.evaluation`` 层的中立契约，供各层评估模块与任务注册表共用，
因此不导入 omnigibson / torch / wbog.tasks（见 ``tests/unit/test_repo_hygiene.py`` 分层门禁）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class AssessmentOutcome:
    """一次离线评估的结果：判定载荷、落盘路径与是否通过。"""

    payload: Mapping[str, Any]
    out_path: str | None
    passed: bool


__all__ = ["AssessmentOutcome"]
