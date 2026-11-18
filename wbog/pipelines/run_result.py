"""流程执行结果：执行状态、产物路径与已执行动作数，不含质量结论。

``RunResult`` 只回答"跑到哪一步、留下什么"，不回答"是否通过 L3"。进程退出码仍由
CLI 与启动器按既有约定决定，不放进本类型。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class RunResult:
    """一次流程的对外结果。

    属性:
      · status: ``COMPLETED``／``FAILED``／``PARTIAL``；中途失败但已落盘部分产物时
        记 ``PARTIAL``。旧 CLI 认的 ``PASS`` 等状态由薄壳在写摘要时保持。
      · run_directory: 本次运行的输出目录。
      · executed_actions: 实际执行并记录的动作数。
      · error: 失败原因；成功时为 None。
      · artifact_paths: 产物名到路径的映射，路径由流程写入时登记。

    本类型不含任何"通过／未通过质量判据"的字段。
    """

    status: str
    run_directory: str
    executed_actions: int
    error: str | None = None
    artifact_paths: Mapping[str, str] = field(default_factory=dict)
