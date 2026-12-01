"""分段计时埋点：按名称累计墙钟，用于冷启动与批跑分段诊断。

设计要点:
  · 只在 ``WBOG_PHASE_PROFILE`` 为非空且不为 ``0`` 时记录，未开启时 ``phase`` 直接让路，
    不给主流程增加可测开销。
  · 记录单位统一为毫秒，同名分段在 ``snapshot`` 里累加并统计次数。
  · 本模块只依赖标准库，不导入仿真引擎、不写文件；输出由调用方决定（默认 stderr）。

子包：``observability/`` 只放纯观测能力，不含业务逻辑。
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from typing import Any, Iterator

#: 开启分段计时的环境变量名；取空、``0``、``false`` 时视为关闭。
ENV_FLAG = "WBOG_PHASE_PROFILE"

#: 按发生顺序保存的分段记录，元素为 ``{"name", "elapsed_ms", "fields"}``。
_RECORDS: list[dict[str, Any]] = []


def enabled() -> bool:
    """判断当前进程是否开启分段计时。

    输出: 环境变量存在且不是 ``0``/``false`` 时返回 True。
    失败行为: 本函数不抛异常。
    """
    raw = os.environ.get(ENV_FLAG, "").strip().lower()
    return bool(raw) and raw not in ("0", "false", "no")


@contextlib.contextmanager
def phase(name: str, **fields: Any) -> Iterator[None]:
    """给一段代码计时；未开启时零记录直接让路。

    输入: name: 分段名，建议用 ``模块_动作`` 形式；fields: 随记录附带的标量元数据。
    失败行为: 被包裹代码抛出的异常原样向上抛出，不计入成功记录。
    """
    if not enabled():
        yield
        return
    started = time.perf_counter()
    yield
    _RECORDS.append({
        "name": name,
        "elapsed_ms": (time.perf_counter() - started) * 1000.0,
        "fields": dict(fields),
    })


def record(name: str, elapsed_ms: float, **fields: Any) -> None:
    """直接登记一条已测好的分段耗时（如由外部计时器测得的步骤）。

    输入: name: 分段名；elapsed_ms: 耗时毫秒；fields: 随记录附带的标量元数据。
    失败行为: 未开启时不记录、不抛异常。
    """
    if not enabled():
        return
    _RECORDS.append({"name": name, "elapsed_ms": float(elapsed_ms), "fields": dict(fields)})


def snapshot() -> dict[str, dict[str, Any]]:
    """按分段名汇总累计耗时与调用次数。

    输出: ``{name: {"total_ms", "count", "max_ms"}}``，按首次出现顺序排列。
    失败行为: 本函数不抛异常。
    """
    merged: dict[str, dict[str, Any]] = {}
    for item in _RECORDS:
        bucket = merged.setdefault(item["name"], {"total_ms": 0.0, "count": 0, "max_ms": 0.0})
        bucket["total_ms"] += float(item["elapsed_ms"])
        bucket["count"] += 1
        bucket["max_ms"] = max(bucket["max_ms"], float(item["elapsed_ms"]))
    return merged


def emit(stream: Any = None, **extra: Any) -> None:
    """把汇总结果按 JSON 打印一行，便于远端日志直接抓取。

    输入:
      · stream: 输出流，缺省为 ``sys.stderr``（避免污染 stdout 的结构化 JSON）。
      · extra: 附加上下文，如 ``hdf5`` / ``start``。
    失败行为: 未开启时不输出；序列化失败抛 ``TypeError``（fields 应为标量）。
    """
    if not enabled():
        return
    payload = {"phases": snapshot(), "records": len(_RECORDS), **extra}
    (stream or sys.stderr).write("WBOG_PHASE_PROFILE " + json.dumps(payload, ensure_ascii=False) + "\n")
    (stream or sys.stderr).flush()


def reset() -> None:
    """清空已记录的样本，供同一进程内多次测量复用。

    失败行为: 本函数不抛异常。
    """
    _RECORDS.clear()
