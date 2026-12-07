"""JSON 证据读写与通用 NumPy 数值转换。

本模块承接旧 ``util.py`` 的 ``write_json`` / ``read_json`` / ``_fallback`` 以及
``seed_scene.array`` 的通用数值转换语义：``to_numpy_array`` 把 torch 张量或数组统一
转成 float64 NumPy 数组，``write_json`` 用同一套 fallback 把 NumPy 标量/数组写成
可序列化 JSON，默认走「同目录临时文件 + ``os.replace``」原子替换（``atomic=False``
才退回直写），``atomic_write_json`` 只是它的薄别名。``is_completed_track_dir`` 是
长批量断点续跑的唯一「这一轨能不能跳过」判定。
不依赖任何 seed 模块，不创建环境，不在导入时读写文件。
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def to_numpy_array(value: Any) -> np.ndarray:
    """把张量或数组统一转换成 float64 NumPy 数组。

    输入: value: 带 ``detach`` 的张量、数组或可转换对象。
    输出: 返回 float64 的 NumPy 数组；与旧 ``seed_scene.array`` 逐元素一致。
    失败行为: 输入无法转成数值数组时向上抛出 ``TypeError`` 或 ``ValueError``。
    """
    raw = value.detach().cpu() if hasattr(value, "detach") else value
    return np.asarray(raw, dtype=float)


def json_fallback(obj: Any) -> Any:
    """把 NumPy 数值转成 JSON 可序列化对象。

    输入: obj: ``json.dump`` 遇到不可直接序列化值时传入的对象。
    输出: ndarray 返回列表，NumPy 标量返回 Python 标量，其余返回 ``repr`` 字符串。
    失败行为:
      · 本函数不抛自定义异常；无法识别的对象按 ``repr`` 处理。
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return repr(obj)


def write_json(path: str | Path, obj: Any, *, atomic: bool = True) -> Path:
    """把对象写成缩进 JSON 文件，自动建父目录；默认原子替换。

    算法与依据:
      · 长批量（逐轨跑几十分钟）中途崩溃时，直接覆盖写会留下半截 JSON，续跑端无法区分
        「没写完」与「写完了」，因此默认写盘对读者必须是原子的；
      · 临时文件与目标同目录，``os.replace`` 在同一文件系统上才是原子重命名（跨目录不一定）；
      · 失败时清掉临时文件，目标文件保持上一次的完整内容。
    输入:
      · path: 目标文件路径。
      · obj: 任意可被 ``json_fallback`` 处理的对象。
      · atomic: 默认 ``True``；仅当调用方明确接受半截文件风险（如进程内临时夹具）才传 ``False``。
    输出: 返回写入的文件路径。
    失败行为: 目标不可写或对象含循环引用时向上抛出 ``OSError`` / ``TypeError``；
      原子路径下不留下临时文件。
    """
    file_path = Path(path)
    directory = os.path.dirname(os.path.abspath(file_path))
    os.makedirs(directory, exist_ok=True)
    if not atomic:
        with open(file_path, "w", encoding="utf-8") as handle:
            json.dump(obj, handle, indent=2, ensure_ascii=False, default=json_fallback)
        return file_path
    handle_fd, temp_name = tempfile.mkstemp(
        prefix=f".{file_path.name}.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
            json.dump(obj, handle, indent=2, ensure_ascii=False, default=json_fallback)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, file_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise
    return file_path


def read_json(path: str | Path) -> Any:
    """读取 UTF-8 JSON 文件。

    输入: path: JSON 文件路径。
    输出: 返回反序列化后的 Python 对象。
    失败行为: 文件不存在或 JSON 非法时向上抛出 ``OSError`` 或 ``json.JSONDecodeError``。
    """
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: str | Path, obj: Any) -> Path:
    """``write_json(..., atomic=True)`` 的显式别名，保留给强调原子性的调用点。

    输入: path: 目标文件路径；obj: 任意可被 ``json_fallback`` 处理的对象。
    输出: 返回写入的文件路径。
    失败行为: 同 ``write_json``。
    """
    return write_json(path, obj, atomic=True)


def is_completed_track_dir(track_dir: str | Path, *, require_sim_states: bool = False) -> bool:
    """判断一条轨道目录是否已经完整落盘、可在续跑时跳过。

    算法与依据:
      · 只认「``record.json`` 存在 + 可解析为对象 + ``wbc`` 是字典」三条：``wbc`` 是逐路点
        执行的最终产物，缺它说明这条轨停在沉降或执行中途；
      · 损坏/半截 JSON（``JSONDecodeError``）与非对象内容一律判否，续跑端据此重跑而不是
        把坏记录当成功；
      · ``require_sim_states=True`` 时还要求 ``sim_states.npz`` 存在且非空——阶段二重渲染
        只消费该文件，缺了它跳过等于丢数据。
    输入: track_dir: 单轨输出目录；require_sim_states: 是否同时要求序列化状态流。
    输出: 可以跳过返回 ``True``，否则 ``False``。
    失败行为: 不抛异常；读目录/读文件失败按「未完成」处理。
    """
    directory = Path(track_dir)
    record_path = directory / "record.json"
    if not record_path.is_file():
        return False
    try:
        payload = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict) or not isinstance(payload.get("wbc"), dict):
        return False
    if require_sim_states:
        states_path = directory / "sim_states.npz"
        try:
            if not states_path.is_file() or states_path.stat().st_size <= 0:
                return False
        except OSError:
            return False
    return True
