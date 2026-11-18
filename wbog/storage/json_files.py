"""JSON 证据读写与通用 NumPy 数值转换。

本模块承接旧 ``util.py`` 的 ``write_json`` / ``read_json`` / ``_fallback`` 以及
``seed_scene.array`` 的通用数值转换语义：``to_numpy_array`` 把 torch 张量或数组统一
转成 float64 NumPy 数组，``write_json`` 用同一套 fallback 把 NumPy 标量/数组写成
可序列化 JSON。不依赖任何 seed 模块，不创建环境，不在导入时读写文件。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def to_numpy_array(value: Any) -> np.ndarray:
    """把张量或数组统一转换成 float64 NumPy 数组。

    输入:
      · value: 带 ``detach`` 的张量、数组或可转换对象。
    输出:
      · 返回 float64 的 NumPy 数组；与旧 ``seed_scene.array`` 逐元素一致。
    失败行为:
      · 输入无法转成数值数组时向上抛出 ``TypeError`` 或 ``ValueError``。
    """
    raw = value.detach().cpu() if hasattr(value, "detach") else value
    return np.asarray(raw, dtype=float)


def json_fallback(obj: Any) -> Any:
    """把 NumPy 数值转成 JSON 可序列化对象。

    输入:
      · obj: ``json.dump`` 遇到不可直接序列化值时传入的对象。
    输出:
      · ndarray 返回列表，NumPy 标量返回 Python 标量，其余返回 ``repr`` 字符串。
    失败行为:
      · 本函数不抛自定义异常；无法识别的对象按 ``repr`` 处理。
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return repr(obj)


def write_json(path: str | Path, obj: Any) -> Path:
    """把对象写成缩进 JSON 文件，自动建父目录。

    输入:
      · path: 目标文件路径。
      · obj: 任意可被 ``json_fallback`` 处理的对象。
    输出:
      · 返回写入的文件路径。
    失败行为:
      · 目标不可写或对象含循环引用时向上抛出 ``OSError`` 或 ``TypeError``。
    """
    file_path = Path(path)
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, default=json_fallback)
    return file_path


def read_json(path: str | Path) -> Any:
    """读取 UTF-8 JSON 文件。

    输入:
      · path: JSON 文件路径。
    输出:
      · 返回反序列化后的 Python 对象。
    失败行为:
      · 文件不存在或 JSON 非法时向上抛出 ``OSError`` 或 ``json.JSONDecodeError``。
    """
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
