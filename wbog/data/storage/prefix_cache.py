"""按指纹索引前摇产物的缓存目录布局（元信息 + NPZ 数组，不使用 pickle）。

本模块只负责目录布局、指纹计算与 ``meta.json`` 读写；内容数组一律交给既有实现
（``source_path``）以 NPZ 落盘，与仓库“不用 pickle”的约定一致。
不创建仿真环境、不导入 ``omnigibson``/``torch``，离线单测可直接导入。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

FORMAT_VERSION = 1
META_NAME = "meta.json"
FINGERPRINT_CHARS = 16


def fingerprint(payload: Mapping[str, Any]) -> str:
    """对指纹载荷做规范化序列化后取 sha256。

    输入: payload: 参与失效判定的键值对，值应为可 JSON 序列化的标量或列表。
    输出: 返回 64 位十六进制摘要；键序与空白不影响结果。
    失败行为: 值不可序列化时按 ``str`` 兜底，不抛异常。
    """
    canonical = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def entry_dir(root: str | os.PathLike[str], digest: str) -> Path:
    """把指纹映射为缓存条目目录。

    输入: root: 缓存根目录；digest: ``fingerprint`` 返回的摘要。
    输出: 返回 ``root/<摘要前 16 位>`` 路径；不创建目录。
    失败行为: 摘要为空时抛 ``ValueError``。
    """
    if not digest:
        raise ValueError("缓存指纹不能为空")
    return Path(root) / digest[:FINGERPRINT_CHARS]


def write_meta(root: str | os.PathLike[str], digest: str, meta: Mapping[str, Any]) -> Path:
    """写入条目元信息；``meta.json`` 是“条目可用”的唯一判据，必须最后写。

    输入: root/digest 见 ``entry_dir``；meta: 任意可 JSON 化的元信息，本函数补写
        ``format`` 与 ``digest`` 两个字段。
    输出: 返回条目目录路径。
    失败行为: 目录不可写时异常原样抛出，不吞错。
    """
    target = entry_dir(root, digest)
    target.mkdir(parents=True, exist_ok=True)
    payload = dict(meta)
    payload["format"] = FORMAT_VERSION
    payload["digest"] = digest
    with open(target / META_NAME, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
    return target


def read_meta(root: str | os.PathLike[str], digest: str) -> dict[str, Any] | None:
    """读取条目元信息。

    输入: root/digest 见 ``entry_dir``。
    输出: 命中且版本与摘要一致时返回元信息字典，否则返回 ``None``。
    失败行为: 文件缺失或 JSON 损坏时返回 ``None``，由调用方回退到完整前摇。
    """
    target = entry_dir(root, digest)
    meta_path = target / META_NAME
    if not meta_path.is_file():
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
    except Exception:  # noqa: BLE001 - 缓存损坏一律回退，不影响主流程
        return None
    if int(meta.get("format", -1)) != FORMAT_VERSION:
        return None
    if str(meta.get("digest", "")) != digest:
        return None
    return meta
