"""按指纹索引解码产物的缓存目录布局（元信息 + NPZ 数组，不使用 pickle）。

两层职责合在一处:
  · 条目层: 指纹计算、``<root>/<digest前16位>`` 目录布局、``meta.json`` 读写；
    ``meta.json`` 是「条目可用」的唯一判据，必须最后写，避免半成品命中。
  · 内容层: 解码后的源轨迹数组走 NPZ（无 pickle），解码误差归 ``source_path.json``，
    由调用方传入的 ``loader``/``saver`` 负责与具体数据类型互转。
基线物理状态不做缓存: 序列化快照在本版 OmniGibson 回写报 uuid 断言失败，
非序列化状态重建后回写会挂起，均已在实测中否决。
本模块不创建仿真环境、不导入 ``omnigibson``/``torch``，离线单测可直接导入。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from wbog.data.storage.json_files import read_json, write_json

FORMAT_VERSION = 1
META_NAME = "meta.json"
FINGERPRINT_CHARS = 16
SOURCE_NPZ_NAME = "source_path.npz"
SOURCE_JSON_NAME = "source_path.json"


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
    """写入条目元信息；``meta.json`` 是“条目可用”的唯一判据，必须最后写且原子落盘。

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
    # 复用公共写盘：meta.json 是「条目可用」的唯一判据，半截文件会让续跑把坏条当命中。
    write_json(target / META_NAME, payload)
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


def source_fingerprint(
    *,
    hdf5_path: str,
    start: int,
    end: int,
    active_arm: str,
    object_name: str,
    box_name: str,
    source_mode: str,
) -> str:
    """计算源轨迹解码缓存指纹，覆盖会影响源路径与基线物理状态的全部输入。

    输入: hdf5_path: 示范 HDF5 路径，指纹里固定使用绝对路径、文件大小与 mtime_ns；
        start/end: 帧区间；active_arm/object_name/box_name/source_mode: 解码语义参数。
    输出: 返回 64 位十六进制指纹。
    失败行为: HDF5 不存在时抛 ``FileNotFoundError``，避免用残缺键命中错误缓存。
    """
    absolute = os.path.abspath(hdf5_path)
    stat = os.stat(absolute)
    payload: Mapping[str, Any] = {
        "hdf5": absolute,
        "hdf5_size": int(stat.st_size),
        "hdf5_mtime_ns": int(stat.st_mtime_ns),
        "start": int(start),
        "end": int(end),
        "active_arm": str(active_arm),
        "object": str(object_name),
        "box": str(box_name),
        "source_mode": str(source_mode),
    }
    return fingerprint(payload)


def load_source_entry(root: str, digest: str, loader: Any) -> tuple[dict[str, Any] | None, Any]:
    """读取缓存条目里的源轨迹数组。

    输入: root/digest 见 ``entry_dir``；loader: 把 npz 还原为具体轨迹对象的调用方函数。
    输出: 命中返回 ``(meta, source)``，未命中或产物缺失返回 ``(None, None)``。
    失败行为: 损坏的 npz 由调用方函数抛出，本函数只负责先确认文件与元信息存在。
    """
    meta = read_meta(root, digest)
    if meta is None:
        return None, None
    target = entry_dir(root, digest)
    npz_path = target / SOURCE_NPZ_NAME
    if not npz_path.is_file():
        return None, None
    source = loader(str(npz_path))
    json_path = target / SOURCE_JSON_NAME
    if json_path.is_file():
        errors = read_json(str(json_path))
        if isinstance(errors, dict):
            # decode_errors 里既有浮点误差也有 mode/grasp_source 这类字符串，原样还原即可。
            source.decode_errors = {str(key): value for key, value in errors.items()}
    return meta, source


def store_source_entry(
    root: str,
    digest: str,
    *,
    source: Any,
    saver: Any,
    meta: Mapping[str, Any] | None = None,
) -> Path:
    """把源轨迹数组写入缓存条目；``meta.json`` 最后写，保证不会出现「半成品命中」。

    输入: root/digest 见 ``entry_dir``；source: 待缓存的轨迹对象；
        saver: 把对象写成 npz 的调用方函数；meta: 额外元信息，例如分段耗时。
    输出: 返回条目目录路径。
    失败行为: 目录不可写时异常原样抛出，不吞错。
    """
    target = entry_dir(root, digest)
    target.mkdir(parents=True, exist_ok=True)
    saver(str(target))
    write_json(str(target / SOURCE_JSON_NAME), dict(source.decode_errors))
    payload = dict(meta or {})
    payload["source_fields"] = {
        "actions": int(np.asarray(source.actions).shape[0]),
        "grasp_step": None if source.grasp_step is None else int(source.grasp_step),
        "release_step": None if source.release_step is None else int(source.release_step),
    }
    return write_meta(root, digest, payload)


def describe_cache_mismatch(
    root: str | os.PathLike[str],
    *,
    requested: Mapping[str, Any],
) -> str:
    """扫描缓存目录已有 ``meta.json``，生成“请求参数 vs 已有缓存条目”的差异诊断文本。

    输入: root: 缓存根目录；requested: 当前请求的语义参数（含 start/end/active_arm/object/box/source_mode/hdf5）。
    输出: 适合直接打印到 stderr 的多行诊断文本。
    失败行为: 目录不存在或无可读条目时返回提示文本，不抛异常。
    """
    base = Path(root)
    lines = [f"前摇缓存未命中（root={base}），请求参数: {dict(requested)}"]
    if not base.is_dir():
        lines.append("  缓存根目录尚不存在。")
        return "\n".join(lines)
    compare_keys = ("hdf5", "start", "end", "active_arm", "object", "box", "source_mode")
    found = 0
    for meta_path in sorted(base.glob(f"*/{META_NAME}")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(meta, dict):
            continue
        found += 1
        diffs = []
        for key in compare_keys:
            req_val = requested.get(key)
            cached_val = meta.get(key)
            if key == "hdf5" and req_val is not None:
                req_val = os.path.abspath(str(req_val))
            if req_val != cached_val:
                diffs.append(f"{key}: req={req_val!r} vs cached={cached_val!r}")
        tag = meta_path.parent.name
        if diffs:
            lines.append(f"  已有条目 {tag} 差异: " + "; ".join(diffs))
        else:
            lines.append(f"  已有条目 {tag} 语义字段相同（可能 HDF5 文件大小或 mtime 变化）")
    if found == 0:
        lines.append("  缓存目录中尚无有效 meta.json 条目。")
    return "\n".join(lines)
