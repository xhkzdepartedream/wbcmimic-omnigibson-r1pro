"""PnP 前摇产物缓存：按指纹索引源路径数组与基线物理状态。

只做“键 → 条目”的落盘与读取，格式全部沿用仓库既有约定：数组走 NPZ（无 pickle），
元信息走 ``meta.json``，基线物理状态走“扁平 float64 + JSON 结构表”的 NPZ。
本模块不导入 ``omnigibson``/``torch``，离线单测可直接覆盖。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from wbog.data.storage import prefix_cache
from wbog.data.storage.json_files import read_json, write_json

SOURCE_NPZ_NAME = "source_path.npz"
SOURCE_JSON_NAME = "source_path.json"
SNAPSHOT_NAME = prefix_cache.DENSE_NAME


def build_fingerprint(
    *,
    hdf5_path: str,
    start: int,
    end: int,
    active_arm: str,
    object_name: str,
    box_name: str,
    source_mode: str,
) -> str:
    """计算前摇缓存指纹，覆盖会影响源路径与基线物理状态的全部输入。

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
    return prefix_cache.fingerprint(payload)


def load_source_entry(root: str, digest: str, loader: Any) -> tuple[dict[str, Any] | None, Any]:
    """读取缓存条目里的源路径。

    输入: root/digest 见 ``prefix_cache.entry_dir``；loader: ``load_source_path_npz``
        这类把 npz 还原为 ``PnpSourcePath`` 的调用方函数。
    输出: 命中返回 ``(meta, source)``，未命中或产物缺失返回 ``(None, None)``。
    失败行为: 损坏的 npz 由调用方函数抛出，本函数只负责先确认文件与元信息存在。
    """
    meta = prefix_cache.read_meta(root, digest)
    if meta is None:
        return None, None
    target = prefix_cache.entry_dir(root, digest)
    npz_path = target / SOURCE_NPZ_NAME
    if not npz_path.is_file():
        return None, None
    source = loader(str(npz_path))
    json_path = target / SOURCE_JSON_NAME
    if json_path.is_file():
        errors = read_json(str(json_path))
        if isinstance(errors, dict):
            source.decode_errors = {str(key): float(value) for key, value in errors.items()}
    return meta, source


def store_source_entry(
    root: str,
    digest: str,
    *,
    source: Any,
    saver: Any,
    meta: Mapping[str, Any] | None = None,
) -> Path:
    """把源路径写入缓存条目；``meta.json`` 最后写，保证不会出现“半成品命中”。

    输入: root/digest 见 ``prefix_cache.entry_dir``；source: ``PnpSourcePath``；
        saver: ``save_source_path_npz`` 这类把对象写成 npz 的调用方函数；
        meta: 额外元信息，例如分段耗时。
    输出: 返回条目目录路径。
    失败行为: 目录不可写时异常原样抛出，不吞错。
    """
    target = prefix_cache.entry_dir(root, digest)
    target.mkdir(parents=True, exist_ok=True)
    saver(str(target))
    write_json(str(target / SOURCE_JSON_NAME), dict(source.decode_errors))
    payload = dict(meta or {})
    payload["source_fields"] = {
        "actions": int(np.asarray(source.actions).shape[0]),
        "grasp_step": None if source.grasp_step is None else int(source.grasp_step),
        "release_step": None if source.release_step is None else int(source.release_step),
    }
    return prefix_cache.write_meta(root, digest, payload)


def load_snapshot_entry(root: str, digest: str) -> dict[str, Any] | None:
    """读取缓存条目里的基线物理状态（非序列化的嵌套状态字典）。

    输入: root/digest 见 ``prefix_cache.entry_dir``。
    输出: 命中返回 ``sim.load_state(..., serialized=False)`` 可直接使用的字典，未命中返回 ``None``。
    失败行为: 文件存在但结构非法时抛 ``OSError``/``ValueError``，由调用方回退到完整前摇。
    """
    meta = prefix_cache.read_meta(root, digest)
    if meta is None:
        return None
    target = prefix_cache.entry_dir(root, digest) / SNAPSHOT_NAME
    if not target.is_file():
        return None
    return prefix_cache.load_dense_state(target)


def store_snapshot_entry(root: str, digest: str, state: Mapping[str, Any], *, frame: int) -> Path:
    """把基线物理状态写入缓存条目。

    输入: root/digest 见 ``prefix_cache.entry_dir``；state: ``dump_state(serialized=False)``
        返回的嵌套字典；frame: 该状态对应的 HDF5 帧号，写入元信息便于排查。
    输出: 返回写出的 npz 路径。
    失败行为: 状态含非数值叶值时抛异常，由调用方回退到不缓存。
    """
    target = prefix_cache.entry_dir(root, digest)
    target.mkdir(parents=True, exist_ok=True)
    path = prefix_cache.save_dense_state(target / SNAPSHOT_NAME, state)
    write_json(str(target / "baseline_state.json"), {"frame": int(frame)})
    return path
