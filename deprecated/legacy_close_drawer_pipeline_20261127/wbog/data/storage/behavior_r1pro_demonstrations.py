"""BEHAVIOR R1Pro 示范 parquet 读取。

本模块承接旧 ``seed_scene.load_episode`` / ``episode543``：按种子清单定位 parquet，
过滤目标 episode、按帧排序并校验 23 维动作 / 61 维状态布局、有限性与 1/30 s 控制间隔。
pandas 在函数内 import，保证离线测试与 ``--help`` 不加载它；本模块不创建仿真环境。
"""
from __future__ import annotations

import numpy as np

from wbog.data.config.seed_manifest import SeedManifest, load_seed_manifest

#: 源数据控制周期，单位 s。
SOURCE_CONTROL_DT_S = 1.0 / 30.0
#: 源控制间隔校验容差，单位 s，与旧实现一致。
SOURCE_INTERVAL_TOLERANCE_S = 1e-4
#: 读取的列集合，与旧实现一致。
SOURCE_COLUMNS = (
    "episode_index",
    "frame_index",
    "timestamp",
    "action",
    "observation.state",
)


def load_behavior_demonstration_arrays(
    episode: int | SeedManifest = 543,
    project_root: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """读取一个 episode 的 23 维动作与 61 维状态数组。

    输入:
      · episode: episode 编号或已解析的 ``SeedManifest``。
      · project_root: 工程根；None 时使用默认工程根。
    输出: 返回 ``(actions, states)``，形状分别为 ``(N, 23)`` 与 ``(N, 61)``。
    失败行为: episode 少于两帧、帧号不连续、动作/状态维度不符、含非有限值或控制间隔 偏离 1/30 s 时抛 ``ValueError``。
    """
    import pandas as pd

    seed = episode if isinstance(episode, SeedManifest) else load_seed_manifest(
        episode, project_root=project_root
    )
    df = pd.read_parquet(str(seed.data), columns=list(SOURCE_COLUMNS))
    df = df[df.episode_index == seed.episode].sort_values("frame_index")
    if len(df) < 2:
        raise ValueError(f"Episode {seed.episode} has fewer than two source frames")
    if not np.array_equal(df.frame_index.to_numpy(), np.arange(len(df))):
        raise ValueError("Non-contiguous episode frames")
    actions = np.stack(df["action"].to_numpy())
    states = np.stack(df["observation.state"].to_numpy())
    if actions.shape != (len(df), 23) or states.shape != (len(df), 61):
        raise ValueError("Unexpected source action/state dimensions")
    if not np.isfinite(actions).all() or not np.isfinite(states).all():
        raise ValueError("Non-finite source data")
    timestamps = df["timestamp"].to_numpy()
    if np.max(np.abs(np.diff(timestamps) - SOURCE_CONTROL_DT_S)) > SOURCE_INTERVAL_TOLERANCE_S:
        raise ValueError("Source control interval is not 1/30 s")
    return actions, states


def load_episode543_demonstration(
    project_root: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """兼容入口：加载 ep543 的示范数组。

    输入: project_root: 工程根；None 时使用默认工程根。
    输出: 返回 ``(actions, states)``。
    失败行为: 同 ``load_behavior_demonstration_arrays``。
    """
    return load_behavior_demonstration_arrays(543, project_root=project_root)


def select_seed_for_episode(
    episode: int, project_root: str | None = None
) -> SeedManifest:
    """按 episode 选择并校验种子清单。

    输入:
      · episode: episode 编号。
      · project_root: 工程根；None 时使用默认工程根。
    输出: 返回 ``SeedManifest``。
    失败行为: episode 不受支持或清单非法时抛 ``SeedManifestError``。
    """
    return load_seed_manifest(episode, project_root=project_root)


#: 61 维源状态里 18 个受控关节的分段，顺序为躯干 4 + 左臂 7 + 右臂 7。
SOURCE_CONTROLLED_SLICES = ((53, 57), (3, 10), (28, 35))


def source_controlled_positions(source_state) -> np.ndarray:
    """从 61 维源状态里取出 18 维受控关节位置。

    输入: source_state: 形状 (61,) 的源状态。
    输出: 返回形状 (18,) 的受控关节位置，顺序为躯干 4 + 左臂 7 + 右臂 7。
    失败行为: 数组维度不足时抛 ``IndexError``。
    """
    values = np.asarray(source_state, dtype=np.float64)
    return np.concatenate([values[a:b] for a, b in SOURCE_CONTROLLED_SLICES])
