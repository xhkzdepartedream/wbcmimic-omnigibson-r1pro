"""三个 pipeline 入口共用的配置装配：种子、任务清单、环境配置与任务组件。

只做解析与装配，不创建仿真、不执行流程。所有默认值都沿用旧入口已验证的取值。
"""
from __future__ import annotations

from pathlib import Path

#: 未在种子清单里声明任务配置时使用的默认任务清单。
DEFAULT_TASK_CONFIG = "configs/tasks/close_drawer_r05.yaml"


def load_source_seed(source_directory: str | Path, episode: int | None = None):
    """按源回放产物确定种子清单与配置。

    输入:
      · source_directory: 已完成的源回放目录。
      · episode: 可选 episode 编号；None 时从源摘要读取。
    输出:
      · 返回 ``(seed, source_config, source_summary)``。
    失败行为:
      · 摘要缺失、episode 与实例不匹配或种子 yaml 不可读时抛 ``ValueError``/``SeedManifestError``。
    """
    import json

    from wbog.config.seed_manifest import load_seed_manifest

    directory = Path(source_directory)
    summary = json.loads((directory / "summary.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    resolved_episode = int(episode if episode is not None else summary["episode"])
    seed = load_seed_manifest(resolved_episode)
    instance = int(summary.get("instance_id", seed.instance_id))
    if instance != seed.instance_id:
        raise ValueError("源 episode 与场景实例不匹配")
    if config["task"]["activity_instance_id"] != seed.instance_id:
        raise ValueError("源配置实例与种子清单不匹配")
    return seed, config, summary


def load_task_components(seed, task_config=None):
    """按种子清单装配任务清单与组件。

    输入:
      · seed: 已解析的种子清单。
      · task_config: 可选任务清单路径；给出时覆盖种子清单里的默认值。
    输出:
      · 返回 ``(task_manifest, components)``。
    失败行为:
      · 任务清单缺失或字段非法时抛 ``TaskManifestError``；未知任务类型抛 ``UnknownTaskTypeError``。
    """
    from wbog.config.task_manifest import load_task_manifest
    from wbog.tasks.task_registry import load_task_components as build_components

    path = task_config or seed.task_config or DEFAULT_TASK_CONFIG
    manifest = load_task_manifest(path)
    return manifest, build_components(manifest)


def environment_config(seed, resolution: int = 256):
    """按种子清单装配完整 OmniGibson 配置。

    输入:
      · seed: 已解析的种子清单。
      · resolution: 相机图像高宽，单位像素。
    输出:
      · 返回可直接交给运行时工厂的配置字典。
    失败行为:
      · 平台路径缺失或清单字段非法时抛 ``SeedManifestError``。
    """
    from wbog.config.seed_manifest import build_behavior_environment_config

    return build_behavior_environment_config(
        resolution=resolution, instance_id=seed.instance_id, manifest=seed,
    )


def segment_from_source(source_summary, start_frame: int, end_frame: int) -> tuple[int, int]:
    """校验源执行完成度并返回区间。

    输入:
      · source_summary: 源回放摘要。
      · start_frame: 起始源帧（含）。
      · end_frame: 结束源帧（不含）。
    输出:
      · 返回 ``(start_frame, end_frame)``。
    失败行为:
      · 源未完成、动作数不足或区间非法时抛 ``RuntimeError``/``ValueError``。
    """
    status = source_summary.get("status")
    if status not in ("SOURCE_PREFIX_EXECUTED", "SOURCE_EPISODE_EXECUTED"):
        raise RuntimeError("A completed source execution is required")
    if int(source_summary.get("completed_actions", 0)) < end_frame:
        raise RuntimeError("A completed source execution is required")
    if not 1 <= start_frame < end_frame:
        raise ValueError("Source interval must satisfy 1 <= start < end")
    return start_frame, end_frame
