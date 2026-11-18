"""BEHAVIOR 场景实例的路径解析：把种子与平台根解析成 TRO 状态文件。

场景名、活动名与实例目录结构属于配置事实，集中在这里；pipeline 只接收解析好的绝对路径，
不拼平台路径，也不从 ``env.task`` 猜。
"""
from __future__ import annotations

from pathlib import Path

#: 本工程采集与回放使用的 BEHAVIOR 场景名。
SCENE_NAME = "house_double_floor_lower"

#: 本工程采集与回放使用的 BEHAVIOR 活动名。
TASK_NAME = "putting_away_Halloween_decorations"

#: 挑战赛实例目录相对 BEHAVIOR 根路径的前缀。
INSTANCE_RELATIVE_ROOT = "datasets/2026-challenge-task-instances/scenes"


class BehaviorScenarioError(FileNotFoundError):
    """TRO 状态文件不存在或场景实例目录缺失时抛出。"""


def instance_directory(behavior_root: str | Path) -> Path:
    """返回当前场景的实例 json 目录。

    输入:
      · behavior_root: BEHAVIOR 数据根目录的绝对路径。
    输出:
      · 返回 ``<root>/datasets/.../scenes/<SCENE_NAME>/json``。
    失败行为:
      · 路径不可拼接时抛 ``TypeError``。
    """
    return Path(behavior_root) / INSTANCE_RELATIVE_ROOT / SCENE_NAME / "json"


def resolve_tro_state_path(behavior_root: str | Path, instance_id: int,
                           scene_name: str = SCENE_NAME, task_name: str = TASK_NAME) -> Path:
    """解析某个实例的 TRO 状态文件路径。

    输入:
      · behavior_root: BEHAVIOR 数据根目录的绝对路径。
      · instance_id: 场景实例编号。
      · scene_name: 场景名，默认当前工程使用值。
      · task_name: 活动名，默认当前工程使用值。
    输出:
      · 返回存在的 TRO 状态文件绝对路径。
    失败行为:
      · 文件不存在时抛 ``BehaviorScenarioError``，消息含期望路径。
    """
    path = (
        instance_directory(behavior_root) / f"{scene_name}_task_{task_name}_instances"
        / f"{scene_name}_task_{task_name}_0_{int(instance_id)}_template-tro_state.json"
    )
    if not path.is_file():
        raise BehaviorScenarioError(f"TRO 状态文件不存在: {path}")
    return path


def resolve_instance_template_path(behavior_root: str | Path, instance_id: int,
                                   scene_name: str = SCENE_NAME,
                                   task_name: str = TASK_NAME) -> Path:
    """解析某个实例的模板 json 路径。

    输入:
      · behavior_root: BEHAVIOR 数据根目录的绝对路径。
      · instance_id: 场景实例编号。
      · scene_name: 场景名，默认当前工程使用值。
      · task_name: 活动名，默认当前工程使用值。
    输出:
      · 返回存在的实例模板 json 绝对路径。
    失败行为:
      · 文件不存在时抛 ``BehaviorScenarioError``，消息含期望路径。
    """
    path = (
        instance_directory(behavior_root) / f"{scene_name}_task_{task_name}_instances"
        / f"{scene_name}_task_{task_name}_0_{int(instance_id)}_template.json"
    )
    if not path.is_file():
        raise BehaviorScenarioError(f"实例模板不存在: {path}")
    return path
