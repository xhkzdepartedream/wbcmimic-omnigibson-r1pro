"""关抽屉任务的摆放组定义：从实测基线构造随组实体与源根位姿。

任务层用已绑定实体与 Inside 成员给出分组，组内所有成员的碰撞盒都相对该组同一个
源根位姿保存，不导入 OG、torch，也不识别碰撞几何细节。通用场景层据此读取边界，
通用几何层据此打分；任务专有的角色与成员口径只在本模块出现。
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from wbog.contracts.task_hooks import InitializationBaseline

OPERATED_ROLE = "operated_object"
CONTROLLED_ROLE = "controlled_robot"


def placement_groups_from_baseline(
    baseline: InitializationBaseline,
) -> dict[str, dict[str, object]]:
    """从基线构造摆放组，柜体组含 Inside 成员，机器人单独成组。

    输入:
      · baseline: 已捕获的实测基线，含角色实体、源根位姿与 Inside 成员。
    输出:
      · 角色键到 ``{"entity_names": (对象名, ...), "root_pose": (4, 4)}`` 的映射；
        组内所有成员的盒都相对该组同一个源根位姿保存。
    失败行为:
      · 被操作角色缺实体或缺源根位姿时抛 ``KeyError``，不静默给空组。
    """
    groups: dict[str, dict[str, object]] = {}
    operated = baseline.entities[OPERATED_ROLE]
    members = tuple(baseline.contained_entities.get(OPERATED_ROLE, ()))
    groups[OPERATED_ROLE] = {
        "entity_names": tuple([operated.object_name, *(m.object_name for m in members)]),
        "entity_refs": (operated, *members),
        "root_pose": np.asarray(baseline.root_poses_world[OPERATED_ROLE], dtype=np.float64),
    }
    robot = baseline.entities.get(CONTROLLED_ROLE)
    if robot is not None:
        groups[CONTROLLED_ROLE] = {
            "entity_names": (robot.object_name,),
            "entity_refs": (robot,),
            "root_pose": np.asarray(baseline.root_poses_world[CONTROLLED_ROLE], dtype=np.float64),
        }
    return groups
