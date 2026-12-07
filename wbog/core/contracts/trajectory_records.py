"""跨层共享的数值契约：机器人状态、轨迹数组字段与只读容器。

本模块只声明"一段机器人轨迹里有哪些量、怎么取"，不做任何 I/O，也不规定某个任务
存哪些字段：字段名与形状由任务侧自己的记录器决定。

依赖方向：只依赖标准库与 NumPy 数组类型。``runtime/`` 产出 ``RobotState``，
``storage/`` 与 ``evaluation/`` 消费 ``TrajectoryArrays``。

设计口径:
  · 这里只放**已被生产代码使用**的类型。曾有一批 ``TrajectoryRecorder``／
    ``TaskArtifactLayout`` 等 Protocol 与 ``RunContext`` 等存档布局抽象，从未有任何实现，
    真 schema 反而在 ``wbog/runtime/sim/trajectory_source.py`` 与 ``trajectory_stepper.py``
    里以字面键出现；它们已随关抽屉纵切归档一并删除，不要再凭空补回来。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


class TrajectoryFormatError(ValueError):
    """轨迹文件缺字段、形状不符或长度不一致时抛出。

    不得用默认零数组、空字典或单位矩阵补齐缺失内容冒充实测数据。
    """


#: 末端顺序。所有 (2, 4, 4) 的末端数组都按此顺序排列。
END_EFFECTOR_ORDER = ("left", "right")

#: 数组长度归属。``state`` 为 N+1 项，``action`` 为 N 项。
LENGTH_BASES = ("state", "action")

#: 轨迹种类，决定任务样本的字段集合与长度归属。
RUN_KINDS = ("source", "generation", "replay")


@dataclass(frozen=True)
class RobotState:
    """某一时刻的机器人实测状态。

    属性:
      · base_pose_world: (4, 4) 底盘世界位姿，平移单位 m。
      · controlled_joint_positions: 18 维受控关节位置，顺序为躯干 4 + 左臂 7 + 右臂 7。
      · all_joint_positions: 全部关节位置，顺序由机器人模型决定。
      · eef_poses_world: 形状 (2, 4, 4) 的末端世界位姿，按 ``END_EFFECTOR_ORDER``。
      · eef_poses_relative: 形状 (2, 4, 4) 的末端相对位姿，参考系固定为原``robot.get_relative_eef_pose(arm)`` 的定义，记录方不得另定基准。

    全身求解配置向量由 R1Pro 层显式组装为"前三项占位零 + 18 个实际关节位置"，底盘世界位姿另外传递；不得把前三项当作底盘位置或实测速度。
    """

    base_pose_world: np.ndarray
    controlled_joint_positions: np.ndarray
    all_joint_positions: np.ndarray
    eef_poses_world: np.ndarray
    eef_poses_relative: np.ndarray


@dataclass(frozen=True)
class ArrayFieldSpec:
    """一个轨迹数组字段的形状与长度约定。

    属性:
      · name: 数组名，例如 ``base``、``actions``。
      · dtype: NumPy dtype 字符串。
      · shape_tail: 单帧形状，例如 ``(4, 4)``；纯量字段为空元组。
      · length_basis: 取 ``LENGTH_BASES`` 之一，声明该字段是 N 项还是 N+1 项。
      · run_kinds: 需要该字段的轨迹种类（``RUN_KINDS`` 的子集）；不在其中的种类不要求补齐。
    """

    name: str
    dtype: str
    shape_tail: tuple[int, ...]
    length_basis: str
    run_kinds: tuple[str, ...]


@dataclass(frozen=True)
class TrajectoryArrays:
    """只读的轨迹数组集合。

    属性:
      · arrays: 数组名到数组的映射，加载后不再修改。

    旧 source、generation、replay 的字段集合并不相同；调用方按自己任务声明的字段访问，不要假设三个阶段都有同一套键。

    ``frozen`` 只禁止字段重绑定，不使内部数组变成物理只读。这里的"只读"是契约要求：消费者不得修改借入数据；实现若需要强制只读，必须自己复制或返回只读视图，并为此单独给出边界与测试，不能拿 frozen 当证据。
    """

    arrays: Mapping[str, np.ndarray]

    def __getitem__(self, name: str) -> np.ndarray:
        try:
            return self.arrays[name]
        except KeyError as exc:
            raise TrajectoryFormatError(f"轨迹缺少数组: {name}") from exc

    def files(self) -> tuple[str, ...]:
        """列出全部数组名。

        输出: 返回按名称排序的元组。
        失败行为: 本方法不做 I/O，正常路径不抛异常。
        """
        return tuple(sorted(self.arrays))

    def __contains__(self, name: str) -> bool:
        return name in self.arrays
