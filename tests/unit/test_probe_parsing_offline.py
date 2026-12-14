"""探针脚本的离线解析自检：用假句柄覆盖所有真实数据的字段形态。

目的：`scripts/tools/probe_l3_recording.py` 在远端 GPU 上连错多次，全部错在「返回对象的字段类型」
（`joints` 是列表而非字典、`aabb` 是元组而非带 `.low/.high` 的对象、`planar["obstacles"]` 不是
`boxes`、`_ag_obj_in_hand` 是「臂名→物体」映射）。这些形态不需要 omnigibson、不需要 GPU，
用假句柄即可断言，故在此一次性覆盖，避免再用远端来回当调试器。
"""

from __future__ import annotations

import importlib.util
import math
import pathlib
import unittest
from unittest import mock

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_PROBE_PATH = _REPO_ROOT / "scripts" / "tools" / "probe_l3_recording.py"


def _load_probe():
    """按文件路径加载探针脚本（`scripts/` 不是包，不能常规 import）。"""
    if not _PROBE_PATH.is_file():
        raise unittest.SkipTest(f"找不到探针脚本 {_PROBE_PATH}")
    spec = importlib.util.spec_from_file_location("probe_l3_recording_under_test", _PROBE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROBE = _load_probe()


def _pose(x: float, y: float, z: float, yaw_rad: float = 0.0) -> np.ndarray:
    """构造绕 z 轴偏航的 4x4 齐次位姿。"""
    matrix = np.eye(4)
    matrix[:3, :3] = np.array([[math.cos(yaw_rad), -math.sin(yaw_rad), 0.0],
                               [math.sin(yaw_rad), math.cos(yaw_rad), 0.0],
                               [0.0, 0.0, 1.0]])
    matrix[:3, 3] = [x, y, z]
    return matrix


class _FakeJoint:
    """模拟 omnigibson 关节：只有 `joint_name` 与 `get_state()`。"""

    def __init__(self, name: str, position: float) -> None:
        self.joint_name = name
        self._position = position

    def get_state(self) -> np.ndarray:
        """返回 `[position, velocity]` 形态，与真实关节一致。"""
        return np.array([self._position, 0.0])


class _FakeObject:
    """模拟场景物体：`aabb` 可以是元组，`joints` 可以是列表或字典。"""

    def __init__(self, name: str, position=(0.0, 0.0, 0.0), yaw_rad: float = 0.0,
                 aabb=None, joints=None) -> None:
        self.name = name
        self.category = "furniture"
        self.fixed_base = True
        self._position = np.asarray(position, dtype=float)
        self._yaw = yaw_rad
        self.aabb = aabb
        self.joints = joints

    def get_position_orientation(self):
        """返回 (position, quaternion_xyzw)。"""
        half = self._yaw / 2.0
        return self._position, np.array([0.0, 0.0, math.sin(half), math.cos(half)])


class _FakeScene:
    """模拟 `env.scene`，只实现 `object_registry("name", ...)`。"""

    def __init__(self, objects) -> None:
        self._objects = {item.name: item for item in objects}

    def object_registry(self, kind: str, name: str):
        """按名字查物体；不存在时抛 `KeyError`，与 omnigibson 行为一致。"""
        if kind != "name":
            raise KeyError(kind)
        if name not in self._objects:
            raise KeyError(name)
        return self._objects[name]


class _FakeEnv:
    """模拟 `og.Environment` 的最小面。"""

    def __init__(self, objects) -> None:
        self.scene = _FakeScene(objects)


class _FakeRobotState:
    """模拟 `RobotState`，只带 `q` 与 `base_pose_world`。"""

    def __init__(self, q, base_pose_world=None) -> None:
        self.q = np.asarray(q, dtype=float)
        self.base_pose_world = _pose(0.0, 0.0, 0.0) if base_pose_world is None else base_pose_world


class _FakeTorch:
    """模拟 `session.torch`，只要 tensor 与 float32。"""

    float32 = np.float32

    @staticmethod
    def tensor(value, dtype=None):
        """按给定 dtype 转成 ndarray。"""
        return np.asarray(value, dtype=dtype if dtype is not None else np.float32)


class _FakeSim:
    """模拟 `og.sim`：记录 `load_state` 调用、`dump_state` 回放最近灌入的状态。"""

    def __init__(self) -> None:
        self.loaded: list[np.ndarray] = []
        self.steps = 0
        self.dump_override: np.ndarray | None = None

    def load_state(self, state, serialized: bool = True) -> None:
        """记录状态；`serialized` 只为对齐真实签名。"""
        self.loaded.append(np.asarray(state, dtype=float).reshape(-1))

    def dump_state(self, serialized: bool = True) -> np.ndarray:
        """返回预置的 dumped 状态，缺省回放最后灌入的状态。"""
        if self.dump_override is not None:
            return np.asarray(self.dump_override, dtype=float)
        return self.loaded[-1] if self.loaded else np.zeros(0)

    def step(self) -> None:
        self.steps += 1


class _FakeOG:
    """模拟 `og`：只需要 `sim`。"""

    def __init__(self) -> None:
        self.sim = _FakeSim()


class _FakeSession:
    """模拟 `SimulationSession`：`og`/`env`/`robot`/`torch`。"""

    def __init__(self, objects, held=None) -> None:
        self.og = _FakeOG()
        self.env = _FakeEnv(objects)
        self.torch = _FakeTorch()
        self.robot = type("FakeRobot", (), {"_ag_obj_in_hand": held or {}})()


class EntityPoseTests(unittest.TestCase):
    """`_entity_pose` 必须同时吃 `joints` 的列表与字典两种形态。"""

    def test_joints_as_list(self):
        obj = _FakeObject("dishwasher", (1.0, 2.0, 0.3), aabb=((0, 0, 0), (1, 1, 1)),
                          joints=[_FakeJoint("j_link_1", 1.396)])
        pose = PROBE._entity_pose(_FakeEnv([obj]), "dishwasher")
        self.assertEqual(pose["joints"], {"j_link_1": 1.396})
        self.assertAlmostEqual(pose["translation"][0], 1.0)

    def test_joints_as_mapping(self):
        obj = _FakeObject("counter", joints={"j_door": _FakeJoint("j_door", -0.25)})
        pose = PROBE._entity_pose(_FakeEnv([obj]), "counter")
        self.assertEqual(pose["joints"], {"j_door": -0.25})

    def test_missing_object_returns_none(self):
        self.assertIsNone(PROBE._entity_pose(_FakeEnv([]), "nope"))


class AabbTests(unittest.TestCase):
    """AABB 既可能是 `(low, high)` 元组，也可能是带 `.low/.high` 的对象。"""

    def test_tuple_bounds(self):
        low, high = PROBE._aabb_bounds(_FakeObject("a", aabb=((1, 2, 3), (4, 5, 6))))
        self.assertEqual(low, [1.0, 2.0, 3.0])
        self.assertEqual(high, [4.0, 5.0, 6.0])

    def test_attribute_bounds(self):
        box = type("Box", (), {"low": (1, 2, 3), "high": (4, 5, 6)})()
        low, high = PROBE._aabb_bounds(_FakeObject("a", aabb=box))
        self.assertEqual((low, high), ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]))

    def test_missing_aabb_raises(self):
        with self.assertRaises(AttributeError):
            PROBE._aabb_bounds(_FakeObject("a"))


class HeldNameTests(unittest.TestCase):
    """`_ag_obj_in_hand` 的值可能是物体对象、字符串、映射或容器。"""

    def test_object_and_mapping(self):
        obj = type("O", (), {"name": "task_plate"})()
        self.assertEqual(PROBE._held_names(obj), ["task_plate"])
        self.assertEqual(PROBE._held_names({"obj": obj}), ["task_plate"])
        self.assertEqual(PROBE._held_names([obj, obj]), ["task_plate"])

    def test_none_and_string(self):
        self.assertEqual(PROBE._held_names(None), [])
        self.assertEqual(PROBE._held_names("task_plate"), ["task_plate"])

    def test_per_arm_selection(self):
        held = {"left": None, "right": type("O", (), {"name": "plate"})()}
        self.assertEqual(PROBE._held_names(held.get("left")), [])
        self.assertEqual(PROBE._held_names(held.get("right")), ["plate"])


class YawTests(unittest.TestCase):
    """偏航差必须做圆周回绕，不能把 -202° 报成 +327°。"""

    def test_gap_across_boundary(self):
        self.assertAlmostEqual(PROBE._yaw_gap_deg(179.6, -179.6), 0.8, places=6)

    def test_gap_large_turn(self):
        self.assertAlmostEqual(PROBE._yaw_gap_deg(89.65, -112.72), 157.63, places=2)


class PhaseEventTests(unittest.TestCase):
    """手指命令负值代表闭合、正值代表张开；事件按穿越后的第一帧记录。"""

    def test_close_and_release(self):
        series = [1.0] * 5 + [-1.0] * 4 + [1.0] * 3
        events = PROBE._phase_events(series)
        self.assertEqual(events["close_starts"], [5])
        self.assertEqual(events["release_starts"], [9])


class ObstacleSectionTests(unittest.TestCase):
    """`extract_planar_obstacles` 返回对象列表，spatial 返回 obstacles，关系距离也不能碰 `.center`。"""

    def _patch(self, planar_objects, spatial_obstacles):
        import wbog.runtime.sim.scene_probe as real

        planar_item = type("Planar", (), {"name": "bookcase_0", "min_xy": (3.9, 10.1),
                                          "max_xy": (4.5, 10.6)})
        return (
            mock.patch.object(real, "extract_planar_obstacles",
                              return_value={"obstacles": [planar_item] * len(planar_objects),
                                            "base_xy": [5.25, 11.61],
                                            "counts": {"kept": len(planar_objects)}}),
            mock.patch.object(real, "extract_spatial_obstacles",
                              return_value={"obstacles": spatial_obstacles,
                                            "counts": {"kept": len(spatial_obstacles)}}),
        )

    def test_planar_serialized_and_relation_uses_bounds(self):
        objects = [
            _FakeObject("task_plate", (6.0, 12.3, 0.6), aabb=((5.9, 12.2, 0.59), (6.1, 12.4, 0.62))),
            _FakeObject("countertop", (5.3, 10.6, 0.9), aabb=((5.0, 10.1, 0.9), (5.6, 11.0, 0.92))),
        ]
        session = _FakeSession(objects)
        planter, spatialer = self._patch([1, 2, 3], [{"name": "countertop", "low": [5.0, 10.1, 0.9],
                                                     "high": [5.6, 11.0, 0.92]}])
        with planter, spatialer:
            result = PROBE._measure_obstacles(session.env, session.robot, ["task_plate", "countertop"],
                                             frame=0, read_frame=lambda frame: None,
                                             relation="task_plate:countertop")
        self.assertEqual(len(result["planar"]["aabbs"]), 3)
        self.assertEqual(result["planar"]["aabbs"][0]["min_xy"], [3.9, 10.1])
        self.assertNotIn("relation_error", result)
        self.assertGreater(result["relation"]["xy_surface_distance_m"], 0.0)
        self.assertEqual(result["spatial"]["count"], 1)


class StateRestoreSectionTests(unittest.TestCase):
    """恢复对比：短窗口回放、布尔标志与连续量分开统计。"""

    def _runtime(self):
        class FakeRuntime:
            def read(self):
                return {"T_world_base": _pose(6.0, 11.3, 0.005), "eef": {}, "q": np.zeros(3)}

        return FakeRuntime()

    def _states(self):
        base = np.zeros(8)
        base[:3] = [6.0, 11.3, 0.005]
        frames = []
        for index in range(6):
            state = base.copy()
            state[3] = 1.0 if index % 2 else 0.0
            state[7] = float(index) * 0.1
            frames.append(state)
        return frames

    def test_replay_window_and_alignment(self):
        states = self._states()
        session = _FakeSession([_FakeObject("plate", (1.0, 2.0, 0.5))])
        session.og.sim.dump_override = np.array([6.0, 11.3, 0.005, 1.0, 0.0, 0.0, 0.0, 0.65])
        read_frame = lambda frame: {"reading": {"T_world_base": _pose(6.0, 11.3, 0.005)},
                                    "robot_state": _FakeRobotState([0.0]),
                                    "objects": {"plate": {"translation": [1.0, 2.0, 0.5],
                                                          "yaw_deg": 0.0}}}
        result = PROBE._measure_state_restore(session.og, session, self._runtime(), states, [4], 1, 2,
                                              ["plate"], read_frame, 8)
        entry = result["frames"]["4"]
        self.assertEqual(entry["replay_start_frame"], 2)
        alignment = entry["state_alignment"]
        self.assertEqual(alignment["recorded_len"], 8)
        self.assertEqual(alignment["env_len"], 8)
        self.assertGreaterEqual(alignment["binary_flag_mismatches"], 1)
        self.assertIn("numeric_mismatches", alignment)
        self.assertEqual(entry["diff_vs_reference"]["base_translation_m"], 0.0)


class DecodeSectionTests(unittest.TestCase):
    """解码段：按臂记录持有物、误差聚合、偏航解缠。"""

    def _runtime(self):
        class FakeRuntime:
            controller_contract = {"action_idx": {"gripper_left": 0, "gripper_right": 1}}
            eef = {"left": _pose(0.1, 0.2, 0.3), "right": _pose(0.3, 0.4, 0.5)}

            def read(self):
                return {"T_world_base": _pose(1.0, 2.0, 0.0),
                        "eef": dict(self.eef),
                        "q": np.zeros(3)}

        return FakeRuntime()

    def test_held_spans_and_yaw_unwrap(self):
        actions = np.zeros((21, 23))
        actions[:, 1] = 1.0                       # 右手张开
        actions[5:15, 1] = -1.0                   # 右手闭合
        frame_yaw = {0: 0.0, 10: 60.0, 20: 150.0}
        held = {}

        def read_frame(frame):
            session.robot._ag_obj_in_hand = {"right": type("O", (), {"name": "plate"})()} if frame >= 5 else {}
            yaw = math.radians(frame_yaw.get(frame, 0.0))
            return {"reading": {"T_world_base": _pose(1.0, 2.0, 0.0, yaw),
                                "eef": {"left": _pose(0.1, 0.2, 0.3), "right": _pose(0.3, 0.4, 0.5)},
                                "q": np.zeros(3)},
                    "robot_state": _FakeRobotState([0.0], _pose(1.0, 2.0, 0.0)),
                    "objects": {}}

        session = _FakeSession([], held)
        runtime = self._runtime()
        import wbog.runtime.robots.r1pro_state as r1state

        with mock.patch.object(r1state, "finger_command_from_action",
                               side_effect=lambda action, rt, arm: float(
                                   action[0 if arm == "left" else 1])), \
             mock.patch.object(r1state, "command_eef_targets",
                               side_effect=lambda action, rt, base: {"left": _pose(0.1, 0.2, 0.3),
                                                                     "right": _pose(0.3, 0.4, 0.5)}), \
             mock.patch.object(r1state, "capture_robot_state",
                               side_effect=lambda rt, reading=None: _FakeRobotState([0.0])):
            result = PROBE._measure_decode(actions, None, runtime, session, session.og, 0, 20, 1,
                                           ["plate"], read_frame)

        self.assertEqual(result["events"]["right"]["close_starts"], [5])
        self.assertEqual(result["events"]["right"]["release_starts"], [15])
        self.assertEqual(result["held_spans"]["left"], [])
        self.assertEqual(result["held_spans"]["right"][0]["held"], ["plate"])
        self.assertGreater(result["base_yaw_delta_deg"], 0.0)
        self.assertLessEqual(result["base_yaw_step_max_deg"], 180.0)


class CompactionSectionTests(unittest.TestCase):
    """`_measure_compaction` 按控制器契约识别速度通道并保活恒速段。"""

    def test_base_velocity_preserved_from_controller_meta(self):
        actions = np.zeros((100, 6))
        actions[30:60, 1] = 0.35  # 恒定底盘速度（列由 events['base_columns'] 指定）
        meta = type("FakeMeta", (), {
            "frames": 100,
            "config": {"robots": [{"controller_config": {
                "base": {"motor_type": "velocity"},
                "arm": {"motor_type": "position"},
            }}]},
        })()
        events = {"base_columns": [0, 1, 2], "gripper_columns": {}}
        comp = PROBE._measure_compaction(actions, 0, 99, events, meta)
        self.assertEqual(comp["stats"]["velocity_signals"], ["base"])
        # 恒速段 30..60 全部保留（比不含 velocity 时 30 多帧更完整），零速段仍裁剪
        self.assertLess(comp["compacted_frames"], 100)
        self.assertGreaterEqual(comp["compacted_frames"], 35)

    def test_position_only_group_not_treated_as_velocity(self):
        actions = np.zeros((60, 4))
        actions[20:40, 0] = 0.5
        meta = type("FakeMeta", (), {
            "frames": 60,
            "config": {"robots": [{"controller_config": {
                "base": {"motor_type": "position"},
            }}]},
        })()
        events = {"base_columns": [0, 1], "gripper_columns": {}}
        comp = PROBE._measure_compaction(actions, 0, 59, events, meta)
        self.assertEqual(comp["stats"]["velocity_signals"], [])


if __name__ == "__main__":
    unittest.main()
