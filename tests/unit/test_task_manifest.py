"""任务清单加载与数值/结构校验的单元测试。

覆盖：九字段满足契约、各映射字段原样传递、native_object_config 完整透传、
frame: root|link 归一化；加载器只校验初始化结构（策略名为非空字符串、parameters
为映射），具体策略是否受支持交由任务装配阶段；仓库 close_drawer_r05.yaml 的
初始化数值、R05 九项阈值与回放容差逐项对齐旧实现。
"""
import tempfile
import unittest
from pathlib import Path

import yaml

from wbog.core.contracts.scene_entities import AssetDescription
from wbog.core.contracts.task_configuration import (
    FrameBindingSpec,
    InitializationStrategySpec,
    TaskManifestView,
)
from wbog.data.config.task_manifest import TaskManifestError, load_task_manifest


def _valid_manifest_dict() -> dict:
    """返回一份能通过校验的任务清单字典。
    输入: 见测试上下文中的输入。
    输出: 断言成立即通过或有返回值。
    失败行为: 断言不成立或输入非法时抛异常。
    """
    return {
        "task_id": "close_drawer_r05",
        "task_type": "close_drawer_contact_following",
        "artifact_layout_id": "close_drawer_legacy_v1",
        "roles": {
            "cabinet": {"source": "behavior_scope", "selector": "cabinet.n.01_1"},
            "external": {
                "source": "external_asset",
                "selector": "cam",
                "native_object_config": {"type": "Camera", "sensor_kwargs": {"aperture": 40.0}},
            },
        },
        "frames": {
            "root_frame": {"role": "cabinet", "frame": "root"},
            "link_frame": {"role": "cabinet", "frame": "link", "link": "left_drawer"},
        },
        "initialization": {
            "strategy_id": "explicit_object_translation",
            "parameters": {"translation_world_m": [-0.05, 0.0, 0.0], "settle_steps": 2},
        },
        "task_parameters": {"active_arm": "left", "push_joint": "left_drawer"},
        "acceptance_config": {"criterion_id": "r05_contact_following_v1", "min_drawer_progress_m": 0.05},
        "replay_config": {"position_tolerance_m": 0.010, "rotation_tolerance_deg": 3.0},
    }


def _write_manifest(directory: Path, data: dict) -> Path:
    """把清单字典写入临时 YAML 并返回路径。
    输入: 见测试上下文中的输入。
    输出: 断言成立即通过或有返回值。
    失败行为: 断言不成立或输入非法时抛异常。
    """
    path = directory / "task.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


class TaskManifestTests(unittest.TestCase):
    """任务清单加载与校验的纯文件测试，不启动仿真。"""

    def test_satisfies_nine_field_view(self):
        """TaskManifest 满足契约九字段视图。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            manifest = load_task_manifest(_write_manifest(Path(directory), _valid_manifest_dict()))
            for field_name in (
                "task_id", "task_type", "artifact_layout_id", "roles", "frames",
                "initialization", "task_parameters", "acceptance_config", "replay_config",
            ):
                self.assertTrue(hasattr(manifest, field_name), field_name)
            self.assertIsInstance(manifest.initialization, InitializationStrategySpec)

    def test_all_fields_passed_through_unchanged(self):
        """角色/帧/任务参数/判据/回放原样带出，不丢字段不改名不填默认。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        data = _valid_manifest_dict()
        with tempfile.TemporaryDirectory() as directory:
            manifest = load_task_manifest(_write_manifest(Path(directory), data))
            self.assertEqual(manifest.task_id, "close_drawer_r05")
            self.assertEqual(manifest.task_type, "close_drawer_contact_following")
            self.assertEqual(manifest.artifact_layout_id, "close_drawer_legacy_v1")
            self.assertEqual(manifest.task_parameters, data["task_parameters"])
            self.assertEqual(manifest.acceptance_config, data["acceptance_config"])
            self.assertEqual(manifest.replay_config, data["replay_config"])
            self.assertEqual(
                manifest.initialization,
                InitializationStrategySpec(
                    strategy_id="explicit_object_translation",
                    parameters=data["initialization"]["parameters"],
                ),
            )

    def test_roles_and_native_config_passed_through(self):
        """三种来源与 native_object_config 完整透传，保持 Mapping[str, object] | None。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        data = _valid_manifest_dict()
        data["roles"]["scene_obj"] = {"source": "scene_object", "selector": "existing"}
        with tempfile.TemporaryDirectory() as directory:
            manifest = load_task_manifest(_write_manifest(Path(directory), data))
            cabinet = manifest.roles["cabinet"]
            self.assertIsInstance(cabinet, AssetDescription)
            self.assertEqual((cabinet.source, cabinet.selector), ("behavior_scope", "cabinet.n.01_1"))
            self.assertIsNone(cabinet.native_object_config)
            external = manifest.roles["external"]
            self.assertEqual(external.native_object_config,
                             {"type": "Camera", "sensor_kwargs": {"aperture": 40.0}})
            self.assertEqual(manifest.roles["scene_obj"].selector, "existing")

    def test_scheme_spellings_scope_key_and_link_name(self):
        """方案写法 scope_key/link_name 归一化为 selector/link_name。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        data = _valid_manifest_dict()
        data["roles"]["operated"] = {"source": "behavior_scope", "scope_key": "cabinet.n.01_1"}
        data["frames"]["target"] = {
            "role": "operated", "frame": "link", "link_name": "left_drawer"
        }
        with tempfile.TemporaryDirectory() as directory:
            manifest = load_task_manifest(_write_manifest(Path(directory), data))
            self.assertEqual(manifest.roles["operated"].selector, "cabinet.n.01_1")
            self.assertEqual(
                manifest.frames["target"],
                FrameBindingSpec(role="operated", link_name="left_drawer"),
            )

    def test_frames_normalized_root_and_link(self):
        """frame: root/link 归一化为 link_name=None / 具体 link。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            manifest = load_task_manifest(_write_manifest(Path(directory), _valid_manifest_dict()))
            self.assertEqual(
                manifest.frames["root_frame"], FrameBindingSpec(role="cabinet", link_name=None)
            )
            self.assertEqual(
                manifest.frames["link_frame"],
                FrameBindingSpec(role="cabinet", link_name="left_drawer"),
            )

    def test_missing_field_error(self):
        """缺必需字段抛 TaskManifestError。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        for field_name in ("task_id", "task_type", "artifact_layout_id", "roles",
                           "frames", "initialization", "task_parameters",
                           "acceptance_config", "replay_config"):
            with self.subTest(field=field_name), tempfile.TemporaryDirectory() as directory:
                data = _valid_manifest_dict()
                del data[field_name]
                with self.assertRaises(TaskManifestError):
                    load_task_manifest(_write_manifest(Path(directory), data))

    def test_role_references_nonexistent_frame_error(self):
        """帧引用不存在的角色抛 TaskManifestError。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        data = _valid_manifest_dict()
        data["frames"]["bad"] = {"role": "does_not_exist", "frame": "root"}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TaskManifestError):
                load_task_manifest(_write_manifest(Path(directory), data))

    def test_unsupported_source_error(self):
        """未支持来源抛 TaskManifestError。
        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        data = _valid_manifest_dict()
        data["roles"]["cabinet"]["source"] = "magic_source"
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TaskManifestError):
                load_task_manifest(_write_manifest(Path(directory), data))

    def test_loader_accepts_unknown_strategy_name(self):
        """通用加载器接受任意非空字符串策略名，不查全局白名单。
        输入: 一份 strategy_id 为假任务自有策略名的清单字典。
        输出: 加载成功且 initialization.strategy_id 原样带出。
        失败行为: 加载器拒绝该策略名或改写其值时断言失败。
        """
        data = _valid_manifest_dict()
        data["initialization"]["strategy_id"] = "custom_test_strategy"
        with tempfile.TemporaryDirectory() as directory:
            manifest = load_task_manifest(_write_manifest(Path(directory), data))
        self.assertEqual(manifest.initialization.strategy_id, "custom_test_strategy")

    def test_loader_rejects_non_string_strategy(self):
        """strategy_id 不是非空字符串时抛 TaskManifestError。
        输入: 一份 strategy_id 为整数 123 的清单字典。
        输出: 断言加载抛出 TaskManifestError。
        失败行为: 加载器接受非字符串策略名时断言失败。
        """
        data = _valid_manifest_dict()
        data["initialization"]["strategy_id"] = 123
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TaskManifestError):
                load_task_manifest(_write_manifest(Path(directory), data))

    def test_loader_rejects_non_mapping_parameters(self):
        """initialization.parameters 不是映射时抛 TaskManifestError。
        输入: 一份 parameters 为列表 [1, 2] 的清单字典。
        输出: 断言加载抛出 TaskManifestError。
        失败行为: 加载器接受非映射参数时断言失败。
        """
        data = _valid_manifest_dict()
        data["initialization"]["parameters"] = [1, 2]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TaskManifestError):
                load_task_manifest(_write_manifest(Path(directory), data))

    def test_repo_yaml_matches_scheme_example(self):
        """仓库 YAML 的初始化数值、九项阈值与回放容差逐项对齐旧实现。
        输入: 仓库 configs/tasks/close_drawer_r05.yaml 与已验收的固定阈值。
        输出: 九项阈值等于旧 THRESHOLDS；settle_steps==6、两个容差==0.002、 translation_world_m==[0,0,0]；回放三项为 0.02 / 0.05235987755982989 / 0.01。
        失败行为: 任一数值与旧实现不一致或 YAML 字段名漂移时断言失败。
        """
        from wbog.data.config.project_paths import CONFIGS

        # 九项 R05 阈值是已验收的固定数值，直接写在测试里作为独立基线，
        # 不再从被测实现或旧算法导入。
        THRESHOLDS = {
            "min_contact_duration_s": 1.0,
            "min_base_displacement_m": 0.05,
            "min_drawer_progress_m": 0.05,
            "max_hand_drawer_drift_m": 0.02,
            "min_base_drawer_simultaneous_s": 0.5,
            "motion_window_s": 0.1,
            "min_window_base_displacement_m": 0.001,
            "min_window_drawer_progress_m": 0.001,
            "closed_drawer_max_q_m": 0.01,
        }

        path = CONFIGS / "tasks" / "close_drawer_r05.yaml"
        manifest = load_task_manifest(path)
        self.assertEqual(manifest.task_id, "close_drawer_r05")
        self.assertEqual(
            (manifest.roles["operated_object"].source,
             manifest.roles["operated_object"].selector),
            ("behavior_scope", "cabinet.n.01_1"),
        )
        self.assertEqual(
            manifest.frames["contact_target"],
            FrameBindingSpec(role="operated_object", link_name="left_drawer"),
        )
        self.assertEqual(manifest.task_parameters["active_end_effector"], "left")
        self.assertEqual(
            manifest.task_parameters["progress_joint"],
            {"role": "operated_object", "index": 0, "unit": "m",
             "success_direction": "decreasing"},
        )

        # 初始化数值实际消费自加载结果，逐项对齐 move_cabinet 的旧行为。
        params = manifest.initialization.parameters
        self.assertEqual(manifest.initialization.strategy_id, "explicit_object_translation")
        self.assertEqual(params["translation_world_m"], [0.0, 0.0, 0.0])
        self.assertEqual(params["settle_steps"], 6)
        self.assertEqual(params["max_root_settle_error_m"], 0.002)
        self.assertEqual(params["max_articulated_joint_change"], 0.002)
        self.assertEqual(params["contained_object_policy"], "preserve_current_membership")
        self.assertEqual(params["contained_object_candidates"], "behavior_task_scope")

        # 九项 R05 阈值与已验收的固定数值逐项一致（含全部显式数值）。
        self.assertEqual(len(THRESHOLDS), 9)
        for key, legacy_value in THRESHOLDS.items():
            self.assertIn(key, manifest.acceptance_config, key)
            self.assertEqual(manifest.acceptance_config[key], legacy_value, key)
        self.assertEqual(
            manifest.acceptance_config["criterion_id"], "r05_contact_following_v1"
        )

        # 回放三项沿用 finalize 的末点比较，不接受收缩后的旧容差。
        replay = manifest.replay_config
        self.assertEqual(replay["max_base_position_error_m"], 0.02)
        self.assertEqual(replay["max_base_orientation_error_rad"], 0.05235987755982989)
        self.assertEqual(replay["max_progress_joint_error"], 0.01)

    def test_task_parameters_have_no_seed_or_media_fields(self):
        """task_parameters 不含 episode/区间/控制周期/展示相机等种子或媒体字段。
        输入: 仓库 configs/tasks/close_drawer_r05.yaml 的 task_parameters。
        输出: 断言五个种子/媒体字段均不在 task_parameters 中。
        失败行为: 任一字段被复制进 task_parameters 时断言失败。
        """
        from wbog.data.config.project_paths import CONFIGS

        path = CONFIGS / "tasks" / "close_drawer_r05.yaml"
        manifest = load_task_manifest(path)
        for field_name in ("source_episode", "source_start_frame", "source_end_frame",
                           "control_dt_s", "review_camera"):
            self.assertNotIn(field_name, manifest.task_parameters, field_name)


    def test_unsupported_strategy_rejected_at_assembly(self):
        """任务装配阶段立即拒绝未实现的初始化策略，早于任何仿真对象创建。
        输入: 仓库 close_drawer_r05.yaml 改坏 strategy_id 后的清单。
        输出: load_task_components 抛 UnsupportedInitializationStrategy。
        失败行为: 装配阶段放行、错误推迟到场景创建后时断言失败。
        """
        from wbog.core.contracts.task_hooks import UnsupportedInitializationStrategy
        from wbog.tasks.task_registry import load_task_components

        data = _valid_manifest_dict()
        data["initialization"]["strategy_id"] = "typo_strategy"
        with tempfile.TemporaryDirectory() as directory:
            manifest = load_task_manifest(_write_manifest(Path(directory), data))
            with self.assertRaises(UnsupportedInitializationStrategy):
                load_task_components(manifest)


if __name__ == "__main__":
    unittest.main()
