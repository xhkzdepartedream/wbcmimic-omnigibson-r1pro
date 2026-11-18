"""静态校验：BEHAVIOR 恢复模块不再依赖旧 robot_model，关节常量来自新模块。

本测试读取源码文本做断言，不导入任何 OmniGibson / torch 依赖，也不创建仿真环境。
"""
from __future__ import annotations

import pathlib
import unittest


class BehaviorSceneRestoreImportsTest(unittest.TestCase):
    """验证关节常量导入路径已迁移。"""

    def test_imports_joint_constants_from_new_module(self):
        """恢复模块从 wbog.robots.r1pro_kinematics 导入两个关节常量。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        root = pathlib.Path(__file__).resolve().parents[2]
        source = (root / "wbog" / "sim" / "behavior_scene_restore.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "from wbog.robots.r1pro_kinematics import "
            "ARM_JOINT_NAMES, TRUNK_JOINT_NAMES",
            source,
        )

    def test_no_old_robot_model_import(self):
        """恢复模块不再从 wbog.robot_model 导入关节常量。

        输入:
          · 无外部输入。
        输出:
          · 无返回值；断言成立即通过。
        失败行为:
          · 断言不成立时抛 AssertionError。
        """
        root = pathlib.Path(__file__).resolve().parents[2]
        source = (root / "wbog" / "sim" / "behavior_scene_restore.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("from wbog.robot_model", source)


if __name__ == "__main__":
    unittest.main()
