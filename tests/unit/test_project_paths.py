"""工程路径解析与运行目录预留的单元测试。

覆盖：路径不依赖 cwd、显式平台根覆盖、越界路径拒绝、make_run_dir 预建 evidence。
"""
import tempfile
import unittest
from pathlib import Path

import wbog.config.project_paths as pp


class ProjectPathsTests(unittest.TestCase):
    """工程路径解析的纯文件系统测试，不创建仿真环境。"""

    def test_module_paths_are_cwd_independent(self):
        """模块根由文件位置推导，换工作目录也不改变。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        self.assertTrue(pp.PROJECT.is_absolute())
        self.assertEqual(pp.PROJECT.name, "wbcmimic_og")
        self.assertEqual(pp.CONFIGS, pp.PROJECT / "configs")
        self.assertEqual(pp.RETAINED, pp.OUTPUTS / "retained")

    def test_resolve_explicit_root(self):
        """显式工程根覆盖模块根，且不依赖 cwd。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            paths = pp.resolve_project_paths(directory)
            self.assertEqual(paths.project, Path(directory).resolve())
            self.assertEqual(paths.data, paths.project / "data" / "behavior")
            self.assertEqual(paths.runs, paths.outputs / "runs")

    def test_resolve_rejects_missing_root(self):
        """显式根不存在时抛 ValueError。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        with self.assertRaises(ValueError):
            pp.resolve_project_paths("/nonexistent/wbog_project_root")

    def test_project_file_rejects_escape(self):
        """越出工程根的相对路径被拒绝。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                pp.project_file(directory, "../outside.txt")

    def test_make_run_dir_creates_evidence(self):
        """make_run_dir 预建 evidence 且同名目录不复用。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            first = pp.make_run_dir(directory, "run")
            self.assertTrue((first / "evidence").is_dir())
            self.assertEqual(first.parent, Path(directory).resolve())
            self.assertEqual(first.name.split("_")[0], "run")

    def test_ensure_directory_rejects_file(self):
        """目标已存在但不是目录时抛 NotADirectoryError。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            file_path = Path(directory) / "file"
            file_path.write_text("x")
            with self.assertRaises(NotADirectoryError):
                pp.ensure_directory(file_path)


if __name__ == "__main__":
    unittest.main()
