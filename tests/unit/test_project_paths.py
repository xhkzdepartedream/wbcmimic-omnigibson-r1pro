"""工程根解析与防越界路径工具的单元测试。

覆盖：根路径不依赖 cwd、显式平台根覆盖、缺失根被拒绝、越界路径被拒绝、
``outputs/runs`` 由根派生、``ensure_directory`` 拒绝同名文件。
"""
import tempfile
import unittest
from pathlib import Path

import wbog.data.config.project_paths as pp


class ProjectPathsTests(unittest.TestCase):
    """工程根解析的纯文件系统测试，不创建仿真环境。"""

    def test_module_root_is_cwd_independent(self):
        """默认根由文件位置推导，换工作目录也不改变。

        失败行为: 推导结果与文件位置不符时断言失败。
        """
        self.assertEqual(pp.PROJECT, Path(pp.__file__).resolve().parents[3])
        self.assertTrue((pp.PROJECT / "wbog").is_dir())
        self.assertEqual(pp.resolve_project_root(), pp.PROJECT)

    def test_resolve_explicit_root(self):
        """显式工程根覆盖模块根，且不依赖 cwd。
        """
        with tempfile.TemporaryDirectory() as directory:
            root = pp.resolve_project_root(directory)
            self.assertEqual(root, Path(directory).resolve())
            self.assertEqual(pp.resolve_run_root(directory), root / "outputs" / "runs")

    def test_resolve_rejects_missing_root(self):
        """显式根不存在时抛 ValueError。
        """
        with self.assertRaises(ValueError):
            pp.resolve_project_root("/nonexistent/wbog_project_root")

    def test_project_file_rejects_escape(self):
        """越出工程根的相对路径被拒绝。
        """
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                pp.project_file(directory, "../outside.txt")
            inside = pp.project_file(directory, "outputs/runs/run_1")
            self.assertEqual(inside, Path(directory).resolve() / "outputs" / "runs" / "run_1")

    def test_ensure_directory_rejects_file(self):
        """目标已存在但不是目录时抛 NotADirectoryError。
        """
        with tempfile.TemporaryDirectory() as directory:
            file_path = Path(directory) / "file"
            file_path.write_text("x")
            with self.assertRaises(NotADirectoryError):
                pp.ensure_directory(file_path)


if __name__ == "__main__":
    unittest.main()
