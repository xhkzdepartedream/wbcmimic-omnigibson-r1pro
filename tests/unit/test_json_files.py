"""JSON 证据读写与 NumPy 数值转换的单元测试。

覆盖：to_numpy_array 与旧 seed_scene.array 一致、JSON fallback 处理 ndarray/标量、
write_json/read_json 往返、非法输入拒绝。
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.storage.json_files import (
    json_fallback,
    read_json,
    to_numpy_array,
    write_json,
)


class FakeTensor:
    """最小张量替身，提供 detach().cpu()。"""

    def __init__(self, value):
        """__init__ 的测试辅助。
        输入:
          · 见调用处。
        输出:
          · 返回本步骤结果。
        失败行为:
          · 输入非法时抛异常。
        """
        self._value = value

    def detach(self):
        """返回自身，模拟 detach。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        return self

    def cpu(self):
        """返回底层数组，模拟 cpu。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        return self._value


class JsonFilesTests(unittest.TestCase):
    """JSON 与数值转换的纯文件测试。"""

    def test_to_numpy_array_matches_old_semantics(self):
        """to_numpy_array 对张量与数组都转成 float64。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        expected = np.array([1, 2, 3], dtype=float)
        np.testing.assert_array_equal(to_numpy_array(FakeTensor([1, 2, 3])), expected)
        np.testing.assert_array_equal(to_numpy_array([1, 2, 3]), expected)

    def test_json_fallback(self):
        """fallback 把 ndarray 转列表、NumPy 标量转 Python 标量。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        self.assertEqual(json_fallback(np.array([1, 2])), [1, 2])
        self.assertEqual(json_fallback(np.float64(1.5)), 1.5)
        self.assertEqual(json_fallback(np.int64(3)), 3)
        self.assertTrue(json_fallback(object()).startswith("<"))

    def test_write_read_roundtrip(self):
        """write_json/read_json 往返保留 NumPy 数值内容。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        payload = {"a": np.array([1.0, 2.0]), "b": np.float64(3.0), "s": "中文"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sub" / "data.json"
            write_json(path, payload)
            result = read_json(path)
            self.assertEqual(result["a"], [1.0, 2.0])
            self.assertEqual(result["b"], 3.0)
            self.assertEqual(result["s"], "中文")

    def test_to_numpy_array_rejects_garbage(self):
        """无法转成数值的输入向上抛异常。
        输入:
        · 见测试上下文中的输入。
        输出:
        · 断言成立即通过或有返回值。
        失败行为:
        · 断言不成立或输入非法时抛异常。
        """
        with self.assertRaises((TypeError, ValueError)):
            to_numpy_array("not-a-number")


if __name__ == "__main__":
    unittest.main()
