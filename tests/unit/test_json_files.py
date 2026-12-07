"""JSON 证据读写与 NumPy 数值转换的单元测试。

覆盖：to_numpy_array 与旧 seed_scene.array 一致、JSON fallback 处理 ndarray/标量、
write_json/read_json 往返、非法输入拒绝。
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.data.storage.json_files import (
    atomic_write_json,
    is_completed_track_dir,
    json_fallback,
    read_json,
    to_numpy_array,
    write_json,
)


class FakeTensor:
    """最小张量替身，提供 detach().cpu()。"""

    def __init__(self, value):
        self._value = value

    def detach(self):
        """返回自身，模拟 detach。
        """
        return self

    def cpu(self):
        """返回底层数组，模拟 cpu。
        """
        return self._value


class JsonFilesTests(unittest.TestCase):
    """JSON 与数值转换的纯文件测试。"""

    def test_to_numpy_array_matches_old_semantics(self):
        """to_numpy_array 对张量与数组都转成 float64。
        """
        expected = np.array([1, 2, 3], dtype=float)
        np.testing.assert_array_equal(to_numpy_array(FakeTensor([1, 2, 3])), expected)
        np.testing.assert_array_equal(to_numpy_array([1, 2, 3]), expected)

    def test_json_fallback(self):
        """fallback 把 ndarray 转列表、NumPy 标量转 Python 标量。
        """
        self.assertEqual(json_fallback(np.array([1, 2])), [1, 2])
        self.assertEqual(json_fallback(np.float64(1.5)), 1.5)
        self.assertEqual(json_fallback(np.int64(3)), 3)
        self.assertTrue(json_fallback(object()).startswith("<"))

    def test_write_read_roundtrip(self):
        """write_json/read_json 往返保留 NumPy 数值内容。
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
        """
        with self.assertRaises((TypeError, ValueError)):
            to_numpy_array("not-a-number")


class AtomicWriteAndResumeGateTests(unittest.TestCase):
    """原子写盘与「这一轨能否跳过」判定的测试。"""

    def test_atomic_write_leaves_no_temp_and_overwrites(self):
        """原子写覆盖旧内容，且同目录不留临时文件。"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "summary.json"
            atomic_write_json(path, {"n": 1})
            atomic_write_json(path, {"n": 2})
            self.assertEqual(read_json(path), {"n": 2})
            leftovers = [item.name for item in path.parent.iterdir() if item.name != path.name]
            self.assertEqual(leftovers, [])

    def test_atomic_write_failure_keeps_previous_content(self):
        """循环引用导致序列化失败时，旧文件保持完整、临时文件被清掉。"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            atomic_write_json(path, {"n": 1})
            circular: list = []
            circular.append(circular)
            with self.assertRaises(ValueError):
                atomic_write_json(path, {"bad": circular})
            self.assertEqual(read_json(path), {"n": 1})
            self.assertEqual([item.name for item in Path(directory).iterdir()], [path.name])

    def test_write_json_is_atomic_by_default(self):
        """``write_json`` 默认原子：序列化失败时旧内容完整、不留临时文件。"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "summary.json"
            write_json(path, {"n": 1})
            circular: list = []
            circular.append(circular)
            with self.assertRaises(ValueError):
                write_json(path, {"bad": circular})
            self.assertEqual(read_json(path), {"n": 1})
            leftovers = [item.name for item in path.parent.iterdir() if item.name != path.name]
            self.assertEqual(leftovers, [])
            write_json(path, {"n": 2}, atomic=False)
            self.assertEqual(read_json(path), {"n": 2})
            self.assertEqual(atomic_write_json(path, {"n": 3}), write_json(path, {"n": 3}))

    def test_completed_track_dir_requires_wbc_dict(self):
        """只有 record.json 存在且 wbc 为字典时才算完成；损坏 JSON 与非字典 wbc 判否。"""
        with tempfile.TemporaryDirectory() as directory:
            track = Path(directory) / "track_a"
            self.assertFalse(is_completed_track_dir(track))
            track.mkdir()
            (track / "record.json").write_text("{半截", encoding="utf-8")
            self.assertFalse(is_completed_track_dir(track))
            write_json(track / "record.json", {"status": "EXECUTED", "wbc": None})
            self.assertFalse(is_completed_track_dir(track))
            write_json(track / "record.json", {"status": "EXECUTED", "wbc": {"frames": 3}})
            self.assertTrue(is_completed_track_dir(track))

    def test_completed_track_dir_requires_sim_states_when_asked(self):
        """require_sim_states 时缺空 npz 不跳过，有内容才跳过。"""
        with tempfile.TemporaryDirectory() as directory:
            track = Path(directory) / "track_b"
            write_json(track / "record.json", {"wbc": {"frames": 1}})
            self.assertTrue(is_completed_track_dir(track))
            self.assertFalse(is_completed_track_dir(track, require_sim_states=True))
            (track / "sim_states.npz").write_bytes(b"")
            self.assertFalse(is_completed_track_dir(track, require_sim_states=True))
            (track / "sim_states.npz").write_bytes(b"PK\x03\x04payload")
            self.assertTrue(is_completed_track_dir(track, require_sim_states=True))


if __name__ == "__main__":
    unittest.main()
