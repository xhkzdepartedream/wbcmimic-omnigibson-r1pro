"""前摇缓存（指纹、源路径、基线快照）的单元测试。

覆盖：指纹随输入变化、源路径 NPZ 往返保持 None 哨兵、基线快照单帧往返、
元信息缺失或损坏时回退为未命中。
"""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbog.data.storage import prefix_cache
from wbog.tasks.pnp_lunchbox.setup.source_path import (
    PnpSourcePath,
    load_source_path_npz,
    save_source_path_npz,
)
from wbog.tasks.pnp_lunchbox.setup.source_prefix_cache import (
    SNAPSHOT_NAME,
    SOURCE_NPZ_NAME,
    build_fingerprint,
    load_snapshot_entry,
    load_source_entry,
    store_snapshot_entry,
    store_source_entry,
)


def _fake_hdf5(directory: str, name: str = "ep.hdf5", payload: bytes = b"episode") -> str:
    """写一个占位 HDF5 文件并返回路径。"""
    path = Path(directory) / name
    path.write_bytes(payload)
    return str(path)


def _source_path(frames: int = 4) -> PnpSourcePath:
    """构造一份字段齐全的小 ``PnpSourcePath``。"""
    steps = frames
    return PnpSourcePath(
        actions=np.arange(steps * 23, dtype=np.float32).reshape(steps, 23),
        targets=np.arange(steps * 2 * 4 * 4, dtype=np.float32).reshape(steps, 2, 4, 4),
        targets_before=np.zeros((steps, 2, 4, 4), dtype=np.float32),
        targets_after=np.ones((steps, 2, 4, 4), dtype=np.float32),
        measured_eef=np.zeros((steps, 2, 4, 4), dtype=np.float32),
        object_pose=np.zeros((steps, 4, 4), dtype=np.float64),
        box_pose=np.zeros((steps, 4, 4), dtype=np.float64),
        base_pose=np.zeros((steps, 4, 4), dtype=np.float64),
        gripper=np.zeros((steps, 2), dtype=np.float32),
        grasp_step=None,
        release_step=3,
        decode_errors={"eef": 0.5},
        close_start=None,
        release_start=2,
    )


class PrefixCacheTests(unittest.TestCase):
    """缓存的纯文件测试，不建仿真。"""

    def test_fingerprint_tracks_inputs(self):
        """指纹随帧区间、手臂与 HDF5 文件内容变化。

        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            hdf5 = _fake_hdf5(directory)
            base = dict(hdf5_path=hdf5, start=400, end=1190, active_arm="left",
                        object_name="packing_box_210", box_name="packing_box_210",
                        source_mode="hdf5_states")
            digest = build_fingerprint(**base)
            self.assertEqual(digest, build_fingerprint(**base))
            self.assertNotEqual(digest, build_fingerprint(**{**base, "start": 401}))
            self.assertNotEqual(digest, build_fingerprint(**{**base, "active_arm": "right"}))
            Path(hdf5).write_bytes(b"episode-2")
            os.utime(hdf5, (1_700_000_000, 1_700_000_000))
            self.assertNotEqual(digest, build_fingerprint(**base))

    def test_source_entry_roundtrip_keeps_none_sentinels(self):
        """源路径往返后数组一致，``None`` 哨兵不被写成 0。

        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            digest = "a" * 64
            source = _source_path()
            store_source_entry(directory, digest, source=source,
                               saver=lambda target: save_source_path_npz(target, source))
            meta, loaded = load_source_entry(directory, digest, load_source_path_npz)
            self.assertIsNotNone(meta)
            self.assertIsNotNone(loaded)
            self.assertIsNone(loaded.grasp_step)
            self.assertEqual(loaded.release_step, 3)
            self.assertEqual(loaded.close_start, None)
            self.assertEqual(loaded.release_start, 2)
            self.assertEqual(loaded.decode_errors, {"eef": 0.5})
            np.testing.assert_array_equal(loaded.actions, source.actions)
            np.testing.assert_array_equal(loaded.targets, source.targets)
            self.assertTrue((Path(directory) / digest[:16] / SOURCE_NPZ_NAME).is_file())

    def test_snapshot_entry_roundtrip(self):
        """基线状态以“扁平 float64 + JSON 结构表”往返，标量与数组逐位一致。

        输入: 含嵌套字典、标量与数组的假状态。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            digest = "b" * 64
            source = _source_path()
            store_source_entry(directory, digest, source=source,
                               saver=lambda target: save_source_path_npz(target, source))
            state = {"0": {"/0/registry/object_registry/box/root_link/pos": np.array([1.0, 2.0, 3.0]),
                           "/0/registry/object_registry/box/root_link/ori_w": 0.5,
                           "nested": {"/x": np.zeros((2, 2))}}}
            path = store_snapshot_entry(directory, digest, state, frame=1190)
            self.assertTrue(Path(path).is_file())
            self.assertEqual(Path(path).name, SNAPSHOT_NAME)
            restored = load_snapshot_entry(directory, digest)
            np.testing.assert_array_equal(
                restored["0"]["/0/registry/object_registry/box/root_link/pos"], [1.0, 2.0, 3.0])
            self.assertEqual(restored["0"]["/0/registry/object_registry/box/root_link/ori_w"], 0.5)
            np.testing.assert_array_equal(restored["0"]["nested"]["/x"], np.zeros((2, 2)))

    def test_missing_or_corrupt_meta_returns_miss(self):
        """元信息缺失或损坏时一律回退为未命中，不抛异常。

        输入: 见测试上下文中的输入。
        输出: 断言成立即通过或有返回值。
        失败行为: 断言不成立或输入非法时抛异常。
        """
        with tempfile.TemporaryDirectory() as directory:
            digest = "c" * 64
            meta, loaded = load_source_entry(directory, digest, load_source_path_npz)
            self.assertIsNone(meta)
            self.assertIsNone(loaded)
            entry = prefix_cache.entry_dir(directory, digest)
            entry.mkdir(parents=True)
            (entry / prefix_cache.META_NAME).write_text("{not json", encoding="utf-8")
            self.assertIsNone(prefix_cache.read_meta(directory, digest))
            (entry / prefix_cache.META_NAME).write_text(
                json.dumps({"format": 999, "digest": digest}), encoding="utf-8")
            self.assertIsNone(prefix_cache.read_meta(directory, digest))


if __name__ == "__main__":
    unittest.main()
