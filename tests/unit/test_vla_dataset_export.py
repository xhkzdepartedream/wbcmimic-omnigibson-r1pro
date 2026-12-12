"""标准 VLA 数据集导出与门禁的离线单测（不需要 omnigibson、不需要 GPU）。

覆盖四块纯逻辑：渲染预算红线（放行/超限抛 ``RenderBudgetError``）、三视角物理相机精确绑定
（命中/缺失/歧义）、RGB 帧清洗（RGBA 去 Alpha、浮点归一化）、HDF5 写入与断点续跑
（完成标记、脏组不误判、质检统计），以及 ``rerender_export_dataset.py --dry-run`` 的离线筛选。

步进器落盘 ``sim_states.npz`` 的部分需要 ``osqp``（``trajectory_stepper`` 导入期依赖），
因此本地缺依赖时整类跳过，远端全量测试里一定执行。
"""
from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from unittest import mock
from pathlib import Path

import numpy as np

from wbog.data.storage.vla_dataset_export import (
    DATASET_FORMAT,
    RenderBudgetError,
    discover_completed_tags,
    discover_episode_views,
    inspect_vla_hdf5,
    render_vla_preview_grid,
    resolve_triview_sensor_bindings,
    sanitize_rgb_frame,
    validate_render_budget,
    write_vla_demo_hdf5,
)
from scripts.tools import rerender_export_dataset as exporter
from wbog.core.contracts.r1pro_triview import R1PRO_TRIVIEW_SPECS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
"""仓库根目录（子进程测试的 cwd）。"""



def _sensors() -> dict[str, dict[str, str]]:
    """三路机载相机的假传感器表（prim_path 与真实层级一致，但同 shape 同 dtype）。"""
    return {
        "head_cam": {"prim_path": "/World/r1pro/zed_link/Camera"},
        "lw_cam": {"prim_path": "/World/r1pro/left_realsense_link/Camera"},
        "rw_cam": {"prim_path": "/World/r1pro/right_realsense_link/Camera"},
    }


def _write_states(run_dir: Path, frames: int = 4, state_dim: int = 6) -> None:
    """写一个最小 ``sim_states.npz``（导出端的唯一输入）。"""
    run_dir.mkdir(parents=True, exist_ok=True)
    state = np.arange(frames * state_dim, dtype=np.float32).reshape(frames, state_dim)
    np.savez_compressed(
        run_dir / "sim_states.npz",
        state=state,
        state_size=np.full(frames, state_dim, dtype=np.int64),
        action=np.zeros((frames, 23), dtype=np.float32),
        q21=np.zeros((frames, 21), dtype=np.float64),
        source_index=np.arange(frames, dtype=np.int64),
    )


class RenderBudgetTest(unittest.TestCase):
    """D3 实测硬件边界：单遍双模态 @HD 与大场景多产品都要被挡住。"""

    def test_single_modality_at_hd_passes(self):
        """单模态 320x180、三视角、场景物体 100 时不越界，摘要回报产品数。"""
        summary = validate_render_budget(
            scene_object_count=100, views=["head", "left_wrist", "right_wrist"],
            modalities=["rgb"], width=320, height=180)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["product_count"], 3)
        self.assertTrue(summary["high_resolution"])
        self.assertFalse(summary["multi_modality"])

    def test_dual_modality_at_hd_raises(self):
        """双模态且分辨率达 320x180 时抛 ``RenderBudgetError``（不静默降级）。"""
        with self.assertRaises(RenderBudgetError):
            validate_render_budget(
                scene_object_count=10, views=["head"], modalities=["rgb", "depth_linear"],
                width=320, height=180)

    def test_dual_modality_below_hd_passes(self):
        """双模态但分辨率 160x90 时放行（预算只看同时达到 HD 的情况）。"""
        summary = validate_render_budget(
            scene_object_count=300, views=["head"], modalities=["rgb", "depth_linear"],
            width=160, height=90)
        self.assertTrue(summary["ok"])
        self.assertFalse(summary["high_resolution"])
        self.assertEqual(summary["product_count"], 2)

    def test_three_products_in_large_scene_raises(self):
        """场景物体 200 > 150 且单遍三路渲染产品时抛错。"""
        with self.assertRaises(RenderBudgetError):
            validate_render_budget(
                scene_object_count=200, views=["head", "left_wrist", "right_wrist"],
                modalities=["rgb"], width=160, height=90)

    def test_empty_views_or_bad_size_raises_value_error(self):
        """空视角、空模态与非正尺寸都是参数错误，先于预算判定抛 ``ValueError``。"""
        with self.assertRaises(ValueError):
            validate_render_budget(scene_object_count=1, views=[], modalities=["rgb"],
                                   width=160, height=90)
        with self.assertRaises(ValueError):
            validate_render_budget(scene_object_count=1, views=["head"], modalities=[],
                                   width=160, height=90)
        with self.assertRaises(ValueError):
            validate_render_budget(scene_object_count=1, views=["head"], modalities=["rgb"],
                                   width=0, height=90)


class SensorBindingTest(unittest.TestCase):
    """三视角绑定只认标识（sensor_key / 父链接），不按顺序或分辨率猜。"""

    def test_binds_by_parent_link_in_prim_path(self):
        """prim_path 的父链接等于规格 ``parent_link`` 时精确命中，且保序返回。"""
        bindings = resolve_triview_sensor_bindings(
            _sensors(), ["right_wrist", "head"], specs=R1PRO_TRIVIEW_SPECS)
        self.assertEqual(list(bindings), ["right_wrist", "head"])
        self.assertEqual(bindings["head"][0], "head_cam")
        self.assertEqual(bindings["right_wrist"][0], "rw_cam")
        self.assertIn("prim_path", bindings["head"][1])

    def test_binds_by_sensor_key(self):
        """字典条目直接声明 ``sensor_key`` 时按它命中（不依赖 prim_path 形态）。"""
        sensors = {
            "cam0": {"sensor_key": "r1pro:left_realsense_link:Camera:0"},
        }
        bindings = resolve_triview_sensor_bindings(sensors, ["left_wrist"], specs=R1PRO_TRIVIEW_SPECS)
        self.assertEqual(bindings["left_wrist"][0], "cam0")

    def test_missing_sensor_raises_key_error(self):
        """视角在场景里找不到任何物理相机时抛 ``KeyError``，不退化到别的相机。"""
        sensors = {"head_cam": {"prim_path": "/World/r1pro/zed_link/Camera"}}
        with self.assertRaises(KeyError):
            resolve_triview_sensor_bindings(sensors, ["left_wrist"], specs=R1PRO_TRIVIEW_SPECS)

    def test_unknown_view_raises_key_error(self):
        """视角名不在规格表里时抛 ``KeyError``。"""
        with self.assertRaises(KeyError):
            resolve_triview_sensor_bindings(_sensors(), ["top_view"], specs=R1PRO_TRIVIEW_SPECS)

    def test_ambiguous_match_raises_key_error(self):
        """同一视角命中两路相机时拒绝猜测，抛 ``KeyError``。"""
        sensors = dict(_sensors())
        sensors["head_cam_copy"] = {"prim_path": "/World/r1pro/zed_link/Camera2"}
        with self.assertRaises(KeyError):
            resolve_triview_sensor_bindings(sensors, ["head"], specs=R1PRO_TRIVIEW_SPECS)


class FrameSanitizeTest(unittest.TestCase):
    """观测帧清洗：批次维、RGBA、浮点归一化与非法形状。"""

    def test_rgba_frame_drops_alpha(self):
        """``(H, W, 4)`` 输入剥掉 Alpha 得到 ``(H, W, 3) uint8``。"""
        raw = np.zeros((4, 5, 4), dtype=np.uint8)
        raw[..., 0] = 10
        raw[..., 3] = 255
        frame = sanitize_rgb_frame(raw)
        self.assertEqual(frame.shape, (4, 5, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertTrue(np.all(frame[..., 0] == 10))

    def test_float_frame_scales_to_uint8(self):
        """``[0, 1]`` 浮点帧乘 255 后截断为 uint8；已是 0-255 的浮点帧只做夹取。"""
        raw = np.zeros((2, 2, 3), dtype=np.float64)
        raw[0, 0] = [0.0, 0.5, 1.0]
        raw[0, 1] = [0.25, 0.999, 0.0]
        frame = sanitize_rgb_frame(raw)
        self.assertEqual(frame.dtype, np.uint8)
        self.assertEqual(frame[0, 0].tolist(), [0, 127, 255])
        self.assertEqual(frame[0, 1].tolist(), [63, 254, 0])
        already_wide = np.full((2, 2, 3), 300.0)
        self.assertTrue(np.all(sanitize_rgb_frame(already_wide) == 255))

    def test_batch_dimension_is_squeezed(self):
        """带批次维的 ``(1, H, W, 3)`` 取首帧，torch 风格对象经 ``detach`` 也可用。"""
        raw = np.zeros((1, 3, 4, 3), dtype=np.uint8)

        class _Tensor:
            """最小的 torch 张量替身：只提供 ``detach().cpu().numpy()``。"""

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return raw[0]

        frame = sanitize_rgb_frame(_Tensor())
        self.assertEqual(frame.shape, (3, 4, 3))

    def test_invalid_shape_raises(self):
        """通道数不在 1/3/4 时抛 ``ValueError``。"""
        with self.assertRaises(ValueError):
            sanitize_rgb_frame(np.zeros((4, 5, 2), dtype=np.uint8))
        with self.assertRaises(ValueError):
            sanitize_rgb_frame(np.zeros((4,), dtype=np.uint8))

    def test_expected_hw_guards_swapped_dimensions(self):
        """``expected_hw`` 拦住宽高颠倒的竖屏帧，匹配尺寸正常放行。"""
        landscape = np.zeros((90, 160, 3), dtype=np.uint8)
        portrait = np.zeros((160, 90, 3), dtype=np.uint8)
        self.assertEqual(sanitize_rgb_frame(landscape, expected_hw=(90, 160)).shape, (90, 160, 3))
        with self.assertRaises(ValueError):
            sanitize_rgb_frame(portrait, expected_hw=(90, 160))


class VlaHdf5Test(unittest.TestCase):
    """写入、完成标记、断点续跑与离线质检。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "vla.hdf5"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, tag: str, frames: int = 3) -> str:
        """写一条最小 demo（一视角 4x5 RGB）。"""
        return write_vla_demo_hdf5(
            self.path, source_tag=tag,
            actions=np.zeros((frames, 23), dtype=np.float32),
            q21=np.zeros((frames, 21)),
            states=np.ones((frames, 8), dtype=np.float32),
            state_sizes=np.full(frames, 8),
            obs_rgb_by_view={"head": [np.full((4, 5, 3), 7, dtype=np.uint8)
                                      for _ in range(frames)]},
            metadata={"note": "synthetic"},
            sensors_meta={"format": "wbog.sensors.v1", "sensors": {}})

    def test_write_then_discover_and_inspect(self):
        """写完即出现在完成标签集合里，质检无 issue 且像素统计可用。"""
        self._write("rand_00")
        self.assertEqual(discover_completed_tags(self.path), {"rand_00"})
        report = inspect_vla_hdf5(self.path)
        self.assertEqual(report["format"], DATASET_FORMAT)
        self.assertEqual(report["n_episodes"], 1)
        self.assertEqual(report["issues"], [])
        episode = report["episodes"][0]
        self.assertTrue(episode["complete"])
        self.assertEqual(episode["source_tag"], "rand_00")
        self.assertEqual(episode["action_shape"], [3, 23])
        self.assertEqual(episode["views"]["head"]["shape"], [3, 4, 5, 3])
        self.assertAlmostEqual(episode["views"]["head"]["pixel_mean"], 7.0, places=6)
        self.assertAlmostEqual(episode["views"]["head"]["pixel_nonzero_fraction"], 1.0, places=6)

    def test_append_keeps_existing_demo(self):
        """追加模式不破坏已有 demo，``n_episodes`` 递增。"""
        self._write("rand_00")
        self._write("rand_01")
        report = inspect_vla_hdf5(self.path)
        self.assertEqual(report["n_episodes"], 2)
        self.assertEqual([item["source_tag"] for item in report["episodes"]],
                         ["rand_00", "rand_01"])
        self.assertEqual(discover_completed_tags(self.path), {"rand_00", "rand_01"})

    def test_incomplete_group_is_not_treated_as_done(self):
        """半途中断留下的组（缺少 complete 标记）不算已完成，也不会被质检判为通过。"""
        import h5py

        self._write("rand_00")
        with h5py.File(self.path, "a") as handle:
            dirty = handle["data"].create_group("demo_9")
            dirty.attrs["source_tag"] = "rand_dirty"
            dirty.create_dataset("action", data=np.zeros((1, 23), dtype=np.float32))
        self.assertEqual(discover_completed_tags(self.path), {"rand_00"})
        report = inspect_vla_hdf5(self.path)
        dirty_entry = next(item for item in report["episodes"] if item["name"] == "demo_9")
        self.assertFalse(dirty_entry["complete"])
        self.assertTrue(any("demo_9" in issue for issue in report["issues"]))

    def test_duplicate_complete_tag_rejected(self):
        """同一标签已完整导出时再次写入报错，避免静默重复存数。"""
        self._write("rand_00")
        with self.assertRaises(ValueError):
            self._write("rand_00")

    def _write_views(self, tag: str, views, *, expected=None, frames: int = 3) -> str:
        """按指定视角写一条 demo（多遍合并用）。"""
        return write_vla_demo_hdf5(
            self.path, source_tag=tag,
            actions=np.zeros((frames, 23), dtype=np.float32),
            q21=np.zeros((frames, 21)),
            states=np.ones((frames, 8), dtype=np.float32),
            state_sizes=np.full(frames, 8),
            obs_rgb_by_view={view: [np.full((4, 5, 3), 7, dtype=np.uint8)
                                    for _ in range(frames)] for view in views},
            expected_views=expected)

    def test_multi_pass_views_merge_into_single_demo(self):
        """分视角多遍写同一标签：复用同一个 demo_k，覆盖全 expected 后才置 complete。"""
        self._write_views("rand_00", ["head"], expected=["head", "left_wrist"])
        self.assertEqual(discover_completed_tags(self.path), set())
        self.assertEqual(discover_episode_views(self.path), {"rand_00": {"head"}})
        self._write_views("rand_00", ["left_wrist"], expected=["head", "left_wrist"])
        self.assertEqual(discover_completed_tags(self.path), {"rand_00"})
        self.assertEqual(discover_episode_views(self.path),
                         {"rand_00": {"head", "left_wrist"}})
        report = inspect_vla_hdf5(self.path)
        self.assertEqual(report["n_episodes"], 1)
        self.assertEqual(report["issues"], [])
        self.assertEqual(sorted(report["episodes"][0]["views"]), ["head", "left_wrist"])

    def test_multi_pass_rejects_frame_mismatch(self):
        """多遍合并时帧数不一致直接拒绝，不拼出半真半假的数据集。"""
        self._write_views("rand_00", ["head"], expected=["head", "left_wrist"])
        with self.assertRaises(ValueError):
            self._write_views("rand_00", ["left_wrist"],
                              expected=["head", "left_wrist"], frames=4)

    def test_preview_grid_tiles_complete_episodes(self):
        """预览图按「行=episode、列=视角」拼图，尺寸与帧尺寸一致。"""
        for tag in ("rand_00", "rand_01"):
            self._write_views(tag, ["head", "left_wrist"])
        out = Path(self._tmp.name) / "preview" / "grid.png"
        summary = render_vla_preview_grid(self.path, out)
        self.assertEqual(summary["size"], [10, 8])
        self.assertEqual(summary["rows"], 2)
        self.assertEqual(summary["columns"], 2)
        self.assertEqual(summary["views"], ["head", "left_wrist"])
        self.assertTrue(out.is_file())

    def test_preview_grid_requires_complete_episode(self):
        """没有任何完整 episode 时预览图抛 ``ValueError``（不生成空图）。"""
        self._write_views("rand_00", ["head"], expected=["head", "left_wrist"])
        with self.assertRaises(ValueError):
            render_vla_preview_grid(self.path, Path(self._tmp.name) / "grid.png")

    def test_frame_mismatch_rejected(self):
        """各数组帧数不一致时拒绝写入（不产生半真半假的数据集）。"""
        with self.assertRaises(ValueError):
            write_vla_demo_hdf5(
                self.path, source_tag="bad",
                actions=np.zeros((3, 23)), q21=np.zeros((2, 21)),
                states=np.ones((3, 8)), state_sizes=np.full(3, 8),
                obs_rgb_by_view={"head": [np.zeros((4, 5, 3), dtype=np.uint8)] * 3})


class ExportDryRunTest(unittest.TestCase):
    """``rerender_export_dataset.py --dry-run``：筛选、断点跳过与预算预检全离线。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.out = self.root / "out" / "vla.hdf5"
        self.args_base = [
            "--run-root", str(self.root / "runs"),
            "--recording", str(self.root / "recording.hdf5"),
            "--out-hdf5", str(self.out),
            "--dry-run",
        ]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_run(self, name: str, *, grasp=True, visibility=True, frames: int = 4) -> Path:
        """造一个运行目录：sim_states + record.json + 可选 visibility_assessment.json。"""
        run_dir = self.root / "runs" / name
        _write_states(run_dir, frames=frames)
        (run_dir / "record.json").write_text(json.dumps({
            "transition_steps": frames,
            "wbc": {"grasp_triggered": grasp},
        }), encoding="utf-8")
        if visibility is not None:
            (run_dir / "visibility_assessment.json").write_text(json.dumps({
                "passed": visibility, "any_view_frame_ratio": 1.0,
            }), encoding="utf-8")
        return run_dir

    def test_dry_run_plans_without_simulation_import(self):
        """干跑输出计划 JSON，且全程不导入 ``omnigibson``。"""
        self._make_run("rand_00")
        self._make_run("rand_01", frames=6)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = exporter.main(self.args_base + ["--stride", "2"])
        self.assertEqual(code, 0)
        plan = json.loads(buffer.getvalue())
        self.assertTrue(plan["dry_run"])
        self.assertEqual(plan["discovered"], 2)
        self.assertEqual([item["tag"] for item in plan["selected"]], ["rand_00", "rand_01"])
        self.assertEqual(plan["selected"][1]["export_frames"], 3)
        self.assertTrue(plan["budget"]["ok"])
        self.assertEqual(plan["budget"]["scene_object_count_source"], "unknown")

    def test_main_consumes_the_same_plan_as_dry_run(self):
        """实跑与 ``--dry-run`` 消费同一份计划：选片、跳过原因与帧序完全一致。"""
        self._make_run("rand_00")
        self._make_run("rand_01", frames=6)
        self._make_run("rand_02", grasp=False)
        self._make_run("rand_03", visibility=False)
        flags = ["--stride", "2", "--require-grasp", "--filter-visibility"]

        dry = io.StringIO()
        with redirect_stdout(dry):
            self.assertEqual(exporter.main(self.args_base + flags), 0)
        plan = json.loads(dry.getvalue())

        captured: dict[str, object] = {}

        def fake_render(args, selected, skipped):
            captured["args"] = args
            captured["selected"] = selected
            captured["skipped"] = skipped
            return {"out_hdf5": str(args.out_hdf5), "episodes": [{"tag": "fake"}], "failed": []}

        live_argv = [item for item in self.args_base if item != "--dry-run"] + flags
        real = io.StringIO()
        with mock.patch.object(exporter, "render_candidates", fake_render), redirect_stdout(real):
            self.assertEqual(exporter.main(live_argv), 0)

        self.assertEqual(captured["selected"], plan["selected"])
        self.assertEqual(captured["skipped"], plan["skipped"])
        self.assertEqual([item["tag"] for item in captured["selected"]], ["rand_00", "rand_01"])
        self.assertEqual(
            [(item["tag"], item["reason"]) for item in captured["skipped"]],
            [("rand_02", "grasp_not_triggered"), ("rand_03", "visibility_not_passed")])

    def test_dry_run_in_subprocess_does_not_import_simulation(self):
        """子进程里单独跑干跑：全程不导入 ``omnigibson``（不被全量测试已加载模块干扰）。"""
        self._make_run("rand_00")
        argv = self.args_base + ["--stride", "2"]
        code = (
            "import sys\n"
            "from scripts.tools import rerender_export_dataset as exporter\n"
            f"assert exporter.main({argv!r}) == 0\n"
            "assert 'omnigibson' not in sys.modules, 'omnigibson 随干跑被导入'\n")
        completed = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT,
                                   capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_dry_run_filter_visibility(self):
        """``--filter-visibility`` 只留下可见性通过的目录，其余记入跳过原因。"""
        self._make_run("rand_00")
        self._make_run("rand_01", visibility=False)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exporter.main(self.args_base + ["--filter-visibility"])
        plan = json.loads(buffer.getvalue())
        self.assertEqual([item["tag"] for item in plan["selected"]], ["rand_00"])
        self.assertEqual(plan["skipped"], [{"tag": "rand_01",
                                            "reason": "visibility_not_passed"}])

    def test_dry_run_require_grasp(self):
        """``--require-grasp`` 跳过未触发抓取的失败轨。"""
        self._make_run("rand_00")
        self._make_run("rand_08", grasp=False, visibility=None)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exporter.main(self.args_base + ["--require-grasp"])
        plan = json.loads(buffer.getvalue())
        self.assertEqual([item["tag"] for item in plan["selected"]], ["rand_00"])
        self.assertEqual(plan["skipped"], [{"tag": "rand_08",
                                            "reason": "grasp_not_triggered"}])

    def test_dry_run_resume_skips_completed(self):
        """``--resume`` 按已导出文件里的完成标签跳过重复存数。"""
        self._make_run("rand_00")
        self._make_run("rand_01")
        write_vla_demo_hdf5(
            self.out, source_tag="rand_00",
            actions=np.zeros((2, 23)), q21=np.zeros((2, 21)),
            states=np.ones((2, 8)), state_sizes=np.full(2, 8),
            obs_rgb_by_view={"head": [np.zeros((2, 2, 3), dtype=np.uint8)] * 2})
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exporter.main(self.args_base + ["--resume"])
        plan = json.loads(buffer.getvalue())
        self.assertEqual([item["tag"] for item in plan["selected"]], ["rand_01"])
        self.assertEqual(plan["skipped"], [{"tag": "rand_00", "reason": "already_exported"}])

    def test_dry_run_resume_merges_partial_views(self):
        """``--resume`` 下已含部分视角的标签不跳过，而是只补缺失视角并报 missing_views。"""
        self._make_run("rand_00")
        self._make_run("rand_01")
        write_vla_demo_hdf5(
            self.out, source_tag="rand_00",
            actions=np.zeros((2, 23)), q21=np.zeros((2, 21)),
            states=np.ones((2, 8)), state_sizes=np.full(2, 8),
            obs_rgb_by_view={"head": [np.zeros((2, 2, 3), dtype=np.uint8)] * 2},
            expected_views=["head", "left_wrist"])
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exporter.main(self.args_base + ["--resume", "--views", "head,left_wrist",
                                            "--expected-views", "head,left_wrist"])
        plan = json.loads(buffer.getvalue())
        self.assertEqual([item["tag"] for item in plan["selected"]], ["rand_00", "rand_01"])
        self.assertEqual(plan["selected"][0]["missing_views"], ["left_wrist"])
        self.assertEqual(plan["selected"][1]["missing_views"], ["head", "left_wrist"])
        self.assertEqual(plan["skipped"], [])
        self.assertEqual(plan["expected_views"], ["head", "left_wrist"])

    def test_dry_run_max_episodes(self):
        """``--max-episodes`` 截断并给多余候选标注原因。"""
        for index in range(3):
            self._make_run(f"rand_0{index}")
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exporter.main(self.args_base + ["--max-episodes", "2"])
        plan = json.loads(buffer.getvalue())
        self.assertEqual(len(plan["selected"]), 2)
        self.assertEqual(plan["skipped"], [{"tag": "rand_02",
                                            "reason": "max_episodes_reached"}])

    def test_parse_views_rejects_empty(self):
        """视角串全空时抛 ``ValueError``（不允许静默导出零视角）。"""
        with self.assertRaises(ValueError):
            exporter.parse_views(" , ,")

    def test_new_cli_flags_parse_with_unchanged_defaults(self):
        """三个新开关解析正确，旧调用下默认值不变（render-passes=1/black-retries=3）。"""
        args = exporter.build_parser().parse_args(self.args_base)
        self.assertEqual(exporter.external_camera_key(args), "")
        self.assertIsNone(exporter.resolve_external_camera_spec(args))
        self.assertEqual(getattr(args, "render_passes"), 1)
        self.assertEqual(getattr(args, "black_retries"), 3)

        args2 = exporter.build_parser().parse_args(
            self.args_base + ["--external-camera", "center",
                              "--render-passes", "3", "--black-retries", "8",
                              "--width", "640", "--height", "480"])
        self.assertEqual(exporter.external_camera_key(args2), "center")
        spec = exporter.resolve_external_camera_spec(args2)
        self.assertEqual(spec["sensor_kwargs"], {"image_width": 640, "image_height": 480})
        self.assertEqual(spec["pose_frame"], "parent")

    def test_external_camera_dry_run_uses_only_that_view(self):
        """外置相机模式 dry-run：视角/期望视角都只有该相机键，不再列机载三视角。"""
        self._make_run("rand_00")
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = exporter.main(self.args_base + ["--external-camera", "center"])
        self.assertEqual(code, 0)
        plan = json.loads(buffer.getvalue())
        self.assertEqual(plan["views"], ["center"])
        self.assertEqual(plan["expected_views"], ["center"])

    def test_main_rejects_invalid_new_flag_values(self):
        """新开关负值/未知相机由 argparse 明确拒绝，不静默降级。"""
        with self.assertRaises(SystemExit):
            exporter.main(self.args_base + ["--render-passes", "0"])
        with self.assertRaises(SystemExit):
            exporter.main(self.args_base + ["--black-retries", "-1"])
        with self.assertRaises(SystemExit):
            exporter.main(self.args_base + ["--external-camera", "bogus"])

    def test_render_candidates_passes_width_height_and_checks_frame_shape(self):
        """重渲染按 ``(width, height)`` 建环境，且帧尺寸与 ``(height, width)`` 不符时记入失败。"""
        import contextlib
        from unittest import mock
        from wbog.runtime.sim import camera_specs as cam_mod
        from wbog.runtime.sim import environment as env_mod

        run_dir = self._make_run("rand_00")
        args = exporter.build_parser().parse_args([
            "--run-root", str(self.root), "--recording", "dummy.hdf5",
            "--out-hdf5", str(self.out), "--views", "head",
            "--width", "160", "--height", "90", "--stride", "2",
        ])
        captured: dict[str, object] = {}

        class _FakeSensor:
            """最小机载相机替身：按指定 ``(H, W, 3)`` 返回一帧。"""

            def __init__(self, hw: tuple[int, int]) -> None:
                self.prim_path = "/World/r1pro/zed_link/Camera"
                self._hw = hw

            def get_obs(self):
                return {"rgb": np.full((*self._hw, 3), 12, dtype=np.uint8)}, {}

        def _fake_session(hw: tuple[int, int]):
            og = types.SimpleNamespace(sim=types.SimpleNamespace(
                load_state=lambda *a, **k: None, render=lambda: None))
            torch_stub = types.SimpleNamespace(
                float32="f32", tensor=lambda values, dtype=None: values)
            return types.SimpleNamespace(
                og=og, torch=torch_stub,
                env=types.SimpleNamespace(scene=types.SimpleNamespace(objects=[1, 2])),
                robot=types.SimpleNamespace(sensors={"r1pro:zed_link:Camera:0": _FakeSensor(hw)}),
            )

        def _fake_build(scene, **kwargs):
            captured["resolution"] = kwargs["robot_sensor_resolution"]
            return {}

        selected = [{"tag": "rand_00", "dir": str(run_dir)}]
        with mock.patch.object(env_mod, "read_l3_recording_scene",
                               lambda _: types.SimpleNamespace(scene={})), \
                mock.patch.object(env_mod, "missing_object_classes", lambda _: []), \
                mock.patch.object(env_mod, "build_l3_environment_config", _fake_build), \
                mock.patch.object(env_mod, "create_omnigibson_session",
                                  lambda _: _fake_session((90, 160))), \
                mock.patch.object(env_mod, "safe_simulation_shutdown",
                                  lambda _: contextlib.nullcontext()), \
                mock.patch.object(env_mod, "flush_render_pipeline", lambda *a, **k: None), \
                mock.patch.object(cam_mod, "export_robot_sensors_metadata", lambda _: {}):
            manifest = exporter.render_candidates(args, selected, [])
        self.assertEqual(captured["resolution"], (160, 90))
        self.assertEqual(manifest["failed"], [])
        self.assertEqual(manifest["inspection"]["episodes"][0]["views"]["head"]["shape"],
                         [2, 90, 160, 3])
        # 若仿真器意外吐出竖屏 (160, 90, 3)，硬校验必须拦截而非静默写进 HDF5
        out_bad = self.root / "bad.hdf5"
        args_bad = exporter.build_parser().parse_args([
            "--run-root", str(self.root), "--recording", "dummy.hdf5",
            "--out-hdf5", str(out_bad), "--views", "head",
            "--width", "160", "--height", "90", "--stride", "2",
        ])
        with mock.patch.object(env_mod, "read_l3_recording_scene",
                               lambda _: types.SimpleNamespace(scene={})), \
                mock.patch.object(env_mod, "missing_object_classes", lambda _: []), \
                mock.patch.object(env_mod, "build_l3_environment_config", _fake_build), \
                mock.patch.object(env_mod, "create_omnigibson_session",
                                  lambda _: _fake_session((160, 90))), \
                mock.patch.object(env_mod, "safe_simulation_shutdown",
                                  lambda _: contextlib.nullcontext()), \
                mock.patch.object(env_mod, "flush_render_pipeline", lambda *a, **k: None), \
                mock.patch.object(cam_mod, "export_robot_sensors_metadata", lambda _: {}):
            manifest_bad = exporter.render_candidates(args_bad, selected, [])
        self.assertEqual(manifest_bad["episodes"], [])
        self.assertEqual(len(manifest_bad["failed"]), 1)
        self.assertIn("帧尺寸不符", manifest_bad["failed"][0]["error"])

    def test_render_passes_renders_requested_times_per_frame(self):
        """``--render-passes N`` 时每帧 load_state 后恰好多渲 N-1 次（首帧 flush 另算）。"""
        import contextlib
        from unittest import mock
        from wbog.runtime.sim import camera_specs as cam_mod
        from wbog.runtime.sim import environment as env_mod

        run_dir = self._make_run("rand_00", frames=4)
        args = exporter.build_parser().parse_args([
            "--run-root", str(self.root), "--recording", "dummy.hdf5",
            "--out-hdf5", str(self.root / "passes.hdf5"), "--views", "head",
            "--width", "16", "--height", "16", "--stride", "2",
            "--render-passes", "3", "--black-retries", "0"])
        renders = {"count": 0}

        class _FakeSensor:
            prim_path = "/World/r1pro/zed_link/Camera"

            def get_obs(self):
                return {"rgb": np.full((16, 16, 3), 12, dtype=np.uint8)}, {}

        def _fake_session():
            def _render():
                renders["count"] += 1

            og = types.SimpleNamespace(sim=types.SimpleNamespace(
                load_state=lambda *a, **k: None, render=_render))
            torch_stub = types.SimpleNamespace(
                float32="f32", tensor=lambda values, dtype=None: values)
            return types.SimpleNamespace(
                og=og, torch=torch_stub,
                env=types.SimpleNamespace(scene=types.SimpleNamespace(objects=[1, 2])),
                robot=types.SimpleNamespace(sensors={"cam": _FakeSensor()}))

        with mock.patch.object(env_mod, "read_l3_recording_scene",
                               lambda _: types.SimpleNamespace(scene={})), \
                mock.patch.object(env_mod, "missing_object_classes", lambda _: []), \
                mock.patch.object(env_mod, "build_l3_environment_config", lambda *a, **k: {}), \
                mock.patch.object(env_mod, "create_omnigibson_session", lambda _: _fake_session()), \
                mock.patch.object(env_mod, "safe_simulation_shutdown",
                                  lambda _: contextlib.nullcontext()), \
                mock.patch.object(env_mod, "flush_render_pipeline", lambda *a, **k: None), \
                mock.patch.object(cam_mod, "export_robot_sensors_metadata", lambda _: {}):
            manifest = exporter.render_candidates(
                args, [{"tag": "rand_00", "dir": str(run_dir)}], [])
        self.assertEqual(manifest["failed"], [])
        # 2 帧（stride=2 over 4），首帧 0 次额外 render + 次帧 3 次 = 3
        self.assertEqual(renders["count"], 3)
        self.assertEqual(manifest["render_passes"], 3)


@unittest.skipUnless(importlib.util.find_spec("osqp") is not None,
                     "本地缺少 osqp：步进器落盘测试只在装了求解器的环境跑")
class SimStatesArtifactTest(unittest.TestCase):
    """``TrajectoryStepper`` 在 ``record_sim_states=True`` 时逐帧取样并落 ``sim_states.npz``。"""

    def test_stepper_writes_sim_states(self):
        """注入 ``state_dumper`` 后每步取样一次，产物含对齐的 state/state_size/action/q21。"""
        import wbog.runtime.sim.trajectory_stepper as stepper_mod
        from unittest import mock

        from wbog.core.control.qp_config import WholeBodyQpConfig
        from wbog.data.config.qp_config_loader import QpConfigBundle
        from wbog.runtime.sim.trajectory_source import ARMS
        from wbog.runtime.sim.trajectory_stepper import ExecutionConfig, TrajectoryStepper

        class _Object:
            """假物体：固定位姿。"""

            def __init__(self, name: str) -> None:
                self.name = name

            def get_position(self) -> np.ndarray:
                return np.array([0.0, 0.0, 0.5])

            def get_orientation(self) -> np.ndarray:
                return np.array([0.0, 0.0, 0.0, 1.0])

        class _Runtime:
            """假运行时：``act`` 只累加调用次数。"""

            def __init__(self) -> None:
                self.kinematic_model = types.SimpleNamespace(
                    compute_link_poses_world=lambda base, q21, links: {n: np.eye(4) for n in links},
                    compute_link_linear_jacobians_world=lambda base, q21, links: {
                        n: np.zeros((3, 21)) for n in links})
                self.controller_contract = {"action_idx": {}}
                self.calls = 0

            def read(self):
                return {"eef": {arm: np.eye(4) for arm in ARMS},
                        "base": np.eye(4), "q": np.zeros(21)}

            def q21(self, reading=None):
                return np.zeros(21)

            def act(self, action):
                self.calls += 1
                return False, False

        env = types.SimpleNamespace(scene=types.SimpleNamespace(
            objects=[_Object("cup"), _Object("tray")],
            robots=[types.SimpleNamespace(_ag_obj_in_hand={})]))
        run_dir = tempfile.mkdtemp()
        counter = {"n": 0}

        def _dumper() -> np.ndarray:
            counter["n"] += 1
            return np.full(5 + counter["n"], float(counter["n"]), dtype=np.float32)

        targets = np.repeat(np.stack([np.eye(4), np.eye(4)])[None], 2, axis=0)
        with mock.patch.object(
                stepper_mod, "capture_robot_state",
                lambda runtime, reading=None, **_: types.SimpleNamespace(base_pose_world=np.eye(4))):
            stepper = TrajectoryStepper(
                env=env, runtime=_Runtime(),
                source=types.SimpleNamespace(gripper=np.array([0.5, 0.5]), release_step=None,
                                             grasp_step=None, close_start=0),
                command_targets=targets, run_dir=run_dir, object_name="cup", box_name="tray",
                qp_bundle=QpConfigBundle(config=WholeBodyQpConfig(), preset=None, frozen=(),
                                         overrides={}, source_path=None),
                config=ExecutionConfig(wait_steps=0, record_sim_states=True),
                contact_probe=lambda: {"available": False, "robot_box": False,
                                       "robot_object": False, "object_box": False},
                solve_fn=lambda *a, **k: {"status": "SOLVED", "u": np.zeros(21)},
                action_fn=lambda *a, **k: np.full(23, 0.5),
                state_dumper=_dumper,
            )
            for index in range(2):
                stepper.step_once(np.eye(4), np.eye(4), [0.5, 0.5], index)
            record = stepper.finalize(0.0)
        self.assertEqual(record["sim_states_frames"], 2)
        payload = np.load(Path(run_dir) / "sim_states.npz")
        self.assertEqual(payload["state"].shape, (2, 7))
        self.assertEqual(payload["state"].dtype, np.float32)
        self.assertEqual(payload["state_size"].tolist(), [6, 7])
        self.assertTrue(np.all(payload["state"][0, :6] == 1.0))
        self.assertEqual(payload["state"][0, 6], 0.0)
        self.assertTrue(np.all(payload["state"][1] == 2.0))
        self.assertEqual(payload["action"].shape, (2, 23))
        self.assertEqual(payload["q21"].shape, (2, 21))
        self.assertEqual(payload["source_index"].tolist(), [0, 1])
        trajectory = np.load(Path(run_dir) / "trajectory.npz")
        self.assertEqual(trajectory["action"].shape, (2, 23))

    def test_write_sim_states_artifacts_pads_to_max_width(self):
        """变长状态按本轮最大长度右侧补零，零帧不落盘。"""
        from wbog.runtime.sim.trajectory_stepper import write_sim_states_artifacts

        run_dir = tempfile.mkdtemp()
        self.assertIsNone(write_sim_states_artifacts(
            run_dir, [], np.zeros((0, 23)), np.zeros((0, 21)), np.zeros(0)))
        self.assertFalse((Path(run_dir) / "sim_states.npz").exists())
        path = write_sim_states_artifacts(
            run_dir, [np.ones(3), np.full(5, 2.0)], np.full((2, 23), 0.25),
            np.zeros((2, 21)), np.array([7, 9]))
        self.assertTrue(Path(path).is_file())
        payload = np.load(path)
        self.assertEqual(payload["state"].shape, (2, 5))
        self.assertEqual(payload["state"][0].tolist(), [1.0, 1.0, 1.0, 0.0, 0.0])
        self.assertEqual(payload["state_size"].tolist(), [3, 5])


class BlackFrameGateTest(unittest.TestCase):
    """``inspect_vla_hdf5`` 的逐帧黑帧率门禁：超标必须判不通过并给出原因。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = str(Path(self._tmp.name) / "vla.hdf5")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, tag: str, frames: list[np.ndarray]) -> None:
        """按给定帧序列写一条 demo（帧值由调用方决定，便于构造黑帧）。"""
        write_vla_demo_hdf5(
            self.path, source_tag=tag,
            actions=np.zeros((len(frames), 23), dtype=np.float32),
            q21=np.zeros((len(frames), 21)),
            states=np.ones((len(frames), 8), dtype=np.float32),
            state_sizes=np.full(len(frames), 8),
            obs_rgb_by_view={"head": frames},
            metadata={"note": "synthetic"})

    def test_clean_episode_reports_zero_black_and_passes(self):
        """全亮帧：黑帧数 0、黑帧率 0、无 issue、整体 passed。"""
        self._write("clean", [np.full((4, 5, 3), 9, dtype=np.uint8) for _ in range(4)])
        report = inspect_vla_hdf5(self.path)
        view = report["episodes"][0]["views"]["head"]
        self.assertEqual(view["black_frames"], 0)
        self.assertEqual(view["black_frame_ratio"], 0.0)
        self.assertTrue(view["black_ok"])
        self.assertTrue(report["episodes"][0]["black_ok"])
        self.assertEqual(report["issues"], [])
        self.assertTrue(report["passed"])
        self.assertEqual(report["black_frame_ratio_max"], 0.0)

    def test_black_frame_ratio_above_threshold_fails_with_reason(self):
        """4 帧里有 1 帧整幅为 0（25% > 2%）：判不通过，原因写明黑帧率与阈值。"""
        frames = [np.full((4, 5, 3), 9, dtype=np.uint8) for _ in range(3)]
        frames.insert(1, np.zeros((4, 5, 3), dtype=np.uint8))
        self._write("dirty", frames)
        report = inspect_vla_hdf5(self.path)
        view = report["episodes"][0]["views"]["head"]
        self.assertEqual(view["black_frames"], 1)
        self.assertAlmostEqual(view["black_frame_ratio"], 0.25, places=6)
        self.assertFalse(view["black_ok"])
        self.assertFalse(report["episodes"][0]["black_ok"])
        self.assertFalse(report["passed"])
        self.assertAlmostEqual(report["black_frame_ratio_max"], 0.25, places=6)
        self.assertTrue(any("黑帧率" in issue and "0.250" in issue for issue in report["issues"]))

    def test_threshold_is_configurable(self):
        """把阈值放宽到 0.30 后同一份数据即可通过，证明门禁由参数而非硬编码决定。"""
        frames = [np.full((4, 5, 3), 9, dtype=np.uint8) for _ in range(3)]
        frames.insert(0, np.zeros((4, 5, 3), dtype=np.uint8))
        self._write("dirty", frames)
        report = inspect_vla_hdf5(self.path, max_black_frame_ratio=0.30)
        self.assertTrue(report["passed"])
        self.assertEqual(report["issues"], [])
        self.assertAlmostEqual(report["max_black_frame_ratio"], 0.30, places=6)


class BlackFrameRetryTest(unittest.TestCase):
    """``capture_views_with_black_retry``：近黑帧重渲重读，正常帧零额外开销。"""

    @staticmethod
    def _sanitize(frame: np.ndarray) -> np.ndarray:
        return np.asarray(frame)

    def test_normal_frame_needs_no_extra_render(self):
        """首读即亮：重渲 0 次、残余黑帧 0。"""
        renders: list[int] = []
        frames, retried, residual = exporter.capture_views_with_black_retry(
            lambda: renders.append(1),
            lambda view: np.full((4, 5, 3), 8, dtype=np.uint8),
            ["head", "left_wrist"],
            sanitize=self._sanitize)
        self.assertEqual(renders, [])
        self.assertEqual(retried, 0)
        self.assertEqual(residual, 0)
        self.assertEqual(sorted(frames), ["head", "left_wrist"])

    def test_black_frame_triggers_single_rerender(self):
        """首读整幅为 0：重渲 1 次后拿到有效帧，残余黑帧 0。"""
        state = {"n": 0, "renders": 0}

        def render() -> None:
            state["renders"] += 1
            state["n"] += 1

        def read(view: str) -> np.ndarray:
            value = 0 if state["n"] == 0 else 7
            return np.full((4, 5, 3), value, dtype=np.uint8)

        frames, retried, residual = exporter.capture_views_with_black_retry(
            render, read, ["head"], sanitize=self._sanitize)
        self.assertEqual(state["renders"], 1)
        self.assertEqual(retried, 1)
        self.assertEqual(residual, 0)
        self.assertEqual(int(frames["head"].mean()), 7)

    def test_persistent_black_frame_stops_after_retry_budget(self):
        """一直黑也不无限重试：用满预算后如实返回残余黑帧数。"""
        renders: list[int] = []
        frames, retried, residual = exporter.capture_views_with_black_retry(
            lambda: renders.append(1),
            lambda view: np.zeros((4, 5, 3), dtype=np.uint8),
            ["head", "right_wrist"],
            sanitize=self._sanitize, retries=2)
        self.assertEqual(len(renders), 2)
        self.assertEqual(retried, 2)
        self.assertEqual(residual, 2)
        self.assertEqual(int(frames["head"].mean()), 0)

    def test_negative_retries_rejected(self):
        """``retries`` 为负说明调用方逻辑有误，直接报错而不是静默按 0 处理。"""
        with self.assertRaises(ValueError):
            exporter.capture_views_with_black_retry(
                lambda: None, lambda view: np.zeros((2, 2, 3), dtype=np.uint8),
                ["head"], sanitize=self._sanitize, retries=-1)


if __name__ == "__main__":
    unittest.main()
