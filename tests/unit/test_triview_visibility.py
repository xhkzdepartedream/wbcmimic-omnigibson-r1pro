"""三视角视锥可见性、传感器元数据与 L3 传感器闸门的离线单测（纯 CPU）。"""
from __future__ import annotations

import unittest

import numpy as np

from wbog.evaluation.visibility import (
    DEFAULT_INTRINSICS,
    R1PRO_TRIVIEW_SPECS,
    evaluate_triview_frustum_visibility,
    intrinsics_matrix,
    project_points_opengl,
    read_sensors_json,
    summarize_seg_instance_visibility,
    write_sensors_json,
)
from wbog.runtime.sim.camera_specs import compute_r1pro_triview_poses_offline
from wbog.runtime.sim.environment import L3RecordingScene, build_l3_environment_config


def _translation(xyz):
    matrix = np.eye(4)
    matrix[:3, 3] = xyz
    return matrix


def _yaw(angle):
    cos, sin = np.cos(angle), np.sin(angle)
    matrix = np.eye(4)
    matrix[:3, :3] = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    return matrix


class OpenGLProjectionTest(unittest.TestCase):
    def test_center_of_view_maps_to_principal_point(self):
        pose = np.eye(4)  # 相机在原点、光轴 -Z
        point = np.array([[0.0, 0.0, -2.0]])
        uv, forward, in_frame = project_points_opengl(point, pose)
        self.assertTrue(in_frame.all())
        self.assertAlmostEqual(float(uv[0, 0]), DEFAULT_INTRINSICS["cx"], places=6)
        self.assertAlmostEqual(float(uv[0, 1]), DEFAULT_INTRINSICS["cy"], places=6)
        self.assertAlmostEqual(float(forward[0]), 2.0, places=6)

    def test_positive_z_is_behind_camera(self):
        uv, forward, in_frame = project_points_opengl(np.array([[0.0, 0.0, 1.0]]), np.eye(4))
        self.assertFalse(bool(in_frame[0]))
        self.assertLess(float(forward[0]), 0.0)

    def test_x_right_and_y_up_signs(self):
        pose = np.eye(4)
        right = project_points_opengl(np.array([[0.1, 0.0, -2.0]]), pose)[0][0]
        up = project_points_opengl(np.array([[0.0, 0.1, -2.0]]), pose)[0][0]
        self.assertGreater(float(right[0]), DEFAULT_INTRINSICS["cx"])  # +X 在画面右侧
        self.assertLess(float(up[1]), DEFAULT_INTRINSICS["cy"])        # +Y 在画面上方（v 变小）

    def test_out_of_frame_when_beyond_width(self):
        uv, _, in_frame = project_points_opengl(np.array([[5.0, 0.0, -2.0]]), np.eye(4))
        self.assertFalse(bool(in_frame[0]))
        self.assertGreater(float(uv[0, 0]), DEFAULT_INTRINSICS["width"])

    def test_intrinsics_matrix_shape(self):
        matrix = intrinsics_matrix()
        self.assertEqual(matrix.shape, (3, 3))
        self.assertAlmostEqual(float(matrix[0, 0]), DEFAULT_INTRINSICS["fx"])
        self.assertAlmostEqual(float(matrix[1, 2]), DEFAULT_INTRINSICS["cy"])


class TriviewFrustumTest(unittest.TestCase):
    def _poses(self, frames, offset=0.0):
        base = _translation([0.0, 0.0, offset])
        return {view: np.repeat(base[None, ...], frames, axis=0) for view in R1PRO_TRIVIEW_SPECS}

    def test_all_visible_in_front(self):
        poses = self._poses(5)
        targets = np.tile(np.array([0.0, 0.0, -2.0]), (5, 1))
        report = evaluate_triview_frustum_visibility(poses, targets)
        self.assertEqual(report["frames"], 5)
        self.assertAlmostEqual(report["any_view_frame_ratio"], 1.0)
        self.assertTrue(report["passed"])
        for view in R1PRO_TRIVIEW_SPECS:
            self.assertAlmostEqual(report["per_view"][view]["in_frame_ratio"], 1.0)
            self.assertAlmostEqual(report["per_view"][view]["mean_forward_m"], 2.0, places=6)

    def test_behind_camera_counts_as_invisible(self):
        poses = self._poses(4)
        targets = np.tile(np.array([0.0, 0.0, 3.0]), (4, 1))
        report = evaluate_triview_frustum_visibility(poses, targets, min_any_view_ratio=0.5)
        self.assertAlmostEqual(report["any_view_frame_ratio"], 0.0)
        self.assertFalse(report["passed"])

    def test_windows_split_ratios(self):
        poses = self._poses(10)
        targets = np.array([[0.0, 0.0, -2.0]] * 5 + [[9.0, 0.0, -2.0]] * 5)
        report = evaluate_triview_frustum_visibility(
            poses, targets, windows={"pre_grasp": (0, 5), "carry": (5, 10)}, min_any_view_ratio=0.5)
        self.assertAlmostEqual(report["windows"]["pre_grasp"]["any_view_ratio"], 1.0)
        self.assertAlmostEqual(report["windows"]["carry"]["any_view_ratio"], 0.0)
        self.assertAlmostEqual(report["windows"]["all"]["any_view_ratio"], 0.5)
        self.assertTrue(report["passed"])

    def test_edge_margin_filter_excludes_border(self):
        poses = {view: np.eye(4)[None, ...] for view in ("head",)}
        # 让 u 刚好贴近右边界：forward=2, u = cx + fx * x / 2 → x = 2 * (319 - cx) / fx
        x = 2.0 * (DEFAULT_INTRINSICS["width"] - 1.0 - DEFAULT_INTRINSICS["cx"]) / DEFAULT_INTRINSICS["fx"]
        targets = np.array([[x, 0.0, -2.0]])
        loose = evaluate_triview_frustum_visibility(poses, targets, intrinsics_by_view={"head": DEFAULT_INTRINSICS})
        strict = evaluate_triview_frustum_visibility(
            poses, targets, intrinsics_by_view={"head": DEFAULT_INTRINSICS}, min_edge_margin_px=5.0)
        self.assertTrue(loose["per_view"]["head"]["in_frame_ratio"] > 0.0)
        self.assertAlmostEqual(strict["per_view"]["head"]["in_frame_ratio"], 0.0)

    def test_corner_ratio_when_half_extents_given(self):
        poses = self._poses(3)
        targets = np.tile(np.array([0.0, 0.0, -2.0]), (3, 1))
        report = evaluate_triview_frustum_visibility(poses, targets, target_half_extents=np.array([0.02, 0.02, 0.02]))
        self.assertAlmostEqual(report["per_view"]["head"]["corner_ratio"], 1.0)

    def test_shape_mismatch_raises(self):
        poses = self._poses(3)
        with self.assertRaises(ValueError):
            evaluate_triview_frustum_visibility(poses, np.zeros((2, 3)))


class SegInstanceSummaryTest(unittest.TestCase):
    def test_pixels_and_centroid(self):
        seg = np.zeros((4, 6), dtype=np.int32)
        seg[1:3, 0:2] = 9    # 4 像素，质心 (0.5, 1.5)
        seg[3, 5] = 12
        out = summarize_seg_instance_visibility(seg, {9: "dishwasher", 12: "plate"}, ["dishwasher", "plate", "sink"])
        self.assertEqual(out["dishwasher"]["pixels"], 4)
        self.assertAlmostEqual(out["dishwasher"]["pixel_ratio"], 4 / 24)
        self.assertEqual(out["dishwasher"]["centroid_uv"], [0.5, 1.5])
        self.assertEqual(out["dishwasher"]["bbox_uv"], [0, 1, 1, 2])
        self.assertEqual(out["plate"]["pixels"], 1)
        self.assertEqual(out["sink"]["pixels"], 0)
        self.assertIsNone(out["sink"]["centroid_uv"])

    def test_string_ids_accepted(self):
        seg = np.array([[7, 7], [0, 0]], dtype=np.int32)
        out = summarize_seg_instance_visibility(seg, {"7": "r1pro"}, ["r1pro"])
        self.assertEqual(out["r1pro"]["pixels"], 2)

    def test_non_2d_raises(self):
        with self.assertRaises(ValueError):
            summarize_seg_instance_visibility(np.zeros((2, 2, 2)), {}, [])


class SensorsJsonTest(unittest.TestCase):
    def test_roundtrip(self):
        with self.subTest("写到临时文件再读回"):
            import tempfile
            from pathlib import Path

            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "sensors.json"
                write_sensors_json(str(path), {"sensors": {"head": {"width": 320}}})
                data = read_sensors_json(str(path))
                self.assertEqual(data["format"], "wbog.sensors.v1")
                self.assertEqual(data["sensors"]["head"]["width"], 320)


class OfflineTriviewPoseTest(unittest.TestCase):
    class _FakeKinematics:
        def __init__(self, link_offsets):
            self.link_offsets = link_offsets
            self.calls = 0

        def compute_link_poses_world(self, base, q21, links):
            self.calls += 1
            return {link: np.asarray(base) @ self.link_offsets[link] for link in links}

    def test_camera_pose_is_link_pose_times_extrinsic(self):
        offsets = {spec["parent_link"]: _translation([0.0, 0.0, 1.0 + index])
                   for index, spec in enumerate(R1PRO_TRIVIEW_SPECS.values())}
        model = self._FakeKinematics(offsets)
        bases = np.stack([np.eye(4), _yaw(0.3)])
        q21 = np.zeros((2, 21))
        poses = compute_r1pro_triview_poses_offline(model, bases, q21)
        self.assertEqual(model.calls, 2)
        for view, spec in R1PRO_TRIVIEW_SPECS.items():
            expected = bases[1] @ offsets[spec["parent_link"]] @ np.asarray(spec["t_link_cam"], dtype=float)
            np.testing.assert_allclose(poses[view][1], expected, atol=1e-12)
            self.assertEqual(poses[view].shape, (2, 4, 4))

    def test_bad_shapes_raise(self):
        model = self._FakeKinematics({spec["parent_link"]: np.eye(4) for spec in R1PRO_TRIVIEW_SPECS.values()})
        with self.assertRaises(ValueError):
            compute_r1pro_triview_poses_offline(model, np.zeros((2, 3)), np.zeros((2, 21)))
        with self.assertRaises(ValueError):
            compute_r1pro_triview_poses_offline(model, np.stack([np.eye(4)]), np.zeros((3, 21)))


def _fake_recording(*, robot_args=None):
    scene = {
        "metadata": {"scene": "house"},
        "init_info": {"args": {"load_room_types": ["kitchen"]}},
        "objects_info": {"init_info": {
            "r1pro": {
                "class_module": "omnigibson.robots",
                "class_name": "Robot",
                "args": dict({"model": "r1pro", "name": "r1pro"}, **(robot_args or {})),
            },
            "task_plate": {"class_module": "omnigibson.objects.dataset_object",
                           "class_name": "DatasetObject",
                           "args": {"category": "plate"}},
        }},
        "state": {"registry": {"object_registry": {"r1pro": {}, "task_plate": {}}}},
    }
    return L3RecordingScene(
        recording_path="/tmp/fake.hdf5",
        demo="demo_0",
        frames=2,
        action_dim=23,
        state_dim=1930,
        state_size_values=(1930,),
        scene_model="house",
        legacy_scene_file=None,
        robot_models=("r1pro",),
        scene_object_names=("r1pro", "task_plate"),
        config_objects=(),
        scene=scene,
        config={"robots": [{"model": "r1pro", "name": "r1pro"}], "scene": {}, "objects": []},
    )


class L3SensorGateTest(unittest.TestCase):
    def test_default_keeps_obs_modalities_untouched(self):
        config = build_l3_environment_config(_fake_recording())
        entry = config["scene"]["scene_file"]["objects_info"]["init_info"]["r1pro"]["args"]
        self.assertNotIn("obs_modalities", entry)
        self.assertNotIn("obs_modalities", config["robots"][0])

    def test_robot_obs_modalities_written_to_scene_file_and_robots(self):
        config = build_l3_environment_config(
            _fake_recording(), robot_obs_modalities=["rgb", "seg_instance"])
        entry = config["scene"]["scene_file"]["objects_info"]["init_info"]["r1pro"]["args"]
        self.assertEqual(entry["obs_modalities"], ["rgb", "seg_instance"])
        self.assertEqual(config["robots"][0]["obs_modalities"], ["rgb", "seg_instance"])
        self.assertNotIn("obs_modalities",
                         config["scene"]["scene_file"]["objects_info"]["init_info"]["task_plate"]["args"])

    def test_robot_obs_modalities_does_not_mutate_recording(self):
        recording = _fake_recording(robot_args={"obs_modalities": []})
        build_l3_environment_config(recording, robot_obs_modalities=["rgb"])
        original = recording.scene["objects_info"]["init_info"]["r1pro"]["args"]["obs_modalities"]
        self.assertEqual(original, [])


if __name__ == "__main__":
    unittest.main()
