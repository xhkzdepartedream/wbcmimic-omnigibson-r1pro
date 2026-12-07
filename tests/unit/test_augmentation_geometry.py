"""增广几何变换的单元测试：末端路点随物体位姿搬移后，物体相对位姿必须保持不变。

用纯 NumPy 构造齐次变换矩阵，验证 ``transform_end_effector_targets`` 的换系语义与
``compute_object_pose_transform`` 对非刚体位姿的拒绝。不启动子进程，不涉及 OmniGibson 仿真，
夹具只有本文件内的 ``pose()`` 构造器。
"""
import unittest

import numpy as np

from wbog.core.geometry.end_effector_targets import (
    compute_object_pose_transform,
    transform_end_effector_targets,
    transform_end_effector_targets_per_frame,
)
from wbog.core.geometry.rigid_transforms import planar_pose, pose_error, pose_inverse


def pose(xyz, yaw=0.):
    """绕 Z 轴转 yaw 弧度、再平移到 xyz 的 4x4 齐次变换矩阵。"""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0., xyz[0]], [s, c, 0., xyz[1]],
                     [0., 0., 1., xyz[2]], [0., 0., 0., 1.]])


class AugmentationGeometryTests(unittest.TestCase):
    """末端路点坐标系变换的纯数值测试，不需要仿真也不派生子进程。"""

    def test_identity_preserves_targets(self):
        """源与目标物体位姿相同时路点必须逐元素还原，防止换系公式带进常量偏移或符号错误。"""
        obj = pose((1., 2., 0.))
        targets = np.stack([pose((1.2, 2.1, .4)), pose((1.3, 2.2, .5), .2)])
        np.testing.assert_allclose(transform_end_effector_targets(targets, obj, obj), targets)

    def test_translation_preserves_object_relative_targets(self):
        """物体只平移时，路点在物体坐标系下的 delta 必须不变，防止把世界系位移误当成相对偏移。"""
        source_obj = pose((1., 2., .3), .4)
        target_obj = pose((1.2, 1.8, .3), .4)
        source_targets = np.stack([pose((1.4, 2.1, .7), .8), pose((1.5, 2.2, .8), .9)])
        transformed = transform_end_effector_targets(source_targets, source_obj, target_obj)
        delta_source = np.linalg.inv(source_obj) @ source_targets
        delta_target = np.linalg.inv(target_obj) @ transformed
        np.testing.assert_allclose(delta_target, delta_source, atol=1e-12)

    def test_rotation_and_translation_use_left_multiplication(self):
        """变换必须是 dst @ inv(src) @ target 的左乘顺序且保持正交，防止左右乘颠倒导致姿态被镜像或拉伸。"""
        src = pose((.4, -.2, .1), -.3)
        dst = pose((1., .5, .1), .7)
        target = pose((.7, -.1, .6), .2)
        out = transform_end_effector_targets(target[None], src, dst)[0]
        np.testing.assert_allclose(out, dst @ np.linalg.inv(src) @ target, atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(out[:3, :3]), 1., places=12)

    def test_rejects_nonrigid_object_pose(self):
        """带缩放的「位姿」（此处对角元为 2）必须抛 ValueError，而不是静默算出错误的相对位姿。"""
        bad = np.eye(4); bad[0, 0] = 2.
        with self.assertRaises(ValueError):
            compute_object_pose_transform(bad, np.eye(4))

    def test_per_frame_transform_uses_each_frame_delta(self):
        """逐帧变换必须按帧左乘各自的矩阵，不能把某一帧的增量广播到整条轨迹。"""
        targets = np.stack([pose((0., 0., 0.)), pose((0., 0., 0.))])
        delta = pose((.2, 0., 0.))
        transforms = np.stack([np.eye(4), delta])
        out = transform_end_effector_targets_per_frame(targets, transforms)
        np.testing.assert_allclose(out[0], targets[0])
        np.testing.assert_allclose(out[1], delta @ targets[1])

    def test_per_frame_transform_rejects_shape_mismatch(self):
        """帧数或矩阵形状不一致时必须报错，不能静默截断或广播。"""
        targets = np.stack([pose((0., 0., 0.)), pose((0., 0., 0.))])
        with self.assertRaises(ValueError):
            transform_end_effector_targets_per_frame(targets, np.eye(4)[None])
        with self.assertRaises(ValueError):
            transform_end_effector_targets_per_frame(targets, np.stack([np.eye(4)]))

    def test_member_relative_pose_preserved(self):
        """偏心成员随柜体搬移后，成员相对柜体的位姿必须保持不变。"""
        cabinet = pose((4., 6., 0.), .2)
        member = pose((4.6, 6.3, .4), -.7)
        moved_cabinet = planar_pose(cabinet, [0.12, -0.07, 0.0], .15)
        delta = moved_cabinet @ pose_inverse(cabinet)
        moved_member = delta @ member
        position, rotation = pose_error(pose_inverse(cabinet) @ member,
                                        pose_inverse(moved_cabinet) @ moved_member)
        self.assertLess(position, 1e-12)
        self.assertLess(rotation, 1e-12)

    def test_yaw_does_not_rotate_about_world_origin(self):
        """只改偏航时实体位置必须原地不动，不能把实体绕世界原点转。"""
        cabinet = pose((4., 6., 0.), .3)
        target = planar_pose(cabinet, [0.0, 0.0, 0.0], .5)
        around_world_origin = pose((0., 0., 0.), .5) @ cabinet
        np.testing.assert_allclose(target[:3, 3], [4., 6., 0.])
        self.assertFalse(np.allclose(target[:3, 3], around_world_origin[:3, 3]))


class GeometryHelperReuseTests(unittest.TestCase):
    """几何层的公开辅助函数必须与刚体变换模块保持同一份实现。"""

    def test_oriented_box_validator_is_shared(self):
        """`oriented_boxes` 直接复用 `rigid_transforms` 的校验函数，错误文案必须同源。"""
        from wbog.core.geometry import oriented_boxes, rigid_transforms

        with self.assertRaises(ValueError) as shared:
            rigid_transforms.as_pose4(np.eye(3))
        with self.assertRaises(ValueError) as via_alias:
            oriented_boxes._as_pose4(np.eye(3))
        self.assertEqual(str(via_alias.exception), str(shared.exception))

    def test_pose_error_matches_componentwise(self):
        """`pose_error` 返回的平移量与旋转角与逐分量测算一致。"""
        from wbog.core.geometry.rigid_transforms import rotation_angle_between

        actual = pose((1., 2., .3), .2)
        expected = pose((1., 2., .3), .5)
        position, rotation = pose_error(actual, expected)
        self.assertEqual(position, 0.0)
        self.assertAlmostEqual(rotation, rotation_angle_between(actual[:3, :3], expected[:3, :3]), places=12)


if __name__ == "__main__":
    unittest.main()
