import unittest

import numpy as np

from wbog.augmentation import object_pose_delta, transform_eef_targets


def pose(xyz, yaw=0.):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0., xyz[0]], [s, c, 0., xyz[1]],
                     [0., 0., 1., xyz[2]], [0., 0., 0., 1.]])


class AugmentationGeometryTests(unittest.TestCase):
    def test_identity_preserves_targets(self):
        obj = pose((1., 2., 0.))
        targets = np.stack([pose((1.2, 2.1, .4)), pose((1.3, 2.2, .5), .2)])
        np.testing.assert_allclose(transform_eef_targets(targets, obj, obj), targets)

    def test_translation_preserves_object_relative_targets(self):
        source_obj = pose((1., 2., .3), .4)
        target_obj = pose((1.2, 1.8, .3), .4)
        source_targets = np.stack([pose((1.4, 2.1, .7), .8), pose((1.5, 2.2, .8), .9)])
        transformed = transform_eef_targets(source_targets, source_obj, target_obj)
        delta_source = np.linalg.inv(source_obj) @ source_targets
        delta_target = np.linalg.inv(target_obj) @ transformed
        np.testing.assert_allclose(delta_target, delta_source, atol=1e-12)

    def test_rotation_and_translation_use_left_multiplication(self):
        src = pose((.4, -.2, .1), -.3)
        dst = pose((1., .5, .1), .7)
        target = pose((.7, -.1, .6), .2)
        out = transform_eef_targets(target[None], src, dst)[0]
        np.testing.assert_allclose(out, dst @ np.linalg.inv(src) @ target, atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(out[:3, :3]), 1., places=12)

    def test_rejects_nonrigid_object_pose(self):
        bad = np.eye(4); bad[0, 0] = 2.
        with self.assertRaises(ValueError):
            object_pose_delta(bad, np.eye(4))


if __name__ == "__main__":
    unittest.main()
