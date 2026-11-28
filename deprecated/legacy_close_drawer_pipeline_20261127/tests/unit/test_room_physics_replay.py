"""离线覆盖关节单位转换和停播状态的根姿态核对。"""

import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from wbog.core.contracts.scene_entities import SceneBindingError
from wbog.runtime.sim.omnigibson_scene_access import OmniGibsonSceneAccess


class RoomPhysicsReplayStateTest(unittest.TestCase):
    """以原生 USD 接口替身核对房间级场景适配器，不加载 Isaac Sim。"""

    def test_rigid_member_does_not_read_joint_positions(self):
        """纯刚体跳过关节读数，避免 OG 的无关节断言。"""
        read = MagicMock(side_effect=AssertionError('zero joints'))
        body = SimpleNamespace(n_joints=0, get_joint_positions=read)
        self.assertIsNone(OmniGibsonSceneAccess._joint_positions(body))
        read.assert_not_called()

    def test_angular_joint_is_authored_in_degrees_and_linear_joint_in_metres(self):
        """输入 π/2 rad 与 0.23 m 时，USD 的位置属性收到 90° 与 0.23 m。"""
        angular = MagicMock()
        angular.GetTypeName.return_value = 'PhysicsRevoluteJoint'
        linear = MagicMock()
        linear.GetTypeName.return_value = 'PhysicsPrismaticJoint'
        joint_state_api = MagicMock()
        angular_api, linear_api = MagicMock(), MagicMock()
        joint_state_api.Apply.side_effect = [angular_api, linear_api]
        body = SimpleNamespace(joints={
            'hinge': SimpleNamespace(prim=angular), 'slide': SimpleNamespace(prim=linear),
        })
        pxr = SimpleNamespace(PhysxSchema=SimpleNamespace(JointStateAPI=joint_state_api))
        with patch.dict(sys.modules, {'pxr': pxr}):
            OmniGibsonSceneAccess._write_joint_state(body, np.array([math.pi / 2, 0.23]))
        angular_api.GetPositionAttr().Set.assert_called_once_with(90.0)
        linear_api.GetPositionAttr().Set.assert_called_once_with(0.23)
        angular_api.GetVelocityAttr().Set.assert_called_once_with(0.0)
        linear_api.GetVelocityAttr().Set.assert_called_once_with(0.0)

    def test_verify_accepts_xyzw_and_rejects_wrong_entity_orientation(self):
        """OG 的 xyzw 与计划同向时通过；实体根转角不符时抛出 SceneBindingError。"""
        expected = np.array([[0, -1, 0, 4], [1, 0, 0, 3], [0, 0, 1, 0], [0, 0, 0, 1]])
        pos = np.array([4, 3, 0])
        half_sqrt = math.sqrt(0.5)
        read = MagicMock(return_value=(pos, np.array([0, 0, half_sqrt, half_sqrt])))
        obj = SimpleNamespace(name='moved_entity', get_position_orientation=read)
        OmniGibsonSceneAccess._verify_replay([(obj, expected)], {}, obj, expected)
        read.return_value = (pos, np.array([0, 0, 0, 1]))
        with self.assertRaisesRegex(SceneBindingError, 'orientation drifted for moved_entity'):
            OmniGibsonSceneAccess._verify_replay([(obj, expected)], {}, None, None)
