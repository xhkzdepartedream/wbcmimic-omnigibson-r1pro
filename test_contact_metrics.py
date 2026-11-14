"""Acceptance must reject approach-only motion, lost contact and sliding."""
import unittest
import numpy as np
from wbog.contact_metrics import push_metrics


def fixture(progress=None):
    n=91
    progress=np.linspace(0.,.3,n) if progress is None else np.asarray(progress)
    base=np.tile(np.eye(4),(n,1,1));base[:,0,3]=progress
    drawer_pose=np.tile(np.eye(4),(n,1,1));drawer_pose[:,0,3]=progress
    eef=np.tile(np.eye(4),(n,2,1,1));eef[:,0,0,3]=progress+.02
    q=np.zeros((n,18));q[:,4]=progress
    cabinet_q=np.zeros((n,2));cabinet_q[:,0]=.3-progress
    return dict(base=base,q=q,cabinet_q=cabinet_q,eef=eef,drawer_pose=drawer_pose,
                contact=np.ones((n,2),dtype=bool))


class ContactMetricsTests(unittest.TestCase):
    def test_push_with_overlapping_motion_passes(self):
        result=push_metrics(fixture())
        self.assertTrue(result['passed'])
        self.assertTrue(result['closed'])

    def test_stationary_arm_does_not_pass_joint_motion_requirement(self):
        data=fixture();data['q'][:]=0
        self.assertFalse(push_metrics(data)['passed'])

    def test_short_disconnected_contacts_cannot_be_combined(self):
        data=fixture();data['contact'][15:77,0]=False
        self.assertFalse(push_metrics(data)['passed'])

    def test_sliding_hand_does_not_pass(self):
        data=fixture();data['eef'][:,0,1,3]=np.linspace(0.,.3,91)
        self.assertFalse(push_metrics(data)['passed'])

    def test_return_motion_does_not_cancel_an_earlier_valid_push(self):
        p=np.r_[np.linspace(0.,.15,46),np.linspace(.15,0.,46)[1:]]
        result=push_metrics(fixture(p))
        self.assertTrue(result['passed'])
        self.assertFalse(result['closed'])
        self.assertIsNotNone(result['accepted_interval'])


if __name__=='__main__': unittest.main()
