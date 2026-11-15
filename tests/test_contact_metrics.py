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

    def test_contact_following_does_not_require_arm_joint_excursion(self):
        data=fixture();data['q'][:]=0
        result=push_metrics(data)
        self.assertTrue(result['passed'])
        self.assertEqual(result['assessment_criterion'], 'r05_contact_following_v1')
        self.assertEqual(result['accepted_interval']['arm_net_rad'], 0.)
        self.assertEqual(result['accepted_interval']['simultaneous_s'], 0.)
        self.assertGreaterEqual(result['accepted_interval']['base_drawer_simultaneous_s'], .5)

    def test_motion_before_contact_does_not_count_as_contact_following(self):
        data=fixture()
        data['contact'][:46,0]=False
        data['base'][46:,0,3]=data['base'][45,0,3]
        self.assertFalse(push_metrics(data)['passed'])

    def test_report_explains_the_reference_family_and_numeric_screens(self):
        result=push_metrics(fixture())
        self.assertEqual(result['assessment_profile']['reference_task_family'], 'R05')
        self.assertEqual(result['assessment_profile']['behavior'], 'close_drawer_contact_following')
        self.assertEqual(result['thresholds']['min_base_displacement_m'], .05)
        self.assertEqual(result['thresholds']['max_hand_drawer_drift_m'], .02)
        self.assertTrue(all(result['accepted_interval']['checks'].values()))

    def test_report_separates_contact_from_missing_base_repositioning(self):
        data=fixture();data['base'][:,0,3]=0
        result=push_metrics(data)
        checks=result['contact_spans'][0]['checks']
        self.assertFalse(result['passed'])
        self.assertTrue(checks['continuous_contact'])
        self.assertTrue(checks['drawer_progress'])
        self.assertTrue(checks['hand_follows_drawer'])
        self.assertFalse(checks['base_repositioning'])
        self.assertFalse(checks['base_drawer_overlap'])

    def test_stationary_base_does_not_pass(self):
        data=fixture();data['base'][:,0,3]=0
        self.assertFalse(push_metrics(data)['passed'])

    def test_stationary_drawer_does_not_pass(self):
        data=fixture();data['cabinet_q'][:,0]=.3
        data['drawer_pose'][:,0,3]=0;data['eef'][:,0,0,3]=.02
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
