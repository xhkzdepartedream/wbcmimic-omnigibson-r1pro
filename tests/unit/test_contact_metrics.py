"""R05 抽屉推动的验收指标单测：仅靠「接近」不算完成，丢接触、打滑、底盘不动都必须被拒。

用合成轨迹直接喂 ``push_metrics``，覆盖 ``r05_contact_following_v1`` 判据的各项数值门槛
（底盘位移 ≥ 0.05 m、手相对抽屉漂移 ≤ 0.02 m、底盘与抽屉同步 ≥ 0.5 s 等）。
纯数组计算，不派生子进程、不碰仿真；夹具是本文件的 ``fixture()`` 合成轨迹构造器。
"""
import unittest
import numpy as np
from wbog.contact_metrics import push_metrics


def fixture(progress=None):
    """构造一条 91 帧、底盘与抽屉同步推进 0.3 m 的合成推动轨迹。"""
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
    """接触跟随判据的数值测试，全部基于合成数组，不需要仿真。"""

    def test_push_with_overlapping_motion_passes(self):
        """底盘与抽屉同步推进且全程接触的正样本必须通过，防止判据把合法推动误判为失败。"""
        result=push_metrics(fixture())
        self.assertTrue(result['passed'])
        self.assertTrue(result['closed'])

    def test_contact_following_does_not_require_arm_joint_excursion(self):
        """手臂关节完全不动（``q`` 置零）时仍应判通过，防止把 R05 退回成需要手臂主动运动的旧判据。"""
        data=fixture();data['q'][:]=0
        result=push_metrics(data)
        self.assertTrue(result['passed'])
        self.assertEqual(result['assessment_criterion'], 'r05_contact_following_v1')
        self.assertEqual(result['accepted_interval']['arm_net_rad'], 0.)
        self.assertEqual(result['accepted_interval']['simultaneous_s'], 0.)
        self.assertGreaterEqual(result['accepted_interval']['base_drawer_simultaneous_s'], .5)

    def test_motion_before_contact_does_not_count_as_contact_following(self):
        """接触建立前就开始的位移不能计入跟随，防止前 45 帧空跑被算成有效推动。"""
        data=fixture()
        data['contact'][:46,0]=False
        data['base'][46:,0,3]=data['base'][45,0,3]
        self.assertFalse(push_metrics(data)['passed'])

    def test_report_explains_the_reference_family_and_numeric_screens(self):
        """报告必须写明 R05 参考族、行为名与各阈值数值，防止结论脱离可核对的数字。"""
        result=push_metrics(fixture())
        self.assertEqual(result['assessment_profile']['reference_task_family'], 'R05')
        self.assertEqual(result['assessment_profile']['behavior'], 'close_drawer_contact_following')
        self.assertEqual(result['thresholds']['min_base_displacement_m'], .05)
        self.assertEqual(result['thresholds']['max_hand_drawer_drift_m'], .02)
        self.assertTrue(all(result['accepted_interval']['checks'].values()))

    def test_report_separates_contact_from_missing_base_repositioning(self):
        """底盘零位移时，接触项应为真而底盘重定位项为假，防止多个失败原因被糊成一个布尔值。"""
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
        """底盘原地不动必须整体判失败，防止只看抽屉是否开够而放过底盘未参与的样本。"""
        data=fixture();data['base'][:,0,3]=0
        self.assertFalse(push_metrics(data)['passed'])

    def test_stationary_drawer_does_not_pass(self):
        """抽屉没动（``cabinet_q`` 与 ``drawer_pose`` 冻结）必须判失败，防止只看末端位移就放行。"""
        data=fixture();data['cabinet_q'][:,0]=.3
        data['drawer_pose'][:,0,3]=0;data['eef'][:,0,0,3]=.02
        self.assertFalse(push_metrics(data)['passed'])

    def test_short_disconnected_contacts_cannot_be_combined(self):
        """中间断开的两段短接触不得拼成一段连续接触，防止按总时长而非连续性判通过。"""
        data=fixture();data['contact'][15:77,0]=False
        self.assertFalse(push_metrics(data)['passed'])

    def test_sliding_hand_does_not_pass(self):
        """手相对抽屉横向滑动 0.3 m 必须判失败，防止打滑被当成稳定跟随。"""
        data=fixture();data['eef'][:,0,1,3]=np.linspace(0.,.3,91)
        self.assertFalse(push_metrics(data)['passed'])

    def test_return_motion_does_not_cancel_an_earlier_valid_push(self):
        """先推 0.15 m 再退回原位的轨迹仍应判通过，防止回程把已经成立的推动段整体作废。"""
        p=np.r_[np.linspace(0.,.15,46),np.linspace(.15,0.,46)[1:]]
        result=push_metrics(fixture(p))
        self.assertTrue(result['passed'])
        self.assertFalse(result['closed'])
        self.assertIsNotNone(result['accepted_interval'])


if __name__=='__main__': unittest.main()
