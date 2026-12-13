"""用实测 NPZ 字段的最小运动片段验证离线复查，不依赖仿真。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from scripts.tools.summarize_run import summarize_run


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        """与实测记录相同：物体为动作前状态，手为动作后状态，源索引可重复。"""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / 'trial'
        self.run.mkdir()
        n = 240
        self.record = {'wbc': {'executed_actions': n, 'grasp_step': 10, 'release_step': 220,
                               'qp_config': {'control_dt': 1/30}}}
        self.pose = np.tile(np.eye(4), (n, 1, 1))
        self.data = dict(source_index=np.arange(n) // 2, base_pose=self.pose.copy(),
                         object_pose=self.pose.copy(), measured_eef=np.repeat(self.pose[:, None], 2, axis=1),
                         position_error_m=np.zeros((n, 2)), contact_robot_box=np.zeros(n, bool),
                         contact_object_box=np.zeros(n, bool), contact_robot_object=np.ones(n, bool),
                         contact_probe_available=np.ones(n, bool))

    def save(self):
        """写单条临时记录。"""
        (self.run / 'record.json').write_text(json.dumps(self.record), encoding='utf-8')
        np.savez(self.run / 'trajectory.npz', **self.data)

    def test_pass_is_reviewed_without_changing_verdict(self):
        """原有成功轨迹仍可命中释放前接触，且不改变汇总口径。"""
        self.record['passed'] = True
        self.data['position_error_m'][100:121, 1] = 0.3
        self.data['contact_object_box'][100:121] = True
        self.data['contact_object_box'][225:] = True
        self.save()
        before = summarize_run(self.root)
        report = summarize_run(self.root, diagnose=True)
        self.assertEqual(before['counts'], {'passed': 1, 'boundary': 0, 'failed': 0})
        diag = report['rows'][0].pop('diagnostics')
        self.assertEqual(before['rows'], report['rows'])
        entry, = report['diagnostic_comparison']['longest_by_signal']['support_before_release']
        self.assertTrue(entry['task_passed'])
        self.assertEqual(entry['duration_s'], 0.7)
        contact, = [e for e in diag['events'] if 'support_before_release' in e['signals']]
        self.assertEqual(contact['source_index'], [50, 60])
        self.assertEqual(contact['seconds'], [3.333, 4.033])
        self.assertEqual(contact['max_error_lr_m'], [0, 0.3])
        self.assertEqual(contact['contact_counts']['contact_object_box'], 21)
        self.assertLess(max(contact['review_steps']), len(self.pose))

    def test_post_action_alignment_and_motion(self):
        """刚性携带时，物体跳变不应伪造手物相对滑动。"""
        obj = self.data['object_pose']
        obj[60:, 2, 3] = -0.07
        self.data['measured_eef'][:-1] = obj[1:, None]
        self.save()
        diag = summarize_run(self.run, diagnose=True)['rows'][0]['diagnostics']
        self.assertEqual(diag['peak']['relative_step_m'], 0)
        self.assertEqual(diag['peak_steps']['object_step_m'], 60)
        self.assertTrue(any('object_step_m' in e['signals'] for e in diag['events']))
        self.assertTrue(any('low_translation' in e['signals'] for e in diag['events']))

    def test_physical_contact_missing_and_corrupt_neighbors(self):
        """接触代理、缺记录和坏文件分别处理。"""
        self.record['wbc'].update(grasp_step=None, release_step=None, grasping_mode='physical')
        self.data['object_pose'][100:, 2, 3] = -0.05
        self.data['contact_probe_available'][110:] = False
        self.save()
        for tag in ('missing', 'broken'):
            (self.root / tag).mkdir()
            (self.root / tag / 'record.json').write_text('{}')
        (self.root / 'broken' / 'trajectory.npz').write_bytes(b'bad')
        rows = summarize_run(self.root, diagnose=True)['rows']
        self.assertEqual([r['diagnostics']['status'] for r in rows], ['invalid', 'missing', 'ok'])
        diag = rows[-1]['diagnostics']
        self.assertEqual(diag['peak_steps']['relative_step_m'], 99)
        self.assertTrue(any('接触' in s for s in diag['notes']))

    def test_missing_object_and_invalid_clock(self):
        """缺物体可降级，缺时间轴不猜测帧率。"""
        del self.data['object_pose']
        self.save()
        diag = summarize_run(self.run, diagnose=True)['rows'][0]['diagnostics']
        self.assertNotIn('object_step_m', diag['peak'])
        del self.record['wbc']['qp_config']
        self.save()
        diag = summarize_run(self.run, diagnose=True)['rows'][0]['diagnostics']
        self.assertEqual(diag['status'], 'invalid')

    def test_partial_comparison(self):
        """清单遗漏的实存轨迹可查，但不改变统计分母。"""
        self.save()
        (self.root / 'other').mkdir()
        (self.root / 'comparison.json').write_text(json.dumps({'candidates': [{'tag': 'other'}]}))
        result = summarize_run(self.root, diagnose=True)
        self.assertEqual([r['tag'] for r in result['rows']], ['other'])
        extra, = result['unlisted_diagnostics']
        self.assertEqual(extra['tag'], 'trial')
        self.assertEqual(extra['diagnostics']['status'], 'ok')

    def test_wrong_video_does_not_drop_report(self):
        """时长错配时保留数值诊断，不保存错帧。"""
        self.save()
        with patch.dict('sys.modules', {'cv2': MagicMock(error=RuntimeError)}) as modules:
            video = modules['cv2'].VideoCapture.return_value
            video.get.side_effect = [10, 903]
            diag = summarize_run(self.root, review_videos={'trial': Path('clip.mp4')})['rows'][0]['diagnostics']
        self.assertEqual(diag['status'], 'ok')
        self.assertIn('时长', diag['notes'][-1])
        video.grab.assert_not_called()
        video.release.assert_called_once()
