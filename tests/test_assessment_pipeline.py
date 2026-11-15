"""Offline assessment preserves recorded rollouts and accepts completed workers."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from scripts.assess_contact import assess_run

PROJECT = Path(__file__).resolve().parent.parent


def write_run(path, status='COMPLETED', base_moves=True):
    path.mkdir()
    n=91
    progress=np.linspace(0.,.3,n)
    base=np.tile(np.eye(4),(n,1,1));base[:,0,3]=progress if base_moves else 0.
    drawer=np.tile(np.eye(4),(n,1,1));drawer[:,0,3]=progress
    eef=np.tile(np.eye(4),(n,2,1,1));eef[:,0,0,3]=progress+.02
    cabinet=np.zeros((n,2));cabinet[:,0]=.3-progress
    np.savez_compressed(path/'trajectory.npz',base=base,q=np.zeros((n,18)),
        cabinet_q=cabinet,eef=eef,drawer_pose=drawer,contact=np.ones((n,2),dtype=bool),
        actions=np.zeros((n-1,23)),time=np.arange(n)/30)
    summary=dict(status=status,closed_predicate=True,stage='WBC_AUGMENTATION',
        translation=[0,-.02,0],source_episode=577,source_start_frame=6900,
        source_end_frame=6990,source_waypoints=90,completed_waypoints=90,executed_actions=90)
    (path/'summary.json').write_text(json.dumps(summary))
    (path/'exit_code').write_text('1\n' if status=='ACCEPTANCE_FAILED' else '0\n')
    (path/'contact_metrics.json').write_text('{"passed": false, "historical": true}')
    return summary


def invoke(module,*args):
    return subprocess.run([sys.executable,'-m',module,*map(str,args)],cwd=PROJECT,
                          capture_output=True,text=True,timeout=30)


class AssessmentPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.run=self.root/'generated'
        self.summary=write_run(self.run)

    def tearDown(self):
        self.temp.cleanup()

    def test_assessment_function_has_no_file_side_effects(self):
        before={p.name:p.read_bytes() for p in self.run.iterdir()}
        result=assess_run(self.run)
        self.assertTrue(result['passed'])
        self.assertTrue(result['subtask_closed'])
        self.assertEqual(result['accepted_interval']['arm_net_rad'],0.)
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.run.iterdir()})

    def test_cli_reassesses_old_rejection_and_preserves_originals(self):
        self.summary['status']='ACCEPTANCE_FAILED'
        (self.run/'summary.json').write_text(json.dumps(self.summary))
        (self.run/'exit_code').write_text('1\n')
        before={p.name:p.read_bytes() for p in self.run.iterdir()}
        result=invoke('scripts.assess_contact',self.run)
        self.assertEqual(result.returncode,0,result.stderr)
        for name,content in before.items():
            self.assertEqual((self.run/name).read_bytes(),content,name)
        self.assertTrue(json.loads((self.run/'contact_assessment.json').read_text())['passed'])

    def test_rejected_assessment_keeps_trajectory(self):
        other=self.root/'stationary_base';write_run(other,base_moves=False)
        before=(other/'trajectory.npz').read_bytes()
        result=invoke('scripts.assess_contact',other)
        self.assertEqual(result.returncode,1,result.stderr)
        self.assertFalse(json.loads((other/'contact_assessment.json').read_text())['passed'])
        self.assertEqual((other/'trajectory.npz').read_bytes(),before)
        self.assertEqual((other/'exit_code').read_text(),'0\n')

    def test_output_cannot_overwrite_execution_summary(self):
        before=(self.run/'summary.json').read_bytes()
        result=invoke('scripts.assess_contact',self.run,'--output',self.run/'summary.json')
        self.assertEqual(result.returncode,2)
        self.assertEqual((self.run/'summary.json').read_bytes(),before)

    def finalize(self,status='COMPLETED',complete=True,replay_moves=True):
        self.summary['status']=status
        self.summary['completed_waypoints']=90 if complete else 89
        (self.run/'summary.json').write_text(json.dumps(self.summary))
        (self.run/'exit_code').write_text('1\n' if status=='ACCEPTANCE_FAILED' else '0\n')
        (self.run/'artifact_validation.json').write_text('{"structure_and_mapping_passed":true}')
        (self.run/'initial_geometry.json').write_text('{"valid":true}')
        replay=self.root/'replay';r=write_run(replay,base_moves=replay_moves)
        r.update(input=str(self.run.resolve()),samples=[dict(base_position_error_m=0.,
            base_orientation_error_rad=0.,cabinet_joint_max_error_m=0.)])
        (replay/'summary.json').write_text(json.dumps(r))
        result=invoke('scripts.finalize_acceptance','--generation',self.run,'--replay',replay)
        return result,json.loads((self.run/'acceptance.json').read_text())

    def test_finalizer_accepts_completed_execution_with_offline_checks(self):
        result,assessment=self.finalize()
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(assessment['overall'],'PASS')

    def test_finalizer_reassesses_historical_rejection_without_rewriting_it(self):
        result,assessment=self.finalize(status='ACCEPTANCE_FAILED')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(assessment['recorded_generation_exit_code'],1)
        self.assertEqual(json.loads((self.run/'summary.json').read_text())['status'],'ACCEPTANCE_FAILED')
        self.assertEqual((self.run/'exit_code').read_text(),'1\n')

    def test_incomplete_execution_cannot_pass_final_acceptance(self):
        result,assessment=self.finalize(complete=False)
        self.assertEqual(result.returncode,1,result.stderr)
        self.assertFalse(assessment['checks']['all_waypoints_executed'])

    def test_replay_contact_is_assessed_from_arrays(self):
        result,assessment=self.finalize(replay_moves=False)
        self.assertEqual(result.returncode,1,result.stderr)
        self.assertFalse(assessment['checks']['independent_replay_coordination'])


if __name__=='__main__':
    unittest.main()
