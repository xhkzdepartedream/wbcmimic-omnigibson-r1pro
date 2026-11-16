"""离线评估与终审的管线测试：评估只读，历史拒判可被重新裁决，未跑完的执行不许通过终审。

测试会以子进程调用 ``scripts.eval.assess_contact`` / ``scripts.eval.finalize_acceptance``，
但只读取合成的 ``trajectory.npz``/``summary.json``，不启动 OmniGibson 仿真。夹具是
``write_run()``：在临时目录里伪造一次已跑完的生成产出与一份回放产出。
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from wbog.evaluation.acceptance import assess_run

PROJECT = Path(__file__).resolve().parents[2]


def write_run(path, status='COMPLETED', base_moves=True):
    """造一份「跑完的」运行目录：91 帧轨迹、summary、exit_code 和一份历史接触指标。"""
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
    """以子进程方式跑一个 CLI 模块，30 s 超时，返回 CompletedProcess。"""
    return subprocess.run([sys.executable,'-m',module,*map(str,args)],cwd=PROJECT,
                          capture_output=True,text=True,timeout=30)


class AssessmentPipelineTests(unittest.TestCase):
    """评估与终审 CLI 的行为测试；只用子进程，不涉及仿真。"""

    def setUp(self):
        """每个用例一个临时根目录，并在其中造一份跑完的生成产出。"""
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.run=self.root/'generated'
        self.summary=write_run(self.run)

    def tearDown(self):
        """清理临时目录。"""
        self.temp.cleanup()

    def test_assessment_function_has_no_file_side_effects(self):
        """直接调用评估函数不得改动运行目录里任何文件，防止离线评估污染原始记录。"""
        before={p.name:p.read_bytes() for p in self.run.iterdir()}
        result=assess_run(self.run)
        self.assertTrue(result['passed'])
        self.assertTrue(result['subtask_closed'])
        self.assertEqual(result['accepted_interval']['arm_net_rad'],0.)
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.run.iterdir()})

    def test_cli_reassesses_old_rejection_and_preserves_originals(self):
        """CLI 要能推翻历史拒判写出新的评估结果，同时逐字节保留原有文件，防止为通过而抹掉历史。"""
        self.summary['status']='ACCEPTANCE_FAILED'
        (self.run/'summary.json').write_text(json.dumps(self.summary))
        (self.run/'exit_code').write_text('1\n')
        before={p.name:p.read_bytes() for p in self.run.iterdir()}
        result=invoke('scripts.eval.assess_contact',self.run)
        self.assertEqual(result.returncode,0,result.stderr)
        for name,content in before.items():
            self.assertEqual((self.run/name).read_bytes(),content,name)
        self.assertTrue(json.loads((self.run/'contact_assessment.json').read_text())['passed'])

    def test_rejected_assessment_keeps_trajectory(self):
        """判失败时轨迹与执行退出码必须原样保留、CLI 以 1 退出，防止评估顺手删掉证据。"""
        other=self.root/'stationary_base';write_run(other,base_moves=False)
        before=(other/'trajectory.npz').read_bytes()
        result=invoke('scripts.eval.assess_contact',other)
        self.assertEqual(result.returncode,1,result.stderr)
        self.assertFalse(json.loads((other/'contact_assessment.json').read_text())['passed'])
        self.assertEqual((other/'trajectory.npz').read_bytes(),before)
        self.assertEqual((other/'exit_code').read_text(),'0\n')

    def test_output_cannot_overwrite_execution_summary(self):
        """``--output`` 指向 summary.json 时必须拒绝（退出码 2）且不写文件，防止评估结果覆盖执行摘要。"""
        before=(self.run/'summary.json').read_bytes()
        result=invoke('scripts.eval.assess_contact',self.run,'--output',self.run/'summary.json')
        self.assertEqual(result.returncode,2)
        self.assertEqual((self.run/'summary.json').read_bytes(),before)

    def finalize(self,status='COMPLETED',complete=True,replay_moves=True):
        """准备生成与回放两份目录，跑终审 CLI，返回 (CompletedProcess, acceptance.json)。"""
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
        result=invoke('scripts.eval.finalize_acceptance','--generation',self.run,'--replay',replay)
        return result,json.loads((self.run/'acceptance.json').read_text())

    def test_finalizer_accepts_completed_execution_with_offline_checks(self):
        """执行完成且离线检查全过的正样本必须退出 0、overall=PASS，防止终审把正常完成误杀。"""
        result,assessment=self.finalize()
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(assessment['overall'],'PASS')

    def test_finalizer_reassesses_historical_rejection_without_rewriting_it(self):
        """历史 ACCEPTANCE_FAILED 可被重判通过，但原退出码仍记为 1 且 summary/exit_code 不被改写。"""
        result,assessment=self.finalize(status='ACCEPTANCE_FAILED')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(assessment['recorded_generation_exit_code'],1)
        self.assertEqual(json.loads((self.run/'summary.json').read_text())['status'],'ACCEPTANCE_FAILED')
        self.assertEqual((self.run/'exit_code').read_text(),'1\n')

    def test_incomplete_execution_cannot_pass_final_acceptance(self):
        """路点只完成 89/90 时终审必须退出 1 且 ``all_waypoints_executed`` 为假，防止半途执行蒙混过关。"""
        result,assessment=self.finalize(complete=False)
        self.assertEqual(result.returncode,1,result.stderr)
        self.assertFalse(assessment['checks']['all_waypoints_executed'])

    def test_replay_contact_is_assessed_from_arrays(self):
        """回放数组里底盘不动时必须判 ``independent_replay_coordination`` 失败，防止只信回放自报的 PASS。"""
        result,assessment=self.finalize(replay_moves=False)
        self.assertEqual(result.returncode,1,result.stderr)
        self.assertFalse(assessment['checks']['independent_replay_coordination'])


if __name__=='__main__':
    unittest.main()
