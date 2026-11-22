#!/usr/bin/env python3
"""启动一次有界 WBC 接触增广尝试，并把真实结果落盘。

从 SSH 里调用时用 ``--detach``：标准输入输出全部脱离，只看 Python 进程返回 0
不够——worker 还必须报告 COMPLETED（或旧版的 PASS）。质量评估是另一条离线步骤，
不会改变这里的退出码。

运行目录由先跑起来的那个进程原子预留，detach 出来的子进程继承同一个 token、
使用同一个目录。之后再用同样的名字调用会被拒绝，绝不覆盖已有文件。
"""
import argparse
import json
import sys
from pathlib import Path

from scripts.tools import _common
from wbog.data.config.project_paths import RUN_SOURCE_REPLAY


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True)
    p.add_argument('--detach',action='store_true')
    p.add_argument('--source',type=Path,default=RUN_SOURCE_REPLAY)
    p.add_argument('--start-frame',type=int,default=4451)
    p.add_argument('--end-frame',type=int,default=4919)
    p.add_argument('--slack-weight-cap',type=float,default=1000.)
    p.add_argument('--waypoint-position-tolerance',type=float,default=.010)
    p.add_argument('--translation',type=float,nargs=3)
    p.add_argument('--initialization-request',type=Path)
    p.add_argument('--task-config',type=Path)
    p.add_argument('--replay-input',type=Path)
    p.add_argument('--frame-stride',type=int,default=1,help='Replay video capture interval in control steps')
    p.add_argument('--video-width',type=int,default=1024)
    p.add_argument('--video-height',type=int,default=768)
    p.add_argument('--export-video',action='store_true',help='Export MP4 automatically after a completed replay')
    a=p.parse_args()
    if a.frame_stride<1 or min(a.video_width,a.video_height)<16: p.error('Invalid video capture settings')
    if a.export_video and not a.replay_input: p.error('--export-video requires --replay-input')
    if a.translation is not None and a.initialization_request is not None:
        p.error('--translation 与 --initialization-request 不能同时给出')
    if a.replay_input and a.initialization_request:
        p.error('回放不接受初始化请求：独立回放禁止重新采样初态')
    if not 1 <= a.start_frame < a.end_frame: p.error('Require 1 <= start-frame < end-frame')
    if not a.name.replace('_','').isalnum(): raise ValueError('Invalid run name')
    if a.detach:
        _common.ensure_detach_allowed()
    out,token=_common.reserve(a.name)
    pid_path=out/'launch.pid'
    exit_path=out/'exit_code'
    log=out/'launch.log'
    if a.detach:
        child=_common.launch_child('scripts.tools.launch_generation',
            ['--name',a.name,'--source',str(a.source),
             '--start-frame',str(a.start_frame),'--end-frame',str(a.end_frame),
             '--slack-weight-cap',str(a.slack_weight_cap),
             '--waypoint-position-tolerance',str(a.waypoint_position_tolerance),
             *(['--translation',*map(str,a.translation)] if a.translation is not None else []),
             *(['--initialization-request',str(a.initialization_request)] if a.initialization_request else []),
             *(['--task-config',str(a.task_config)] if a.task_config else []),
             *(['--replay-input',str(a.replay_input)] if a.replay_input else []),
             '--frame-stride',str(a.frame_stride),'--video-width',str(a.video_width),
             '--video-height',str(a.video_height),*(['--export-video'] if a.export_video else [])],
            out/'launcher.log',token)
        print(json.dumps({'launcher_pid':child.pid,'run':str(out),'log':str(log)}))
        return 0
    if a.replay_input:
        rc=_common.run_worker(_common.worker_spec('scripts.pipeline.replay_trajectory'),
            ['--input',str(a.replay_input),'--out',str(out),
             '--frame-stride',str(a.frame_stride),'--video-width',str(a.video_width),
             '--video-height',str(a.video_height),
             *(['--task-config',str(a.task_config)] if a.task_config else [])],out,token)
    else:
        rc=_common.run_worker(_common.worker_spec('scripts.pipeline.generate_trajectory'),
            ['--out',str(out),'--source',str(a.source),
             '--start-frame',str(a.start_frame),'--end-frame',str(a.end_frame),
             '--slack-weight-cap',str(a.slack_weight_cap),
             '--waypoint-position-tolerance',str(a.waypoint_position_tolerance),
             *(['--translation',*map(str,a.translation)] if a.translation is not None else []),
             *(['--initialization-request',str(a.initialization_request)] if a.initialization_request else []),
             *(['--task-config',str(a.task_config)] if a.task_config else [])],out,token)
    summary_path=out/'summary.json'
    summary=json.loads(summary_path.read_text()) if summary_path.exists() else {}
    rc=rc if rc else (0 if summary.get('status') in ('COMPLETED','PASS') else 1)
    if rc==0 and a.export_video:
        rc=_common.run_export_video(out,token)
    exit_path.write_text(str(rc)+'\n')
    return rc


if __name__ == '__main__':
    sys.exit(main())
