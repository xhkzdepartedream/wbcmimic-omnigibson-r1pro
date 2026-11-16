# /home/binjie/yyl —— WBCMimic × OmniGibson 项目入口

一句话：把 WBCMimic 的「搬运物体相对目标 → 重求全身动作」内核接到 BEHAVIOR-1K / OmniGibson + R1Pro 上，
产出带底盘运动的 L3 移动操作增广数据。首条协同增广轨迹已完成并通过独立回放。

工程根 `wbcmimic_og/`，Python `/home/binjie/anaconda3/envs/behavior/bin/python`，BEHAVIOR 源码与资产只读引用
`/home/binjie/BEHAVIOR-1K/`。完整落盘规则见 `/home/xhkz/vault/embodied-ai/rules/远程服务器代码与产物落盘.md`。

## 目录（2026-11-14 重构后）

```text
/home/binjie/yyl/
├── README.md                     本文件
├── wbcmimic_og/                  工程根
│   ├── README.md                 用法、当前结果、四套保留运行 ← 从这里开始
│   ├── wbog/                     可复用实现（QP、执行器、目标变换、种子恢复、接触指标、路径常量）
│   ├── scripts/                  命令入口（python -m scripts.<module>）
│   ├── configs/                  验收条件 contact_acceptance.yaml、模型检查阈值 robot_model_check.json
│   ├── tests/                    9 项单元测试
│   ├── docs/                     r1pro_model_check.md、wholebody_qp_mapping.md
│   ├── data/behavior/            原始输入 ep543 / ep577 / meta（约 1.5 GB，不复制）
│   └── outputs/
│       ├── runs/                 四套保留运行（源回放、恒等生成、−5 cm 生成、30 fps 回放）
│       ├── checks/               模型检查、无接触跟踪、种子筛选、历史发现
│       └── maintenance/          2026-11-14 移动／删除记录与自检脚本
└── yyl_scratch/                  临时区；当前含 wbcmimic_og_cleanup_20261114/（本次重构的短期备份）
```

## 首条通过结果（直接看这里）

| 内容 | 路径（相对 `wbcmimic_og/`） |
|---|---|
| 首条增广轨迹（777 动作／778 状态） | `outputs/runs/20261114_ep543_drawer_generate_xminus5cm_pass/trajectory.npz` |
| 最终验收汇总（`overall: PASS`） | `outputs/runs/20261114_ep543_drawer_generate_xminus5cm_pass/acceptance.json` |
| 独立回放（777 动作，新进程） | `outputs/runs/20261114_ep543_drawer_replay_xminus5cm_30fps_pass/summary.json` |
| 展示视频（30 fps、778 帧、25.93 s、外部斜上方） | `outputs/runs/20261114_ep543_drawer_replay_xminus5cm_30fps_pass/contact_rollout.mp4` |
| 生成时机载相机视频 | `outputs/runs/20261114_ep543_drawer_generate_xminus5cm_pass/contact_rollout.mp4` |
| 源动作回放 | `outputs/runs/20261114_ep543_drawer_source_replay/` |
| 恒等变换对照（严格验收通过） | `outputs/runs/20261114_ep543_drawer_generate_identity_pass/` |

验收单位是完整关抽屉子任务；完整 Halloween BEHAVIOR 任务的 `success` 仍为 false。

## 怎么跑

```bash
cd /home/binjie/yyl/wbcmimic_og
P=/home/binjie/anaconda3/envs/behavior/bin/python
$P -m scripts.tools.launch_generation --detach --name <新运行名> --replay-input outputs/runs/<生成运行> \
   --frame-stride 1 --video-width 1024 --video-height 768 --export-video   # 独立回放 + 导出视频
$P -m scripts.launch_source_replay --detach --name <新运行名> --steps 5000  # 源动作回放
$P -m scripts.eval.finalize_acceptance --generation outputs/runs/<生成运行> --replay outputs/runs/<回放运行>
$P -m unittest discover -s tests
```

`scripts/` 下 10 个入口都可用 `python -m scripts.<模块> --help` 查看参数。启动器把配置、stdout、launcher 日志、
PID 和 `exit_code` 都写在 `outputs/runs/<name>/`，同名运行会被拒绝。

## 归档与检查

| 内容 | 位置 |
|---|---|
| A1–A5 模型与动作映射检查（全 PASS） | `outputs/checks/20261113_r1pro_model_pass/` |
| 无接触全身跟踪 B/C（root05 全 PASS） | `outputs/checks/20261114_r1pro_wholebody_control_pass/` |
| ep543／ep577 种子判定证据 | `outputs/checks/seed_screening/` |
| 失败尝试与已确立的选择 | `outputs/checks/historical_findings/historical_findings.md` |
| 本次重构的移动／删除表与自检 | `outputs/maintenance/20261114_project_cleanup.md` |

## 落盘约定（短版）

根目录只放八项：`README.md`、`wbog/`、`scripts/`、`configs/`、`tests/`、`docs/`、`data/`、`outputs/`。
新入口放 `scripts/` 并用 `python -m`；路径常量集中在 `wbog/project_paths.py`，不要在脚本里写绝对路径。
每次运行独立目录进 `outputs/runs/`（配置、日志、退出码同目录），跨运行核验进 `outputs/checks/`，
整理记录进 `outputs/maintenance/`。临时调试进 `yyl_scratch/<项目>_<YYYYMMDD>/` 并在当轮迁出。
已验收运行不追溯改名；研究结论与实测日志回本地 notes 与 vault，服务器只放代码、数据与产物。

> 本文件同步自服务器入口 `/home/binjie/yyl/README.md`，描述该目录的整体布局。
