# WBCMimic on OmniGibson + R1Pro：移动操作接触增广

把 WBCMimic 的「搬运物体相对目标 → 重求全身动作」内核接到 BEHAVIOR-1K / OmniGibson + R1Pro 上，
用公开示范生成带底盘运动的 L3 增广数据。

**当前结果**：两条独立公开示范已生成 7 条通过最终验收的非零位置增广轨迹：ep543 有 5 条，ep577 有 2 条。全部完成关抽屉子任务，通过离线接触跟随、记录检查和独立动作回放。ep577 的 −y 2 cm、−x 2 cm 两次回放均完成，30 fps 外部视角视频已完整解码并抽查关键画面；3 mm 恒等对照另计。
验收单位是关抽屉子任务；完整 Halloween 长任务的 `success` 仍为 false。

运行：`ssh robotsakura`（frp，原 `robotnet` 同机），Python `/home/binjie/anaconda3/envs/behavior/bin/python`（OmniGibson 3.9.3 / Isaac Sim 6.0.1，
物理 1/120 s、控制 30 Hz）。BEHAVIOR 源码与资产 `/home/binjie/BEHAVIOR-1K/` 只读。

## 目录

```text
wbcmimic_og/
├── README.md                    本文件
├── wbog/                        可复用实现（QP、执行器、目标变换、种子恢复、接触指标、路径常量）
│   └── evaluation/              离线评估层：轨迹校验、综合验收、位置扫描状态机
├── scripts/                     命令入口，全部用 python -m scripts.<子包>.<module>
│   ├── pipeline/                生成与回放：会启动仿真并逐步执行动作
│   ├── eval/                    离线检查与验收：只读已保存轨迹
│   ├── batch/                   位置扫描入口
│   ├── tools/                   启动器、运行目录预留、视频导出
│   └── checks/                  模型与全身控制台架自检
├── configs/                     模型检查配置与原始 A–F 验收约定
├── tests/                       单元测试，分 unit/（纯逻辑）、pipeline/（起子进程）、fixtures/
├── docs/                        QP 映射、模型与相机结论
├── data/behavior/              原始输入：ep543、ep577、meta（不复制、不重建）
└── outputs/
    ├── README.md               产物入口
    ├── retained/               按种子保存的正式成果、检查证据、位置扫描与整理映射
    └── runs/                   后续新实验，当前为空
```

## 快速开始

先 `cd /home/binjie/yyl/wbcmimic_og`，所有命令从项目根执行。

```bash
P=/home/binjie/anaconda3/envs/behavior/bin/python

# 从同一公开种子生成（−x 5 cm）
$P -m scripts.tools.launch_generation --detach --name 20261114_ep543_drawer_generate_xminus5cm_pass2 \
   --slack-weight-cap 1000 --translation -0.05 0 0

# 独立回放已保存的动作（新进程，不重求 QP），并导出视频
$P -m scripts.tools.launch_generation --detach --name 20261114_ep543_drawer_replay_check_01 \
   --replay-input outputs/retained/ep543/xminus5cm/generation \
   --frame-stride 1 --video-width 1024 --video-height 768 --export-video

# 源动作回放（恢复 ep543 实例 188）
$P -m scripts.tools.launch_source_replay --detach --name 20261114_ep543_drawer_source_replay2 --steps 5000

# 从已保存数组检测接触跟随（不启动仿真）
$P -m scripts.eval.assess_contact outputs/runs/<生成或回放运行>

# 记录检查与最终验收
$P -m scripts.eval.validate_trajectory outputs/runs/<生成运行>
$P -m scripts.eval.finalize_acceptance --generation outputs/runs/<生成运行> --replay outputs/runs/<回放运行>

# 单个运行导出视频 / 模型检查 / 单元测试
$P -m scripts.tools.export_video outputs/runs/<运行>
$P -m scripts.checks.verify_robot_model --outdir outputs/runs/$(date +%Y%m%d)_r1pro_model_check
$P -m scripts.checks.verify_wholebody_control --outdir outputs/runs/$(date +%Y%m%d)_wholebody_check
$P -m unittest discover -s tests

# 从保留成果重建已完成的位置扫描汇总（不启动仿真）
$P -m scripts.batch.sweep_positions --config configs/ep543_position_sweep.json \
   --rebuild --retained-seed ep543 --sweep-root outputs/retained/position_sweep
```

启动器把配置、stdout、launcher 日志、PID 和 `exit_code` 都写在 `outputs/runs/<name>/`，并用 `run_reservation.json` 里的令牌把该目录原子预留给 `--detach` 的后台子进程；外部对同名运行的再次调用会被拒绝，已有目录既不复用也不覆写。
`--detach` 立即返回，之后读 `outputs/runs/<name>/exit_code` 与 `summary.json` 判断执行是否完成。`COMPLETED`／退出码 0 表示目标或动作执行完成，质量判定另做。

生成与回放脚本始终保存已执行的动作、实际状态和接触记录；求解失败／超时也保留已生成的部分。它们不调用协同检测。`wbog.contact_metrics.push_metrics(records, dt)` 只计算数组关系；`scripts.eval.assess_contact` 读取保存的轨迹与任务谓词，另写 `contact_assessment.json`。检测失败不会删轨迹，也不改原摘要、原判定与退出码；可用 `--output` 另存一次检测结果。手臂变化量作为诊断数据，不设最低运动量。

离线报告按组内《20261105_移动操作L3任务分类》的 R05“机构轨迹跟随”检查关抽屉行为。`thresholds` 列出实际使用的数值筛查，接触区间的 `checks` 分别给出持续接触、底盘换位、抽屉推进、手跟随抽屉、底盘与抽屉同步推进的结果。R05 与普通机构开合 R17 的任务分类由场景条件确定；当前 `passed` 表示接触跟随通过。其他协同类别需分别记录持物稳定、施力方向或不可中断的操作状态。


## 位置扫描

批量入口已接入 `COMPLETED` 执行状态和离线判定文件。完成后先检查结构与接触，未通过则保留轨迹并继续后续位置；检查通过再独立回放并汇总最终验收。中断恢复会复用已完成的阶段；`--rebuild` 只读已有产物。

`configs/ep543_position_sweep.json` 列出 8 个候选（6 个必跑 + 2 个条件追加），世界系平移、不转动柜体。
`scripts/batch/sweep_positions.py` 逐点调用现有 `scripts.tools.launch_generation`／
`scripts.eval.validate_trajectory`／`scripts.eval.finalize_acceptance`，判定规则在
`wbog/evaluation/sweep.py`；对完成的生成先做离线结构与接触检查，再做独立 30 fps 回放与最终验收，
不抽样。批次产物在 `outputs/retained/position_sweep/`
（`results.json`、`results.csv`、`report.md`、`batch.log`、`exit_code`）。
初态被拒的点不计入生成成功率分母；条件不满足的点记 `SKIPPED_CONDITION`。
单独跑 `--rebuild` 只读已有运行重建 `results.json`／`results.csv`／`report.md`，
不执行任何阶段、不覆盖已有轨迹。超时、信号退出或缺 `summary.json` 记 `INFRASTRUCTURE_*`
并中止后续点，与「这个位置被拒」分开。

## ep543 基线

| 内容 | 生成／回放目录 | 动作／状态 | 最终验收 |
|---|---|---:|---|
| 源动作回放 | `outputs/retained/ep543/source/` | 5000/5001 | `exit_code` 0，抽屉 0.29729 → 0.0000393 m |
| 恒等对照（不计入 7 条） | `identity/generation` | 769/770 | 零平移生成对照 |
| 世界 −x 5 cm | `xminus5cm/generation` + `xminus5cm/replay` | 777/778 | `acceptance.json` PASS |
| 世界 −y 2 cm | `yminus2cm/generation` + `yminus2cm/replay` | 772/773 | PASS |
| 世界 +y 5 cm | `yplus5cm/generation` + `yplus5cm/replay` | 777/778 | PASS |
| 世界 −y 5 cm | `yminus5cm/generation` + `yminus5cm/replay` | 776/777 | PASS |
| 世界 −x 5 cm / +y 5 cm | `xminus5cm_yplus5cm/generation` + `xminus5cm_yplus5cm/replay` | 780/781 | PASS |

展示视频：`outputs/retained/ep543/xminus5cm/replay/contact_rollout.mp4`
（1024×800，含标题栏，外部斜上方视角）。生成时的机载相机视频在 `outputs/retained/ep543/xminus5cm/generation/contact_rollout.mp4`。
视频是按真实采样帧编码的，不是插帧；完整动作与状态始终按 30 Hz 保存。

检查产物：
- `outputs/retained/checks/robot_model/`：A1–A5 模型与动作映射检查（全 PASS）
- `outputs/retained/checks/wholebody_control/`：无接触全身跟踪 B1–B4、C1–C4（全 PASS）
- `outputs/retained/checks/seed_screening/`：ep543／ep577 种子判定证据
- `outputs/retained/checks/historical_findings/`：失败尝试与已确立的选择（含 `historical_findings.md`）


## 第二条示范 ep577

源实例为 241。已完成的源回放位于 `outputs/retained/ep577/source/`，保存前 7250 个动作及 6600–7250 帧场景快照。下面的生成调用使用源目标 `[6900,7111)`，保持现有 QP，把逐路点的位置跟踪误差设为 3 mm。

```bash
# 新建一次生成运行；name 必须未使用
$P -m scripts.tools.launch_generation --detach --name ep577_drawer_translation_example \
   --source outputs/retained/ep577/source \
   --start-frame 6900 --end-frame 7111 \
   --waypoint-position-tolerance 0.003 --slack-weight-cap 1000 \
   --translation 0 -0.02 0
```

ep543 的默认调用仍使用 10 mm 位置跟踪。`summary.json` 记录实际容差，3 mm 恒等生成保存在 `outputs/retained/ep577/identity/generation/`。零平移只作控制对照；`finalize_acceptance` 用于非零位置增广。


| ep577 验证 | 动作／实际状态 | 结果 |
|---|---:|---|
| 3 mm 恒等对照 | 709／710 | 生成、记录检查、独立回放通过 |
| 世界 −y 2 cm | 720／721 | 独立动作回放与最终验收通过；30 fps 视频已核对 |
| 世界 −x 2 cm | 717／718 | 独立动作回放与最终验收通过；30 fps 视频已核对 |

非零变换分别保存在 `outputs/retained/ep577/yminus2cm/generation/` 与 `outputs/retained/ep577/xminus2cm/generation/`，各自原始的 `summary.json`、`contact_metrics.json`、退出码 1 和旧判定分析保持原样。原实现自行加入的 0.05 rad 手臂变化否决项已撤销；新复检结果写在 `contact_assessment.json`。两条轨迹均已完成独立动作回放，生成目录的 `acceptance.json` 均为 PASS。视频均为 30 fps、1024×800 外部斜上方视角：

- 侧向 −y 2 cm：`outputs/retained/ep577/yminus2cm/replay/contact_rollout.mp4`（721 帧，24.033 s）。
- 轴向 −x 2 cm：`outputs/retained/ep577/xminus2cm/replay/contact_rollout.mp4`（718 帧，23.933 s）。

每个回放目录的 `replay_review.jpg` 与 `replay_review.json` 保存采样画面和检查记录。

场景快照 `sim_states.npz` / `scene_states.npz` 可能是二维等长 `states`，也可能是一维 `states` 加 `state_offsets`。统一用 `wbog.state_archive.state_at()` 取帧、`state_count()` 计帧；NPZ 的字段数不代表帧数。

## 数据

`data/behavior/` 是下载的公开示范（LeRobot v3.0，30 Hz，action 23 维、state 61 维，含 rgb 与 depth_linear），
不复制、不重建：
- `ep543/`：源种子（关抽屉片段）
- `ep577/`：第二条独立示范，实例 241，含 depth
- `meta/meta/episodes/`：100 个 episodes 分片（`raw_episode_id` / `task_instance_id` / 长度映射）

`wbog/config/seed_manifest.py` 按 episode 选择 parquet、实例和环境配置；`wbog/storage/source_video.py` 用对应视频与 episode 起始时间解码首帧。
旧文件名 `hf_ep543`／`hf_ep577`／`hf_meta` 已删除，路径常量在 `wbog/config/project_paths.py`。

## 代码分层（2026-11 重构后）

| 层 | 模块 | 职责 |
|---|---|---|
| 配置 | `wbog/config/` | 种子与任务清单解析、环境装配、平台路径、TRO 路径解析 |
| 契约 | `wbog/contracts/` | `RobotState`、`TaskSample`、`TaskRuntime`、`TaskArtifactLayout` 等纯数据类型 |
| 机器人 | `wbog/robots/` | R1Pro 关节索引与状态适配、动作映射、URDF 正运动学 |
| 仿真 | `wbog/sim/` | 会话生命周期、场景访问、源场景恢复、初态执行、机器人运行时 |
| 控制 | `wbog/control/` | 全身速度 QP，不读任务对象 |
| 存储 | `wbog/storage/` | 轨迹记录、快照归档、JSON、示范加载、源视频取帧 |
| 任务 | `wbog/tasks/close_drawer/`、`wbog/tasks/task_registry.py` | 关抽屉的绑定、初态、判定与存档布局；按任务类型显式注册 |
| 流程 | `wbog/pipelines/` | 三条业务流程：源回放、目标生成、独立动作回放；工厂只建会话，源恢复是独立步骤 |
| 评估 | `wbog/evaluation/`、`wbog/batch/` | 纯结构完整性、组合验收、位置扫描状态机与子进程执行 |

依赖方向单向：`contracts → config/storage/robots → sim/control → tasks → pipelines → scripts`。

三条流程的入口：

```bash
P=/home/binjie/anaconda3/envs/behavior/bin/python
$P -m scripts.tools.launch_source_replay --name <run> --episode 543 --detach
$P -m scripts.tools.launch_generation   --name <run> --translation -0.05 0.0 0.0 --detach
$P -m scripts.tools.launch_generation   --name <run> --replay-input outputs/runs/<generation> --export-video
```

## 必须记住的语义约束

- 官方 `eval/r1pro.yaml`：`action_normalize=false`，上身是**物理绝对关节位置**；底盘输入归一化 ±1 →
  输出 ±0.75 m/s、±1.0 rad/s。A 组自建配置的 ±1.5 m/s、±π rad/s **不能**用于官方数据。
- 源数据是关节空间命令，世界系末端目标由源关节命令在实际底盘位姿上正解得到；不是原始笛卡尔命令。
- OmniGibson 四元数是 **xyzw**。
- 只有初始化阶段创建好的相机能渲染场景几何，回放用的外部相机必须在 `config.json` 里预置。
- 原始 A–F 工程设置在 `configs/contact_acceptance.yaml`；实际运行配置与接触检查条件随各运行保存。接触检查的数值筛查不作为 L3 任务分类的定义。
- 完整 Halloween 任务不是当前验收单位。

## 更多

- 目录规则：`/home/xhkz/vault/embodied-ai/rules/远程服务器代码与产物落盘.md`
- 成果布局与本次整理：`outputs/retained/organization.json`（old→new 映射、删除项与原因、整理前后统计）
- 模型与相机结论：`docs/r1pro_model_check.md`；QP 变量与约束：`docs/wholebody_qp_mapping.md`

`configs/contact_acceptance.yaml` 保存首轮 A–F 历史约定，不被运行时代码读取；其中 QP 权重上限 10 是初始设置。已通过生成使用 1000，求解权重以各运行 `wbc_config.json` 为准，场景与控制器以 `config.json` 为准。
