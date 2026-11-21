# WBCMimic on OmniGibson + R1Pro：移动操作接触增广

把 WBCMimic 的「搬运物体相对目标 → 重求全身动作」内核接到 BEHAVIOR-1K / OmniGibson + R1Pro 上，
用公开示范生成带底盘运动的 L3 增广数据。

实验进展、验收数字与当前状态由本地 benchmark 资料库维护（`waypoint/00_当前状态.md` 为入口，技术依据在 `raw_materials/`），
本 README 只保留工程入口，不重复叙述进展。验收单位是关抽屉子任务；完整 Halloween 长任务的 `success` 不是验收目标。

运行：`ssh robotsakura`（frp），Python `/home/binjie/anaconda3/envs/behavior/bin/python`
（OmniGibson 3.9.3 / Isaac Sim 6.0.1，物理 1/120 s、控制 30 Hz）。
BEHAVIOR 源码与资产 `/home/binjie/BEHAVIOR-1K/` 只读。
工程位于 gocryptfs 加密卷，一律经 `vault-run` 前台执行；加密挂载内 `--detach` 会被拒绝。

## 目录

```text
wbcmimic_og/
├── README.md                    本文件
├── wbog/                        分层实现，见「代码分层」
├── scripts/                     命令入口，全部用 python -m scripts.<子包>.<module>
│   ├── pipeline/                生成与回放：会启动仿真并逐步执行动作
│   ├── eval/                    离线检查与验收：只读已保存轨迹
│   ├── batch/                   位置扫描入口
│   ├── tools/                   启动器、运行目录预留、视频导出
│   └── checks/                  模型与全身控制台架自检
├── deprecated/                  已退役的房间级搬运实验（历史归档，不参与运行与默认测试）
├── configs/                     platform／seeds／tasks／sweeps／checks
├── tests/                       unit/（纯逻辑、注入假运行时）、pipeline/（起子进程）、fixtures/
├── docs/                        QP 映射、模型与相机结论
├── data/behavior/              原始输入：ep543、ep577、meta（不复制、不重建）
└── outputs/
    ├── README.md               产物入口
    ├── retained/               正式成果、检查证据与整理映射
    └── runs/                   新实验运行目录
```

## 快速开始

先 `cd /home/binjie/yyl/wbcmimic_og`，所有命令从项目根执行。

```bash
P=/home/binjie/anaconda3/envs/behavior/bin/python

# 生成：同一种子换初态。--translation 是平移策略入口；整组换初态改用
# --task-config configs/tasks/close_drawer_random_placement.yaml --initialization-request <请求.json>
$P -m scripts.tools.launch_generation --name 20261114_ep543_drawer_generate_xminus5cm_pass2 \
   --slack-weight-cap 1000 --translation -0.05 0 0

# 批量初态筛查：一次会话、一次源恢复，逐候选回载源首帧快照并走正式初态检查；输出目录必须不存在。
# 请求文件形如 {"strategy_id":"explicit_task_poses","parameters":{...}}，按文件名排序依次筛查。
$P -m scripts.pipeline.screen_room_candidates \
   --task-config configs/tasks/close_drawer_random_placement.yaml \
   --start-frame 4451 --end-frame 4919 \
   --out outputs/runs/screen_batch_new \
   --initialization-requests configs/sweeps/ep543_random_initial_states

# 独立回放已保存的动作（新进程，不重求 QP），并导出视频；回放保留的房间级轨迹时
# 加 --task-config configs/tasks/close_drawer_room_replay.yaml（清单身份对齐，不执行初始化）
$P -m scripts.tools.launch_generation --name 20261114_ep543_drawer_replay_check_01 \
   --replay-input outputs/retained/ep543/xminus5cm/generation \
   --frame-stride 1 --video-width 1024 --video-height 768 --export-video

# 源动作回放（恢复 ep543 实例 188）
$P -m scripts.tools.launch_source_replay --name 20261114_ep543_drawer_source_replay2 --steps 5000

# 离线检测（不启动仿真）：结构检查、接触跟随、综合验收
$P -m scripts.eval.validate_trajectory outputs/runs/<生成运行>
$P -m scripts.eval.assess_contact outputs/runs/<生成或回放运行>
$P -m scripts.eval.finalize_acceptance --generation outputs/runs/<生成运行> --replay outputs/runs/<回放运行>

# 单个运行导出视频 / 模型检查 / 单元测试
$P -m scripts.tools.export_video outputs/runs/<运行>
$P -m scripts.checks.verify_robot_model --outdir outputs/runs/$(date +%Y%m%d)_r1pro_model_check
$P -m scripts.checks.verify_wholebody_control --outdir outputs/runs/$(date +%Y%m%d)_wholebody_check
$P -m unittest discover -s tests
```

启动器把配置、stdout、launcher 日志、PID 和 `exit_code` 写在 `outputs/runs/<name>/`，并用 `run_reservation.json`
里的令牌原子预留运行目录；同名运行的再次调用会被拒绝，已有目录既不复用也不覆写。
`COMPLETED`／退出码 0 表示动作执行完成，质量判定另做。

生成与回放始终保存已执行的动作、实际状态和接触记录；求解失败／超时也保留已生成的部分，但不做协同检测。
`scripts.eval.assess_contact` 读取保存的轨迹与任务谓词，另写 `contact_assessment.json`；
检测失败不删轨迹，也不改原摘要、原判定与退出码。手臂变化量作为诊断数据，不设最低运动量。

离线报告按 R05「机构轨迹跟随」检查关抽屉行为；判据与阈值来自任务清单的 `acceptance_config`，
检查语义见本地 `raw_materials/`，不在此重复。

## 位置扫描

`configs/sweeps/ep543_position_sweep.json` 列 8 个候选，`scripts.batch.sweep_positions` 逐点走
生成 → 离线检查 → 独立回放 → 综合验收，状态机在 `wbog/batch/position_sweep.py`；
初态被拒的点不计入生成成功率分母。`--rebuild` 只读已有产物重建汇总，不执行任何阶段。

## 已通过成果

正式成果按种子存放在 `outputs/retained/ep543/`、`outputs/retained/ep577/`：
源回放、恒等对照、非零位置增广的生成与独立回放及视频；检查证据在 `outputs/retained/checks/`。
逐条数字与验收结论见本地 waypoint。

## 数据

`data/behavior/` 是下载的公开示范（LeRobot v3.0，30 Hz，action 23 维、state 61 维），
不复制、不重建：`ep543/`（关抽屉源种子）、`ep577/`（实例 241，含 depth）、
`meta/meta/episodes/`（100 个 episodes 分片）。
`wbog/config/seed_manifest.py` 按 episode 选择 parquet、实例和环境配置；
旧文件名 `hf_ep543`／`hf_ep577`／`hf_meta` 已删除，路径常量在 `wbog/config/project_paths.py`。

场景快照 `sim_states.npz` 支持等长二维 `states` 与变长扁平数组加 `state_offsets` 两种格式，
统一用 `wbog.storage.scene_snapshots.read_scene_snapshot()` 取帧、`count_scene_snapshots()` 计帧；NPZ 字段数不代表帧数。

## 代码分层

| 层 | 模块 | 职责 |
|---|---|---|
| 配置 | `wbog/config/` | 种子与任务清单解析、初态请求解析、平台路径、TRO 路径解析 |
| 契约 | `wbog/contracts/` | `RobotState`、`TaskSample`、`SceneAccess`、`TaskRuntime`、`TaskArtifactLayout` 等纯类型，只依赖标准库与 NumPy |
| 几何 | `wbog/geometry/` | 刚体变换、整组搬移的相对位姿与刚体增量 |
| 机器人 | `wbog/robots/` | R1Pro 关节索引与状态适配、动作映射、URDF 正运动学 |
| 控制 | `wbog/control/` | 全身速度 QP，不读任务对象 |
| 仿真 | `wbog/sim/` | 会话生命周期、场景访问、源场景恢复、初态写入与 PhysX 几何重建、机器人运行时 |
| 存储 | `wbog/storage/` | 轨迹记录、变长快照归档、JSON、示范加载、源视频取帧 |
| 媒体／增广 | `wbog/media/`、`wbog/augmentation/` | 视频导出与回顾帧；物体相对末端目标变换 |
| 任务 | `wbog/tasks/` | `task_registry` 显式工厂表 + `close_drawer/` 的绑定、初态、判定与存档布局 |
| 流程 | `wbog/pipelines/` | 源回放、目标生成、独立动作回放；运行时工厂可注入 |
| 评估／批处理 | `wbog/evaluation/`、`wbog/batch/` | 纯结构完整性、组合验收、扫描状态机与子进程执行 |

依赖方向单向：`contracts → config/storage/robots → sim/control → tasks → pipelines → scripts`。

任务与初态初始化是配置驱动的：任务清单绑定资产角色与帧（`configs/tasks/`），
初态策略族为 `identity`、`explicit_object_translation`、`explicit_task_poses`、`random_task_poses`；
未实现的策略在改动场景之前抛 `UnsupportedInitializationStrategy`，不静默回退。
房间级米级搬运（`random_room_task_poses`、`ranked_room_task_poses`、`constrained_room_task_poses`）
已退役，实现归档在 [`deprecated/`](deprecated/README.md)，不再注册为可选策略。

## 必须记住的语义约束

- 官方 `eval/r1pro.yaml`：`action_normalize=false`，上身是**物理绝对关节位置**；底盘输入归一化 ±1 →
  输出 ±0.75 m/s、±1.0 rad/s。A 组自建配置的 ±1.5 m/s、±π rad/s **不能**用于官方数据。
- 源数据是关节空间命令，世界系末端目标由源关节命令在实际底盘位姿上正解得到；不是原始笛卡尔命令。
- OmniGibson 四元数是 **xyzw**。
- 只有初始化阶段创建好的相机能渲染场景几何，回放用的外部相机必须在 `config.json` 里预置。
- 首轮 A–F 历史约定在 `configs/checks/contact_acceptance_v1_archive.yaml`，不被运行时代码读取；
  求解权重以各运行 `wbc_config.json` 为准，场景与控制器以 `config.json` 为准。

## 更多

- 目录与产物规则：本地 `~/vault/embodied-ai/rules/远程服务器代码与产物落盘.md`
- 成果布局与整理映射：`outputs/retained/organization.json`
- 已退役的房间级搬运实验与其恢复方式：`deprecated/README.md`
- 模型与相机结论：`docs/r1pro_model_check.md`；QP 变量与约束：`docs/wholebody_qp_mapping.md`
