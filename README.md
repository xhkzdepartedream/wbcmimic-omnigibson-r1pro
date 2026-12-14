# WBCMimic on OmniGibson + R1Pro：移动操作接触增广

把 WBCMimic 的「搬运物体相对目标 → 重求全身动作」内核接到 BEHAVIOR-1K / OmniGibson + R1Pro 上，
用公开示范生成带底盘运动的 L3 增广数据。

实验进展、验收数字与当前状态由本地 benchmark 资料库维护（`waypoint/00_当前状态.md` 为入口，技术依据在 `raw_materials/`），
本 README 只保留工程入口，不重复叙述进展。验收单位是 PnP 午餐盒（`pnp_lunchbox_v1`）的 L2 位姿增广与离线几何判定；完整 Halloween 长任务的 `success` 不是验收目标。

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
│   ├── pipeline/                run_task.py：按任务注册表分派执行（通用参数 + `--` 透传）
│   ├── eval/                    assess_run.py：按任务注册表分派离线评估
│   └── tools/                   export_video.py：任务无关满帧 MP4 导出与 md5 摘要
│      （scripts/ 只放任务无关入口，不出现单任务实体名或专属参数；
│        单任务实现放 wbog/tasks/<任务名>/，入口在此薄壳分派）
├── deprecated/                  历史归档：房间级实验、早期 A/B/C 组台架自检，以及两批关抽屉实现
│                                （legacy_close_drawer_pipeline_20261127/：第一代 flows 管道 + 2026-12-03
│                                 归档的插件、场景恢复、初态更新与两道离线门）
├── configs/                     platform／seeds／tasks／sweeps
├── tests/                       unit/（纯逻辑、注入假运行时）、pipeline/（起子进程）、fixtures/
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

# 通用执行入口：通用控制参数在此（支持 --qp-config YAML 统一覆盖），任务专属参数放 -- 之后原样透传
$P -m scripts.pipeline.run_task --list-tasks
$P -m scripts.pipeline.run_task --task pnp_lunchbox --qp-config configs/control/pink_t11_capj12.yaml --camera center --out outputs/runs/<运行> -- --candidates-json <json>

# 通用离线评估入口（--list-tasks 看支持的任务；退出码 0 = 通过，1 = 不通过）
$P -m scripts.eval.assess_run --list-tasks
$P -m scripts.eval.assess_run --task pnp_lunchbox outputs/runs/<运行> -- --geom <geom.json>

# 视频导出：run 目录、frames/<cam>/ 目录或纯帧目录都可，输出 JSON 含帧数与 md5
$P -m scripts.tools.export_video outputs/runs/<运行>

# 全量测试（本地无 pytest 依赖时也可用标准库 discover）
$P -m unittest discover -s tests
```

### L3 冷启动到结果、状态流到审阅视频

**仿真后立即看视频**，加 `--demo-out` 即可。仿真和回放共用场景，符合条件的源轨迹也会自动快速解码。在项目根运行下列命令，结果写入 `outputs/runs/review_r02`，成片为 `outputs/videos/review_r02/baseline_wbc_base.mp4`。

```bash
PYTHONPATH=.:.deps "$P" -m scripts.pipeline.run_task \
  --task r02_shelf_restock --out outputs/runs/review_r02 \
  --demo-out outputs/videos/review_r02 -- --baseline-only
```

`--demo-out` 支持已登记的 R02、R05、R06。请给 `--out` 和 `--demo-out` 分别指定新目录或空目录。它自动记录 `sim_states.npz`，在仿真结束后回放本轮有状态的轨迹，导出 `base` 640×480、步幅 3、10 fps 的 MP4 和 `preview_grid.png`。执行期间不采集该相机的图像。清单 `export_manifest.json` 中 `offline_render.reused_task_session` 为 `true` 即表示复用了场景。

**只跑仿真**时用第一条命令，`WBOG_FAST_L3=1` 可开启加速。**给已有轨迹补视频**时只用第二条命令，默认加速，支持 `--episodes` 和 `--views`。续跑、执行相机和 `--save-all-frames` 也走这条路径。如果同会话编码失败，可以直接用已保存的状态重新出片，给视频指定新的输出目录。

```bash
WBOG_FAST_L3=1 PYTHONPATH=.:.deps "$P" -m scripts.pipeline.run_task \
  --task r02_shelf_restock --out outputs/runs/perf_r02 --record-sim-states -- --baseline-only
PYTHONPATH=.:.deps "$P" -m scripts.tools.render_demo_videos \
  outputs/runs/perf_r02 --out outputs/videos/perf_r02
```

- **物理仿真**：无外置相机时启用无头模式并关闭 viewer；无机载传感器时才关闭逐步渲染。仅在纯物理双臂、显式抓放分段且不采集解码图像时使用真值直写，首尾及失败帧仍全量加载。辅助抓取仍逐帧完整解码。
- **审阅视频**的命令输出和 `export_manifest.json` 会报告 `fast_video`。快速出片只看随车视角时不额外创建机载 RGB，因此清单只含实际创建的传感器元数据。连续渲染时仅跳过位姿、关节角与关节速度完全相同的对象；跨轨首帧完整重置。训练 HDF5 不启用这两项优化。需要多视角时用一次 `--views base,head+right_wrist`，分开运行要多付一次冷启动。
- **复现旧流程**时分两次运行，给两条独立命令各设 `WBOG_FAST_L3=0`。`--demo-out` 本身就会启用加速，优先于环境变量。用同一录制、窗口、相机和步幅，比较新目录的任务汇总、`sim_states.npz` 和 `export_manifest.json`。清单中的单轨 `seconds` 不含会话启动与编码器关闭。计时从命令启动算到任务汇总或 MP4 写完，同会话的追加出片时间为两者之差。

### QP 预设、YAML 覆盖与策略开关

`--qp-preset` 选一套已验证的 QP 参数，`--qp-config <yaml>` 支持以精简 YAML（含 `preset`/`overrides`/`frozen`）统一声明白名单覆盖（例如 `configs/control/pink_t11_capj12.yaml`）；优先级严格为 **`默认值 < preset < --qp-config YAML < 显式 CLI 选项`**。不带预设与 YAML 时回落 `WholeBodyQpConfig()` 默认值，与历史行为位级一致（所有新策略默认关闭）。`--camera` 支持 `base` / `center` / `world` 简写或任务 YAML 中任意自定义机位键名。

| 预设 | 后端 | 主要特点 |
|---|---|---|
| `legacy` | osqp | 与 `wbcmimic_legacy()` 相同，即默认配置 |
| `daqp` | daqp | 与 `wbcmimic_daqp()` 相同：可操作度项关闭，用 daqp 求解（需把 `.deps` 加入 `PYTHONPATH`） |
| `pink_t11` | daqp | 吸收 Pink T11 四项策略：分层速度阻尼、inward 越限恢复、肘部弯曲余量、舒适姿态回归 |

四项策略各有独立开关，默认全部关闭：`trunk_yaw_weight` / `arm_proximal_weight` / `arm_wrist_weight`
（分层阻尼）、`limit_recovery="inward"`、`elbow_min_bend_rad`、`trunk_posture_cost` /
`arm_posture_cost` / `posture_gain`。`record.json::qp_config` 保存全部生效字段与 `preset` 名；
`posture.json` 追加大臂/手腕细分峰峰值与 `wrist_share`，可直接用于预设间的姿势客观对照。

第一代 close_drawer 的五条 CLI（生成、源回放、独立回放、初态批筛、离线三道门）与位置扫描入口
连同其 `wbog/flows/` 实现已于 2026-11-27 归档到
[`deprecated/legacy_close_drawer_pipeline_20261127/`](deprecated/legacy_close_drawer_pipeline_20261127/README.md)，
命令原文与回退方式见该归档 README；新分层上的通用入口见「离线评估与 CLI 入口」一节。

2026-12-03 该纵切的剩余部分一并归档：`wbog/tasks/close_drawer/`、`wbog/runtime/sim/` 的
场景访问／场景恢复／初态更新／PhysX 重启、两道离线门（`trajectory_integrity`、`run_acceptance`）、
`configs/tasks/close_drawer_*.yaml` 与 `configs/seeds/{ep543,ep577,test_alternate_scene}.yaml`。
归档后 `wbog/tasks/` 只注册 PnP 午餐盒执行／评估适配器，主干不再有 `close_drawer_*` 任务类型。

启动器把配置、stdout、launcher 日志、PID 和 `exit_code` 写在 `outputs/runs/<name>/`，并用 `run_reservation.json`
里的令牌原子预留运行目录；同名运行的再次调用会被拒绝，已有目录既不复用也不覆写。
`COMPLETED`／退出码 0 表示动作执行完成，质量判定另做（归档入口同样遵守这一分工）。

生成与回放始终保存已执行的动作、实际状态和接触记录；求解失败／超时也保留已生成的部分，但不做协同检测。
离线接触判定读取保存的轨迹与任务谓词，另写 `contact_assessment.json`；
检测失败不删轨迹，也不改原摘要、原判定与退出码。手臂变化量作为诊断数据，不设最低运动量。

离线报告按 R05「机构轨迹跟随」检查关抽屉行为；判据与阈值来自任务清单的 `acceptance_config`，
检查语义见本地 `raw_materials/`，不在此重复。

## 位置扫描

`deprecated/legacy_close_drawer_pipeline_20261127/configs/sweeps/ep543_position_sweep.json` 曾列 8 个候选，逐点走
生成 → 离线检查 → 独立回放 → 综合验收，状态机在归档目录下的 `wbog/flows/batch/position_sweep.py`。
该状态机、驱动它的 `scripts.batch.sweep_positions` 与该 sweep 清单本身已于 2026-12-03 一并归档到
[`deprecated/legacy_close_drawer_pipeline_20261127/`](deprecated/legacy_close_drawer_pipeline_20261127/README.md)，
主干不再保留位置扫描入口；历史口径（初态被拒的点不计入生成成功率分母、`--rebuild` 只读已有产物重建汇总）见归档 README。
仍留在主干的 `configs/sweeps/ep543_random_initial_states/*.json` 是初态请求样例，供归档管道恢复时使用。

## 已通过成果

在保留实验产物的环境中，演示索引 `outputs/retained/README.md` 列出房间级米级换位和厘米级平移的代表轨迹及独立回放。
源回放仍按种子存放，检查证据在 `outputs/retained/checks/`。具体实验与判定口径见本地 waypoint。

## 数据

`data/behavior/` 是下载的公开示范（LeRobot v3.0，30 Hz，action 23 维、state 61 维），
不复制、不重建：`ep543/`（关抽屉源种子）、`ep577/`（实例 241，含 depth）、
`meta/meta/episodes/`（100 个 episodes 分片）。工程根与防越界路径工具在 `wbog/data/config/project_paths.py`；
按 episode 选择 parquet 与环境配置的 `seed_manifest.py` 已随关抽屉纵切归档。

现役任务读 BEHAVIOR HDF5 episode：`wbog/data/storage/behavior_hdf5_demonstrations.py` 抽出帧区间的
23 维源动作与起始序列化状态（自带 config / scene_file），前摇缓存在 `wbog/data/storage/prefix_cache.py`。

## 代码分层与逐文件职责清单

依赖方向单向：`core → data → runtime → evaluation / tasks / scripts`；`evaluation/` 与 `tasks/` 只消费 `core/`、`data/`、`runtime/`，`scripts/` 是入口薄壳，不承载业务逻辑。
`wbog/flows/`（第一代主管道与批处理状态机）已于 2026-11-27 归档，活跃代码不得再 import 它，该约束由 `tests/unit/test_repo_hygiene.py` 守卫。
任务级实验实现放在 `wbog/tasks/<任务名>/`，通用化后升入 `wbog/runtime/` 或 `wbog/evaluation/`，再由 `scripts/` 薄壳调用。
任务包内部保持平铺（不再划分子包）：执行角色文件 = `orchestration.py`／`run_augmented.py`，评估角色统一在 `wbog/evaluation/`（任务包不再自带评估外壳），
该角色划分由 `tests/unit/test_repo_hygiene.py` 守卫。

现役任务 PnP 午餐盒由 `configs/tasks/pnp_lunchbox_v1.yaml` 提供机位与验收参数，执行策略统一由
`wbog/runtime/sim/trajectory_stepper.py::ExecutionConfig` 承载，QP 覆盖项由 `controller.QpRequest` 承载，
跨任务开关只在 `wbog/tasks/task_registry.py::SHARED_EXECUTION_OPTIONS` 声明一次。
任务清单视图、初态策略族（`identity`／`explicit_object_translation`／`explicit_task_poses`／`random_task_poses`）
与房间级米级搬运策略均已随关抽屉纵切归档，主干不再有 `TaskManifestView` 与 `UnsupportedInitializationStrategy`。

### 1. 配置解析与数据存储（`wbog/data/config/`、`wbog/data/storage/`）

| 所属子文件夹 | 脚本路径 | 职责与用途 | 日常是否需修改 |
|---|---|---|---|
| `wbog/data/config/` | `wbog/data/config/project_paths.py` | 解析工程根（`resolve_project_root`／`resolve_run_root`）并提供防越界拼接与目录构造工具。 | 不用改 |
| `wbog/data/config/` | `wbog/data/config/batch_manifest.py` | 加载并校验批清单：一次冷启动跑多组配置，把任务特有键（`candidates_json`／`tags`／`all`／`skip_baseline`）与跨任务执行覆盖键分开。 | 不用改（平时只改清单 yaml） |
| `wbog/data/config/` | `wbog/data/config/qp_config_loader.py` | 解析 `--qp-preset` 与 `--qp-config` YAML：白名单覆盖、冻结自由度与预设叠加，未知键在加载阶段立即报错。 | 调 QP 参数时改 `configs/control/*.yaml` |
| `wbog/data/storage/` | `wbog/data/storage/behavior_hdf5_demonstrations.py` | 读取 BEHAVIOR HDF5 episode 的帧区间：23 维源动作与起始序列化状态（自带 config / scene_file）。 | 接入新 HDF5 数据源时才看 |
| `wbog/data/storage/` | `wbog/data/storage/prefix_cache.py` | 前摇缓存：`source_path.npz`／`source_path.json` 的指纹、读写与命中判定，命中时跳过前缀恢复与源路径回放。 | 不用改 |
| `wbog/data/storage/` | `wbog/data/storage/json_files.py` | 把含 NumPy 数值的字典安全序列化写入 `.json` 报告文件。 | 不用改 |
| `wbog/data/processing/` | `wbog/data/processing/trajectory_compaction.py` | 通用源轨迹紧凑化：裁掉连续静止段并给出步序重映射，保证首末帧、夹爪变化窗口与全部活跃帧不丢。 | 不用改 |

### 2. 抽象契约、3D 仿真引擎适配与任务插件（`wbog/core/contracts/`、`wbog/runtime/sim/`、`wbog/tasks/`）

| 所属子文件夹 | 脚本路径 | 职责与用途 | 日常是否需修改 |
|---|---|---|---|
| `wbog/core/contracts/` | `wbog/core/contracts/trajectory_records.py` | 定义机器人单帧状态 `RobotState`（底盘 `4×4`、受控关节 18 维、双手末端 `4×4`）、轨迹数组契约、任务样本/评估记录类型与轨迹写入器接口。 | 除非给执行轨迹加新字段，否则不改 |
| `wbog/runtime/sim/` | `wbog/runtime/sim/environment.py` | 环境装配与会话生命周期：`SimulationSession`（建环境、单步推进、渲染管道 flush、幂等关闭）、两条活数据源构造器（BEHAVIOR HDF5 示范装配、L3 录制内嵌场景装配）与 `open_l3_task_session`／`L3TaskSession`（读录制→建会话→装配运行时→安全关停的唯一入口）、相机与会话的对外门面。 | 改数据源或仿真启动方式时修改 |
| `wbog/runtime/sim/` | `wbog/runtime/sim/camera_specs.py` | 相机规格：解析任务 YAML 机位块（单机位与多机位列表），把 local/world 姿态换算成 OmniGibson 外部传感器配置；另提供任务无关的随车机位 `default_follow_camera_spec`（几何在 R1Pro 底盘系，不依赖任何任务 YAML）；含审阅相机的朝向四元数求法。 | 新增机位类型时才看 |
| `wbog/runtime/sim/` | `wbog/runtime/sim/scene_probe.py` | 场景探针：2D/3D 障碍提取（按高度带与包围盒过滤）与 PhysX 只读接触采样，统一提供局部避障输入；另含全仓唯一的落地式初态沉降门 `settle_object_pose`（r05/r06/pnp 共用阶段机与支撑面真值表，阈值由调用方透传）。 | 调避障几何口径或沉降阶段语义时修改 |
| `wbog/runtime/sim/` | `wbog/runtime/sim/trajectory_source.py` | 源路径解码与回放：从 HDF5 帧区间或前摇缓存解出 `DecodedSourcePath`（起始步骤、双手目标、底盘位姿），含 `D(k)` 剖面。 | 接入新源数据格式时才看 |
| `wbog/runtime/sim/` | `wbog/runtime/sim/trajectory_stepper.py` | 执行内核：`ExecutionConfig`（唯一执行策略载体）、逐步解 QP → 映射动作 → 推进环境 → 写帧与轨迹，支持注入 `frame_sink` 与纯内存单测。 | **调执行策略（等待步数、避障开关）时修改** |
| `wbog/runtime/sim/` | `wbog/runtime/sim/r1pro_robot_runtime.py` | R1Pro 机器人运行时：从仿真读取真实关节角与底盘位姿，并将 23 维动作送入控制器。 | 不用改 |
| `wbog/tasks/` | `wbog/tasks/task_registry.py` | 任务显式注册表 + 跨任务执行开关的单一事实来源（`SHARED_EXECUTION_OPTIONS`）；按 `--task` 分派执行／评估适配器。 | **新增子任务时登记 1 行** |
| `wbog/tasks/pnp_lunchbox/` | `run_augmented.py` | PnP 增广命令行入口：参数解析、相机选择、组循环与产物汇总（对外 CLI 契约）。 | **只在改 PnP 实验入口时修改** |
| `wbog/tasks/pnp_lunchbox/` | `orchestration.py` | 单次增广编排：源路径解码 → 基线执行 → 候选初态检查 → 候选执行 → `comparison.json` 汇总（接受 `ExecutionConfig` + `QpRequest`）。 | **调实验流程时修改** |
| `wbog/tasks/pnp_lunchbox/` | `settle_check.py` | 候选初态薄适配：按 PnP 阈值（25° 朝向差／0.10 m 滑移／0.02+0.1 速度）调用 `scene_probe.settle_object_pose`，再把结果映射回本任务的 `record.json` 契约。 | 调 PnP 初态可行性口径时修改 |
| `wbog/tasks/pnp_lunchbox/` | `screen.py` | 离线几何筛查命令行：批量判定候选落点是否可达、是否与台面/障碍冲突。 | 调筛查阈值时修改 |
| `wbog/tasks/pnp_lunchbox/` | `countertop_random.py` | 台面随机落点采样：在可达域内生成候选初始位姿。 | 调采样域时修改 |

### 3. 数学控制内核与媒体导出（`wbog/core/geometry/`、`wbog/core/control/`、`wbog/runtime/robots/`、`wbog/data/media/`）

| 所属子文件夹 | 脚本路径 | 职责与用途 | 日常是否需修改 |
|---|---|---|---|
| `wbog/core/geometry/` | `wbog/core/geometry/end_effector_targets.py` | 物体相对末端目标变换：执行 $T_{\text{new}} = O_{\text{new}} O_{\text{src}}^{-1} T_{\text{src}}$，将源世界系双手目标搬移到新锚点。 | 不用改 |
| `wbog/core/geometry/` | `wbog/core/geometry/rigid_transforms.py` | 刚体位姿与四元数（`xyzw`/`wxyz`）基础数学、求逆、姿态角差与平面扰动（`planar_pose`）。 | 不用改 |
| `wbog/runtime/robots/` | `wbog/runtime/robots/urdf_kinematics.py` | 通用 URDF 关节解析与串联运动学正运动学链。 | 不用改 |
| `wbog/runtime/robots/` | `wbog/runtime/robots/r1pro_kinematics.py` | R1Pro 21 维受控轴（底盘 3 + 躯干 4 + 双臂 14）的世界系正运动学与 `6×21` 几何雅可比（含 `r1pro.usda` 腕部到夹爪中心固定偏移）。 | 不用改 |
| `wbog/runtime/robots/` | `wbog/runtime/robots/r1pro_state.py` | 将机器人运行时读数整理为契约中的 `RobotState`，并提取左右夹爪开合指令。 | 不用改 |
| `wbog/runtime/robots/` | `wbog/runtime/robots/r1pro_action_mapping.py` | 21 维全身速度 → 23 维环境动作映射：底盘按 `±[0.75, 0.75, 1.0]` 归一化，上身 18 关节基于当前实测关节角做单步积分 $q + \dot{q}\Delta t$，拼入 2 维夹爪。 | 不用改 |
| `wbog/core/control/` | `wbog/core/control/whole_body_velocity_qp.py` | 33 变量速度级全身 QP 求解器：按当前位置误差计算动态松弛权重 $k = \min(1/\max(e_t, 0.001)^4, \text{cap})$，组装 $P, q, A, l, u$ 并调用 OSQP。 | **调整 QP 目标权重、动态 $k$ 公式或约束时修改** |
| 归档 | `deprecated/legacy_close_drawer_pipeline_20261127/wbog/flows/pipelines/` | 第一代四条主管道（WBC 增广生成、源示范回放、新进程独立回放、单会话初态批筛）及其配套支撑，2026-11-27 整体移出主干，只读参考，不参与运行与默认测试。 | 不修改；重建时迁回新分层 |
| `wbog/data/media/` | `wbog/data/media/rgb_video_export.py` | 帧写入与视频导出口：`AsyncFrameSink`（带写线程的帧接收器，执行内核可注入它或自己的 sink）、单帧 PNG 保存与 FFmpeg 合帧；`build_rgb_video_export_command` 可显式传 `input_pattern`，缺省按首帧位数推导 `%05d`／`%08d`。 | 不用改 |

### 4. 离线评估与 CLI 入口（`wbog/evaluation/`、`scripts/`）

| 所属子文件夹 | 脚本路径 | 职责与用途 |
|---|---|---|
| `wbog/evaluation/` | `wbog/evaluation/contact_semantics.py` | **离线两阶段接触裁判**：区分「活动夹爪合法贴合」与「非活动部位撞物」，只消费执行记录里的逐帧接触标志与接触对明细。 |
| `wbog/evaluation/` | `wbog/evaluation/trajectory_diagnostics.py` | **离线运动复查**：从逐步轨迹中提取复查区间、手物相对运动、接触和同批离群证据，不改变验收结果。 |
| 归档 | `deprecated/legacy_close_drawer_pipeline_20261127/wbog/evaluation/` | 第一代两道离线门（`trajectory_integrity.py` 结构与映射安检、`run_acceptance.py` 生成+回放综合验收）已于 2026-12-03 随关抽屉纵切归档；当前主干的离线判定走 `wbog/evaluation/contact_semantics.py` 与 `wbog/evaluation/collision_assessment.py`。 |
| 归档 | `deprecated/legacy_close_drawer_pipeline_20261127/wbog/flows/batch/`<br/>`deprecated/legacy_close_drawer_pipeline_20261127/scripts/` | 第一代位置扫描状态机与全部旧 CLI（启动器、四条主管道薄壳、离线三道门、扫描入口）。2026-11-27 移出主干；`scripts/` 主干只留 `pipeline/`、`eval/`、`tools/` 三个包与阶段 2 重建的三个薄入口。 |
| `scripts/pipeline/` | `scripts/pipeline/run_task.py` | **通用执行入口**：按 `--task` 经 `wbog/tasks/task_registry.py` 分派到任务 runner，顶层只暴露跨任务通用参数（QP 预设、后端、权重、底盘封顶、避障、录帧）；QP 选项除 `--base-radius` 外缺省都是 `None` 且不转发，由 `--qp-preset` 或 `WholeBodyQpConfig` 默认值决定，避免 CLI 缺省静默覆盖预设。任务专属参数写在 `--` 之后。 |
| `scripts/eval/` | `scripts/eval/assess_run.py` | **通用离线评估入口**：按 `--task` 经同一注册表分派到任务评估适配器，退出码 0／1 表通过与不通过，`--` 之后透传任务参数（如 `--geom`、`--out`）。 |
| `scripts/tools/` | `scripts/tools/export_video.py` | **视频导出入口**：`source` 可为 run 目录（自动识别 `frames/<cam>/`，多相机需 `--camera`）或纯帧目录；帧率取 `--fps` → `camera.json::encode_fps` → `video_capture.json` → 30.0；已有输出默认拒绝覆盖（`--overwrite`），打印 `path/frame_count/fps/md5/bytes/camera`。 |
| `scripts/tools/` | `scripts/tools/summarize_run.py` | **运行结果汇总**：输出 `report_summary.json` 与 Markdown 表，可串联视频导出与打包。加 `--diagnose` 复查包含成功轨迹的整批运动；`--review-video TAG=MP4` 从同起点原速视频抽帧（需要 OpenCV）。 |
| `scripts/tools/` | `scripts/tools/probe_l3_recording.py` | **L3 录制单次实跑探针**：一段录制只跑一次仿真，回答内嵌场景能否建环境、状态能否跳帧恢复、核心运动段解码与时间轴、平面／空间障碍预览，落盘一个 JSON。 |
| `scripts/tools/` | `scripts/tools/render_demo_videos.py` | **极简审阅视频导出**：从 `sim_states.npz` 管道直出清晰 MP4（默认 `base` 640×480 `stride=3`/10fps）与首/中/尾抽检拼图，自动发现 `recording`/`task`，已有 MP4 默认跳过；支持 `--episodes` 与 `+` 并排拼接（如 `base,head+right_wrist`）。 |
| `scripts/tools/` | `scripts/tools/rerender_export_dataset.py` | **标准 VLA 数据集导出与共享重渲染内核**：从 `sim_states.npz` 离线重渲染写入 `wbog.vla_hdf5.v1`（默认 160×90 三视角、`--only` 筛选、`--resume` 分视角续跑），并向 `render_demo_videos` 提供共享快径引擎。 |

### 5. 常见开发与实验改码速查表

| 实验或开发需求 | 需要打开 / 修改的文件 | 修改位置说明 |
|---|---|---|
| **调整静置容差或 R05 5+1 验收阈值** | `deprecated/legacy_close_drawer_pipeline_20261127/configs/tasks/close_drawer_r05.yaml` | 关抽屉整条纵切已归档；重跑时无需改 `.py`，直接修改归档 YAML 的 `initialization.parameters` 或 `acceptance_config`。现役任务的验收参数在 `configs/tasks/pnp_lunchbox_v1.yaml`。 |
| **固定家具、改变机器人或物体初始位姿** | `deprecated/legacy_close_drawer_pipeline_20261127/configs/tasks/close_drawer_random_placement.yaml` + `configs/sweeps/ep543_random_initial_states/*.json` | 任务 YAML 已归档，初态请求样例仍在主干；在请求 JSON 中配置平移与偏航角范围。批量体检入口 `screen_room_candidates` 已归档，需重跑时从归档目录恢复。 |
| **接入新遥操作/公开示范种子** | `configs/seeds/lunchbox_120020.yaml` | 无需改 `.py`；参照该 YAML 填写 HDF5 路径、demo 与帧区间，再跑 L3 探针探路（`python -m scripts.tools.probe_l3_recording`）。 |
| **修改 QP 目标权重、动态权重 $k$ 或约束** | `wbog/core/control/whole_body_velocity_qp.py` | 修改 `WholeBodyQpConfig` 默认权重（平铺字段）、`solve_whole_body_velocity` 中的动态松弛权重 $k$ 公式或 OSQP 矩阵组装；四项 Pink T11 策略（分层阻尼、inward 越限恢复、肘部余量、姿态回归）与 `pink_t11_inspired` 预设也在此文件，改实验用预设加开关，不改默认值。 |
| **修改双层循环追点或起点路点裁剪逻辑** | `deprecated/legacy_close_drawer_pipeline_20261127/wbog/flows/pipelines/trajectory_generation.py` | 旧实现只读参考；需要在 `transformed` 目标计算后的路点预处理、或 `solve_waypoints` 阶段的外层/内层追点循环做改动时，按新分层重建后再改，不直接修改归档文件。 |
| **新增全新操作子任务（如关冰箱门）** | 1. `configs/tasks/<新任务>.yaml`<br/>2. `wbog/tasks/<新任务>/` 平铺模块（执行角色 `orchestration.py`／`run_augmented.py`；评估直接复用 `wbog/evaluation/collision_assessment.py`）<br/>3. `wbog/tasks/task_registry.py` | 通用层（`runtime/sim/`、`core/control/`、`runtime/robots/`、`data/storage/`）无需改动；跨任务开关只需在 `SHARED_EXECUTION_OPTIONS` 声明一次。现役任务可参照 `wbog/tasks/pnp_lunchbox/`。 |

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
- 模型与相机结论、QP 映射：本地 waypoint 笔记 `03_R1Pro模型与动作映射_验证记录.md` 与 `11_台架自检归档与文档迁移.md`
