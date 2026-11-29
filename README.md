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
│   ├── pipeline/                run_task.py：按任务注册表分派执行（通用参数 + `--` 透传）
│   ├── eval/                    assess_run.py：按任务注册表分派离线评估
│   └── tools/                   export_video.py：任务无关满帧 MP4 导出与 md5 摘要
│      （scripts/ 只放任务无关入口，不出现单任务实体名或专属参数；
│        单任务实现放 wbog/tasks/<任务名>/，入口在此薄壳分派）
├── deprecated/                  历史归档：房间级实验、早期 A/B/C 组台架自检，以及第一代
│                                close_drawer 管道（legacy_close_drawer_pipeline_20261127/）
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

启动器把配置、stdout、launcher 日志、PID 和 `exit_code` 写在 `outputs/runs/<name>/`，并用 `run_reservation.json`
里的令牌原子预留运行目录；同名运行的再次调用会被拒绝，已有目录既不复用也不覆写。
`COMPLETED`／退出码 0 表示动作执行完成，质量判定另做（归档入口同样遵守这一分工）。

生成与回放始终保存已执行的动作、实际状态和接触记录；求解失败／超时也保留已生成的部分，但不做协同检测。
离线接触判定读取保存的轨迹与任务谓词，另写 `contact_assessment.json`；
检测失败不删轨迹，也不改原摘要、原判定与退出码。手臂变化量作为诊断数据，不设最低运动量。

离线报告按 R05「机构轨迹跟随」检查关抽屉行为；判据与阈值来自任务清单的 `acceptance_config`，
检查语义见本地 `raw_materials/`，不在此重复。

## 位置扫描

`configs/sweeps/ep543_position_sweep.json` 列 8 个候选，逐点走
生成 → 离线检查 → 独立回放 → 综合验收，状态机在 `wbog/flows/batch/position_sweep.py`。
该状态机与驱动它的 `scripts.batch.sweep_positions` 已于 2026-11-27 归档到
[`deprecated/legacy_close_drawer_pipeline_20261127/`](deprecated/legacy_close_drawer_pipeline_20261127/README.md)，
本轮不重跑；历史口径（初态被拒的点不计入生成成功率分母、`--rebuild` 只读已有产物重建汇总）见归档 README。

## 已通过成果

[演示索引](outputs/retained/README.md)列出房间级米级换位和厘米级平移的代表轨迹及独立回放。
源回放仍按种子存放，检查证据在 `outputs/retained/checks/`。具体实验与判定口径见本地 waypoint。

## 数据

`data/behavior/` 是下载的公开示范（LeRobot v3.0，30 Hz，action 23 维、state 61 维），
不复制、不重建：`ep543/`（关抽屉源种子）、`ep577/`（实例 241，含 depth）、
`meta/meta/episodes/`（100 个 episodes 分片）。
`wbog/data/config/seed_manifest.py` 按 episode 选择 parquet、实例和环境配置；
旧文件名 `hf_ep543`／`hf_ep577`／`hf_meta` 已删除，路径常量在 `wbog/data/config/project_paths.py`。

场景快照 `sim_states.npz` 支持等长二维 `states` 与变长扁平数组加 `state_offsets` 两种格式，
统一用 `wbog.data.storage.scene_snapshots.read_scene_snapshot()` 取帧、`count_scene_snapshots()` 计帧；NPZ 字段数不代表帧数。

## 代码分层与逐文件职责清单

依赖方向单向：`core → data → runtime → evaluation / tasks / scripts`；`evaluation/` 与 `tasks/` 只消费 `core/`、`data/`、`runtime/`，`scripts/` 是入口薄壳，不承载业务逻辑。
`wbog/flows/`（第一代主管道与批处理状态机）已于 2026-11-27 归档，活跃代码不得再 import 它，该约束由 `tests/unit/test_repo_hygiene.py` 守卫。
任务级实验实现放在 `wbog/tasks/<任务名>/`，通用化后升入 `wbog/runtime/` 或 `wbog/evaluation/`，再由 `scripts/` 薄壳调用。

任务与初态初始化由配置驱动：任务清单绑定资产角色与帧（`configs/tasks/`），
初态策略族为 `identity`、`explicit_object_translation`、`explicit_task_poses`、`random_task_poses`；
未实现的策略在改动场景之前抛 `UnsupportedInitializationStrategy`，不静默回退。
房间级米级搬运（`random_room_task_poses`、`ranked_room_task_poses`、`constrained_room_task_poses`）
已退役，实现归档在 [`deprecated/`](deprecated/README.md)，不再注册为可选策略。

### 1. 配置解析与数据存储（`wbog/data/config/`、`wbog/data/storage/`）

| 所属子文件夹 | 脚本路径 | 职责与用途 | 日常是否需修改 |
|---|---|---|---|
| `wbog/data/config/` | `wbog/data/config/project_paths.py` | 集中定义工程根目录、`data/`、`configs/`、`outputs/` 等路径常量与运行目录构造。 | 不用改 |
| `wbog/data/config/` | `wbog/data/config/seed_manifest.py` | 读取 `configs/seeds/*.yaml`，解析 TRO 场景状态文件路径，并装配 OmniGibson 环境启动字典（含 250 kg 配重、头相机孔径 40.0）。 | 不用改（平时只改 yaml） |
| `wbog/data/config/` | `wbog/data/config/task_manifest.py` | 读取 `configs/tasks/*.yaml`，校验 `roles`、`frames`、`initialization`、`acceptance_config` 等必填块结构。 | 不用改（平时只改 yaml） |
| `wbog/data/config/` | `wbog/data/config/initialization_request.py` | 解析命令行传入的 `--translation` 或 `--initialization-request xxx.json`，打包成统一的 `InitializationRequest`。 | 不用改 |
| `wbog/data/storage/` | `wbog/data/storage/behavior_r1pro_demonstrations.py` | 读取官方 `.parquet` 表格，抽出 `(N, 23)` 源动作与 `(N, 61)` 源状态，校验帧连续性与 `1/30 s` 采样间隔。 | 接入新遥操作格式时才看 |
| `wbog/data/storage/` | `wbog/data/storage/behavior_hdf5_demonstrations.py` | 读取 BEHAVIOR HDF5 episode 的帧区间：23 维源动作与起始序列化状态（自带 config / scene_file）。 | 接入新 HDF5 数据源时才看 |
| `wbog/data/storage/` | `wbog/data/storage/scene_snapshots.py` | 读写 `sim_states.npz` 里的 3D 场景物理快照（兼容固定长度二维 `states` 与变长扁平数组 + `state_offsets`）。 | 不用改 |
| `wbog/data/storage/` | `wbog/data/storage/trajectory_arrays.py` | 轨迹记录器：在仿真每走一步时追加动作（$N$ 步）与状态（$N+1$ 帧），落盘为 `trajectory.npz`。 | 不用改 |
| `wbog/data/storage/` | `wbog/data/storage/json_files.py` | 把含 NumPy 数值的字典安全序列化写入 `.json` 报告文件。 | 不用改 |
| `wbog/data/storage/` | `wbog/data/storage/source_video.py` | 按 episode 起始时间戳从官方源示范 MP4 视频解码首帧 RGB 图像，供首帧恢复对照使用。 | 不用改 |

### 2. 抽象契约、3D 仿真引擎适配与任务插件（`wbog/core/contracts/`、`wbog/runtime/sim/`、`wbog/tasks/`）

| 所属子文件夹 | 脚本路径 | 职责与用途 | 日常是否需修改 |
|---|---|---|---|
| `wbog/core/contracts/` | `wbog/core/contracts/scene_entities.py` | 定义 `SceneAccess` 场景访问接口（读位姿、写位姿、读关节、查接触/重叠、判谓词）及资产绑定数据结构。 | 除非给场景接口加新能力，否则不改 |
| `wbog/core/contracts/` | `wbog/core/contracts/task_configuration.py` | 定义任务清单 YAML 读入内存后的标准只读视图（`TaskManifestView`）。 | 不用改 |
| `wbog/core/contracts/` | `wbog/core/contracts/task_hooks.py` | 定义任务插件必须提供的 4 个标准组件接口（`TaskRuntime`、`TaskInitializer`、`TaskEvaluator`、`TaskArtifactLayout`）。 | 不用改 |
| `wbog/core/contracts/` | `wbog/core/contracts/trajectory_records.py` | 定义机器人单帧状态 `RobotState`（底盘 `4×4`、受控关节 18 维、双手末端 `4×4`）和轨迹数组契约。 | 不用改 |
| `wbog/runtime/sim/` | `wbog/runtime/sim/omnigibson_session.py` | 管理 OmniGibson `Environment` 的创建、单步推进（`step`）、快照导入/导出（`save_state`/`load_state`）与关闭。 | 不用改 |
| `wbog/runtime/sim/` | `wbog/runtime/sim/omnigibson_scene_access.py` | `SceneAccess` 接口的 OmniGibson 后端实现：将通用场景查询与位姿写入翻译为 OmniGibson / PhysX 底层调用。 | 不用改 |
| `wbog/runtime/sim/` | `wbog/runtime/sim/behavior_scene_restore.py` | “三合一拼装第 0 帧”：在实例 0 场景模板上恢复指定实例的 `tro_state` 与首帧机器人关节角。 | 不用改 |
| `wbog/runtime/sim/` | `wbog/runtime/sim/initial_state_updates.py` | 初态更新与体检总调度：按固定顺序执行“写位姿 → 清零残留速度 → 静置前查外部穿模 → 锁死空转 6 步 → 静置后体检”。 | 不用改 |
| `wbog/runtime/sim/` | `wbog/runtime/sim/physx_geometry_restart.py` | 大位移搬移物体或机器人后，暂停并重播 PhysX 物理视图以强制刷新碰撞几何缓存。 | 不用改 |
| `wbog/runtime/sim/` | `wbog/runtime/sim/r1pro_robot_runtime.py` | R1Pro 机器人运行时：从仿真读取真实关节角与底盘位姿，并将 23 维动作送入控制器。 | 不用改 |
| `wbog/tasks/` | `wbog/tasks/task_registry.py` | 任务显式注册表：按 YAML 中的 `task_type`（如 `close_drawer_contact_following`）查表装配对应的任务组件。 | **新增子任务时登记 1 行** |
| `wbog/tasks/` | `wbog/tasks/close_drawer/scene_binding.py` | 关抽屉插件第 1 块：按角色绑定柜体与左抽屉，每步采集抽屉开度 `cabinet_q`、位姿、谓词与手部接触事件，并编码输出字典。 | **新增子任务时仿照编写** |
| `wbog/tasks/` | `wbog/tasks/close_drawer/initialization.py` | 关抽屉插件第 2 块：采集挪动前基线、生成“单移柜体”或“柜体+柜内成员+机器人整组搬移”计划、执行撞墙与 2 mm 静置体检。 | **调整初态采样与体检逻辑时修改** |
| `wbog/tasks/` | `wbog/tasks/close_drawer/trajectory_assessment.py` | 关抽屉插件第 3 块：纯 CPU 离线裁判，按 R05 的“5 项过程指标 + 1 项终点指标”搜索连续接触合格窗口。 | **修改任务业务合格判据时修改** |
| `wbog/tasks/` | `wbog/tasks/pnp_lunchbox/` | PnP 初始位姿增广任务包（实验实现，已登记执行／评估适配器，`TaskHooks` 角色清单仍未接）：环境与相机、源路径解码、`D(k)` 剖面、候选初态检查、QP 执行、几何筛查。可直接跑 `python -m wbog.tasks.pnp_lunchbox.execution.run_augmented`，也可经通用入口 `python -m scripts.pipeline.run_task --task pnp_lunchbox`／`python -m scripts.eval.assess_run --task pnp_lunchbox`；说明见包内 `README.md`。 | **只在改 PnP 实验时修改** |

### 3. 数学控制内核与媒体导出（`wbog/core/geometry/`、`wbog/core/control/`、`wbog/runtime/robots/`、`wbog/data/media/`）

| 所属子文件夹 | 脚本路径 | 职责与用途 | 日常是否需修改 |
|---|---|---|---|
| `wbog/core/geometry/` | `wbog/core/geometry/end_effector_targets.py` | 物体相对末端目标变换：执行 $T_{\text{new}} = O_{\text{new}} O_{\text{src}}^{-1} T_{\text{src}}$，将源世界系双手目标搬移到新锚点。 | 不用改 |
| `wbog/core/geometry/` | `wbog/core/geometry/rigid_transforms.py` | 刚体位姿与四元数（`xyzw`/`wxyz`）基础数学、求逆与姿态角差计算。 | 不用改 |
| `wbog/core/geometry/` | `wbog/core/geometry/entity_group_transforms.py` | 整组搬移几何计算：当容器平移旋转时，用同一刚体增量同步计算容器内成员的新世界位姿。 | 不用改 |
| `wbog/runtime/robots/` | `wbog/runtime/robots/urdf_kinematics.py` | 通用 URDF 关节解析与串联运动学正运动学链。 | 不用改 |
| `wbog/runtime/robots/` | `wbog/runtime/robots/r1pro_kinematics.py` | R1Pro 21 维受控轴（底盘 3 + 躯干 4 + 双臂 14）的世界系正运动学与 `6×21` 几何雅可比（含 `r1pro.usda` 腕部到夹爪中心固定偏移）。 | 不用改 |
| `wbog/runtime/robots/` | `wbog/runtime/robots/r1pro_state.py` | 将机器人运行时读数整理为契约中的 `RobotState`，并提取左右夹爪开合指令。 | 不用改 |
| `wbog/runtime/robots/` | `wbog/runtime/robots/r1pro_action_mapping.py` | 21 维全身速度 → 23 维环境动作映射：底盘按 `±[0.75, 0.75, 1.0]` 归一化，上身 18 关节基于当前实测关节角做单步积分 $q + \dot{q}\Delta t$，拼入 2 维夹爪。 | 不用改 |
| `wbog/core/control/` | `wbog/core/control/whole_body_velocity_qp.py` | 33 变量速度级全身 QP 求解器：按当前位置误差计算动态松弛权重 $k = \min(1/\max(e_t, 0.001)^4, \text{cap})$，组装 $P, q, A, l, u$ 并调用 OSQP。 | **调整 QP 目标权重、动态 $k$ 公式或约束时修改** |
| 归档 | `deprecated/legacy_close_drawer_pipeline_20261127/wbog/flows/pipelines/` | 第一代四条主管道（WBC 增广生成、源示范回放、新进程独立回放、单会话初态批筛）及其配套支撑，2026-11-27 整体移出主干，只读参考，不参与运行与默认测试。 | 不修改；重建时迁回新分层 |
| `wbog/data/media/` | `wbog/data/media/review_camera.py`<br/>`wbog/data/media/rgb_video_export.py` | 计算外部审阅相机朝向四元数、保存单帧 PNG 并构造 FFmpeg 命令合成 30 fps 的 `contact_rollout.mp4`；`build_rgb_video_export_command` 可显式传 `input_pattern`，缺省按首帧位数推导 `%05d`／`%08d`。 | 不用改 |

### 4. 离线评估与 CLI 入口（`wbog/evaluation/`、`scripts/`）

| 所属子文件夹 | 脚本路径 | 职责与用途 |
|---|---|---|
| `wbog/evaluation/` | `wbog/evaluation/trajectory_integrity.py` | **离线第一道门（结构与映射安检）**：校验 $N$ 个动作配 $N+1$ 个状态、无非有限值，并验算 21→23 维动作单步积分无偏差。 |
| `wbog/evaluation/` | `wbog/evaluation/run_acceptance.py` | **离线第三道门（生成+回放综合验收）**：汇总生成完成态、第一道门结构检查、第二道门 R05 接触打分及独立回放末帧跟踪误差，写出 `acceptance.json`。 |
| 归档 | `deprecated/legacy_close_drawer_pipeline_20261127/wbog/flows/batch/`<br/>`deprecated/legacy_close_drawer_pipeline_20261127/scripts/` | 第一代位置扫描状态机与全部旧 CLI（启动器、四条主管道薄壳、离线三道门、扫描入口）。2026-11-27 移出主干；`scripts/` 主干只留 `pipeline/`、`eval/`、`tools/` 三个包与阶段 2 重建的三个薄入口。 |
| `scripts/pipeline/` | `scripts/pipeline/run_task.py` | **通用执行入口**：按 `--task` 经 `wbog/tasks/task_registry.py` 分派到任务 runner，顶层只暴露跨任务通用参数（QP 预设、后端、权重、底盘封顶、避障、录帧）；QP 选项除 `--base-radius` 外缺省都是 `None` 且不转发，由 `--qp-preset` 或 `WholeBodyQpConfig` 默认值决定，避免 CLI 缺省静默覆盖预设。任务专属参数写在 `--` 之后。 |
| `scripts/eval/` | `scripts/eval/assess_run.py` | **通用离线评估入口**：按 `--task` 经同一注册表分派到任务评估适配器，退出码 0／1 表通过与不通过，`--` 之后透传任务参数（如 `--geom`、`--out`）。 |
| `scripts/tools/` | `scripts/tools/export_video.py` | **视频导出入口**：`source` 可为 run 目录（自动识别 `frames/<cam>/`，多相机需 `--camera`）或纯帧目录；帧率取 `--fps` → `camera.json::encode_fps` → `video_capture.json` → 30.0；已有输出默认拒绝覆盖（`--overwrite`），打印 `path/frame_count/fps/md5/bytes/camera`。 |

### 5. 常见开发与实验改码速查表

| 实验或开发需求 | 需要打开 / 修改的文件 | 修改位置说明 |
|---|---|---|
| **调整静置容差或 R05 5+1 验收阈值** | `configs/tasks/close_drawer_r05.yaml`（或 `close_drawer_random_placement.yaml`） | 无需改 `.py`；直接修改 YAML 中的 `initialization.parameters` 或 `acceptance_config`。 |
| **固定家具、改变机器人或物体初始位姿** | `configs/tasks/close_drawer_random_placement.yaml` + `configs/sweeps/ep543_random_initial_states/*.json` | 无需改 `.py`；在请求 JSON 中配置 `explicit_task_poses` 或 `random_task_poses` 的平移与偏航角范围。批量体检入口 `screen_room_candidates` 已归档，需重跑时从归档目录恢复。 |
| **接入新遥操作/公开示范种子** | `configs/seeds/<新种子>.yaml` | 无需改 `.py`；参照 `ep543.yaml` 填写 `.parquet`、`instance_id` 与起止帧，再跑源回放导出场景快照（归档入口 `scripts.tools.launch_source_replay`）。 |
| **修改 QP 目标权重、动态权重 $k$ 或约束** | `wbog/core/control/whole_body_velocity_qp.py` | 修改 `WholeBodyQpConfig` 默认权重（平铺字段）、`solve_whole_body_velocity` 中的动态松弛权重 $k$ 公式或 OSQP 矩阵组装；四项 Pink T11 策略（分层阻尼、inward 越限恢复、肘部余量、姿态回归）与 `pink_t11_inspired` 预设也在此文件，改实验用预设加开关，不改默认值。 |
| **修改双层循环追点或起点路点裁剪逻辑** | `deprecated/legacy_close_drawer_pipeline_20261127/wbog/flows/pipelines/trajectory_generation.py` | 旧实现只读参考；需要在 `transformed` 目标计算后的路点预处理、或 `solve_waypoints` 阶段的外层/内层追点循环做改动时，按新分层重建后再改，不直接修改归档文件。 |
| **新增全新操作子任务（如关冰箱门）** | 1. `configs/tasks/<新任务>.yaml`<br/>2. `wbog/tasks/<新任务>/` 四段骨架<br/>3. `wbog/tasks/task_registry.py` | 通用层（`runtime/sim/`、`core/control/`、`runtime/robots/`、`data/storage/`）无需改动，仅编写任务插件并在 `task_registry.py` 登记一行；现有插件可参照 `wbog/tasks/close_drawer/`。 |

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
