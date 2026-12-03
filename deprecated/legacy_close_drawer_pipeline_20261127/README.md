# legacy_close_drawer_pipeline_20261127：第一代 close_drawer 管道归档

2026-11-27 归档。来源：`master@1a9a7fe`（工程维护阶段 1，任务书
`tmp_handoff/工程维护_阶段1_归档旧轨道与测试瘦身交接.md`）。

## 为什么归档

第一代 close_drawer 的「`wbog/flows/` 主管道 + `scripts/` 薄壳 CLI + 其专属测试」是一套与任务绑定的
实现：管道里写死了关抽屉的七个运行名、房间级换位与位置扫描流程，`scripts/` 也按同一批命令一分为五。
它把通用层（`core` / `data` / `runtime`）与单任务实验搅在一起，任何新任务都要绕过或复制这套管道。
阶段 1 决定把它整批移出主干：主干只保留可复用的核心库、任务插件与干净入口骨架，
第一代实现留作只读参考与回退底本。

## 归档范围（保留原相对路径）

| 来源路径 | 内容 |
|---|---|
| `wbog/flows/` | 四条主管道（`trajectory_generation`、`source_replay`、`action_replay`、`room_candidate_screening`）＋配套支撑（`source_restore`、`runtime_factory`、`requests`）＋批处理状态机（`position_sweep`、`subprocess_execution`），共 12 个文件 |
| `scripts/pipeline/` | 四条主管道的 CLI 薄壳与 `_setup.py`，共 5 个文件 |
| `scripts/eval/` | 离线三道门 CLI（`validate_trajectory`、`assess_contact`、`finalize_acceptance`），共 3 个文件 |
| `scripts/tools/` | 安全启动器与子进程调度（`launch_generation`、`launch_source_replay`、`_common`），共 3 个文件 |
| `scripts/batch/` | 位置扫描 CLI（`sweep_positions`）与包文件，共 2 个文件 |
| `tests/pipeline/` | `test_pipeline_smoke`、`test_launchers`、`test_sweep_positions`，共 3 个文件 |
| `tests/unit/` | `test_random_initial_states`、`test_room_candidate_screening`、`test_room_physics_replay`、`test_room_replay_manifest`、`test_request_fields`、`test_launcher_detach`，共 6 个文件 |
| `tests/fixtures/` | `fake_worker` 与包文件，共 2 个文件 |

合计 36 个 `.py`。归档内容**不能直接运行**（外部依赖主干已改动的模块），也不进入默认测试收集。

以下文件在本轮任务中被**物理删除**而非归档，Git 历史可查：`tests/unit/test_r1pro_kinematics.py`、
`tests/unit/test_urdf_kinematics.py`（均为 0 个 `test_*` 的空壳文件）、
`tests/unit/test_behavior_scene_restore_imports.py`（其 AST 依赖门禁已并入 `tests/unit/test_repo_hygiene.py`）。
两条纯几何不变量（整组搬移保持成员相对位姿、偏航不绕世界原点旋转）已从归档的 `test_random_initial_states.py`
迁入 `tests/unit/test_augmentation_geometry.py`，没有随归档丢失。

## 恢复方式

需要整批回退时，按原相对路径取回即可：

```bash
git mv deprecated/legacy_close_drawer_pipeline_20261127/wbog/flows wbog/flows
git mv deprecated/legacy_close_drawer_pipeline_20261127/scripts/* scripts/
git mv deprecated/legacy_close_drawer_pipeline_20261127/tests/pipeline/*.py tests/pipeline/
git mv deprecated/legacy_close_drawer_pipeline_20261127/tests/fixtures tests/fixtures
```

回退后必须同时把 `tests/unit/test_repo_hygiene.py` 的 `ALLOWED_SCRIPT_DIRS` 加回 `batch`、
恢复 `"wbog.flows"` 的 import 禁令口径，并核对 `tests/unit/test_scene_snapshots.py` 已剥离的
`validate_replay_input` 用例是否需要重新引入；`wbog/flows` 一旦回流，`test_repo_hygiene.py` 的
依赖方向门禁会直接失败，这是预期的保护。

## 现行替代

- 通用层：`wbog/core/`、`wbog/data/`、`wbog/runtime/`、`wbog/evaluation/`、`wbog/tasks/`。
- 入口：`scripts/pipeline/`、`scripts/eval/`、`scripts/tools/` 三个包骨架，当前唯一在用入口是
  `scripts/tools/export_video.py`；生成与回放入口在阶段 2 按新分层重建。
- 分层与改码入口见仓库 `README.md`「代码分层与逐文件职责清单」。

## 2026-12-03 追加归档：关抽屉整条纵切

2026-11-27 那批只搬走了 `wbog/flows/` 主管道与旧 CLI，任务实现本身（`wbog/tasks/close_drawer/`）
以及它依赖的死基座仍在主干：判据（`trajectory_assessment`）仍被包注册表引用而活着，执行路径却已
没有任何生产入口。本轮把这条纵切整条搬走，让 `wbog/` 只剩真正被 `scripts/` 入口用到的模块。
来源 `master@9e35d24`，分支 `refactor/arch-deepening-20261203`。

### 为什么这一批必须一起走

- **判据活、执行路径死**：`register_task_components` / `load_task_components` 这条插件装配链
  在归档前就已零调用方（`scripts/` 两条 CLI 只登记 `pnp_lunchbox`），`close_drawer` 之所以还能被
  import，只因 `wbog/tasks/__init__.py` 里有一行 eager import。
- **零 Adapter 的假插件契约**：`TaskRuntime` / `TaskInitializer` / `TaskEvaluator` / `TaskComponents` /
  `TaskManifestView` 五个契约在归档后没有任何实现方，留着只会让人以为「加任务要写这些钩子」。
  唯一需要保留的类型（`TaskSample`、`TaskAssessment`、`MetricColumn`、`RUN_KINDS`）是纯数据载体，
  已就地并入 `wbog/core/contracts/trajectory_records.py`。
- **共享死基座**：`scene_entities` 的 8 个消费者、`trajectory_arrays` / `scene_snapshots` 的记录器、
  `seed_manifest` / `task_manifest` 的清单加载器，全部只服务这条纵切；留下任何一件都会把
  「通用记录层」这个名字占住而实际无人调用。

### 归档范围（保留原相对路径）

| 分组 | 文件 | 行数 |
|---|---|---|
| 任务实现 | `wbog/tasks/close_drawer/{__init__,initialization,scene_binding,trajectory_assessment}.py` | 1,936 |
| 场景访问与恢复 | `wbog/runtime/sim/{omnigibson_scene_access,behavior_scene_restore,initial_state_updates,physx_geometry_restart}.py` | 1,327 |
| 离线验收 | `wbog/evaluation/{run_acceptance,trajectory_integrity}.py` | 540 |
| 初态请求 | `wbog/data/config/initialization_request.py` | 215 |
| 插件契约 | `wbog/core/contracts/{task_hooks,task_configuration,scene_entities}.py` | 784 |
| 清单加载 | `wbog/data/config/{task_manifest,seed_manifest}.py` | 664 |
| 记录与载入 | `wbog/data/storage/{trajectory_arrays,scene_snapshots,source_video,behavior_r1pro_demonstrations}.py` | 652 |

源码 20 个文件、6,118 行；专属测试 11 个文件、7,411 行（`tests/pipeline/test_close_drawer_assessment`、
`test_integrity_and_acceptance`，`tests/unit/test_close_drawer_initialization`、`test_initial_state_updates`、
`test_scene_access_fake`、`test_execution_summary`、`test_task_manifest`、`test_seed_manifest`、
`test_trajectory_arrays`、`test_scene_snapshots`、`test_behavior_r1pro_demonstrations`）；
配置 7 个文件 `configs/tasks/close_drawer_{r05,random_placement,room_replay}.yaml`、
`configs/seeds/{ep543,ep577,test_alternate_scene}.yaml`、`configs/sweeps/ep543_position_sweep.json`。

**没有跟着走的两件**：`wbog/tasks/pnp_lunchbox/candidates/{screen,countertop_random}.py` 一度被
「零生产 import」误判为死代码，实际是 L2 PnP 的离线候选工具（由 `tests/unit/test_pnp_screening.py`、
`test_pnp_collision.py`、`test_countertop_random.py` 直接驱动），已原地保留。
`wbog/data/config/project_paths.py` 与 `wbog/data/media/review_camera.py` 亦保留。

### 14-run 数值 oracle

`tests/pipeline/test_close_drawer_assessment.py` 是这条纵切**唯一不可替代的资产**：它按 7 个 run ×
2 类运行（`generation` / `replay`）回放已落盘的 `summary.json`，断言抽屉关闭判据的数值（接触时长、
底盘净位移、抽屉行程、逐项阈值），并把结果与 `outputs/runs/wbog_package_refactor/baseline/offline_workspace`
的基线目录比对。它比自然语言判据更硬，所以整包搬走而不是删除。

注意两点：
- 本机基线目录不存在，因此该测试即使恢复到主干也会 skip 而不是 fail；
- 该测试自带的 `configs/tasks/close_drawer_r05.yaml` 已一并搬走，恢复时必须同时把配置搬回，
  否则 `load_task_manifest` 找不到清单。

### 恢复方式

```bash
# 源码（按原相对路径）
git mv deprecated/legacy_close_drawer_pipeline_20261127/wbog/tasks/close_drawer wbog/tasks/
git mv deprecated/legacy_close_drawer_pipeline_20261127/wbog/runtime/sim/*.py wbog/runtime/sim/   # 4 个
git mv deprecated/legacy_close_drawer_pipeline_20261127/wbog/evaluation/*.py wbog/evaluation/     # 2 个
git mv deprecated/legacy_close_drawer_pipeline_20261127/wbog/data/config/*.py wbog/data/config/   # 4 个
git mv deprecated/legacy_close_drawer_pipeline_20261127/wbog/data/storage/*.py wbog/data/storage/ # 4 个
git mv deprecated/legacy_close_drawer_pipeline_20261127/wbog/core/contracts/*.py wbog/core/contracts/  # 3 个
# 测试与配置
git mv deprecated/legacy_close_drawer_pipeline_20261127/tests/pipeline/*.py tests/pipeline/
git mv deprecated/legacy_close_drawer_pipeline_20261127/tests/unit/*.py tests/unit/
git mv deprecated/legacy_close_drawer_pipeline_20261127/configs/* configs/
```

回退后还要手工恢复三处被本批改动的活跃文件：
1. `wbog/tasks/__init__.py` 的 `from wbog.tasks.close_drawer import build_close_drawer_components`；
2. `wbog/tasks/task_registry.py` 的工厂表（`TaskBuilder`、`_TASK_BUILDERS`、`register_task_components`、
   `registered_task_types`、`load_task_components`、`_close_drawer_builder` 与那行注册调用）；
3. `tests/unit/test_contracts.py` 中被删掉的 `scene_entities` / `task_configuration` / `task_hooks`
   三个协议与类型用例（Git 里有原文），以及 `tests/unit/test_repo_hygiene.py` 的
   `test_behavior_scene_restore_uses_new_joint_module`。

`trajectory_records.py` 里的 `TaskSample` / `TaskAssessment` / `MetricColumn` / `RUN_KINDS` 是从
`task_hooks.py` 搬进来的，回退时可以删掉这四处并恢复原来的 `TYPE_CHECKING` 导入。

### 现行替代

- 任务实现只剩 `wbog/tasks/pnp_lunchbox/`；任务入口经 `wbog/tasks/task_registry.py` 的
  `register_task_cli` 适配器表登记，`scripts/pipeline/run_task.py` 与 `scripts/eval/assess_run.py`
  按 `--task <task_id>` 分派。
- 场景访问改为各任务自行落地：`wbog/runtime/sim/omnigibson_session.py` 提供会话与
  `step_environment_action`，障碍查询在 `scene_obstacles.py`，接触采样在 `contact_sampling.py`。
- 离线判定重建时不要复活 `run_acceptance`：它只读 `summary.json`，与 `trajectory_integrity`
  的两阶段校验没有调用关系，二者是一个薄壳包着两个无关函数。
