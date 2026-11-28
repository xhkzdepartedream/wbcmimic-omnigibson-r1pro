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
