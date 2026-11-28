# deprecated：已退役的房间级柜体搬运实验

本目录归档 2026-11-19 决定停止的「房间级柜体随机搬运」及其辅助实验实现。归档理由：该方向把柜体与
机器人一起搬到房间任意空闲地面做米级换位，实测未达到预期合法率，且残留拒绝集中在仿真自身对柜内
物体的重定位，继续调参与扩样没有收益。用户决定暂停该实验，只保留工程收尾。

归档是**历史快照**：目录内容不再注册为生产策略、不进入默认测试收集、正式代码也不反向导入。
其中多数模块相互引用，**不能直接运行**；需要恢复时按下方「恢复方式」整批复原。

2026-11-27 工程维护阶段 1 在本目录下新增
[`legacy_close_drawer_pipeline_20261127/`](legacy_close_drawer_pipeline_20261127/README.md)：
第一代 close_drawer 管道（`wbog/flows/` ＋ 旧 `scripts/` ＋ 其专属测试，共 36 个文件），
与本文件描述的房间级实验不是同一批，归档理由与恢复方式见该子目录 README。

本目录除房间级实验外，还收了两类东西：其一是「从混合文件里删掉的分支」的恢复补丁（见
[`patches/`](patches/README.md)），其二是清理 `wbog/` 根目录时移除的散落历史模块（见下一节）。
后者不是房间实验的一部分，而是与现行实现重复或早已断链的死代码。

第二批归档是 2026-11-21 移入的「早期 A/B/C 组空场景台架自检」生态（`scripts/checks/`、
`wbog/official_sim.py`、`wbog/sim/r1pro_check_runtime.py`、`wbog/sim/r1pro_check_environments.py`
与 `configs/checks/robot_model_check.json`）。它只验证机器人自身模型与控制器，不参与主线增广；
其结论已固化进 `wbog/robots/`、`wbog/control/` 与 `tests/unit/`，归档后不可直接运行。
恢复时按下方「恢复方式」整批取回原相对路径。

## 归档清单（保留原相对目录）

| 归档路径 | 原路径 | 作用 |
|---|---|---|
| `wbog/geometry/room_layout_sampling.py` | 同 | 二维支撑点、角色足迹矩形集合与障碍排斥采样 |
| `wbog/geometry/floor_candidate_sampling.py` | 同 | 房间地面候选点上的随机地点／整圈偏航采样 |
| `wbog/geometry/candidate_ranking.py` | 同 | 固定候选的重叠打分与排序 |
| `wbog/geometry/placement_scoring.py` | 同 | AABB 重叠打分的基础几何 |
| `wbog/contracts/scene_collision_geometry.py` | 同 | 场景碰撞几何契约 |
| `wbog/contracts/scene_geometry.py` | 同 | 布局几何快照契约 |
| `wbog/sim/scene_collision_geometry.py` | 同 | 从场景读取碰撞几何 |
| `wbog/sim/scene_collision_geometry_adapter.py` | 同 | 碰撞几何读取适配器 |
| `wbog/sim/geometry_snapshot_export.py` | 同 | 导出几何快照，供排序 CLI 消费 |
| `wbog/tasks/close_drawer/placement_groups.py` | 同 | 从初态基线构造整组几何 |
| `scripts/tools/rank_room_candidates.py` | 同 | 候选排序 CLI |
| `scripts/tools/run_room_comparison.py` | 同 | 排序候选与实际初态检查的等预算对照 |
| `scripts/tools/summarize_room_comparison.py` | 同 | 对照汇总 |
| `scripts/tools/render_layout_plot.py` | 同 | 二维布局俯视图 |
| `configs/tasks/close_drawer_room_placement.yaml` | 同 | 房间级随机地点清单（`random_room_task_poses`） |
| `configs/tasks/close_drawer_room_constrained.yaml` | 同 | 二维约束采样清单（`constrained_room_task_poses`） |
| `configs/sweeps/ep543_room_initial_states/` | 同 | 房间级种子请求样本（含 `room_seed_*.json`） |
| `tests/unit/test_room_layout_sampling.py` | 同 | 二维采样单元测试 |
| `tests/unit/test_room_layout_context.py` | 同 | 布局上下文构造测试 |
| `tests/unit/test_room_placement_scoring.py` | 同 | 排序打分测试 |
| `tests/unit/test_room_comparison_tools.py` | 同 | 对照工具测试 |
| `tests/unit/test_geometry_snapshot_export.py` | 同 | 几何快照导出测试 |
| `tests/unit/test_ranked_room_initialization.py` | 同 | 固定候选初态策略测试 |
| `tests/unit/room_sampling_tests_extracted.py` | 摘自 `tests/unit/test_random_initial_states.py` | 房间采样／地图适配／房间初始化器三组测试的摘录 |
| `wbog/augmentation.py` | 同 | 旧顶层增广实现，已被 `wbog/augmentation/` 包取代且被同名包遮蔽 |
| `wbog/behavior_sim.py` | 同 | 旧 A 组仿真适配，依赖已删除的 `wbog.seed_scene`，无消费者 |
| `wbog/initial_geometry.py` | 同 | 旧柜体搬移几何，依赖已删除的 `wbog.seed_scene`，无消费者 |
| `wbog/project_paths.py` | 同 | 旧路径常量，已被 `wbog/config/project_paths.py` 取代，无消费者 |
| `wbog/scene_restore.py` | 同 | 旧源帧解码，已被 `wbog/sim/behavior_scene_restore.py` 取代，无消费者 |
| `wbog/simulation_base.py` | 同 | 旧 R1Pro 仿真基类，`wbog/official_sim.py` 已改用 `wbog.sim.r1pro_check_runtime`，无消费者 |
| `scripts/checks/verify_robot_model.py` | 同 | A1–A5 模型与动作映射台架自检入口（启动仿真） |
| `scripts/checks/verify_wholebody_control.py` | 同 | B/C 组空地追点与官方控制器跟踪自检入口（启动仿真） |
| `scripts/checks/__init__.py` | 同 | 自检入口包说明，阈值来自 `configs/checks/robot_model_check.json` |
| `wbog/official_sim.py` | 同 | 官方 `eval/r1pro.yaml` 台架适配器 `OfficialSim`，继承 `CheckSim` |
| `wbog/sim/r1pro_check_runtime.py` | 同 | `CheckSim`：自检脚本共用的轻量仿真句柄 |
| `wbog/sim/r1pro_check_environments.py` | 同 | A 组/官方两套控制器契约，生产 0 调用 |
| `configs/checks/robot_model_check.json` | 同 | A5 自检阈值配置 |
| `tests/unit/test_r1pro_check_environments.py` | 同 | 上面两套控制器契约的自检单测 |

摘录文件与其它归档一样不可直接运行：它依赖被归档的采样模块和有效测试文件里的替身定义。

## 顺带归档的散落历史模块（`wbog/` 根目录整理）

用户要求把 `wbog/` 下散落的文件整理到合适位置。先按「是否有活消费者」逐个核对，再决定去留：

| 模块 | 判定依据 | 处置 |
|---|---|---|
| `wbog/augmentation.py` | 同名包 `wbog/augmentation/` 已存在并优先被导入，本文件被遮蔽；包内 `__init__` 明确写着不 import 旧文件 | 归档 |
| `wbog/behavior_sim.py` | 无任何消费者；自身 `from .seed_scene import ...` 指向已删除模块，导入即失败 | 归档 |
| `wbog/initial_geometry.py` | 无任何消费者；同样依赖已删除的 `wbog.seed_scene` | 归档 |
| `wbog/project_paths.py` | 无任何消费者；现行路径常量在 `wbog/config/project_paths.py`，全仓只引用后者 | 归档 |
| `wbog/scene_restore.py` | 无任何消费者；源帧恢复现由 `wbog/sim/behavior_scene_restore.py` 承担 | 归档 |
| `wbog/simulation_base.py` | 无任何消费者；`wbog/official_sim.py` 已改为继承 `wbog.sim.r1pro_check_runtime.CheckSim` | 归档 |

2026-11-21 清理后 `wbog/` 根目录只剩 `wbog/__init__.py`：下方四个旧入口已于上一轮
作为零调用转发壳删除，历史证据脚本 `outputs/retained/checks/wholebody_control/run_bc_source.py`
按旧路径导入它们，但该文件是 gitignore 的冻结副本，不参与运行与测试。

## 归档后仍然有效的替代清单

`configs/tasks/close_drawer_room_replay.yaml`（**不在** deprecated 内）是为保留房间级历史轨迹准备的可维护清单：
`task_id` 与 `artifact_layout_id` 和退役清单一致，回放身份校验才能通过；初始化策略换成仍受支持的
`explicit_task_poses`（零偏移），回放不执行初始化，因此不需要归档初始化器。用它回放的房间级历史运行：

```bash
P=/home/binjie/anaconda3/envs/behavior/bin/python
$P -m scripts.tools.launch_generation --name <新目录> --replay-input outputs/retained/ep543/room_seed61027/generation \
   --task-config configs/tasks/close_drawer_room_replay.yaml --frame-stride 1
```

`close_drawer_room_constrained` 时代的运行只存在于 `outputs/runs/`，保留目录里没有对应成果；
如需回放，按同样方式复制该清单并把 `task_id` 改成 `close_drawer_room_constrained`。

## 已从正式代码移除的分支

这些实现在有效文件里是**分支**，已从主干删除。恢复它们不需要父提交：完整补丁见
[`patches/`](patches/README.md)（`restore_removed_experimental_branches.patch`，基线 `0e63b3a`、
目标内容 `1b96c8e`，`git apply --check` 已验证通过）。下列清单只是索引：

- `wbog/tasks/close_drawer/initialization.py`：`random_room_task_poses`、`ranked_room_task_poses`、
  `constrained_room_task_poses` 三个策略，布局上下文缓存与 `prepare_layout_context`，
  `placement_groups_from_baseline`，房间／候选参数键与两个布局足迹解析辅助函数。
- `wbog/contracts/task_hooks.py`：三个房间策略的注册项，`InitializationBaseline.sampling_domains`
  与 `layout_context` 字段。
- `wbog/contracts/scene_entities.py`：`FloorPlacementCandidates`、`RoomLayoutContext` 两个契约类型，
  以及 `SceneAccess.read_floor_placement_candidates` 协议方法。
- `wbog/config/initialization_request.py`：房间策略标识、房间参数键校验与请求覆盖规则。
- `wbog/sim/omnigibson_scene_access.py`：`read_entity_collision_aabbs`、
  `read_floor_placement_candidates`、`prepare_room_layout_context`、`_room_object_names`、
  `_entity_layout_footprints` 与地图换算辅助方法。
- `wbog/pipelines/room_candidate_screening.py`：布局准备段（含布局状态恢复与刷新步）与几何预筛注入、
  判定分支；通用批筛生命周期保留。
- `wbog/pipelines/trajectory_generation.py` 与 `wbog/pipelines/requests.py`：生成期的几何快照导出。
- `scripts/pipeline/generate_trajectory.py`：`--geometry-snapshot-out`、`--geometry-exclude-paths`。
- `tests/unit/test_random_initial_states.py`：房间采样／地图适配／房间初始化器三组测试与其独占替身。

## 曾有的结果（历史证据，不作为整理后实测）

- 单会话场景复用已通过：3 候选与 32 候选都只创建 1 次会话、1 次完整源恢复，判定与历史 32 份报告一致。
- 房间级随机地点（`random_room_task_poses`）在 ep543 上通过 1/32 候选；首批通过种子 `61027` 完成了
  生成、独立回放与 R05 验收，属于停止该方向之前已取得的成果。
- 二维约束采样（`constrained_room_task_poses`）修复表示与过滤缺陷后，残留拒绝 100% 来自
  `cauldron_92` 与三支 `pillar_candle_*` 被仿真随柜体一起重定位，属分组／关系语义问题，不是采样覆盖问题。

保留在 `outputs/retained/` 的房间级轨迹与筛查证据是历史产物，仍然可以读取、离线判定与独立回放；
它们**不能**用当前主干重新生成，因为对应策略已退役。

## 恢复方式

分两步，先整文件、后分支补丁：

1. 按上表把整份归档的文件移回原相对路径（`git mv`）。这些文件内容 100% 未改，不需要改动。
2. 应用分支补丁，把混合文件里的实验分支补回来：

   ```bash
   git apply --check deprecated/patches/restore_removed_experimental_branches.patch
   git apply deprecated/patches/restore_removed_experimental_branches.patch
   ```

   补丁的基线、目标、覆盖范围、应用顺序与冲突处理见 [`patches/README.md`](patches/README.md)。
3. 恢复后必须重跑 `python -m unittest discover -s tests`；归档测试需要被移回 `tests/unit/` 才会进入收集，
   房间策略也会重新注册为可选策略。

恢复边界：本次整理提交只做代码归档与依赖整理，没有改动 `outputs/` 下任何数据、轨迹或运行产物。
