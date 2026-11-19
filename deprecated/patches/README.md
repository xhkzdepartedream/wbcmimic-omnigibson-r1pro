# 恢复补丁：从混合文件移除的退役实验分支

本目录保存一份自足的恢复补丁，用来把「房间级柜体搬运」实验在混合文件里被删除的分支原样取回，
不必依赖父提交 `1b96c8e` 仍然可访问、也不必手工比对历史差异。

| 项 | 值 |
|---|---|
| 补丁文件 | `restore_removed_experimental_branches.patch` |
| SHA-256 | `3a1d9f33a7ae1cfa20fd629188cea3e32188c585aceb3d183ecef1c3f6daef1a` |
| 大小 | 97622 字节 / 2010 行 |
| 生成命令 | `git diff 0e63b3a 1b96c8e -- <12 个文件>`（方向：从清理后的主干回到含实验分支的状态） |
| 适用基线提交 | `0e63b3a`（清理提交），以及其后的补充提交——两者都没有修改这 12 个文件 |
| 目标内容提交 | `1b96c8e`（清理提交的父提交，实验分支仍在主干时的状态） |
| 覆盖范围 | 12 个文件，`+1596 / −23` 行 |
| 与 HEAD 的兼容性 | `git apply --check` 通过（2026-11-19 在 `0e63b3a` 上实测） |

## 补丁包含什么

被删除的实验分支，按文件：

| 文件 | 恢复内容 |
|---|---|
| `wbog/tasks/close_drawer/initialization.py` | 三个房间策略（`random_room_task_poses`／`ranked_room_task_poses`／`constrained_room_task_poses`）与它们的计划方法、`prepare_layout_context`、`placement_groups_from_baseline`、布局上下文缓存、房间与候选参数键、`_layout_z_range`／`_layout_footprint_rects` |
| `wbog/contracts/task_hooks.py` | 三个策略注册项；`InitializationBaseline.sampling_domains` 与 `layout_context` 字段 |
| `wbog/contracts/scene_entities.py` | `FloorPlacementCandidates`、`RoomLayoutContext` 类型；`SceneAccess.read_floor_placement_candidates` 协议方法 |
| `wbog/config/initialization_request.py` | 房间策略标识、`ROOM_OVERRIDE_KEYS`／`ROOM_CONFIG_ONLY_KEYS` 校验与 `_non_negative_scalar` |
| `wbog/sim/omnigibson_scene_access.py` | `read_entity_collision_aabbs`、`read_floor_placement_candidates`、`prepare_room_layout_context`、`_room_object_names`、`_entity_layout_footprints`、`_map_grid`／`_resize_nearest`／`_map_pixels_to_world` |
| `wbog/pipelines/room_candidate_screening.py` | 布局准备段（布局状态恢复、刷新步、`layout_context.json` 落盘）、几何预筛注入与判定分支、`geometry_rejected`／`layout_prepared` 汇总字段 |
| `wbog/pipelines/trajectory_generation.py` | 生成期几何快照导出分支 |
| `wbog/pipelines/requests.py` | `GenerationRequest.geometry_snapshot_out`／`geometry_exclude_paths` 字段 |
| `scripts/pipeline/generate_trajectory.py` | `--geometry-snapshot-out`、`--geometry-exclude-paths` 两个开关 |
| `tests/unit/test_random_initial_states.py` | 三个房间测试类与其独占的地图替身方法（同一份内容也另存为 `deprecated/tests/unit/room_sampling_tests_extracted.py`） |
| `tests/unit/test_initial_state_updates.py` | 测试请求里的策略标签恢复成 `random_room_task_poses` |
| `tests/unit/test_room_candidate_screening.py` | 请求模式用例恢复成房间策略字符串 |

补丁里另有 23 行删除，是清理时对同一批文件做过的措辞与标签微调（例如模块 docstring 里“已退役”的说明、
测试请求的策略标签）。应用补丁等于把这些文件整体回到 `1b96c8e` 的状态，这是有意的：恢复时必须整段一致，
不能只挑分支、留下自相矛盾的 docstring。

## 应用顺序

1. 先把 `deprecated/` 下被整份归档的模块／配置／测试按 `../README.md` 的清单 `git mv` 回原相对路径。
   补丁只处理混合文件，不包含这些整份归档的文件。
2. 再应用本补丁（在仓库根执行）：

   ```bash
   git apply --check deprecated/patches/restore_removed_experimental_branches.patch
   git apply deprecated/patches/restore_removed_experimental_branches.patch
   ```

3. 若这些文件在此后又被改过，`git apply` 会失败。改用 `git apply --3way` 让 Git 按三方合并尝试，
   或 `git show 1b96c8e -- <文件>` 逐段对照手工合入。
4. 恢复后必须重跑全量测试（`python -m unittest discover -s tests`）：房间测试会重新进入收集，
   房间策略也会重新注册为可选策略。

## 与归档整份文件的区别

- 整份归档（`deprecated/wbog/...`、`deprecated/scripts/...`、`deprecated/tests/...`、`deprecated/configs/...`）：
  文件内容 100% 未改，恢复只需 `git mv` 回原位。
- 本补丁：文件本身留在主干（含其它有效策略），只把其中被删的**分支**补回来。
