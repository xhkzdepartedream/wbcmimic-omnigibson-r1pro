# PnP 初始位姿增广（BEHAVIOR 2026 Challenge task-0012）

最小 pick-and-place 单变量对照：**只平移被抓物**（`club_sandwich_209`）在源起点帧（第 1191 帧）的初始位姿，
放置目标（`packing_box_210`）、其余场景与源动作全部不变。

本包是**任务级实验实现**，暂不接 `wbog/tasks/task_registry.py` 与 `TaskHooks`（`TaskInitializer`
策略族里没有本任务使用的初始化方式）：模块由 `run_augmented` 内部直接装配，任务清单
`configs/tasks/pnp_lunchbox_v1.yaml` 目前只提供相机机位与角色选择。

## 为什么不能直接回放 HDF5 动作（根因）

旧版直接使用 `HDF5PlaybackWrapper.create_from_hdf5(..., include_robot_control=False)` 再 `env.step(action)`。
`include_robot_control=False` 会执行：

```python
robot.control_enabled = False
# 所有控制器设为 EFFORT、kp/kd 为零 —— “keeps the robot still”
```

因此手臂关节根本不跟随动作；baseline 只会出现“底盘带着冻结的手臂扫过物体”，
三明治位移约 0.14 m、最终距盒约 0.57 m，**不是抓取—放置**。`COMPLETED` 只代表循环跑完。

## 正确路径：按 HDF5 自带 config 建正常 Environment

按 HDF5 自带的 `config` / `scene_file` 建**正常 `Environment`**（控制器与 `assisted` 抓取启用、
30 Hz 控制 / 120 Hz 物理），并复刻官方回放所需的对象 schema 对齐（`wbog/runtime/sim/environment.py`）：

1. `merge_scene_files(full_scene, recorded_scene, keep_robot_from="b")`
2. `_add_recorded_non_kin_states_to_scene_file(scene_file, [recorded_scene])`（建环境前）
3. `Environment(configs=config)`
4. `_align_scene_object_states_with_recorded_schema(env.scene, recorded_scene)`（`load_state` 前）

之后 `og.sim.load_state(torch.tensor(state[:state_size]), serialized=True)` 才能正确反序列化
（否则报 `Could not find object ... hash_key uuid`）。

## 模块职责

| 文件 | 职责 |
|---|---|
| `run_augmented.py` | 命令行入口：参数解析、相机装配、恢复源起点帧、调用 `run_pnp_augmentation` |
| `orchestration.py` | 编排：源路径回放 → WBC 基线 → 逐候选沉降与执行 → `comparison.json` |
| `settle_check.py` | 候选初态：从基线快照恢复、放置物体、沉降 60 步、合法性检查与 `record.json`（支撑判定原语实现在 `scene_probe`） |
| `screen.py` | 两阶段 OBB 候选筛查（离线、不启动仿真）：足迹栅格 + 盒 AABB 净空 + 臂展可达 + 预抓取/搬运段碰撞预筛 + 确定性多候选采样 |
| `countertop_random.py` | 台面随机候选采样（离线）：在 `core/geometry/random_init` 采样基元上叠加台面高度带、走廊可达与 `elevated` 规则 |

本包平铺组织，不再划分子包；执行外壳与评估外壳（`controller.py` / `collision.py`）已删除，
调用方直连 `core/geometry/end_effector_targets`、`data/config/qp_config_loader`、
`runtime/sim/trajectory_stepper` 与 `evaluation/collision_assessment`；
任务身份常量（对象名、盒名、砧板名）集中在包级 `__init__`。
环境装配与源路径解码已下沉到通用层：
环境/相机在 `wbog/runtime/sim/environment.py` 与 `camera_specs.py`，
23 维动作解码、抓取/释放步与阶段检测在 `wbog/runtime/sim/trajectory_source.py`，
场景障碍与接触采样在 `wbog/runtime/sim/scene_probe.py`。
纯数学 OBB 几何位于 `wbog/core/geometry/oriented_boxes.py`。

## 运行

```bash
# 1) 纯几何筛查：从场景几何与源路径挑一个合法候选位置
python -m wbog.tasks.pnp_lunchbox.screen \
  --geom <场景几何 JSON> \
  --source-path outputs/runs/<源回放>/source_path.npz \
  --out /tmp/new_candidates.json
# 多候选：输出 5 个彼此间距 >= 0.10 m 的候选
python -m wbog.tasks.pnp_lunchbox.screen \
  --geom <场景几何 JSON> \
  --source-path outputs/runs/<源回放>/source_path.npz \
  --count 5 --min-spacing 0.10 --out /tmp/new_candidates_5.json

# 离线碰撞裁判：对历史 run 复核两阶段接触（走任务注册表，默认实体名由包级常量提供）
python -m scripts.eval.assess_run --task pnp_lunchbox \
  outputs/runs/<run>/cand_board_00 -- --geom <场景几何 JSON> --out /tmp/assess.json

# 2) 先验证源目标解码与 WBC 基线（必须显式传 --task-config YAML，不再内置静态三明治默认值）
python -m wbog.tasks.pnp_lunchbox.run_augmented \
  --task-config configs/tasks/pnp_lunchbox_v1.yaml \
  --out outputs/runs/pnp_augmented_<ts> --baseline-only

# 3) 移动 PnP 优先使用专用 YAML（已内置窗口/实体/安全栈/缓存/全帧保存），亦可 --replay-from 已有目录
python -m scripts.pipeline.run_task --task pnp_lunchbox \
  --task-config configs/tasks/mobile_pnp_ep120020.yaml \
  --out outputs/runs/pnp_augmented_<ts> --require-cache-hit \
  -- --candidates-json /tmp/new_candidates.json --tags d2a_00
```

`--candidates-json` 读的是含 `proposals` 字段的 JSON：必须显式指定，且未传 `--all` 时必须显式传 `--tags`（不再使用隐式默认候选文件或默认 tag）。本入口不重新采样。

外部相机由 `--camera` 选择：未指定且 YAML 未配置时默认 `none`（纯物理零渲染）；配置 YAML 中可选择 `base`（`base_follow_camera`）、`center`（`center_follow_camera`）或 `world`（`review_camera`）。
实际机位写进 `<out>/camera.json` 与 `run_summary.json` 的 `camera` 字段。

## 算法要点

- 源目标：对每个 23 维动作的躯干/双臂绝对关节，用同一控制时刻的实测底盘位姿做 R1Pro FK，
  得到世界系双手目标；同时记录 `base-after` 相位，取位置误差更小者。原动作只用于解码、夹爪时序和对照。
- 候选：从同一帧快照恢复，按候选提议位姿沉降并复用既有合法性检查；不重新采样。
- `D(k)`：抓取前为 `O_new @ O_src^{-1}`；抓取后到释放用平移 smoothstep 连续降回单位阵，
  释放后为单位阵。左右臂目标逐帧左乘 `D(k)`。
- 最终动作由 `solve_whole_body_velocity` 重新求解，经 21→23 维映射执行；不可达候选记录
  QP 失败/跟踪误差和实际抓取状态，不伪报成功。
筛查与执行同口径：`screen.py` 直接调用 `build_delta_profile` 构造逐帧变换，
  另加盒 AABB 余量 2 cm、臂展余量 2 cm、砧板足迹内缩 5 mm、栅格 1 cm。

## 产物

`source_path.npz` / `source_path.json`（解码误差、抓取/释放步）、`baseline_wbc/`、每个候选
`<tag>/record.json` + `trajectory.npz` + `posture.json` + `frames/`，以及 `comparison.json`、
`camera.json`、`experiment_control.json`。`frames/<相机名>/<step:05d>.png` 逐控制步落帧，
可用 FFmpeg 按 30 fps 编码为 `contact_rollout.mp4`。

## 语义边界

- 源动作不变；抓取端是否成功取决于扰动后物体是否仍在夹爪可达范围——这正是 DR 对照要观察的。
- 放置段目标仍是固定 `packing_box_210`，不做整条手轨迹的全局刚体平移。
- 物体名与源窗口由任务 YAML（`configs/tasks/mobile_pnp_ep120020.yaml` / `configs/tasks/pnp_lunchbox_v1.yaml`）或显式 CLI 声明，`run_augmented` 不再内置三明治默认值，也不在通用层硬编码。
