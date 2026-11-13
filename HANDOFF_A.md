# A 组交接：环境、模型与动作映射（A1–A5）

工程：`robotnet:/home/binjie/yyl/wbcmimic_og/`
验收运行：`runs/A_handoff_20261113_230412/`（A1–A5 在同一次进程里全部 PASS，墙钟 47.5 s，无异常退出）
git：`f044a23`（工程首个提交；`runs/`、`logs/` 已 gitignore，证据留在磁盘不进门禁）
本文件由副手（`w3:p3`）写，交付主代理（`w3:p1`）。

## 1 范围与地块划分

| 组 | 状态 |
|---|---|
| A（环境/模型/动作映射） | **完成**，A1–A5 全部 PASS，证据在 `runs/A_final2_*` |
| B（QP 求解） | 副手**未写也未运行**。`wbog/wbc_qp.py` 曾起草了一半，现**保留现场、不删除、不再扩展**，主代理可整份丢弃或重写 |
| C（闭环全身跟踪） | 未写、未运行 |
| E（原场景执行与增广生成） | 未写、未运行 |

`wbog/wbc_qp.py` 里只有：`tr2delta`/`p_servo`（spatialmath 一阶约定）、`joint_velocity_damper`、`manipulability_gradient`、`velocity_bounds`、osqp 绑定和一个 `solve_wbc()` 草稿。**它没有对应的验收、没有跑过任何一次求解**，不要当作 B 组的既有实现。

## 2 环境与版本（实测）

| 项 | 值 |
|---|---|
| 登录 | `ssh robotnet`（`binjie@100.112.209.103:2222`，Tailscale） |
| Python | `/home/binjie/anaconda3/envs/behavior/bin/python`，3.12.16 |
| OmniGibson | 3.9.3，`/home/binjie/BEHAVIOR-1K/OmniGibson/omnigibson/__init__.py` |
| Isaac Sim | 6.0.1（`isaacsim.exp.base-6.0.1`） |
| numpy / torch | 2.2.6 / 2.7.0+cu128 |
| BEHAVIOR 源码 | `/home/binjie/BEHAVIOR-1K`，HEAD `1e7b45ff1aef86d88e49924703ee11ee536cad04`，有他人未提交改动（`eval.py`、`evaluator.py`、`metrics/__init__.py`、新增 `eval/configs/`、`benchmark_metrics.py`） |
| 资产 | `/home/binjie/BEHAVIOR-1K/datasets`（只读复用） |
| 机器人 URDF | `/home/binjie/BEHAVIOR-1K/datasets/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf`（= `robot.urdf_path` 实测值） |
| 物理步长 / 控制频率 | **1/120 s** / **30 Hz**（decimation = 4） |
| 新增依赖 | **无**。只用 numpy / scipy / osqp(1.0.5) / PIL，均已在 `behavior` 环境里；没有装 Isaac Lab，没有改共用 conda |

启动命令（headless）：

```bash
ssh robotnet
cd /home/binjie/yyl/wbcmimic_og
OMNIGIBSON_HEADLESS=True setsid nohup timeout 1500 \
  /home/binjie/anaconda3/envs/behavior/bin/python run_a_all.py \
  --outdir runs/$(date +%Y%m%d_%H%M%S) --phases a1,a2,a3,a4,a5 --a5-cfg a5_cfg.json \
  > logs/manual.log 2>&1 &
```

单次全量 A（5 项）墙钟约 75 s，其中 Isaac Sim 启动约 20 s，30 个控制步约 1 s。

## 3 A 组逐项结果

### A1 环境 + R1Pro + 30 控制步 + 相机

- `A1_env.json`：`n_steps_ge_30=true`，`action_dim=23`，控制步用 `env.step(zeros(23))` 走正式入口。
- 基座 30 步漂移（零动作）：见 `A1_env.json:control_steps.max_abs_base_drift_m`。
- **相机结论（重要，写给主代理）**：在本机这套 6.0.1 构建里，**非机器人挂载的相机渲染不到场景几何**：
  - `external_sensor0`（`env.external_sensors[0]`）与 `og.sim.viewer_camera` 的 `depth_linear` **逐像素全 inf**、`seg_instance_id` **全 0**，RGB 只有环境贴图；
  - 同一时刻机器人自带相机 `depth_linear` 有限像素占 76%–85%，唯一值上万 → 渲染链路本身正常，只是这两个相机没把几何栅格化进自己的 render product；
  - 复现证据：`runs/probe4b_225105/`（外部 vs 自带相机同帧对比）、`runs/probe5_225152/`（viewer_camera）、`runs/probe3_224933/`（重建 render product 无效）。
  - 这**不是**我的相机位姿算错：`probe_cam2` 里把机器人 `visible=False` 前后整帧差异满屏（环境贴图每次渲染随机旋转），`probe_cam3` 里重建 render product 后 `depth` 仍全 inf。
- 再补一个受控对照：运行期用 `create_sensor(...)` 把**新相机挂到机器人 prim 下**（`/World/scene_0/controllable__r1pro__robot_0/inspect_cam`）仍然 `depth` 全 inf。三次独立对照（外部传感器 / `og.sim.viewer_camera` / 运行期新建）都是 0，而**加载阶段建好的** 3 个机器人相机都是有限深度。所以问题在创建时机（render product 早于场景 populate），不在相机位姿或挂载位置。
- 因此**机器人可见的图片取自机器人自带相机**：把 `torso_joint1` 前倾 0.9 rad，此时头部 `zed` 相机 `depth_linear` **有限像素占 100%**（整屏都是机器人自身几何），左右 `realsense` 各 36%/35%（夹指与机身）；同时存 RGB、对比度拉伸版、深度着色版：
  - `evidence/A1_robot_cam_zed_link_{raw,contrast,depth}.png`
  - `evidence/A1_robot_cam_{left,right}_realsense_link_{raw,contrast,depth}.png`
  - `evidence/A1_inspect_cam_*`（运行期新建相机的对照证据，可选）
  - `evidence/A1_external_sensor_raw.png`（外部相机只有天空，作为上条结论的原始证据）
- 机器可读版本在 `A1_env.json:data.diagnostics`。
- 后续若必须用外部视角出图（F 组的短视频），要么先修这个 render product 问题，要么在真实 BEHAVIOR 场景里用机器人自带相机 + 回放补采。**样本外推：我没有验证过带场景资产时外部相机是否同样为空。**

### A2 受控量与环境动作映射

`A2_action_map.json` 是机器可读版，下面是人读版。

**21 个速度变量（QP 的决策变量，次序固定）**

| idx | 名称 | 轴 | 单位 | 坐标 |
|---|---|---|---|---|
| 0 | base_x | 基座 body x | m/s | 机器人 base link 系 |
| 1 | base_y | 基座 body y | m/s | 机器人 base link 系 |
| 2 | base_yaw | 基座 body z | rad/s | 机器人 base link 系 |
| 3–6 | `torso_joint1..4` | 各关节 URDF 轴 | rad/s | URDF 关节系 |
| 7–13 | `left_arm_joint1..7` | 同上 | rad/s | 同上 |
| 14–20 | `right_arm_joint1..7` | 同上 | rad/s | 同上 |

- 位置限位取自 URDF（`A2_action_map.json:data.a2.q21_variables[*].position_limit`），速度限位取自 URDF `<limit velocity>`（躯干 2.5、臂 6 号以后 7.12–10.47 rad/s）。
- 夹爪（4 个 finger joint）与相机（`zed_link`、两个 `realsense_link`）**不在 21 维里**。
- 基座轴向：OmniGibson `HolonomicBaseJointController._update_goal` 把命令按 **base link 局部系**解释再转到 canonical 系；实测 base 的 OG 关节是 `base_footprint_x_joint / _y_joint / _rz_joint`（另有 z/rx/ry 三个恒零虚拟关节，共 6 个，**不要**用"前 3 项"截取）。

**23 维动作（`env.step` 的入口）**

| 槽 | 组 | 控制器 | 语义 | 输出限幅（ng 归一化 → 物理） |
|---|---|---|---|---|
| 0–2 | base | `HolonomicBaseJointController`，velocity | `[vx, vy, wz]` 局部系**速度**，绝对速率 | ±1.5 m/s、±1.5 m/s、±π rad/s（`default` = 速度控制限） |
| 3–6 | trunk | `JointController`，position | 关节**绝对位置目标** | 各关节 URDF 上下限 |
| 7–13 | arm_left | `JointController`，position | 绝对位置目标 | 同上 |
| 14 | gripper_left | `MultiFingerGripperController`，smooth | 开合命令，非位置目标 | 控制器内部；实测见 A5 |
| 15–21 | arm_right | `JointController`，position | 绝对位置目标 | 同上 |
| 22 | gripper_right | 同 gripper_left | | |

映射公式（`python` 侧已实现为 `Sim.normalize/denormalize`）：

```
physical = out_l + (a - in_l) * (out_u - out_l) / (in_u - in_l)     # in_limits = (-1, 1)
a        = in_l + (physical - out_l) * (in_u - in_l) / (out_u - out_l)
```

注意两处与新环境核对后的实际情况，和旧材料不同：

1. **基座输出限幅是 ±1.5 m/s、±π rad/s**，不是旧 eval 配置里的 ±0.75 / ±1.0。速度帽（0.10 m/s 等）必须在动作之外再夹一次，不能依赖归一化。
2. **躯干/手臂的 action 是绝对关节位置**，单位 rad，不是增量、也不是 delta 命令（`use_delta_commands=false` 已实测）。因此 `q_target = q_actual + u*control_dt` 之后还要按上面的公式归一化。

**夹爪语义（A5 实测）**：`action=-1` → 两指位置 0.0（闭合），`action=+1` → 0.05（张开），单侧行程 0.05，左右一致。

### A3 模型 FK vs OmniGibson 双手位姿

- 3 个静态构型：`cfg1` yaw=0/躯干 0、`cfg2` yaw=+30°/躯干非零、`cfg3` yaw=−20°/躯干+双臂非零。
- 结果（`A3_fk.json:data.worst`）：
  - 末端位置误差 **8.2e-7 m**（阈值 1 mm）
  - 末端姿态误差 **4.7e-5 deg**（阈值 0.5°，用相对旋转角，未做四元数相减）
  - URDF 直接验证：`left/right_gripper_link` 位置误差 **7.4e-7 m**
- `left_eef_link`/`right_eef_link` **不在 URDF 里**，是 USD 里挂在 gripper link 上的固定关节（`r1pro.usda`: `localPos0=(0,0,-0.06)`、`localRot0=(0,0,1,0)`）。实测该 offset 在三个构型下完全一致（偏差 < 1e-6），已写入 `robot_model.R1ProModel.eef_offsets`，不再依赖硬编码猜测。

### A4 21 列雅可比中心差分

- 双手各 21 列，转动关节 1e-4 rad、平移 1e-4 m；角速度用相对旋转的旋转向量。
- 结果（`A4_jacobian.json:data.worst`）：平移 **3.1e-4**（容差 1e-3+1%）、角速度 **1.6e-4**（容差 1e-2+1%），底盘 3 列与躯干 4 列都在内，全部 PASS。
- 期间修掉一个真实 bug 并保留证据：基座平移列最初用"右乘局部平移"构造扰动，等价于多乘一次 `R_wb`，cfg1（yaw=180°）整体反号、cfg3 变成 −2θ；改成左乘世界平移、yaw 绕基座原点旋转后全部通过。

### A5 正式动作入口逐项测试

| 测试 | 命令 | 实测 | 判定 |
|---|---|---|---|
| base x, yaw=0 | `[0.02, 0, 0]` 30 步 | 位移 17.4 mm，方向误差 **0.01°** | PASS（≥5 mm，≤10°） |
| base y, yaw=0 | `[0, 0.02, 0]` 30 步 | 18.2 mm，**0.94°** | PASS |
| base x, yaw=90° | `[0.02, 0, 0]` 30 步 | **0.01°**（局部 x 已随 yaw 转成世界 −y） | PASS |
| base yaw 符号 | `[0, 0, 0.05]` 30 步 | **+2.48°**（未包裹时是 −357.5°，已按 ±π 包裹） | PASS |
| 躯干 `torso_joint1` | 目标 = 实际 + 0.02 rad，远离限位侧 | **+0.0200 rad** | PASS |
| 左臂 `left_arm_joint1` | 同上 | **+0.0220 rad** | PASS |
| 右臂 `right_arm_joint1` | 同上 | **−0.0207 rad**（符号由"远离最近限位"决定） | PASS |
| 左/右夹爪 | `action=∓1` | 指位置 0.0 ↔ 0.05，行程 **0.05** | PASS |

轨迹执行阶段只能用 `env.step(action)`；A3/A4 里出现的直接 `set_joint_positions` / `set_position_orientation` 只用于静态几何核对，不可用于 C/E。

## 4 主代理接续所需接口

```python
import sys; sys.path.insert(0, "/home/binjie/yyl/wbcmimic_og")
from run_a_all import Sim          # 环境构建与状态/动作封装（A 组唯一入口）
from wbog.robot_model import R1ProModel, Q21_NAMES   # 21 列 FK/雅可比
```

| 需求 | 调用 | 返回/约定 |
|---|---|---|
| 建环境 | `sim = Sim()` | 空 `Scene` + R1Pro，`grasping_mode="assisted"`，`action_normalize=True`，控制器配置见 `run_a_all.CONTROLLER_CONFIG` |
| 读世界系基座位姿 | `st = sim.read(); st["T_world_base"]` | 4×4；`st["base_pos"]`、`st["base_quat_xyzw"]` |
| 读双手实际位姿 | `st["eef"]["left"|"right"]` | 4×4，`left_eef_link`/`right_eef_link` |
| 读关节 | `st["q"]` | 28 维，顺序 = `sim.joint_names`（`robot.joints` 键序；base 6 + trunk 4 + 双臂交错 + 4 指） |
| 组装 21 维状态 | `sim.q21(st)` | `[0:3]=0`（基座位姿走 `T_world_base`），`[3:7]` 躯干，`[7:14]` 左臂，`[14:21]` 右臂 |
| FK | `m = R1ProModel(robot.urdf_path, sim.model.eef_offsets); m.fk(T_world_base, q21)` | dict arm → 4×4 世界位姿 |
| 雅可比 | `m.jacobian_eef(T_world_base, q21)` | dict arm → 6×21，**末端表达系**（与 `jacobe` 同含义） |
| 提交动作 | `sim.act(action_23, n_steps=1)` | 内部 `env.step(torch.tensor)`；`action` 必须在 [-1,1] |
| 归一化 | `sim.normalize(group, physical)` / `sim.denormalize(group, a)` | group ∈ `base, trunk, arm_left, arm_right, gripper_left, gripper_right`；夹爪没有显式输出限幅，直接给 ∓1 |
| 控制器元数据 | `sim.ctrl[group]` | `command_dim / dof_idx / in_limits / out_limits / control_type / motor_type / isaac_kp / kp` |
| 控制周期 | `sim.control_dt`（=1/30） | 与 `og.sim.get_physics_dt()`（1/120）区分 |
| 关环境 | `sim.shutdown()` | 调 `og.shutdown()` |

**四元数约定**：OmniGibson 的 `get_position_orientation()` 返回 **xyzw**。我最初按 wxyz 处理，导致 cfg2 把 yaw=30° 当成绕 x 轴 150°、机器人被掀翻，A3 一度差 3.8 m。`wbog.util.pose_to_mat_xyzw` / `wxyz_to_xyzw` 已封装，**接收端一律用这两个**。

## 5 三个已知缺口（不在 A 组验收内，但会影响 B/C/E）

1. **只有加载期建好的相机能渲染几何**（见 A1 与 `data.diagnostics`）。影响 F 组短视频：目前能出图的只有机器人自带的 3 个相机（`left_realsense_link`、`right_realsense_link`、`zed_link`）。若必须有第三人称视角，得在 `env_base._load_external_sensors` 之前建相机，或直接改 render product 的创建时机——这是环境层问题，我没有改共享源码。
2. **`robot.action_space` 是 [-1,1]，且基座限幅 ±1.5 m/s**：B 组求解出的 `u` 是物理量，必须按第 3 节的公式转换，速度帽要单独夹。
3. **`robot.get_joint_limits()` / `joint_names` 都不存在**：限位要用 `robot.joint_lower_limits / joint_upper_limits / joint_velocity_limits`（按 `robot.joints` 键序），控制器对象要从 `ControllerView.get_*` 拿，`robot._controllers` 只有 `(group_key, idx)` 元组。

## 6 产物清单

```
/home/binjie/yyl/wbcmimic_og/
├── acceptance.yaml                  A–F 阈值（版本 20261113.v1）
├── a5_cfg.json                      A5 阈值（与 acceptance.yaml 一致）
├── run_a_all.py                     A1–A5 全部实现 + Sim 封装（唯一入口）
├── wbog/{util,robot_model,wbc_qp}.py  util/robot_model 属 A；wbc_qp 属 B 的残稿
├── probe_cam*.py, diag_jac*.py      诊断脚本，保留现场（不参与验收）
├── logs/A_final2.log                最终验收运行日志
└── runs/A_final2_20261113_230147/   验收产物（A1_env/A2_action_map/A3_fk/A4_jacobian/A5_action_entry/A_summary + evidence/）
```

所有 run 目录一律新建、不覆盖历史（`runs/probe*`、`runs/a12*` 等失败/诊断现场全部保留）。

## 7 我改了但不在 A 组的文件

- `wbog/wbc_qp.py`：B 组草稿（约 400 行）。含 QP 变量/代价/约束的迁移笔记，但**未运行、未验收**。按分工我不再动它；主代理可删除重写，或按其中 `B1` 的映射注释继续。
- 没有修改 `~/BEHAVIOR-1K` 下任何文件，没有改 conda、驱动、系统包。
