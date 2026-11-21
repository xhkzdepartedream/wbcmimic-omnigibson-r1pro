# R1Pro 模型、动作映射与相机限制（A 组结论）

> 归档说明（2026-11-21）：本文件记录的历史自检入口（`-m scripts.checks.verify_robot_model`、
> `wbog/official_sim.py` 等）已整体移入 [`deprecated/`](../deprecated/README.md)，
> 结论仍然有效，但下列复跑命令需先把归档文件整批取回原相对路径后才能执行。

A1–A5 的实测结论归并。历史交接全文（`HANDOFF_A.md`）已删除，事实以本文件与结果目录为准：
`outputs/checks/20261113_r1pro_model_pass/`（`A1_env.json` … `A5_action_entry.json`、`A_summary.json`）。

复跑（不启动增广，也不需要下载数据）：

```bash
cd /home/binjie/yyl/wbcmimic_og
/home/binjie/anaconda3/envs/behavior/bin/python -m scripts.checks.verify_robot_model \
  --outdir outputs/checks/$(date +%Y%m%d)_r1pro_model_recheck
```

A1 的裸相机探针已退役（见下文「相机」）：它的结论已固化，重跑只需 A2–A5。

## 环境与版本（实测）

| 项 | 值 |
|---|---|
| 登录 | `ssh robotnet`（`binjie@100.112.209.103:2222`，Tailscale） |
| Python | `/home/binjie/anaconda3/envs/behavior/bin/python`，3.12.16 |
| OmniGibson | 3.9.3 |
| Isaac Sim | 6.0.1（`isaacsim.exp.base-6.0.1`） |
| numpy / torch | 2.2.6 / 2.7.0+cu128 |
| BEHAVIOR 源码 | `/home/binjie/BEHAVIOR-1K`，HEAD `1e7b45ff…`，有他人未提交改动（只读） |
| 机器人 URDF | `datasets/omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf`（= `robot.urdf_path`） |
| 物理步长 / 控制频率 | 1/120 s / 30 Hz（decimation 4） |
| 新增依赖 | 无；只用 numpy、scipy、osqp 1.0.5、PIL |

## 相机

**在本机这套 6.0.1 构建里，只有初始化阶段创建好的相机能渲染到场景几何**；运行期新建的相机
深度全为 `inf`、RGB 为空白。三次独立对照（隐藏机器人前后整帧差异、重建 render product）都指向同一结论。
因此：`wbog/official_sim.py` 把外部相机写进 `env.external_sensors`，在 `og.Environment` 构造时创建；
`wbog/behavior_sim.py` 复用场景里加载期的相机；回放脚本同理，在 `config.json` 里预置 `external_sensors`。

## 受控量（21 维）与动作槽（23 维）

`q21` 是 WBC 的决策量，**不含夹爪、不含相机关节**，基座位姿由 `T_world_base` 承载：

| idx | 名称 | 单位 | 坐标系 |
|---|---|---|---|
| 0–2 | base x/y/yaw | m/s、rad/s | 机器人 base link 系（体坐标系速度） |
| 3–6 | `torso_joint1..4` | rad/s | URDF 关节轴 |
| 7–13 | `left_arm_joint1..7` | rad/s | 同上 |
| 14–20 | `right_arm_joint1..7` | rad/s | 同上 |

环境动作 23 维按官方 `eval/r1pro.yaml` 的槽位排列：

| 槽 | 组 | 控制器 | 语义 |
|---|---|---|---|
| 0–2 | base | `HolonomicBaseJointController`（velocity） | `[vx, vy, wz]` 体坐标速度 |
| 3–6 | trunk | `JointController`（position） | **绝对关节位置目标** |
| 7–13 | arm_left | 同上 | 绝对位置目标 |
| 14 | gripper_left | `MultiFingerGripperController`（smooth） | 开合命令，非位置目标 |
| 15–21 | arm_right | `JointController`（position） | 绝对位置目标 |
| 22 | gripper_right | 同 gripper_left | |

**两套限幅不能混用**：官方 YAML 的 base 输出限幅是 ±0.75 m/s、±1.0 rad/s（输入归一化 ±1）；
A 组自建的 `CONTROLLER_CONFIG` 用的是控制限 ±1.5 m/s、±π rad/s。官方示范数据必须走官方口径
（`action_normalize=false`，上身物理绝对弧度），A 的 `Sim.normalize` 只适用于 A 自建配置。
夹爪命令实测：`-1 → 0.0`（闭）、`+1 → 0.05`（开）。

## 模型与雅可比精度

- **A3 FK**（3 个静态构型，含 yaw 30° 与非零躯干）：双手末端位置最大误差 **1.21e-6 m**、
  姿态最大误差 **6.4e-5°**、URDF 夹爪 link 位置误差 1.23e-6 m；`eef` 偏移在三个构型中恒定（<1e-6）。
- **A4 雅可比**（21 列，双手中心差分）：线速度最大绝对误差 **3.17e-4**、角速度 **1.58e-4**。
- **A5 动作入口**：底盘 x/y 位移 17.4 / 18.2 mm、方向误差 0.01° / 0.94°，yaw +2.48°；
  `torso_joint1` +0.0200 rad；双臂与双夹爪均按预期响应。

## 坐标与四元数约定

OmniGibson 的 `get_position_orientation()` 返回四元数为 **xyzw**；`wbog.util` 同时提供
`pose_to_mat_xyzw` 与 `wxyz_to_xyzw`。`set_position_orientation(orientation=...)` 也接受 xyzw。
误用 wxyz 会导致底盘朝向整体旋转错误，这是 A 组早期实测发现的两个真错之一。

## 相关代码

| 文件 | 职责 |
|---|---|
| `wbog/simulation_base.py` | `Sim`：裸 R1Pro 环境、状态读取、动作归一化/反归一化、控制器元数据表 |
| `wbog/official_sim.py` | `OfficialSim`：按官方 `eval/r1pro.yaml` 建环境与 23 维动作映射 |
| `wbog/behavior_sim.py` | `BehaviorSim`：把已验收适配器接到恢复好的 BEHAVIOR 场景 |
| `wbog/robot_model.py` | URDF 解析、FK、21 列雅可比、关节限位 |
| `scripts/verify_robot_model.py` | A2–A5 检查入口 |
