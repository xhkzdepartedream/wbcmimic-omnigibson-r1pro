# WBCMimic 在 OmniGibson + R1Pro 上的接触增广

已完成公开 ep543 关抽屉片段的源回放、WBC 恒等变换、柜体沿世界 -x 平移 5 cm 后的生成，以及新进程中的动作重执行。首条增广包含 777 个动作与 778 个实际状态；`acceptance.json` 为 `PASS`。

工程使用 robotnet 已有的 behavior 环境。Python 为 `/home/binjie/anaconda3/envs/behavior/bin/python`，项目为 `/home/binjie/yyl/wbcmimic_og/`；BEHAVIOR 源码与资产只读引用 `/home/binjie/BEHAVIOR-1K/`。

## 回放已保存的增广轨迹

进入工程目录后运行以下命令。运行名必须唯一；入口在后台启动、保存 PID 与日志，并立即返回。

```bash
/home/binjie/anaconda3/envs/behavior/bin/python launch_contact_generation.py \
  --detach --name F_close_drawer_check_001 \
  --replay-input /home/binjie/yyl/wbcmimic_og/runs/E_ep543_wbc_translationm5cm_20261114_root01
```

该入口从产物的初始仿真状态重新执行动作，不再求 QP、不读取源示范，也不逐步加载记录状态。固定侧面相机用于同时查看底盘、双臂与抽屉。退出码保存在 `runs/<name>.exit`，结果在 `runs/<name>/summary.json`，日志在 `logs/<name>.log`。仿真结束后可导出视频：

```bash
/home/binjie/anaconda3/envs/behavior/bin/python export_contact_video.py runs/F_close_drawer_check_001
```

## 从同一公开种子生成

当前入口以 `E_ep543_source_20261114_root01` 的源回放产物为输入，从第 4451 帧场景快照开始，消费第 4451–4918 帧世界系双手目标及夹爪动作。源数据是关节空间命令；目标由源关节命令在源回放实际底盘位姿上做正解得到。

```bash
/home/binjie/anaconda3/envs/behavior/bin/python launch_contact_generation.py \
  --detach --name E_close_drawer_check_001 \
  --slack-weight-cap 1000 --translation -0.05 0 0
```

将平移改为 `0 0 0` 可做恒等变换。当前种子沿 +x 平移 5 cm 会新增柜体与墙体重叠，已被初态检查拒绝；沿 -x 平移 5 cm 的初态检查和生成已通过。初态检查还确认抽屉内两个南瓜仍在内部，并记录静置后的根位姿与关节变化。

WBC 使用 R1Pro 的 3 个底盘速度、4 个躯干关节和双臂 14 个关节联合求解；每步读取实际状态。执行动作按官方 `eval/r1pro.yaml` 映射为底盘归一化速度、上身绝对关节位置及夹爪命令。生成入口默认 `slack_weight_cap=1000`；底层 `WbcConfig` 仍保留无接触验证使用的原默认值。

## 验收与产物

`trajectory.npz` 将目标、动作与实际状态分开保存，时间顺序为执行前状态、动作、执行后状态。`sim_states.npz` 保存 N+1 个完整场景状态；`seed_targets.npz` 保存源目标、变换目标及对象锚点。运动抽屉 `left_drawer` 的实际接触对在 `contact_events.json`，接触与同步推进指标在 `contact_metrics.json`。

严格验收要求连续接触至少 1 s，期间底盘净移至少 5 cm、抽屉推进至少 5 cm、作业臂关节净变化至少 0.05 rad、手相对运动抽屉的位置变化不超过 2 cm；0.1 s 窗口下的同步运动累计至少 0.5 s。数值阈值在 `acceptance.yaml`。关闭还须同时满足机构关节阈值与 `Open` 谓词。

生成后检查整条记录，再对本次生成产物单独回放，最后生成验收：

```bash
/home/binjie/anaconda3/envs/behavior/bin/python validate_contact_artifact.py runs/E_close_drawer_check_001
/home/binjie/anaconda3/envs/behavior/bin/python launch_contact_generation.py \
  --detach --name F_close_drawer_generated_001 --replay-input runs/E_close_drawer_check_001
# 回放结束、同名 .exit 文件落盘后执行：
/home/binjie/anaconda3/envs/behavior/bin/python finalize_contact_acceptance.py \
  --generation runs/E_close_drawer_check_001 --replay runs/F_close_drawer_generated_001
```

验收单位是完整关抽屉子任务。完整 Halloween BEHAVIOR 任务还有其它步骤，成功字段单独保留为 false。当前验证覆盖同一柜体的小位置变化；生成采用源任务的抓取配置，推阶段另由实际物理接触验收。

## 首条通过记录

- 源回放：`runs/E_ep543_source_20261114_root01/`。
- 恒等变换：`runs/E_ep543_wbc_identity_20261114_root03/`。
- 新位置生成：`runs/E_ep543_wbc_translationm5cm_20261114_root01/`。
- 独立动作回放：`runs/F_ep543_wbc_translationm5cm_replay_20261114_root01/`。

首条通过前保留了权重 10 的路点超时、权重 100 的接触验收失败，以及 +x 5 cm 的初态拒绝。最终验收记录了全部 5 次生成尝试，不据此估计固定配置下的生成成功率。
