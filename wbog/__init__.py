"""库内的可复用实现：求解、仿真适配、增广变换、种子恢复与离线评估。

按用途分四块：

* 控制与模型：``control/``（WBCMimic 速度 QP）、``robots/``（R1Pro 关节、动作映射与运动学）。
* 数据与场景：``config/``、``storage/``（轨迹与快照归档）、``sim/``（会话、场景访问与源场景恢复）。
* 增广与几何：``augmentation/``（物体相对末端目标变换）、``geometry/``（刚体变换与整组搬移）。
* 任务、流程与评估：``tasks/``、``pipelines/``、``evaluation/``、``batch/``。

根目录只保留 ``official_sim``（``scripts/checks`` 的官方 R1Pro 台架适配器）；
已保存 ``states`` 数组由 ``storage/scene_snapshots`` 统一读取。房间级搬运实验与其余历史模块归档在
仓库根的 ``deprecated/``，不参与运行。

这一层不读命令行参数，也不决定退出码；入口在 ``scripts/``。
"""
