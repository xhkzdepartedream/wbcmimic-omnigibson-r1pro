"""库内的可复用实现：契约、几何与控制、数据读写、仿真运行时、主流程与评估。

按依赖方向分四组：

* ``core/``：``contracts/``（跨层数据契约）、``geometry/``（刚体变换与末端目标搬移）、
  ``control/``（WBCMimic 速度 QP）。不碰文件系统与 OmniGibson。
* ``data/``：``config/``（清单与路径）、``storage/``（轨迹与快照归档）、``media/``（图像与视频导出）。
* ``runtime/``：``robots/``（R1Pro 关节、动作映射与运动学）、``sim/``（会话、场景访问与源场景恢复）。
* ``flows/``：``pipelines/``（四条主管道）、``batch/``（位置扫描状态机）。

``evaluation/`` 与 ``tasks/`` 留在顶层：前者只读消费契约，后者按任务提供插件。

已保存 ``states`` 数组由 ``data/storage/scene_snapshots`` 统一读取。早期 A/B/C 组台架自检的
适配器与房间级搬运实验等历史模块归档在仓库根的 ``deprecated/``，不参与运行。

这一层不读命令行参数，也不决定退出码；入口在 ``scripts/``。
"""
