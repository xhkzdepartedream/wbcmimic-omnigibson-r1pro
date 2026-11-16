"""库内的可复用实现：求解、仿真适配、增广变换、种子恢复与离线评估。

按用途分四块：

* 控制与模型：``wbc_qp``（WBCMimic 速度 QP）、``robot_model``（R1Pro 运动学）、
  ``simulation_base`` / ``behavior_sim`` / ``official_sim``（三种仿真适配）。
* 数据与场景：``seed_scene``、``scene_restore``、``state_archive``、``project_paths``。
* 增广与几何：``augmentation``、``initial_geometry``。
* 评估：``contact_metrics`` 与 ``evaluation/`` 子包（轨迹校验、综合验收、扫描状态机）。

这一层不读命令行参数，也不决定退出码；入口在 ``scripts/``。
"""
