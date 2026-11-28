"""控制层包：速度级全身二次规划。

本包只承载速度 QP 的配置、组装、求解与相关误差/可操作度计算；允许使用 osqp、可选后端
daqp（需把项目 .deps 加入 PYTHONPATH）与 scipy，但不导入仿真后端，也不触发任何计算或 I/O。
配置提供 `JointWeightConfig` / `JointSafetyConfig` / `TrackingConfig` / `PostureTaskConfig` 四个语义分组视图
（`WholeBodyQpConfig.to_groups` / `from_groups` 无损互转）与 `wbcmimic_legacy` / `wbcmimic_daqp` /
`pink_t11_inspired` 预设工厂（`resolve_qp_preset` 按名取用）；平铺字段名与默认值保持不变，
所有 Pink T11 策略（分层阻尼、inward 越限恢复、射部弯曲余量、舒适姿态回归）默认关闭，
因此历史调用零破坏、位级可比。
"""
