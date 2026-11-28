"""控制层包：速度级全身二次规划。

本包只承载速度 QP 的配置、组装、求解与相关误差/可操作度计算；允许使用 osqp、可选后端
daqp（需把项目 .deps 加入 PYTHONPATH）与 scipy，但不导入仿真后端，也不触发任何计算或 I/O。
配置提供 `JointWeightConfig` / `JointSafetyConfig` / `TrackingConfig` 三个语义分组视图
（`WholeBodyQpConfig.to_groups` / `from_groups` 无损互转）与 `wbcmimic_legacy` /
`wbcmimic_daqp` 预设工厂；平铺字段名与默认值保持不变，历史调用零破坏。
"""
