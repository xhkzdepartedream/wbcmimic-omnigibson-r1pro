"""控制层包：速度级全身二次规划。

包内按职责拆为三个模块，不导入仿真后端，也不在 import 时触发计算或 I/O：
  · `qp_config.py`：运动学协议、`WholeBodyQpConfig` 与四个语义分组视图、预设工厂（`wbcmimic_legacy` / `wbcmimic_daqp` / `pink_t11_inspired`）及策略校验。
  · `qp_backends.py`：OSQP 与可选 DAQP（需将 `.deps` 加入 `PYTHONPATH`）求解后端封装、注册分发与残差校验循环。
  · `whole_body_velocity_qp.py`：末端误差、可操作度梯度、QP 矩阵/约束组装、顶层入口，并 re-export 其余两模块的公开符号以保持历史导入兼容。
所有 Pink T11 策略（分层阻尼、inward 越限恢复、肘部弯曲余量、舒适姿态回归）默认关闭，保证历史调用零破坏、位级一致。
"""
