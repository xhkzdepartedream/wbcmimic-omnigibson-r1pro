# R1Pro QP 实现对应

实现负责人：主代理。作者来源：ByteDance-Seed/manip-as-in-sim-suite@757b2ea，`wbc_controller_dual.py::DualArmWbcController.step_robot`（Apache-2.0）。

- 21 个物理速度 + 每个作业手 6 个松弛；全身只解一个 QP。单臂任务闲置臂速度为零，其位置保持由执行器处理。
- 作者双手速度等式、速度/松弛代价、共享自由度的可操作性梯度累加、底盘朝向一次项和额外偏航代价均保留。
- `et` 是每手在当前末端系的平移误差绝对值之和，再对作业手求平均。增益7/3、角速度×1.3、代价0.01/k/yaw×200沿作者。
- Robotics Toolbox `p_servo` 默认 `method="rpy"`：相对变换的平移与 ZYX 分解后的 roll/pitch/yaw。SciPy `as_euler("xyz")` 返回相同的 RPY 顺序。副手草稿的反对称一阶旋转误差未沿用。
- 作者 `jacobm(start=links[4])` 去掉底盘虚拟关节后计算子链梯度。本项目对 R1Pro 的共享躯干4+作业臂7计算 `sqrt(det(JJᵀ))` 的中心差分梯度，双手对躯干项相加；不只算手臂。
- 作者 Joint velocity damper(ps=.01,pi=.9)保留；真实模型速度与项目速度帽相交，另保证下一控制步位置不越界；修复 `qlim` 被当速度界。
- 以现有 OSQP1.0.5 代替 ProxQP，不更改 QP 目标含义。最多2次调用，后端异常立即失败；不通过重试放松硬位置/速度约束。
- 只有显式传入碰撞距离才可能加距离约束：首轮开阔场景未启用。QP没有力/摩擦/力矩约束。
- 主循环每步用实际状态重建问题，外层按实际位置+姿态+保持时间推进；不再积分内部虚构构型。

配置来源：当前服务器 `OmniGibson/omnigibson/eval/r1pro.yaml`。A组归一化测试配置另存，不能混用于官方源示范。
