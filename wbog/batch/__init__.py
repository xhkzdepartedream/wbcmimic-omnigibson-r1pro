"""批处理层：位置扫描状态机与子进程执行。

本包组合已有的生成、回放与验收入口，按位置点串起一次扫描，并负责中断恢复、只读重建与结果
汇总。它不改求解器、物理、验收阈值或种子帧；判定规则在 ``position_sweep``，进程启动与清理
在 ``subprocess_execution``。

``scripts.batch.sweep_positions`` 只做参数解析与退出码。
"""
