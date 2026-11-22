"""批处理入口：把多个位置点串成一次扫描。

扫描本身只做排序、调用和汇总，实际生成、回放与验收仍走 ``scripts.pipeline``
与 ``scripts.eval`` 的入口；判定逻辑在 ``wbog.flows.batch.position_sweep``。
"""
