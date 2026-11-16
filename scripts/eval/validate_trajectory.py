"""轨迹结构与动作映射校验入口：只读已保存数组，不启动仿真。

用法：``python -m scripts.eval.validate_trajectory outputs/runs/<生成运行>``。
检查 N/N+1 长度、源帧覆盖、目标序列一致、物体相对位姿不变以及关节与底盘的动作映射，
然后把结论写进 ``artifact_validation.json``、``acceptance.yaml`` 与一个等待最终验收的
``acceptance.json``。原轨迹与原摘要不变。

注意：这一步会把 ``acceptance.json`` 覆盖成 ``overall=INCOMPLETE`` /
``independent_replay=PENDING``，表示最终验收尚未运行；已通过验收的运行要重新跑
``finalize_acceptance`` 才能恢复 PASS，不能拿这个中间态当结论。
"""
import argparse
import json
from pathlib import Path

from wbog.evaluation.validation import validate_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    a = p.parse_args()
    checks = validate_run(a.run)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
