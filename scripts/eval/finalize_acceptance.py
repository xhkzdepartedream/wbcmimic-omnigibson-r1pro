"""最终验收入口：把生成、结构检查、接触结论与独立回放合成一个总判定。

用法：

    python -m scripts.eval.finalize_acceptance \\
        --generation outputs/runs/<生成运行> --replay outputs/runs/<回放运行>

结果写进生成目录的 ``acceptance.json``；退出码 0 表示总体 PASS，1 表示 FAIL。
判定细则在 ``wbog.evaluation.acceptance.finalize``。这一步会重算并覆写两边的
``contact_assessment.json``，因此会在校验之后运行。
"""
import argparse
import json
import sys
from pathlib import Path

from wbog.evaluation.acceptance import finalize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generation", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    a = p.parse_args()
    result = finalize(a.generation, a.replay)
    print(json.dumps(result, indent=2))
    return 0 if result["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
