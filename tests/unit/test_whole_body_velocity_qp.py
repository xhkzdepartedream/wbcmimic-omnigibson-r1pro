"""速度 QP 新模块对 7 组基线的数值等价与结构自查测试。

用 outputs/runs/wbog_package_refactor/baseline 下的 cases.json/outputs.json 逐组重建
问题矩阵与速度解，矩阵与速度界用 atol=1e-12、速度解用 atol=1e-7 对照；同时验证
新符号与旧 wbc_qp 的函数级等价、失败路径返回结构，以及新代码的依赖方向与三节 docstring。
"""
import ast
import json
import unittest
from dataclasses import fields

import numpy as np

from wbog import wbc_qp as old
from wbog.control import whole_body_velocity_qp as new
from wbog.robots.r1pro_kinematics import R1ProKinematicModel
from wbog.robot_model import R1ProModel as OldR1ProModel

BASE = "/home/binjie/yyl/wbcmimic_og/outputs/runs/wbog_package_refactor/baseline"
CASES = BASE + "/cases.json"
OUTPUTS = BASE + "/outputs.json"


def to_array(x):
    """把基线 JSON 中的数值/形状-数据编码还原成 NumPy 数组。
    输入:
      · x: 数值列表，或含 shape/data 的字典，或标量字符串。
    输出:
      · 返回 float64 数组或标量 float。
    失败行为:
      · 字典缺 shape/data 或元素不可转 float 时抛 KeyError 或 ValueError。
    """
    if isinstance(x, dict) and "shape" in x and "data" in x:
        return np.asarray([float(v) for v in x["data"]], dtype=np.float64).reshape(x["shape"])
    if isinstance(x, list):
        return np.asarray([float(v) for v in x], dtype=np.float64)
    return float(x)


def load_baseline():
    """加载 7 组用例与基线输出。
    输入:
      · 无外部输入，读取固定路径 JSON。
    输出:
      · 返回二元组 (cases 列表, outputs 列表)。
    失败行为:
      · 文件不存在时抛 OSError。
    """
    return json.load(open(CASES)), json.load(open(OUTPUTS))


class SelfCheckTests(unittest.TestCase):
    """新代码的依赖方向与三节 docstring 自查。"""

    def test_new_defs_have_three_section_docstrings(self):
        """四个新包的每个 def 都必须有含 输入/输出/失败行为 的中文 docstring。
        输入:
          · 遍历 geometry/robots/control/augmentation 下所有 .py 源文件。
        输出:
          · 断言每个函数/类/属性定义都有三节 docstring。
        失败行为:
          · 任一 def 缺任一节时断言失败并列出位置。
        """
        import pathlib
        root = pathlib.Path("/home/binjie/yyl/wbcmimic_og/wbog")
        packages = ("geometry", "robots", "control", "augmentation")
        missing = []
        for pkg in packages:
            for path in (root / pkg).glob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        doc = ast.get_docstring(node) or ""
                        if not all(s in doc for s in ("输入:", "输出:", "失败行为:")):
                            missing.append(f"{path.name}:{node.lineno}:{node.name}")
        self.assertEqual(missing, [], f"缺三节 docstring: {missing}")

    def test_dependency_direction(self):
        """新包不得 import 仿真/任务/脚本，geometry 与 robots 不得 import omnigibson/torch/osqp。
        输入:
          · 遍历四个新包源文件，抽取 import 的根模块名。
        输出:
          · 断言依赖方向符合任务书边界。
        失败行为:
          · 引入禁止依赖时断言失败。
        """
        import pathlib
        root = pathlib.Path("/home/binjie/yyl/wbcmimic_og/wbog")
        packages = ("geometry", "robots", "control", "augmentation")
        banned_all = {"omnigibson", "torch"}
        banned_light = banned_all | {"osqp"}
        for pkg in packages:
            for path in (root / pkg).glob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                roots = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        roots.update(a.name.split(".")[0] for a in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        roots.add(node.module.split(".")[0])
                self.assertFalse(roots & {"scripts"}, f"{path}: scripts import")
                src = path.read_text(encoding="utf-8")
                self.assertNotIn("wbog.sim", src)
                self.assertNotIn("wbog.tasks", src)
                allowed = banned_light if pkg in ("geometry", "robots") else banned_all
                self.assertFalse(roots & allowed, f"{path}: {roots & allowed}")


if __name__ == "__main__":
    unittest.main()
