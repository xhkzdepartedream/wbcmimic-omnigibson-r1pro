"""自检脚本共用的仿真适配入口：直接转发 ``wbog.sim.r1pro_check_runtime``。

保留本模块只是为了让既有 ``scripts/checks/*`` 的导入路径不变，实现只在 wbog 层一处。
"""
from wbog.sim.r1pro_check_runtime import (  # noqa: F401
    CHECK_ENVIRONMENT_CONFIG,
    CheckSim,
    to_np,
    to_jsonable,
)

__all__ = ["CheckSim", "CHECK_ENVIRONMENT_CONFIG", "to_jsonable", "to_np"]
