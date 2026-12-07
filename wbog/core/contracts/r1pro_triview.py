"""R1Pro 三视角机载相机的硬件真源（D0 实测常量）。

本模块只放数值常量，不做任何计算、不导入 NumPy 与仿真器：三路相机的传感器键名、
父连杆、``T_link_cam`` 与共用内参都按 D0 实测定值固化，改一个数字就会让所有投影
与重渲染结果偏移。因此它必须住在比使用者更靠下的层（``core``），不能反过来由
``evaluation`` 或 ``runtime`` 提供——否则 ``data``／``runtime`` 为了取硬件事实
不得不反向依赖上层。

使用方: ``wbog.evaluation.visibility``（投影与在框率）、``wbog.runtime.sim.camera_specs``
（离线算外参、导出传感器元数据）、``wbog.data.storage.vla_dataset_export``（视角绑定）。
"""
from __future__ import annotations

SENSORS_FORMAT = "wbog.sensors.v1"

#: D0 实测：三路相机在 320x180 下的共用内参（fx=fy=17/20.995*320）。
DEFAULT_INTRINSICS: dict[str, float] = {
    "fx": 259.109297,
    "fy": 259.109297,
    "cx": 160.0,
    "cy": 90.0,
    "width": 320.0,
    "height": 180.0,
}

#: 三视角真源：传感器键名、父连杆、``T_link_cam``（URDF link 系到相机系）。
#: 平移单位米，旋转为行主序 3x3；相机系与父连杆系的差异来自 USD 相机 prim 的固定偏移。
R1PRO_TRIVIEW_SPECS: dict[str, dict] = {
    "head": {
        "sensor_key": "r1pro:zed_link:Camera:0",
        "parent_link": "zed_link",
        "t_link_cam": [
            [1.0, 0.0, 0.0, 0.060],
            [0.0, -1.0, 0.0, 0.000],
            [0.0, 0.0, -1.0, 0.010],
            [0.0, 0.0, 0.0, 1.0],
        ],
    },
    "left_wrist": {
        "sensor_key": "r1pro:left_realsense_link:Camera:0",
        "parent_link": "left_realsense_link",
        "t_link_cam": [
            [0.0, -1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    },
    "right_wrist": {
        "sensor_key": "r1pro:right_realsense_link:Camera:0",
        "parent_link": "right_realsense_link",
        "t_link_cam": [
            [0.0, -1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    },
}

#: 三视角顺序真源；需要"按固定顺序遍历相机"的地方一律引用它，不再各写一份字面量元组。
VIEW_NAMES: tuple[str, ...] = tuple(R1PRO_TRIVIEW_SPECS)
