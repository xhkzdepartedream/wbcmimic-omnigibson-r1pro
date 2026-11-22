"""媒体工具包：视频源帧解码、相机朝向与 RGB 视频导出。

本包只处理图像、视频与相机朝向；不创建仿真环境、不导入 ``wbog.runtime.sim``。
重量级依赖（OpenCV、PIL、imageio）在函数内 import，保证导入本包与 ``--help``
不加载它们。
"""
