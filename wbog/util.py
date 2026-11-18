"""旧 ``wbog.util`` 的兼容转发：只做符号转发，不保留第二套实现。

保留本模块的原因是 ``outputs/retained/checks`` 里的历史证据脚本仍按旧路径导入；正常代码
与新测试一律直接用 ``wbog.geometry`` ／ ``wbog.media``。
"""
from wbog.geometry.rigid_transforms import (  # noqa: F401
    matrix_to_pose as mat_to_pose,
    matrix_to_quaternion_wxyz as mat_to_quat_wxyz,
    pose_inverse as pose_inv,
    pose_to_matrix as pose_to_mat,
    pose_to_matrix_xyzw as pose_to_mat_xyzw,
    quaternion_wxyz_to_matrix as quat_wxyz_to_mat,
    quaternion_wxyz_to_xyzw as wxyz_to_xyzw,
    quaternion_xyzw_to_wxyz as xyzw_to_wxyz,
    rotation_angle_between as rot_angle_between,
    rotation_vector_from_matrix as rotvec_from_mat,
)
from wbog.media.review_camera import look_at_quat_wxyz, usd_look_at_quat_wxyz  # noqa: F401
from wbog.media.rgb_video_export import save_rgb_frame as save_rgb  # noqa: F401
from wbog.storage.json_files import write_json  # noqa: F401
