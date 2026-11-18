"""URDF 关节解析与串联链运动学。

本模块把 URDF 的 joint 元素解析成纯数据关节对象，并提供从 root_link 到目标 link
的串联链正向运动学与几何雅可比。它只依赖标准库与 NumPy，不导入 OmniGibson，也不理解
R1Pro 的受控轴编号；这些职责分别属于 r1pro_kinematics 与 control 层。
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

MOVABLE = ("revolute", "continuous", "prismatic")


def _rpy_to_mat(rpy):
    """把 (roll, pitch, yaw) 欧拉角转成 3x3 旋转矩阵，顺序为 Rz @ Ry @ Rx。
    输入:
      · rpy: 三个浮点角度，单位 rad，次序 (roll, pitch, yaw)。
    输出:
      · 返回 3x3 float64 旋转矩阵。
    失败行为:
      · rpy 元素不足三个或不可转 float 时抛 ValueError 或 IndexError。
    """
    r, p, y = [float(v) for v in rpy]
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _axis_angle_mat(axis, theta):
    """用 Rodrigues 公式把轴角 (axis, theta) 转成 3x3 旋转矩阵。
    输入:
      · axis: 3 维旋转轴，不要求归一化；theta 为旋转角，单位 rad。
    输出:
      · 返回 3x3 float64 旋转矩阵；零轴返回单位矩阵。
    失败行为:
      · axis 不可转 float64 时抛 ValueError。
    """
    a = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(a)
    if n == 0:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


class UrdfJoint:
    """URDF 中一个 joint 的纯数据记录，保留名称、类型、父子 link 与限位。

    属性:
      · name/type/parent/child: joint 标识与拓扑。
      · axis: 3 维关节轴；origin: 4x4 关节原点变换。
      · lower/upper/velocity: URDF limit 标签中的位置与速度限位。
      · movable: 类型属于 MOVABLE 时为真。
    """

    __slots__ = ("name", "type", "parent", "child", "axis", "origin", "lower", "upper", "velocity")

    def __init__(self, name, jtype, parent, child, axis, origin, lower, upper, velocity):
        """初始化一个 URDF 关节记录。
        输入:
          · name/jtype/parent/child: 关节标识与拓扑字符串。
          · axis: 3 维关节轴；origin: 4x4 关节原点变换。
          · lower/upper/velocity: 位置与速度限位标量。
        输出:
          · 无返回值；各字段原样保存在槽位中。
        失败行为:
          · 本构造函数不校验参数，错误形状在后续计算处才暴露。
        """
        self.name = name
        self.type = jtype
        self.parent = parent
        self.child = child
        self.axis = axis
        self.origin = origin
        self.lower = lower
        self.upper = upper
        self.velocity = velocity

    @property
    def movable(self):
        """判断该关节是否为可动关节。
        输入:
          · 无外部输入，读取 self.type。
        输出:
          · 类型属于 MOVABLE 时返回 True，否则返回 False。
        失败行为:
          · 本属性不抛异常。
        """
        return self.type in MOVABLE

    def as_dict(self):
        """把关节记录序列化成 JSON 可写字典。
        输入:
          · 无外部输入，读取本关节各字段。
        输出:
          · 返回字典；axis 与 origin 平移转为列表，其余字段原样。
        失败行为:
          · axis 为 None 时该字段写 None；其余字段不额外校验。
        """
        return {
            "name": self.name,
            "type": self.type,
            "parent": self.parent,
            "child": self.child,
            "axis": self.axis.tolist() if self.axis is not None else None,
            "origin_xyz": self.origin[:3, 3].tolist(),
            "lower": self.lower,
            "upper": self.upper,
            "velocity": self.velocity,
        }


def parse_urdf_joints(path):
    """从 URDF 文件解析出关节名到 UrdfJoint 的映射。
    输入:
      · path: URDF 文件路径。
    输出:
      · 返回 dict[str, UrdfJoint]；缺失 axis/origin/limit 时分别用 [1,0,0]、零位姿、零限位补齐。
    失败行为:
      · 文件不存在、XML 非法或 joint 缺 parent/child 元素时抛解析异常或 AttributeError。
    """
    root = ET.parse(path).getroot()
    joints = {}
    for jel in root.findall("joint"):
        name = jel.get("name")
        jtype = jel.get("type")
        parent = jel.find("parent").get("link")
        child = jel.find("child").get("link")
        ax_el = jel.find("axis")
        axis = np.array([float(v) for v in ax_el.get("xyz").split()]) if ax_el is not None else np.array([1.0, 0, 0])
        org_el = jel.find("origin")
        xyz = np.array([float(v) for v in (org_el.get("xyz") if org_el is not None else "0 0 0").split()])
        rpy = [float(v) for v in (org_el.get("rpy") if org_el is not None else "0 0 0").split()]
        origin = np.eye(4)
        origin[:3, :3] = _rpy_to_mat(rpy)
        origin[:3, 3] = xyz
        lim = jel.find("limit")
        lower = float(lim.get("lower")) if lim is not None and lim.get("lower") is not None else 0.0
        upper = float(lim.get("upper")) if lim is not None and lim.get("upper") is not None else 0.0
        vel = float(lim.get("velocity")) if lim is not None and lim.get("velocity") is not None else 0.0
        joints[name] = UrdfJoint(name, jtype, parent, child, axis, origin, lower, upper, vel)
    return joints


class KinematicChain:
    """从 root_link 到 target_link 的串联链，末尾可附加一个固定后变换。

    属性:
      · joints: 从根到目标排序的关节列表；movable_joints: 其中可动关节。
      · post: 4x4 固定后变换，用于补偿 URDF 之外的末端偏置。
      · root_link/target_link: 链两端 link 名。
    """

    def __init__(self, joints, root_link, target_link, post=None):
        """构造一条串联运动链。
        输入:
          · joints: 关节名到 UrdfJoint 的映射；root_link/target_link: 链两端 link 名。
          · post: 可选的 4x4 固定后变换，默认单位矩阵。
        输出:
          · 无返回值；按子 link 反查构造从根到目标的关节序列。
        失败行为:
          · target_link 无法经父子关系回溯到 root_link 时抛 KeyError。
        """
        by_child = {j.child: j for j in joints.values()}
        seq = []
        cur = target_link
        while cur != root_link:
            if cur not in by_child:
                raise KeyError(f"link {cur!r} is not reachable from root {root_link!r}")
            j = by_child[cur]
            seq.append(j)
            cur = j.parent
        self.joints = list(reversed(seq))
        self.movable_joints = [j for j in self.joints if j.movable]
        self.post = np.eye(4) if post is None else np.asarray(post, dtype=np.float64)
        self.root_link = root_link
        self.target_link = target_link

    @property
    def dof_names(self):
        """列出链上可动关节的名称。
        输入:
          · 无外部输入，读取 self.movable_joints。
        输出:
          · 返回关节名字符串列表，顺序从根到目标。
        失败行为:
          · 本属性不抛异常。
        """
        return [j.name for j in self.movable_joints]

    def fk(self, q_by_name, want_joint_frames=False):
        """计算串联链末端相对 root_link 的正向运动学。
        输入:
          · q_by_name: 关节名到角度/位移的映射，缺失关节按 0 处理。
          · want_joint_frames: 为真时同时返回每个可动关节的轴与锚点。
        输出:
          · 默认返回 4x4 末端变换；want_joint_frames 为真时返回 (变换, 关节坐标系列表)。
        失败行为:
          · 关节类型非 prismatic 时按 revolute 处理；不校验角度范围。
        """
        T = np.eye(4)
        frames = []
        for j in self.joints:
            T = T @ j.origin
            if j.movable:
                theta = float(q_by_name.get(j.name, 0.0))
                M = np.eye(4)
                if j.type == "prismatic":
                    M[:3, 3] = j.axis * theta
                else:
                    M[:3, :3] = _axis_angle_mat(j.axis, theta)
                frames.append(
                    {
                        "name": j.name,
                        "type": j.type,
                        "axis_root": T[:3, :3] @ j.axis,
                        "origin_root": T[:3, 3].copy(),
                    }
                )
                T = T @ M
        T = T @ self.post
        if want_joint_frames:
            return T, frames
        return T

    def jacobian(self, q_by_name):
        """计算链末端坐标系原点的几何雅可比，以 ROOT 坐标系表达。
        输入:
          · q_by_name: 关节名到角度/位移的映射，缺失关节按 0 处理。
        输出:
          · 返回 (J, T)，J 形状 (6, 可动关节数)，T 为 4x4 末端变换；线速度行由轴叉乘原点差得到，角速度行为 root 系下的轴。
        失败行为:
          · 内部调用 fk 的失败行为一致；不校验奇异位形。
        """
        T, frames = self.fk(q_by_name, want_joint_frames=True)
        p = T[:3, 3]
        n = len(frames)
        J = np.zeros((6, n))
        for i, f in enumerate(frames):
            a = f["axis_root"]
            if f["type"] == "prismatic":
                J[:3, i] = a
            else:
                J[:3, i] = np.cross(a, p - f["origin_root"])
                J[3:, i] = a
        return J, T
