"""URDF 关节解析与串联链运动学。

本模块把 URDF 的 joint 元素解析成纯数据关节对象，并提供从 root_link 到目标 link
的串联链正向运动学与几何雅可比。它只依赖标准库与 NumPy，不导入 OmniGibson，也不理解
R1Pro 的受控轴编号；这些职责分别属于 r1pro_kinematics 与 control 层。
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

MOVABLE = ("revolute", "continuous", "prismatic")
LIMITED = ("revolute", "prismatic")


class UrdfFormatError(ValueError):
    """URDF 结构不满足运动学前提时抛出的显式错误。

    继承 ValueError，让既有按 ValueError 捕获的调用方行为不变；名字单独给出，
    便于区分“文件格式缺项”与“数值越界”两类失败。
    """


def _rpy_to_mat(rpy):
    """把 (roll, pitch, yaw) 欧拉角转成 3x3 旋转矩阵，顺序为 Rz @ Ry @ Rx。
    输入: rpy: 三个浮点角度，单位 rad，次序 (roll, pitch, yaw)。
    输出: 返回 3x3 float64 旋转矩阵。
    失败行为: rpy 元素不足三个或不可转 float 时抛 ValueError 或 IndexError。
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
    输入: axis: 3 维旋转轴，不要求归一化；theta 为旋转角，单位 rad。
    输出: 返回 3x3 float64 旋转矩阵；零轴返回单位矩阵。
    失败行为: axis 不可转 float64 时抛 ValueError。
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
        输出: 类型属于 MOVABLE 时返回 True，否则返回 False。
        失败行为: 本属性不抛异常。
        """
        return self.type in MOVABLE

    def as_dict(self):
        """把关节记录序列化成 JSON 可写字典。
        输出: 返回字典；axis 与 origin 平移转为列表，其余字段原样。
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


def _limit_value(joint_name, lim, attr):
    """读取并校验 <limit> 上的一个数值属性。
    输入: joint_name: 出错信息中的关节名；lim: limit 元素（可为 None）；attr: lower/upper/velocity。
    输出: 返回有限 float；velocity 额外要求非负。
    失败行为: limit 缺失、属性缺失、值不可转 float、非有限或 velocity 为负时抛 UrdfFormatError。
    """
    raw = None if lim is None else lim.get(attr)
    if raw is None:
        raise UrdfFormatError(f"joint {joint_name!r} 的 <limit> 缺少 {attr}")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise UrdfFormatError(f"joint {joint_name!r} 的 {attr}={raw!r} 不是数值") from None
    if not np.isfinite(value):
        raise UrdfFormatError(f"joint {joint_name!r} 的 {attr}={raw!r} 不是有限值")
    if attr == "velocity" and value < 0.0:
        raise UrdfFormatError(f"joint {joint_name!r} 的 velocity={raw!r} 不能为负")
    return value


def _parse_joint_limits(joint_name, jtype, lim):
    """按关节类型解析位置与速度限位，缺项按类型决定是报错还是取零。
    输入: joint_name: 关节名；jtype: URDF joint type；lim: limit 元素（可为 None）。
    输出: 返回 (lower, upper, velocity) 三元组，单位分别为 rad 或 m、rad/s 或 m/s。
    失败行为:
      · revolute/prismatic 缺 <limit> 或缺 lower/upper/velocity 时抛 UrdfFormatError。
      · continuous 允许无 <limit>（真实 R1Pro 的轮电机即如此）；带 <limit> 时只校验 velocity。
      · fixed 与其他类型无 <limit> 时按零限位补齐，保持旧行为。
    """
    if jtype in LIMITED:
        lower = _limit_value(joint_name, lim, "lower")
        upper = _limit_value(joint_name, lim, "upper")
        velocity = _limit_value(joint_name, lim, "velocity")
        if upper < lower:
            raise UrdfFormatError(f"joint {joint_name!r} 的 upper < lower")
        return lower, upper, velocity
    if jtype == "continuous":
        velocity = _limit_value(joint_name, lim, "velocity") if lim is not None else 0.0
        return 0.0, 0.0, velocity
    velocity = _limit_value(joint_name, lim, "velocity") if lim is not None else 0.0
    return 0.0, 0.0, velocity


def parse_urdf_joints(path):
    """从 URDF 文件解析出关节名到 UrdfJoint 的映射。
    输入: path: URDF 文件路径。
    输出: 返回 dict[str, UrdfJoint]；缺失 axis/origin 时分别用 [1,0,0] 与零位姿补齐，限位按类型解析。
    失败行为:
      · 文件不存在、XML 非法或 joint 缺 parent/child 元素时抛解析异常或 AttributeError。
      · revolute/prismatic 缺 <limit> 或缺 lower/upper/velocity 时抛 UrdfFormatError。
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
        lower, upper, vel = _parse_joint_limits(name, jtype, lim)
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
        # 单条链在同一次控制步内常被连续调 fk() 与 jacobian()；只缓存最近一次的
        # (q 键, T, frames)，q 一变自然失效，不引入跨步陈旧值。
        self._fk_cache = None

    @property
    def dof_names(self):
        """列出链上可动关节的名称。
        输出: 返回关节名字符串列表，顺序从根到目标。
        失败行为: 本属性不抛异常。
        """
        return [j.name for j in self.movable_joints]

    def _q_key(self, q_by_name):
        """把链上可动关节的取值转成缓存键。
        输入: q_by_name: 关节名到角度/位移的映射。
        输出: 返回按 dof_names 顺序的 float 元组。
        失败行为: 值不可转 float 时抛 TypeError/ValueError（与 fk 直接取值一致）。
        """
        return tuple(float(q_by_name.get(j.name, 0.0)) for j in self.movable_joints)

    def fk(self, q_by_name, want_joint_frames=False):
        """计算串联链末端相对 root_link 的正向运动学。
        输入:
          · q_by_name: 关节名到角度/位移的映射，缺失关节按 0 处理。
          · want_joint_frames: 为真时同时返回每个可动关节的轴与锚点。
        输出: 默认返回 4x4 末端变换；want_joint_frames 为真时返回 (变换, 关节坐标系列表)。
        两个返回值都是副本，调用方可以原地修改而不污染缓存。
        失败行为:
          · 关节类型非 prismatic 时按 revolute 处理；不校验角度范围。
        """
        key = self._q_key(q_by_name)
        cached = self._fk_cache
        if cached is not None and cached[0] == key:
            T, frames = cached[1], cached[2]
        else:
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
            self._fk_cache = (key, T, frames)
        if want_joint_frames:
            return T.copy(), [
                dict(
                    f,
                    axis_root=f["axis_root"].copy(),
                    origin_root=f["origin_root"].copy(),
                )
                for f in frames
            ]
        return T.copy()

    def jacobian(self, q_by_name):
        """计算链末端坐标系原点的几何雅可比，以 ROOT 坐标系表达。
        输入: q_by_name: 关节名到角度/位移的映射，缺失关节按 0 处理。
        输出: 返回 (J, T)，J 形状 (6, 可动关节数)，T 为 4x4 末端变换；线速度行由轴叉乘原点差得到，角速度行为 root 系下的轴。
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
