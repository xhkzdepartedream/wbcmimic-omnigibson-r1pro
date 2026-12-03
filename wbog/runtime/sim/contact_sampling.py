"""通用接触采样：把 PhysX 接触对解析为「机器人／目标物／支撑物」三组语义命中。

本模块只回答「这一物理步谁碰到了谁」，不做合法性判定；接触语义（允许部位、阶段阈值）
归 ``wbog.evaluation`` 层。角色由调用方按参数传入，模块内不含任何单任务实体名。
放在仿真接入层而不是评估层，是为了让任务执行器能直接采样接触而无需依赖评估层。
"""
from __future__ import annotations

from typing import Any, Mapping


def link_object_map(env: Any) -> dict[str, str]:
    """建立 link prim 路径到物体名的映射，供初态检查与接触采样共用。

    输入: env: 带 ``scene.objects`` 的 OmniGibson 环境（或等价假环境）。
    输出: 返回 ``{link.prim_path: object.name}``；没有 links 的对象跳过。
    失败行为: 环境缺少 ``scene.objects`` 时抛 ``AttributeError``。
    """
    mapping: dict[str, str] = {}
    for obj in env.scene.objects:
        for link in getattr(obj, "links", {}).values():
            mapping[link.prim_path] = obj.name
    return mapping


def object_for_prim(prim_path: str | None, mapping: Mapping[str, str]) -> str | None:
    """把 rigid body prim 路径解析为物体名，取最长匹配前缀。

    输入: prim_path: 待解析的 prim 路径；mapping: ``link_object_map`` 结果。
    输出: 返回命中的物体名；空路径或无法匹配时返回 ``None``。
    失败行为: 不抛异常，未命中即 ``None``。
    """
    if not prim_path:
        return None
    if prim_path in mapping:
        return mapping[prim_path]
    best = None
    for path, name in mapping.items():
        if prim_path.startswith(path) and (best is None or len(path) > len(best[0])):
            best = (path, name)
    return best[1] if best else None


def classify_robot_contact_part(prim_path: str) -> str:
    """把机器人 link 路径归为 ``right_gripper`` / ``left_gripper`` / ``other_robot``。

    输入: prim_path: 机器人侧的 link prim 路径。
    输出: 返回三个部位名之一；夹爪指节（finger）与夹爪根（gripper）归同一手臂。
    失败行为: 不抛异常，无法识别的手指／腕部一律归 ``other_robot``。
    """
    lowered = str(prim_path).lower()
    if "right_gripper" in lowered or "right_finger" in lowered:
        return "right_gripper"
    if "left_gripper" in lowered or "left_finger" in lowered:
        return "left_gripper"
    return "other_robot"


def empty_contact_result() -> dict[str, Any]:
    """返回「本步无接触信息」的空结果。

    输出: ``available=False`` 且三组命中全为 False、``pairs`` 三组空列表。
    失败行为: 不抛异常；每次调用返回新的独立字典，避免调用方互污染。
    """
    return {
        "available": False,
        "robot_box": False,
        "robot_object": False,
        "object_box": False,
        "pairs": {"robot_box": [], "robot_object": [], "object_box": []},
    }


def sample_body_contacts(
    env: Any,
    robot: Any,
    target_object: Any,
    support_object: Any = None,
    link_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """只读查询当前物理步的接触对，按机器人／目标物／支撑物三组归类。

    输入:
      · env/robot: 仿真环境与机器人对象；target_object: 被搬运/抓取的物体。
      · support_object: 放置容器（可为 ``None``，此时 ``robot_box`` 与 ``object_box`` 恒 False）。
      · link_map: 可选的 ``link_object_map(env)`` 缓存，单轨迹内复用一次构建结果。
    输出:
      · ``{available, robot_box, robot_object, object_box, pairs}``；``pairs`` 每项为
        ``{part, robot_prim, other_prim}``，``part`` 由 ``classify_robot_contact_part`` 或
        ``"object"`` 给出。``support_object`` 为 ``None`` 时不报错，只跳过支撑物两组。
    失败行为: 没有 omnigibson、对象缺少 ``links`` 或接触 API 抛异常时降级为
      ``available=False``，不伪装为通过。
    """
    empty = empty_contact_result()
    try:
        from omnigibson.utils.usd_utils import RigidContactAPI
    except Exception:  # noqa: BLE001 - 离线环境没有 omnigibson
        return empty
    if not hasattr(robot, "links") or not hasattr(target_object, "links"):
        return empty
    if support_object is not None and not hasattr(support_object, "links"):
        return empty
    mapping = link_map if link_map is not None else link_object_map(env)
    scene_idx = getattr(getattr(env, "scene", None), "idx", 0)
    robot_name = getattr(robot, "name", None)
    target_name = getattr(target_object, "name", None)
    support_name = None if support_object is None else getattr(support_object, "name", None)
    result = empty_contact_result()
    result["available"] = True
    queries = [("robot_object", {robot}, {target_object}, target_name)]
    if support_object is not None:
        queries.insert(0, ("robot_box", {robot}, {support_object}, support_name))
        queries.append(("object_box", {target_object}, {support_object}, support_name))
    try:
        for key, query_set, with_set, expected in queries:
            pairs = RigidContactAPI.get_contact_pairs(scene_idx, query_set, with_set, True)
            for query_prim, other_prim in pairs:
                if object_for_prim(other_prim, mapping) != expected:
                    continue
                if key != "object_box" and robot_name is not None:
                    if object_for_prim(query_prim, mapping) != robot_name:
                        continue
                part = ("object" if key == "object_box"
                        else classify_robot_contact_part(str(query_prim)))
                result["pairs"][key].append({
                    "part": part,
                    "robot_prim": str(query_prim),
                    "other_prim": str(other_prim),
                })
            result[key] = bool(result["pairs"][key])
    except Exception:  # noqa: BLE001 - 接触 API 异常时降级，不伪装为通过
        return empty
    return result
