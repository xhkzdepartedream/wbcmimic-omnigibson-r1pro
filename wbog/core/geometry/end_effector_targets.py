"""物体相对末端目标的世界系刚体变换。

本模块以源物体与目标物体的世界位姿之差构造刚体变换 delta，再用它把世界坐标系下的
末端（EEF）目标位姿整体搬到新物体位置上，从而保持目标相对物体的位姿不变。
所有位姿均为 4x4 齐次变换矩阵，平移单位 m，旋转为无量纲旋转矩阵。
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .rigid_transforms import as_pose_series, pose_inverse


def _poses(value, name):
    """校验输入含有限 4x4 刚体变换，并返回 float64 数组。
    输入: value: 形状以 (4, 4) 结尾的位姿数组；name: 报错时使用的字段名。
    输出: 返回 float64 位姿数组，形状不变（校验实现见 rigid_transforms.as_pose_series）。
    失败行为: 非有限、末两维非 (4,4)、底行非 (0,0,0,1)、旋转非正交或行列式非 +1 时抛 ValueError。
    """
    return as_pose_series(value, name)


def compute_object_pose_transform(source_object_world, target_object_world):
    """计算物体从源位姿到目标位姿的增量变换。
    输入: source_object_world: 形状 (4, 4) 的源物体世界位姿；target_object_world: 形状 (4, 4) 的目标物体世界位姿。
    输出: 返回 4x4 变换 T = T_target_object_world @ inverse(T_source_object_world)。
    失败行为: 任一输入不是有限刚体变换或形状非 (4,4) 时抛 ValueError。
    """
    source = _poses(source_object_world, "source_object_world")
    target = _poses(target_object_world, "target_object_world")
    if source.shape != (4, 4) or target.shape != (4, 4):
        raise ValueError("object poses must each have shape (4, 4)")
    return target @ pose_inverse(source)


def transform_end_effector_targets(source_eef_world, source_object_world, target_object_world):
    """在世界系平移末端目标序列，同时保持其相对物体的位姿不变。
    输入: source_eef_world: 形状 (T, 4, 4) 的源末端目标序列；source_object_world/target_object_world: 各为 (4, 4) 源与目标物体世界位姿。
    输出: 返回形状 (T, 4, 4) 的搬移后目标序列，逐帧为 T_new = O_new @ inv(O_source) @ T_source。
    失败行为: source_eef_world 形状非 (T,4,4) 或任一输入非有限刚体变换时抛 ValueError。
    """
    targets = _poses(source_eef_world, "source_eef_world")
    if targets.ndim != 3:
        raise ValueError("source_eef_world must have shape (T, 4, 4)")
    delta = compute_object_pose_transform(source_object_world, target_object_world)
    return np.einsum("ij,tjk->tik", delta, targets)


def transform_end_effector_targets_per_frame(source_eef_world, transforms):
    """对每帧末端目标左乘各自的刚体变换，用于分段/渐变增广。

    输入:
      · source_eef_world: 形状 (T, 4, 4) 的源世界系末端目标序列。
      · transforms: 形状 (T, 4, 4) 的逐帧左乘变换，例如抓取段用物体增量、搬运段平滑回到单位阵。
    输出: 返回形状 (T, 4, 4) 的目标序列，逐帧为 transforms[t] @ source_eef_world[t]。
    失败行为: 两个输入形状不一致、非有限刚体变换或不是 (T, 4, 4) 时抛 ValueError。
    """
    targets = _poses(source_eef_world, "source_eef_world")
    profiles = _poses(transforms, "transforms")
    if targets.ndim != 3 or targets.shape != profiles.shape:
        raise ValueError("source_eef_world and transforms must both have shape (T, 4, 4)")
    return np.einsum("tij,tjk->tik", profiles, targets)


def base_local_hold_reference(T_world_base, T_world_idle):
    """把闲置臂的一次世界系位姿表达到底盘局部系，作为收姿参考。

    输入: T_world_base 参考时刻实测底盘位姿 4x4；T_world_idle 同一时刻实测闲置末端位姿 4x4。
    输出: ``T_base_idle_ref = inv(T_world_base) @ T_world_idle``。此后按当前实测底盘位姿投影，
        闲置手随车体平移而不被底盘大位移或活动臂旋转甩进障碍。
    失败行为: 位姿非法时抛 ValueError。
    """
    base = _poses(T_world_base, "T_world_base")
    idle = _poses(T_world_idle, "T_world_idle")
    return pose_inverse(base) @ idle


def project_base_local(reference, T_world_base):
    """把底盘局部系位姿按当前实测底盘位姿投影回世界系。

    输入: reference 底盘局部系位姿 4x4（由 ``base_local_hold_reference`` 得到）；T_world_base 当前底盘位姿。
    输出: ``T_world_base @ reference`` 形式的 4x4 世界系目标。
    失败行为: 位姿非法时抛 ValueError。
    """
    base = _poses(T_world_base, "T_world_base")
    return base @ _poses(reference, "reference")


def horizontal_offset_ramp(heights, clearance_z_m, *, ramp_m=0.05):
    """按源末端高度曲线生成水平偏移引入系数（0→1，单调不回退）。

    算法与依据:
      · 手低于安全高度线时系数为 0，让抬升段沿原示范的安全区垂直抬起，避免低空切角蹭碍碍面/桌沿；
      · 越过安全高度线后在 ``ramp_m`` 范围内用 smoothstep 平滑过渡到 1；
      · 对全程取单调累积最大，保证一旦引入水平偏移就不再回退（后续下探到释放点时仍保持完整偏移）。
    输入: heights 形状 (T,) 的源末端高度（m）；clearance_z_m 安全高度线（m）；ramp_m 过渡宽度（m，默认 0.05）。
    输出: 形状 (T,) 的系数数组，取值 [0, 1]。
    失败行为: 高度非一维/非有限、或 ramp_m 非正时抛 ValueError。
    """
    curve = np.asarray(heights, dtype=np.float64).reshape(-1)
    if curve.size == 0:
        raise ValueError("heights 不能为空")
    if not np.all(np.isfinite(curve)):
        raise ValueError("heights 必须为有限值")
    width = float(ramp_m)
    if width <= 0.0:
        raise ValueError("ramp_m 必须为正")
    line = float(clearance_z_m)
    ratio = np.clip((curve - line) / width, 0.0, 1.0)
    smooth = ratio * ratio * (3.0 - 2.0 * ratio)
    return np.maximum.accumulate(smooth)


def piecewise_offset_profile(
    keyframes: Sequence[tuple[int, Sequence[float]]],
    count: int,
) -> np.ndarray:
    """把有序关键帧偏置插值成逐帧 ``(count, 3)`` 平移偏置曲线。

    算法与依据: 相邻关键帧之间用余弦平滑 ``0.5 - 0.5*cos(pi*t)`` 插值，端点处速度为零，
      避免阶跃抖动；首关键帧之前恒取首帧值、末关键帧之后恒取末帧值，从而既能表达
      「抓取前不介入、搬运中恒定、释放前归零」，也能表达任意多段的接近/搬运/入槽偏置。
    输入:
      · keyframes: 有序 ``(step, delta_xyz)`` 序列，步号严格递增且落在 ``[0, count)`` 内。
      · count: 总帧数。
    输出: 形状 (count, 3) 的 float64 平移偏置曲线。
    失败行为: 关键帧为空、步号越界或非严格递增、偏置不是长度 3 的有限向量、``count`` 非正时抛 ValueError。
    """
    if count <= 0:
        raise ValueError("count 必须为正整数")
    steps: list[int] = []
    offsets: list[np.ndarray] = []
    for item in keyframes:
        if len(item) != 2:
            raise ValueError("关键帧必须为 (step, delta_xyz) 二元组")
        step, delta = item
        step = int(step)
        offset = np.asarray(delta, dtype=np.float64).reshape(-1)
        if offset.shape != (3,):
            raise ValueError("关键帧偏置必须是长度 3 的平移向量")
        if not np.all(np.isfinite(offset)):
            raise ValueError("关键帧偏置必须为有限值")
        if not 0 <= step < count:
            raise ValueError(f"关键帧步号越界: {step} 不在 [0, {count}) 内")
        if steps and step <= steps[-1]:
            raise ValueError("关键帧步号必须严格递增")
        steps.append(step)
        offsets.append(offset)
    if not steps:
        raise ValueError("keyframes 至少需要一个关键帧")
    profile = np.repeat(offsets[0][None], count, axis=0)
    for index in range(len(steps) - 1):
        start, end = steps[index], steps[index + 1]
        span = end - start
        for frame in range(start + 1, end):
            t = (frame - start) / span
            weight = 0.5 - 0.5 * float(np.cos(np.pi * t))
            profile[frame] = offsets[index] + weight * (offsets[index + 1] - offsets[index])
        profile[end] = offsets[index + 1]
    profile[steps[-1]:] = offsets[-1]
    return profile


def build_delta_profile(
    source_pose: np.ndarray,
    candidate_pose: np.ndarray,
    grasp_step: int,
    release_step: int | None,
    count: int,
    *,
    place_delta: Any = None,
    pick_end_step: int | None = None,
    place_start_step: int | None = None,
    clearance_z_m: float | None = None,
    source_eef_z: Any = None,
    clearance_ramp_m: float = 0.05,
    offset_keyframes: Sequence[tuple[int, Sequence[float]]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """构造纯平移逐帧左乘变换 D(k)：抓取段对齐新起点，搬运段平滑过渡到目标终点偏移。

    算法与依据:
      · 起点平移增量直接取 ``candidate_pose[:3, 3] - source_pose[:3, 3]``（纯平移差），
        不取 SE(3) 刚体差 ``T_cand @ inv(T_src)`` 的平移列，避免沉降微小倾角乘世界原点杠杆引入厘米级伪平移。
      · 默认 ``place_delta=None`` 时终点偏移为零向量（与旧单端偏移位级一致）；传入 3 维平移向量或 4x4 位姿矩阵时，
        搬运段 ``(grasp_step, release_step]`` 按三次 Hermite 曲线 ``3t² - 2t³`` 从起点增量平滑过渡到 ``place_delta``，
        释放后保持 ``place_delta`` 以便在新落点撤手。
      · 可选两段式走廊保护：指定 ``pick_end_step`` 时起点增量在 ``(grasp_step, pick_end_step]``
        提前平滑归零；指定 ``place_start_step`` 时终点增量仅在 ``(place_start_step, release_step]``
        平滑引入，使中段窄过道搬运严格沿原示范中心线行进而不偏蹭两侧障碍。
    输入:
      · source_pose / candidate_pose: 形状为 (4, 4) 的源与候选物体世界位姿。
      · grasp_step: 抓取步；release_step: 释放步（None 时回落末帧）；count: 总帧数。
      · place_delta: 可选终点平移偏移（长度 3 向量或 4x4 矩阵的平移列），单位 m。
      · pick_end_step: 起点偏移归零步（None 时同 ``release_step``，与旧行为逐位一致）。
      · place_start_step: 终点偏移引入起点步（None 时同 ``grasp_step``，与旧行为逐位一致）。
      · clearance_z_m 与 source_eef_z：同时给出时按源末端高度曲线把**水平分量**乘上 0..1 引入系数
        （低于安全高度线为 0，越线后 0.05 m 内平滑到 1 并单调保持），抬升段仍走原示范安全区，
        避免低空切角碍到碍面/桌沿；垂直分量始终照旧相加。默认 None 时与旧行为位级一致。
      · offset_keyframes：可选分段关键帧偏置曲线，经 ``piecewise_offset_profile`` 插值后
        **叠加**在上面算出的走廊/落点偏移之上（默认 None 时与旧行为逐位一致）。用它可表达
        任意任务的搬运净空、接近爬升或入槽下压，而不必在核心层新增任务味具名参数。
    输出:
      · ``(transforms, delta)``：``transforms`` 形状为 (count, 4, 4)，``delta`` 为起点纯平移刚体变换矩阵。
    失败行为: 位姿或 ``place_delta`` 形状/有限性非法、或阶段步号越界时抛 ValueError。
    """
    src = np.asarray(source_pose, dtype=np.float64)
    cand = np.asarray(candidate_pose, dtype=np.float64)
    if src.shape != (4, 4) or cand.shape != (4, 4) or not (np.all(np.isfinite(src)) and np.all(np.isfinite(cand))):
        raise ValueError("source_pose 与 candidate_pose 必须是有限的 (4, 4) 矩阵")
    translation = cand[:3, 3] - src[:3, 3]
    if place_delta is None:
        end_translation = np.zeros(3, dtype=np.float64)
    else:
        raw_end = np.asarray(place_delta, dtype=np.float64)
        if raw_end.shape == (4, 4):
            end_translation = raw_end[:3, 3].copy()
        elif raw_end.shape == (3,):
            end_translation = raw_end.copy()
        else:
            raise ValueError("place_delta 必须是形状 (3,) 的平移向量或 (4, 4) 矩阵")
        if not np.all(np.isfinite(end_translation)):
            raise ValueError("place_delta 必须为有限值")
    delta = np.eye(4, dtype=np.float64)
    delta[:3, 3] = translation
    if not 0 <= grasp_step < count:
        raise ValueError("grasp_step 越界")
    release = count - 1 if release_step is None else int(release_step)
    if not grasp_step < release < count:
        raise ValueError("release_step 必须晚于 grasp_step 且不越界")
    pick_end = release if pick_end_step is None else int(pick_end_step)
    place_start = grasp_step if place_start_step is None else int(place_start_step)
    if not grasp_step < pick_end <= release:
        raise ValueError("pick_end_step 必须满足 grasp_step < pick_end_step <= release_step")
    if not grasp_step <= place_start < release:
        raise ValueError("place_start_step 必须满足 grasp_step <= place_start_step < release_step")
    transforms = np.repeat(np.eye(4)[None], count, axis=0)
    if pick_end == release and place_start == grasp_step:
        transforms[:grasp_step + 1, :3, 3] = translation
        span = release - grasp_step
        for index in range(grasp_step + 1, release + 1):
            t = (index - grasp_step) / span
            smooth = t * t * (3.0 - 2.0 * t)
            transforms[index, :3, 3] = (1.0 - smooth) * translation + smooth * end_translation
        if release + 1 < count:
            transforms[release + 1:, :3, 3] = end_translation
    else:
        pick_span = pick_end - grasp_step
        place_span = release - place_start
        for index in range(count):
            if index <= grasp_step:
                w_pick = 1.0
            elif index <= pick_end:
                tp = (index - grasp_step) / pick_span
                w_pick = 1.0 - tp * tp * (3.0 - 2.0 * tp)
            else:
                w_pick = 0.0
            if index <= place_start:
                w_place = 0.0
            elif index <= release:
                tq = (index - place_start) / place_span
                w_place = tq * tq * (3.0 - 2.0 * tq)
            else:
                w_place = 1.0
            transforms[index, :3, 3] = w_pick * translation + w_place * end_translation
    if clearance_z_m is not None:
        if source_eef_z is None:
            raise ValueError("给出 clearance_z_m 时必须同时给出 source_eef_z")
        heights = np.asarray(source_eef_z, dtype=np.float64).reshape(-1)
        if heights.shape[0] != count:
            raise ValueError("source_eef_z 长度必须等于 count")
        ramp = horizontal_offset_ramp(heights, clearance_z_m, ramp_m=clearance_ramp_m)
        transforms[:, :2, 3] *= ramp[:, None]
    if offset_keyframes is not None:
        transforms[:, :3, 3] += piecewise_offset_profile(offset_keyframes, count)
    return transforms, delta


ARM_INDEX_BY_NAME: dict[str, int] = {"left": 0, "right": 1}


def _resolve_arm_index(key: int | str, num_arms: int) -> int:
    """把臂名（``'left'``/``'right'``）或整型下标归一化为合法臂索引。"""
    if isinstance(key, str):
        name = key.strip().lower()
        if name not in ARM_INDEX_BY_NAME:
            raise ValueError(f"未知臂名 {key!r}；仅支持 'left' 或 'right'")
        idx = ARM_INDEX_BY_NAME[name]
    elif isinstance(key, (int, np.integer)) and not isinstance(key, bool):
        idx = int(key)
    else:
        raise TypeError(f"臂键必须是 int 或 str，收到 {type(key).__name__}")
    if not 0 <= idx < num_arms:
        raise ValueError(f"臂下标越界: {idx}（总臂数 {num_arms}）")
    return idx


def build_candidate_targets(
    source_targets: np.ndarray,
    transforms: np.ndarray | None = None,
    *,
    arm_transforms: Mapping[int | str, np.ndarray] | None = None,
) -> np.ndarray:
    """构造候选双臂目标，支持双臂共享变换或按臂独立施加不同物体变换。

    算法与依据:
      · 协同搬运同一物体时只传 ``transforms``，左右臂均左乘同一 ``D(k)``；
      · 双臂异步操作不同物体（如右手抓放挪动后的盘子、左手关原位洗碗机门）时传
        ``arm_transforms={"right": D_plate}``，未指定的臂回落到 ``transforms``（为 ``None`` 时保持原位）。
    输入:
      · source_targets: 形状 ``(T, n_arms, 4, 4)`` 的源世界系末端位姿序列。
      · transforms: 可选默认变换 ``(T, 4, 4)``，作用于未在 ``arm_transforms`` 显式指定的臂。
      · arm_transforms: 可选按臂独立变换映射，键为 ``'left'/'right'`` 或臂索引 ``0/1``，值为 ``(T, 4, 4)``。
    输出: 形状 ``(T, n_arms, 4, 4)`` 的候选世界系末端位姿序列。
    失败行为: ``transforms`` 与 ``arm_transforms`` 全为 ``None``、臂键非法或重复映射同一臂时抛 ``ValueError``。
    """
    source = np.asarray(source_targets, dtype=np.float64)
    if source.ndim != 4 or source.shape[2:] != (4, 4):
        raise ValueError(f"source_targets 必须是 (T, n_arms, 4, 4)，收到 {source.shape}")
    if transforms is None and not arm_transforms:
        raise ValueError("transforms 与 arm_transforms 不能同时为空")
    num_arms = int(source.shape[1])
    per_arm: dict[int, np.ndarray] = {}
    if arm_transforms:
        for key, mat in arm_transforms.items():
            idx = _resolve_arm_index(key, num_arms)
            if idx in per_arm:
                raise ValueError(f"arm_transforms 对第 {idx} 臂存在重复定义")
            per_arm[idx] = mat
    arms = []
    for i in range(num_arms):
        mat = per_arm.get(i, transforms)
        if mat is None:
            arms.append(source[:, i].copy())
        else:
            arms.append(transform_end_effector_targets_per_frame(source[:, i], mat))
    return np.stack(arms, axis=1)
