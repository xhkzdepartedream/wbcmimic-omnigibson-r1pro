#!/usr/bin/env python
"""R1Pro 模型与动作映射自检（A2–A5）。

A2 输出受控变量/动作表；A3 对比模型 FK 与 OmniGibson 末端位姿；
A4 用中心差分逐列校验解析雅可比；A5 实测官方动作入口（底盘/躯干/双臂/夹爪）。

整个脚本要启动 OmniGibson + Isaac Sim 仿真，最终在 --outdir 下产出检查报告：
每阶段一个 JSON（A2_action_map.json、A3_fk.json、A4_jacobian.json、A5_action_entry.json），
外加汇总 A_summary.json；进程退出码由所有阶段是否 PASS 决定。
A5 的激励幅度与阈值从 configs/checks/robot_model_check.json 读取。

A1（裸相机探测）已废弃：它唯一的结论——相机必须在初始化阶段创建才能渲染几何——
已记录在 A 组交接与文档中。

在工程根目录运行：
    python -m scripts.checks.verify_robot_model --outdir outputs/checks/<name>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

from wbog.config.project_paths import CHECKS, CONFIGS
from wbog.sim.r1pro_check_runtime import CheckSim as Sim
from wbog.sim.r1pro_check_runtime import to_jsonable, to_np
from wbog.geometry.rigid_transforms import (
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
from wbog.media.review_camera import usd_look_at_quat_wxyz
from wbog.media.rgb_video_export import save_rgb_frame as save_rgb
from wbog.robots.r1pro_kinematics import (
    ARM_JOINT_NAMES,
    BASE_JOINT_NAMES,
    Q21_NAMES,
    TRUNK_JOINT_NAMES,
    R1ProKinematicModel as R1ProModel,
)
from wbog.storage.json_files import write_json

def phase_a2(sim, outdir, res):
    r = sim.robot
    info = {"versions": {"python": sys.version.split()[0], "omnigibson": getattr(sim.og, "__version__", None),
                         "og_package": getattr(sim.og, "__file__", None),
                         "numpy": np.__version__, "torch": sim.th.__version__,
                         "isaac_sim": os.environ.get("ISAAC_SIM_VERSION", "6.0.1")},
            "physics_dt": float(sim.og.sim.get_physics_dt()),
            "control_freq": sim.control_freq,
            "control_dt": sim.control_dt,
            "decimation": round(sim.control_dt / float(sim.og.sim.get_physics_dt())),
            "device": str(sim.og.sim.device),
            "grasping_mode": r.grasping_mode,
            "action_normalize": True,
            "action_dim": sim.action_dim,
            "urdf_path": str(r.urdf_path),
            "n_og_joints": sim.n_joint,
            "og_joint_names": sim.joint_names,
            "base_joint_names": list(getattr(r, "base_joint_names", [])),
            "trunk_joint_names": list(getattr(r, "trunk_joint_names", [])),
            "arm_joint_names": to_jsonable(getattr(r, "arm_joint_names", {})),
            "finger_joint_names": to_jsonable(getattr(r, "finger_joint_names", {})),
            "eef_link_names": to_jsonable(r.eef_link_names),
            "controller_order": list(r.controller_order),
            "controller_action_idx": safe(lambda: r.controller_action_idx),
            "base_control_idx": safe(lambda: r.base_control_idx),
            "trunk_control_idx": safe(lambda: r.trunk_control_idx),
            "arm_control_idx": safe(lambda: r.arm_control_idx),
            "gripper_control_idx": safe(lambda: r.gripper_control_idx),
            "joint_position_limits_lower": safe(lambda: r.joint_lower_limits),
            "joint_position_limits_upper": safe(lambda: r.joint_upper_limits),
            "joint_velocity_limits": safe(lambda: r.joint_velocity_limits),
            "joint_position_limits_all": safe(lambda: r.joint_position_limits)}

    ctrl_table = {}
    for group, c in sim.ctrl.items():
        try:
            in_l, in_u, out_l, out_u = sim.limits_for(group)
            olimits = [out_l.tolist(), out_u.tolist()]
        except NotImplementedError:
            in_l, in_u = np.atleast_1d(c["in_limits"]), np.atleast_1d(c["in_limits"])
            olimits = None
        ctrl_table[group] = {
            "type": c["type"],
            "control_type": c["control_type"],
            "motor_type": c["motor_type"],
            "mode": c["mode"],
            "use_delta_commands": c["use_delta_commands"],
            "control_freq": c["control_freq"],
            "command_dim": c["command_dim"],
            "control_dim": c["control_dim"],
            "dof_idx": c["dof_idx"].tolist(),
            "command_input_limits": [np.atleast_1d(in_l).tolist(), np.atleast_1d(in_u).tolist()],
            "command_output_limits": olimits,
            "control_limits_key": c["control_limits_key"],
            "finger_position_limits_reference": c["finger_position_limits_reference"],
            "isaac_kp": c["isaac_kp"],
            "isaac_kd": c["isaac_kd"],
            "group_key": c["group_key"],
        }
    info["controllers"] = ctrl_table

    # 21 个受控速度变量
    model = sim.model
    lower, upper, vel = model.joint_limits()
    rows = []
    axes = {"base_x": "body x", "base_y": "body y", "base_yaw": "body z"}
    for i, name in enumerate(Q21_NAMES):
        if i == 0:
            axis, unit, frame, limit = "x (body)", "m/s", "robot base_link frame", [None, None]
        elif i == 1:
            axis, unit, frame, limit = "y (body)", "m/s", "robot base_link frame", [None, None]
        elif i == 2:
            axis, unit, frame, limit = "z (yaw, body)", "rad/s", "robot base_link frame", [None, None]
        else:
            j = model.joints[name]
            axis, unit, frame = "axis " + np.array2string(j.axis, precision=0), "rad/s", "URDF joint frame"
            limit = [j.lower, j.upper]
        rows.append({"index": i, "name": name, "axis": axis, "unit": unit, "frame": frame,
                     "position_limit": limit, "model_velocity_limit": float(vel[i]) if i >= 3 else None})
    info["q21_variables"] = rows

    # 23 维动作槽位
    slots = []
    start = 0
    for group in r.controller_order:
        c = sim.ctrl[group]
        dim = int(c["command_dim"])
        try:
            in_l, in_u, out_l, out_u = sim.limits_for(group)
            out_l_l, out_u_l = out_l.tolist(), out_u.tolist()
        except NotImplementedError:
            in_l, in_u = np.atleast_1d(c["in_limits"]), np.atleast_1d(c["in_limits"])
            out_l_l = out_u_l = None
        if group == "base":
            semantics = "velocity command [vx, vy, wz] in robot base-link frame; rotated into the " \
                        "canonical frame inside HolonomicBaseJointController._update_goal; absolute rate"
            absolute = "absolute rate (not incremental)"
        elif group == "trunk" or group.startswith("arm"):
            semantics = "absolute joint position targets (JointController, motor_type=position, " \
                        "use_delta_commands=False)"
            absolute = "absolute position"
        else:
            semantics = "gripper command (MultiFingerGripperController, mode=smooth); " \
                        "action -1/+1 spans the controller output limits"
            absolute = "absolute finger command"
        slots.append({
            "group": group, "start": start, "dim": dim, "end": start + dim - 1,
            "controller": c["type"],
            "control_type": c["control_type"],
            "motor_type": c["motor_type"],
            "semantics": semantics, "semantics_kind": absolute,
            "dof_idx": c["dof_idx"].tolist(),
            "input_limits": [np.atleast_1d(in_l).tolist(), np.atleast_1d(in_u).tolist()],
            "output_limits": [out_l_l, out_u_l],
            "output_limits_note": ("controller-internal; MultiFingerGripperController computes its own "
                                   "output limits. Measured behaviour is in A5." if out_l_l is None else None),
            "mapping": "out = out_l + (a - in_l) * (out_u - out_l) / (in_u - in_l)",
        })
        start += dim
    info["action_slots"] = slots
    info["action_slot_sum"] = start
    res["a2"] = info
    checks = {
        "action_dim_23": sim.action_dim == 23,
        "slots_cover_23": start == 23,
        "q21_count_21": len(rows) == 21,
        "gripper_not_in_q21": all("gripper" not in n for n in Q21_NAMES),
        "camera_joints_not_in_q21": all(not n.startswith("camera") for n in Q21_NAMES),
    }
    res["checks"] = checks
    return checks


# --------------------------------------------------------------------------- A3
def phase_a3(sim, outdir, res):
    st0 = sim.read()
    q0 = st0["q"].copy()
    configs = []
    # 1：底盘偏航 0，躯干全零
    configs.append(("cfg1_yaw0_trunk0", st0["base_pos"], np.array([0, 0, 0, 1.0]),
                     np.zeros(7), np.zeros(7), [0.0, 0.0, 0.0, 0.0]))
    # 2：底盘偏航 +30 度，躯干非零
    yaw = np.deg2rad(30.0)
    configs.append(("cfg2_yaw30_trunk_nonzero", st0["base_pos"],
                     np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]),
                     np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                     np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                     [0.25, -0.15, 0.10, 0.35]))
    # 3：底盘偏航 -20 度，躯干非零，双臂有位移
    yaw = np.deg2rad(-20.0)
    configs.append(("cfg3_yaw-20_trunk_arms", st0["base_pos"] + np.array([0.15, -0.10, 0.0]),
                     np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]),
                     np.array([0.15, -0.10, 0.05, 0.20, -0.10, 0.10, -0.15]),
                     np.array([-0.15, 0.10, -0.05, -0.20, 0.10, -0.10, 0.15]),
                     [-0.30, 0.20, -0.10, -0.25]))
    body_idx = sim.trunk_idx + sim.arm_idx["left"] + sim.arm_idx["right"]

    results = []
    offsets = {}
    for name, bpos, bquat, arm_l, arm_r, trunk in configs:
        q_target = q0.copy()
        q_target[sim.trunk_idx] = trunk
        q_target[sim.arm_idx["left"]] = q0[sim.arm_idx["left"]] + arm_l
        q_target[sim.arm_idx["right"]] = q0[sim.arm_idx["right"]] + arm_r
        sim.set_base(bpos, bquat)
        sim.set_body_joints(q_target, body_idx)
        st = sim.read()
        q21 = sim.q21(st)
        fk_eef = sim.model.fk(st["T_world_base"], q21)
        fk_grip = sim.model.fk_gripper(st["T_world_base"], q21)
        entry = {"name": name,
                 "commanded": {"base_pos": np.asarray(bpos).tolist(),
                               "base_quat_wxyz": np.asarray(bquat).tolist(),
                               "trunk": list(trunk), "arm_left_offset": arm_l.tolist(),
                               "arm_right_offset": arm_r.tolist()},
                 "actual": {"base_pos": st["base_pos"].tolist(),
                            "base_quat_xyzw": st["base_quat_xyzw"].tolist(),
                            "base_quat_wxyz": st["base_quat_wxyz"].tolist(),
                            "q21": q21.tolist(), "base_velocity": to_np(sim.robot.get_joint_velocities())[:3].tolist()},
                 "arms": {}}
        for arm in ("left", "right"):
            T_og = st["eef"][arm]
            T_grip_og = st["gripper_link"][arm]
            # 实测 gripper -> eef 的恒定偏移
            off = pose_inv(T_grip_og) @ T_og
            offsets.setdefault(arm, []).append(off)
            model_grip = fk_grip[arm]
            model_eef_with_default_off = fk_eef[arm]
            pos_err_grip = float(np.linalg.norm(model_grip[:3, 3] - T_grip_og[:3, 3]))
            rot_err_grip = rot_angle_between(model_grip[:3, :3], T_grip_og[:3, :3])
            entry["arms"][arm] = {
                "og_eef_pos": T_og[:3, 3].tolist(),
                "og_eef_quat_xyzw": wxyz_to_xyzw(mat_to_pose(T_og)[1]).tolist(),
                "og_gripper_link_pos": T_grip_og[:3, 3].tolist(),
                "model_gripper_link_pos": model_grip[:3, 3].tolist(),
                "gripper_link_pos_err_m": pos_err_grip,
                "gripper_link_rot_err_deg": float(np.rad2deg(rot_err_grip)),
                "model_eef_pos_default_offset": model_eef_with_default_off[:3, 3].tolist(),
                "measured_gripper_to_eef_offset": off.tolist(),
            }
        results.append(entry)

    # 检查偏移是否恒定，并用实测偏移做末端对比
    offset_report = {}
    for arm in ("left", "right"):
        offs = offsets[arm]
        base_off = offs[0]
        dev = [float(np.max(np.abs(o - base_off))) for o in offs[1:]]
        offset_report[arm] = {"measured_first": base_off.tolist(), "max_deviation_other_configs": dev}
    sim.model.eef_offsets = {arm: offsets[arm][0] for arm in ("left", "right")}

    # 用实测偏移重新对比（状态不变：复用最后一次配置读出的结果）
    for entry in results:
        q21 = np.array(entry["actual"]["q21"])
        T_wb = pose_to_mat_xyzw(entry["actual"]["base_pos"], entry["actual"]["base_quat_xyzw"])
        fk_eef = sim.model.fk(T_wb, q21)
        for arm in ("left", "right"):
            T_og = pose_to_mat_xyzw(entry["arms"][arm]["og_eef_pos"], entry["arms"][arm]["og_eef_quat_xyzw"])
            pos_err = float(np.linalg.norm(fk_eef[arm][:3, 3] - T_og[:3, 3]))
            rot_err = rot_angle_between(fk_eef[arm][:3, :3], T_og[:3, :3])
            entry["arms"][arm]["eef_pos_err_m"] = pos_err
            entry["arms"][arm]["eef_rot_err_deg"] = float(np.rad2deg(rot_err))
            entry["arms"][arm]["model_eef_pos"] = fk_eef[arm][:3, 3].tolist()

    res["configs"] = results
    res["eef_offset"] = offset_report
    tol_pos, tol_rot = 1e-3, 0.5
    worst_pos = max(e["arms"][a]["eef_pos_err_m"] for e in results for a in ("left", "right"))
    worst_rot = max(e["arms"][a]["eef_rot_err_deg"] for e in results for a in ("left", "right"))
    worst_grip = max(e["arms"][a]["gripper_link_pos_err_m"] for e in results for a in ("left", "right"))
    checks = {
        "three_configs": len(results) == 3,
        "has_nonzero_base_yaw": any(abs(e["actual"]["base_quat_xyzw"][2]) > 1e-3
                                    for e in results),
        "has_nonzero_trunk": any(np.max(np.abs(e["actual"]["q21"][3:7])) > 1e-6 for e in results),
        "eef_pos_err_within_1mm": worst_pos <= tol_pos,
        "eef_rot_err_within_0.5deg": worst_rot <= tol_rot,
        "urdf_gripper_link_pos_err_within_1mm": worst_grip <= tol_pos,
        "offset_constant": all(max(v["max_deviation_other_configs"] or [0.0]) < 1e-6
                               for v in offset_report.values()),
    }
    res["worst"] = {"eef_pos_err_m": worst_pos, "eef_rot_err_deg": worst_rot,
                    "gripper_link_pos_err_m": worst_grip}
    res["checks"] = checks
    return checks


# --------------------------------------------------------------------------- A4
def phase_a4(sim, outdir, res, eps_rev=1e-4, eps_trans=1e-4):
    st = sim.read()
    q21 = sim.q21(st)
    T_wb = st["T_world_base"]
    J = sim.model.jacobian_eef(T_wb, q21)
    base_pos, base_quat = st["base_pos"].copy(), st["base_quat_xyzw"].copy()
    R_wb = T_wb[:3, :3]

    def fk_with(col, delta):
        """扰动 21 列中的某一列，返回左右两条臂的末端位姿。

        底盘的平移列在 WORLD 坐标系下平移底盘（左乘），因为解析列是 R_wb @ e_body。
        底盘偏航让底盘绕自身原点旋转：底盘位置不变，只有 R_wb 被左乘 Rz(delta)。
        """
        if col < 3:
            T = T_wb.copy()
            if col == 0:
                T[:3, 3] = T_wb[:3, 3] + R_wb[:, 0] * delta
            elif col == 1:
                T[:3, 3] = T_wb[:3, 3] + R_wb[:, 1] * delta
            else:
                c, s = np.cos(delta), np.sin(delta)
                Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                T[:3, :3] = Rz @ R_wb
            return sim.model.fk(T, q21)
        q = q21.copy()
        q[col] += delta
        return sim.model.fk(T_wb, q)

    out = {}
    for arm in ("left", "right"):
        cols = []
        for col in range(21):
            # 步长：底盘的 x/y 用米、偏航用弧度；其余关节都是转动关节
            h = eps_rev if col >= 3 else (eps_trans if col < 2 else eps_rev)
            Tp = fk_with(col, +h)[arm]
            Tm = fk_with(col, -h)[arm]
            v = (Tp[:3, 3] - Tm[:3, 3]) / (2 * h)
            w = rotvec_from_mat(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * h)
            R_we = sim.model.fk(T_wb, q21)[arm][:3, :3]
            v_e = R_we.T @ v
            w_e = R_we.T @ w
            ref_v = J[arm][:3, col]
            ref_w = J[arm][3:, col]
            dv = np.abs(v_e - ref_v)
            dw = np.abs(w_e - ref_w)
            tol_v = 1e-3 + 0.01 * np.abs(ref_v)
            tol_w = 1e-2 + 0.01 * np.abs(ref_w)
            cols.append({
                "col": col, "name": Q21_NAMES[col],
                "J_lin": ref_v.tolist(), "fd_lin": v_e.tolist(),
                "J_ang": ref_w.tolist(), "fd_ang": w_e.tolist(),
                "lin_err_max": float(dv.max()), "lin_tol_max": float(tol_v.max()),
                "ang_err_max": float(dw.max()), "ang_tol_max": float(tol_w.max()),
                "lin_pass": bool(np.all(dv <= tol_v)), "ang_pass": bool(np.all(dw <= tol_w)),
            })
        out[arm] = cols
    res["columns"] = out
    res["eps"] = {"revolute_rad": eps_rev, "translation_m": eps_trans}
    worst_lin = max(c["lin_err_max"] for arm in out for c in out[arm])
    worst_ang = max(c["ang_err_max"] for arm in out for c in out[arm])
    checks = {
        "all_21_columns_two_hands": all(len(out[a]) == 21 for a in out),
        "base_columns_checked": all(any(c["col"] == i for c in out[a]) for i in (0, 1, 2) for a in out),
        "trunk_columns_checked": all(any(c["col"] in (3, 4, 5, 6) for c in out[a]) for a in out),
        "lin_all_pass": all(c["lin_pass"] for a in out for c in out[a]),
        "ang_all_pass": all(c["ang_pass"] for a in out for c in out[a]),
    }
    res["worst"] = {"lin_err_max": worst_lin, "ang_err_max": worst_ang}
    res["checks"] = checks
    return checks


# --------------------------------------------------------------------------- A5
def _base_yaw(T):
    R = T[:3, :3]
    return float(np.arctan2(R[1, 0], R[0, 0]))


def phase_a5(sim, outdir, res, cfg=None):
    cfg = cfg or {}
    v_trans = cfg.get("base_translation_m_s", 0.02)
    w_yaw = cfg.get("base_yaw_rad_s", 0.05)
    dur = cfg.get("duration_s", 1.0)
    dur_max = cfg.get("duration_extend_max_s", 2.0)
    ang_tol = cfg.get("base_angle_err_max_deg", 10.0)
    min_trans = cfg.get("base_min_translation_m", 0.005)
    pulse = cfg.get("joint_pulse_rad", 0.02)
    min_joint = cfg.get("joint_min_change_rad", 0.01)

    n_steps = max(1, int(round(dur * sim.control_freq)))
    out = {}

    def reset_all():
        sim.robot.reset()
        sim.step_sim(3)

    def run_base(vec_body, n=None, hold=None):
        n = n or n_steps
        a = sim.zero_action()
        a[0:3] = sim.normalize("base", vec_body)
        st0 = sim.read()
        sim.act(a, n)
        st1 = sim.read()
        if hold:
            sim.act(sim.zero_action(), hold)
        return st0, st1

    # --- 偏航 = 0 时的底盘平移
    reset_all()
    sim.set_base([0.0, 0.0, 0.0055], [0.0, 0.0, 0.0, 1.0])
    for axis, idx, label in (("x", 0, "base_x_yaw0"), ("y", 1, "base_y_yaw0")):
        reset_all()
        sim.set_base([0.0, 0.0, 0.0055], [0.0, 0.0, 0.0, 1.0])
        vec = np.zeros(3)
        vec[idx] = v_trans
        st0, st1 = run_base(vec, hold=max(1, int(0.3 * sim.control_freq)))
        disp = st1["base_pos"] - st0["base_pos"]
        R0 = st0["T_world_base"][:3, :3]
        cmd_world = (R0 @ np.array([vec[0], vec[1], 0.0]))
        cmd_norm = np.linalg.norm(cmd_world)
        if np.linalg.norm(disp[:2]) > 1e-9 and cmd_norm > 1e-9:
            cosang = float(np.dot(disp[:2], cmd_world[:2]) / (np.linalg.norm(disp[:2]) * cmd_norm))
            ang = float(np.rad2deg(np.arccos(np.clip(cosang, -1, 1))))
        else:
            ang = 180.0
        out[label] = {
            "command_body": vec.tolist(), "command_world": cmd_world.tolist(),
            "n_steps": n_steps, "control_dt": sim.control_dt,
            "base_pos_before": st0["base_pos"].tolist(), "base_pos_after": st1["base_pos"].tolist(),
            "displacement": disp.tolist(), "displacement_norm": float(np.linalg.norm(disp)),
            "displacement_xy_norm": float(np.linalg.norm(disp[:2])),
            "angle_err_deg": ang,
            "pass": bool(ang <= ang_tol and np.linalg.norm(disp[:2]) >= min_trans),
        }

    # --- 底盘偏航
    reset_all()
    sim.set_base([0.0, 0.0, 0.0055], [0.0, 0.0, 0.0, 1.0])
    vec = np.zeros(3)
    vec[2] = w_yaw
    st0, st1 = run_base(vec, hold=max(1, int(0.3 * sim.control_freq)))
    def wrap_pi(a):
        return float((a + np.pi) % (2 * np.pi) - np.pi)

    yaw0 = _base_yaw(st0["T_world_base"])
    yaw1 = _base_yaw(st1["T_world_base"])
    d_yaw = float(np.rad2deg(wrap_pi(yaw1 - yaw0)))
    out["base_yaw"] = {"command_body": vec.tolist(),
                       "yaw_before_deg": float(np.rad2deg(yaw0)),
                       "yaw_after_deg": float(np.rad2deg(yaw1)),
                       "wrapped": True,
                       "delta_yaw_deg": d_yaw, "n_steps": n_steps,
                       "expected_sign_positive": True,
                       "pass": bool(d_yaw > 0.5)}

    # --- 偏航 = 90 度时的底盘 x 方向平移
    reset_all()
    yaw = np.pi / 2
    sim.set_base([0.0, 0.0, 0.0055], [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    vec = np.zeros(3)
    vec[0] = v_trans
    st0, st1 = run_base(vec, hold=max(1, int(0.3 * sim.control_freq)))
    disp = st1["base_pos"] - st0["base_pos"]
    R0 = st0["T_world_base"][:3, :3]
    cmd_world = R0 @ np.array([v_trans, 0.0, 0.0])
    if np.linalg.norm(disp[:2]) > 1e-9:
        cosang = float(np.dot(disp[:2], cmd_world[:2]) / (np.linalg.norm(disp[:2]) * np.linalg.norm(cmd_world[:2])))
        ang = float(np.rad2deg(np.arccos(np.clip(cosang, -1, 1))))
    else:
        ang = 180.0
    out["base_x_yaw90"] = {"command_body": vec.tolist(), "command_world": cmd_world.tolist(),
                           "yaw_at_start_deg": float(np.rad2deg(_base_yaw(st0["T_world_base"]))),
                           "displacement": disp.tolist(), "displacement_norm": float(np.linalg.norm(disp)),
                           "angle_err_deg": ang, "n_steps": n_steps,
                           "pass": bool(ang <= ang_tol and np.linalg.norm(disp[:2]) >= min_trans)}

    # --- 躯干与双臂的位置脉冲
    reset_all()

    def joint_pulse(group, dof_index_in_group, label, sign_hint):
        st0 = sim.read()
        q = st0["q"].copy()
        ctrl = sim.ctrl[group]
        dof_idx = ctrl["dof_idx"].tolist()
        gi = dof_idx[dof_index_in_group]
        lower = to_np(sim.robot.joint_lower_limits)[gi]
        upper = to_np(sim.robot.joint_upper_limits)[gi]
        room_up = upper - q[gi]
        room_down = q[gi] - lower
        sign = 1.0 if room_up >= room_down else -1.0
        target = q[gi] + sign * pulse
        a = sim.zero_action()
        a_idx = 0
        for g in sim.robot.controller_order:
            if g == group:
                break
            a_idx += int(sim.ctrl[g]["command_dim"])
        cur = to_np(sim.robot.get_joint_positions())[dof_idx]
        vals = cur.copy()
        vals[dof_index_in_group] = target
        a[a_idx:a_idx + int(ctrl["command_dim"])] = sim.normalize(group, vals)
        sim.act(a, n_steps)
        st1 = sim.read()
        delta = float(st1["q"][gi] - st0["q"][gi])
        return {
            "group": group, "dof_index_in_group": dof_index_in_group, "og_joint_index": gi,
            "joint_name": sim.joint_names[gi],
            "position_before": float(st0["q"][gi]), "position_target": float(target),
            "position_after": float(st1["q"][gi]), "delta_rad": delta,
            "chosen_direction": "away from nearest limit", "sign": sign,
            "limits": [float(lower), float(upper)],
            "n_steps": n_steps, "control_dt": sim.control_dt,
            "pass": bool(delta * sign >= min_joint),
        }

    out["trunk_joint1"] = joint_pulse("trunk", 0, "trunk_joint1", 1.0)
    out["arm_left_joint1"] = joint_pulse("arm_left", 0, "arm_left_joint1", 1.0)
    out["arm_right_joint1"] = joint_pulse("arm_right", 0, "arm_right_joint1", 1.0)

    # --- 夹爪开合
    reset_all()
    grip_out = {}
    for group in ("gripper_left", "gripper_right"):
        dim = int(sim.ctrl[group]["command_dim"])
        start = 0
        for g in sim.robot.controller_order:
            if g == group:
                break
            start += int(sim.ctrl[g]["command_dim"])
        arm = "left" if group.endswith("left") else "right"
        widths = {}
        for tag, val in (("action_minus1", -1.0), ("action_plus1", 1.0)):
            a = sim.zero_action()
            a[start:start + dim] = val
            sim.act(a, max(2, int(0.5 * sim.control_freq)))
            st = sim.read()
            widths[tag] = {"commanded_action": val,
                           "finger_positions": st["fingers"][arm].tolist(),
                           "gripper_link_pos": st["gripper_link"][arm][:3, 3].tolist()}
        grip_out[group] = widths
    for group, widths in grip_out.items():
        arm = "left" if group.endswith("left") else "right"
        open_a = np.mean(widths["action_minus1"]["finger_positions"])
        open_b = np.mean(widths["action_plus1"]["finger_positions"])
        grip_out[group]["mean_finger_minus1"] = float(open_a)
        grip_out[group]["mean_finger_plus1"] = float(open_b)
        grip_out[group]["finger_travel"] = float(abs(open_b - open_a))
        grip_out[group]["pass"] = bool(abs(open_b - open_a) >= 0.01)
    out["grippers"] = grip_out

    checks = {
        "base_x_yaw0": out["base_x_yaw0"]["pass"],
        "base_y_yaw0": out["base_y_yaw0"]["pass"],
        "base_x_yaw90": out["base_x_yaw90"]["pass"],
        "base_yaw_sign": out["base_yaw"]["pass"],
        "trunk_joint_moves": out["trunk_joint1"]["pass"],
        "arm_left_joint_moves": out["arm_left_joint1"]["pass"],
        "arm_right_joint_moves": out["arm_right_joint1"]["pass"],
        "gripper_left_open_close": grip_out["gripper_left"]["pass"],
        "gripper_right_open_close": grip_out["gripper_right"]["pass"],
    }
    res["tests"] = out
    res["checks"] = checks
    return checks


# --------------------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--phases", default="a2,a3,a4,a5")
    ap.add_argument("--a5-cfg", default=str(CONFIGS / "checks/robot_model_check.json"),
                    help="JSON file with A5 thresholds")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.outdir, "evidence"), exist_ok=True)
    a5_cfg = json.loads(open(args.a5_cfg).read()) if args.a5_cfg else None
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    summary = {"phases": {}}
    t0 = time.time()
    sim = None
    try:
        sim = Sim()
        summary["env"] = {
            "og_import": str(sim.og.__file__),
            "og_version": getattr(sim.og, "__version__", None),
            "urdf_path": str(sim.robot.urdf_path),
            "control_freq": sim.control_freq,
            "control_dt": sim.control_dt,
            "physics_dt": float(sim.og.sim.get_physics_dt()),
            "action_dim": sim.action_dim,
            "n_og_joints": sim.n_joint,
            "joint_names": sim.joint_names,
        }
        for ph in phases:
            t_ph = time.time()
            res = {}
            if ph == "a2":
                checks = phase_a2(sim, args.outdir, res)
                name = "A2_action_map.json"
            elif ph == "a3":
                checks = phase_a3(sim, args.outdir, res)
                name = "A3_fk.json"
            elif ph == "a4":
                checks = phase_a4(sim, args.outdir, res)
                name = "A4_jacobian.json"
            elif ph == "a5":
                checks = phase_a5(sim, args.outdir, res, a5_cfg)
                name = "A5_action_entry.json"
            else:
                raise ValueError(f"unknown phase {ph}")
            payload = {"phase": ph.upper(), "checks": checks,
                       "status": "PASS" if all(checks.values()) else "FAIL",
                       "elapsed_s": time.time() - t_ph, "data": res}
            write_json(os.path.join(args.outdir, name), payload)
            summary["phases"][ph.upper()] = {"status": payload["status"], "checks": checks,
                                             "elapsed_s": payload["elapsed_s"], "file": name}
            print(f"[{ph.upper()}] {payload['status']} {json.dumps(checks)}", flush=True)
    except Exception:  # noqa: BLE001
        summary["traceback"] = traceback.format_exc()
        print(summary["traceback"], flush=True)
    finally:
        summary["elapsed_s"] = time.time() - t0
        try:
            write_json(os.path.join(args.outdir, "A_summary.json"), summary)
        except Exception:  # noqa: BLE001
            pass
        if sim is not None:
            try:
                sim.shutdown()
            except Exception:  # noqa: BLE001
                pass
    ok = all(v["status"] == "PASS" for v in summary["phases"].values()) and "traceback" not in summary
    print(json.dumps(summary.get("phases", {}), indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
