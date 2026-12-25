from __future__ import annotations

import numpy as np

TOOL_TRANSLATION = (0.0, 0.0, -0.28)
TOOL_ROTATION = (0.0, 0.0, 0.0, 1.0)


def quat_rotate(q, v):
    qv = np.asarray(q[:3], dtype=float)
    w = float(q[3])
    t = 2.0 * np.cross(qv, v)
    return np.asarray(v, dtype=float) + w * t + np.cross(qv, t)


def quat_multiply(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def tool_from_tcp(tcp_pose, tool_translation=TOOL_TRANSLATION, tool_rotation=TOOL_ROTATION):
    tcp_pose = np.asarray(tcp_pose, dtype=float)
    if tcp_pose.shape != (7,):
        raise ValueError(f"tcp_pose 应为 [x,y,z,qx,qy,qz,qw]，实际形状为 {tcp_pose.shape}")
    pos, quat = tcp_pose[:3], tcp_pose[3:7]
    tool_pos = pos + quat_rotate(quat, tool_translation)
    tool_quat = quat_multiply(quat, tool_rotation)
    return np.concatenate([tool_pos, tool_quat])


def tool_from_dual_tcp(tcp_pose, arm: str, tool_translation=TOOL_TRANSLATION, tool_rotation=TOOL_ROTATION):
    tcp_pose = np.asarray(tcp_pose, dtype=float)
    if tcp_pose.shape != (14,):
        raise ValueError(f"双臂 tcp_pose 应为 14 维，实际形状为 {tcp_pose.shape}")
    if arm == "left":
        arm_tcp = tcp_pose[:7]
    elif arm == "right":
        arm_tcp = tcp_pose[7:14]
    else:
        raise ValueError(f"未知机械臂 {arm!r}，应为 left 或 right")
    return tool_from_tcp(arm_tcp, tool_translation=tool_translation, tool_rotation=tool_rotation)


def quat_conjugate(q):
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=float)


def tcp_from_tool(tool_pose, tool_translation=TOOL_TRANSLATION, tool_rotation=TOOL_ROTATION):
    tool_pose = np.asarray(tool_pose, dtype=float)
    if tool_pose.shape != (7,):
        raise ValueError(f"tool_pose 应为 [x,y,z,qx,qy,qz,qw]，实际形状为 {tool_pose.shape}")
    pos, tool_quat = tool_pose[:3], tool_pose[3:7]
    tcp_quat = quat_multiply(tool_quat, quat_conjugate(tool_rotation))
    tcp_pos = pos - quat_rotate(tcp_quat, tool_translation)
    return np.concatenate([tcp_pos, tcp_quat])


def quat_slerp(q0, q1, t: float):
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    if q0.shape != (4,) or q1.shape != (4,):
        raise ValueError("四元数必须为 4 维 XYZW")
    norm0 = np.linalg.norm(q0)
    norm1 = np.linalg.norm(q1)
    if norm0 == 0 or norm1 == 0:
        raise ValueError("四元数模长不能为 0")
    q0 = q0 / norm0
    q1 = q1 / norm1
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1 = -q1
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        out = q0 + t * (q1 - q0)
        return out / np.linalg.norm(out)
    theta = float(np.arccos(dot))
    if theta < 1e-8:
        return q0.copy()
    return (np.sin((1.0 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)
