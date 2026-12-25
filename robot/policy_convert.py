"""policy 输入/输出与机器人数据之间的转换（只依赖 numpy/scipy/cv2）。

FastWAM 训练约定（见 scripts/data_convert/convert_tienyi_h5_to_lerobot.py）：
  state  16 维 = 每臂 [xyz(3) + 四元数xyzw(4) + 夹爪(1)] x 2 臂
  action 20 维 = 每臂 [xyz(3) + 旋转6D(6) + 夹爪(1)] x 2 臂
  旋转 6D 为 Zhou 表示：旋转矩阵前两行（与 FastWAM utils/rotation.py 一致）

机器人侧（tienyi pose + absolute_action）：
  指令 16 维 = 每臂 [xyz(3) + 四元数xyzw(4) + 夹爪(1)] x 2 臂

图像：env 输出 {head,left,right} HWC RGB；policy 需要
  {cam_high,cam_left_wrist,cam_right_wrist} CHW uint8 240x320（按任务裁剪后 resize）。
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

CAMERA_MAP = {"head": "cam_high", "left": "cam_left_wrist", "right": "cam_right_wrist"}

# 20 维动作中每臂的布局
ARM_SLICE = {"left": slice(0, 10), "right": slice(10, 20)}
ARMS = ("left", "right")

# 与 configs/data/tienyi.yaml 中 processor Resize size [240, 320] 对齐（H, W）
IMAGE_HW = (240, 320)
STATE_DIM = 16
ACTION_DIM = 20


def quat_to_6d(quat: np.ndarray) -> np.ndarray:
    """四元数 (xyzw) -> 旋转 6D（旋转矩阵前两行）。(..., 4) -> (..., 6)"""
    rot = Rotation.from_quat(np.asarray(quat, dtype=np.float64)).as_matrix()
    return rot[..., :2, :].reshape(rot.shape[:-2] + (6,))


def rot6d_to_matrix(r6: np.ndarray) -> np.ndarray:
    """旋转 6D -> 旋转矩阵，Gram-Schmidt 正交化。(..., 6) -> (..., 3, 3)"""
    r6 = np.asarray(r6, dtype=np.float64)
    a1, a2 = r6[..., :3], r6[..., 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-2)


def rot6d_to_quat(r6: np.ndarray, ref_quat: np.ndarray | None = None) -> np.ndarray:
    """旋转 6D -> 四元数 (xyzw)。

    ref_quat：参考四元数；结果与其点积为负时翻号，保证时间序列符号连续
    （q 与 -q 同姿态，但指令跳号会导致控制器走短弧反向）。
    """
    quat = Rotation.from_matrix(rot6d_to_matrix(r6)).as_quat()
    if ref_quat is not None and np.dot(quat, ref_quat) < 0:
        quat = -quat
    return quat


def robot_obs_state(tcp_pose: np.ndarray, gripper: np.ndarray) -> np.ndarray:
    """env 的 tcp_pose(14) + gripper(2) -> FastWAM policy 输入 state(16)。

    tcp_pose: [左臂 xyz+quat(7), 右臂 xyz+quat(7)]；gripper: [左, 右]
    """
    tcp_pose = np.asarray(tcp_pose, dtype=np.float64)
    gripper = np.asarray(gripper, dtype=np.float64).reshape(-1)
    left = np.concatenate([tcp_pose[:7], [gripper[0]]])
    right = np.concatenate([tcp_pose[7:14], [gripper[1]]])
    return np.concatenate([left, right]).astype(np.float32)


def robot_state_to_policy(tcp_pose: np.ndarray, gripper: np.ndarray) -> np.ndarray:
    """env 的 tcp_pose(14) + gripper(2) -> 20 维动作空间（键盘接管用）。

    注意：发给 FastWAM server 的观测 state 请用 robot_obs_state（16 维 quat）。
    """
    tcp_pose = np.asarray(tcp_pose, dtype=np.float64)
    gripper = np.asarray(gripper, dtype=np.float64)
    out = []
    for i, _ in enumerate(ARMS):
        pose = tcp_pose[i * 7 : (i + 1) * 7]
        out.append(np.concatenate([pose[:3], quat_to_6d(pose[3:7]), [gripper[i]]]))
    return np.concatenate(out).astype(np.float32)


def policy_action_to_robot(action20: np.ndarray, curr_tcp_pose: np.ndarray) -> np.ndarray:
    """模型输出 action(20) -> env 绝对位姿指令(16)。

    curr_tcp_pose 用于四元数符号连续性（相对当前姿态翻号）。
    """
    action20 = np.asarray(action20, dtype=np.float64)
    curr_tcp_pose = np.asarray(curr_tcp_pose, dtype=np.float64)
    out = []
    for i, name in enumerate(ARMS):
        a = action20[ARM_SLICE[name]]
        ref = curr_tcp_pose[i * 7 + 3 : i * 7 + 7]
        quat = rot6d_to_quat(a[3:9], ref_quat=ref)
        gripper = float(np.clip(a[9], 0.0, 1.0))
        out.append(np.concatenate([a[:3], quat, [gripper]]))
    return np.concatenate(out)


def process_images(
    images: dict[str, np.ndarray],
    image_crop: dict,
    image_hw: tuple[int, int] = IMAGE_HW,
) -> dict[str, np.ndarray]:
    """env 图像 {head,left,right} HWC RGB -> policy 输入 {cam_*} CHW uint8（裁剪+resize）。"""
    height, width = int(image_hw[0]), int(image_hw[1])
    out = {}
    for key, dest in CAMERA_MAP.items():
        img = np.asarray(images[key])
        (y0, y1), (x0, x1) = image_crop[key]
        img = cv2.resize(img[y0:y1, x0:x1], (width, height), interpolation=cv2.INTER_LINEAR)
        out[dest] = np.moveaxis(img, -1, 0)
    return out
