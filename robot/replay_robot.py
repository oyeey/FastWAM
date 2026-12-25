"""数据集回放机器人：用采集的 hdf5 episode 当"机器人"，走与真机相同的转换路径。

用途（训练侧验证）：
- 完整验证 run_episode 链路：图像裁剪/缩放（policy_convert.process_images）、
  state 转换（robot_obs_state）、动作转换（policy_action_to_robot）、
  服务端归一化/反归一化、录制；
- 回放结束后给"执行动作 vs 同帧真值"评分。

hdf5 读取对齐 scripts/data_convert/convert_tienyi_h5_to_lerobot.py。
"""

from __future__ import annotations

import logging
import pathlib
import sys
import threading

import cv2
import h5py
import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import policy_convert as pc  # noqa: E402

logger = logging.getLogger("replay_robot")

ARMS = ("left", "right")
GROUPS = {
    "l_xyz": slice(0, 3),
    "l_rot6d": slice(3, 9),
    "l_gripper": slice(9, 10),
    "r_xyz": slice(10, 13),
    "r_rot6d": slice(13, 19),
    "r_gripper": slice(19, 20),
}
CAMERA_CANDIDATES = {
    "head": ("camera_head", "camera_camera"),
    "left": ("camera_left",),
    "right": ("camera_right",),
}


def find_camera_key(root: h5py.File, candidates: tuple[str, ...]) -> str:
    for key in candidates:
        if f"camera_observations/color_images/{key}" in root:
            return key
    raise KeyError(f"none of {candidates} exist in hdf5")


def _as_jpeg_bytes(blob) -> bytes:
    if isinstance(blob, (bytes, bytearray)):
        return bytes(blob)
    if isinstance(blob, np.ndarray):
        return blob.tobytes()
    if hasattr(blob, "tobytes"):
        return blob.tobytes()
    return bytes(blob)


def read_image_bytes(root: h5py.File, cam_keys: dict[str, str], frame: int) -> dict[str, bytes]:
    out = {}
    for dst, key in cam_keys.items():
        out[dst] = _as_jpeg_bytes(root[f"camera_observations/color_images/{key}"][frame])
    return out


def decode_rgb(jpeg_bytes: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("failed to decode a JPEG frame")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_task_stats(task_name_or_file: str) -> dict:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    candidate = pathlib.Path(task_name_or_file)
    if candidate.suffix in {".yaml", ".yml"} and candidate.exists():
        stats_file = candidate
    else:
        stats_file = repo_root / "scripts" / "data_convert" / "data_stats" / f"{task_name_or_file}.yaml"
        if not stats_file.exists() and candidate.exists():
            stats_file = candidate
    if not stats_file.exists():
        raise FileNotFoundError(f"找不到任务统计文件: {stats_file}")
    with open(stats_file, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_episode_hdf5(task_name: str, episode_id: str) -> pathlib.Path:
    stats = load_task_stats(task_name)
    episodes = stats.get("episodes") or {}
    if episode_id not in episodes:
        raise KeyError(f"episode {episode_id!r} 不在 {task_name} 的 data_stats 中")
    info = episodes[episode_id]
    rel = info["path"]
    if stats.get("data_dir"):
        data_dir = pathlib.Path(stats["data_dir"])
    else:
        sources = stats.get("data_sources") or {}
        source_name = info.get("source")
        if source_name and source_name in sources:
            data_dir = pathlib.Path(sources[source_name]["data_dir"])
        elif len(sources) == 1:
            data_dir = pathlib.Path(next(iter(sources.values()))["data_dir"])
        else:
            raise KeyError(f"episode {episode_id!r} 缺少可用 data_dir/source")
    hdf5 = data_dir / rel / "tienkung_hdf5" / "trajectory.hdf5"
    if not hdf5.exists():
        raise FileNotFoundError(f"hdf5 不存在: {hdf5}")
    return hdf5


class EpisodeReplayRobot:
    """run_episode 机器人协议实现（get_observation/send_action/last_frame/reset/hold/close/done）。

    观测构造与真机一致：原始 640x480 JPEG -> HWC RGB -> process_images（裁剪+resize+CHW）；
    state 由 tcp_pose(xyz+quat x2)+gripper 经 robot_obs_state 得到 16 维。
    """

    def __init__(
        self,
        hdf5_path: str | pathlib.Path,
        image_crop: dict,
        prompt: str,
        fps: int = 30,
        state_history: int = 0,
        time_stride: int = 1,
    ):
        self._h5 = h5py.File(hdf5_path, "r")
        self._cam_keys = {
            dst: find_camera_key(self._h5, candidates) for dst, candidates in CAMERA_CANDIDATES.items()
        }
        puppet = self._h5["puppet"]
        pose_l = puppet["end_effector_left_pose_align/data"][:].astype(np.float64)
        pose_r = puppet["end_effector_right_pose_align/data"][:].astype(np.float64)
        grip_l = puppet["end_effector_left_position_align/data"][:].astype(np.float64)
        grip_r = puppet["end_effector_right_position_align/data"][:].astype(np.float64)
        joint_l = puppet["arm_left_position_align/data"][:].astype(np.float64)
        joint_r = puppet["arm_right_position_align/data"][:].astype(np.float64)

        n = min(len(pose_l), len(pose_r), len(grip_l), len(grip_r), len(joint_l), len(joint_r))
        self._tcp_pose = np.concatenate([pose_l[:n], pose_r[:n]], axis=1)  # (N, 14)
        self._gripper = np.concatenate(
            [grip_l[:n].reshape(-1, 1), grip_r[:n].reshape(-1, 1)], axis=1
        )  # (N, 2)
        self._joints = np.concatenate([joint_l[:n], joint_r[:n]], axis=1)  # (N, 14)
        self._states = np.stack(
            [pc.robot_obs_state(self._tcp_pose[t], self._gripper[t]) for t in range(n)]
        )
        # FastWAM: action[t] = 下一帧绝对位姿的 20 维 rot6d 形式。
        next_tcp = np.empty_like(self._tcp_pose)
        next_grip = np.empty_like(self._gripper)
        next_tcp[:-1] = self._tcp_pose[1:]
        next_grip[:-1] = self._gripper[1:]
        next_tcp[-1] = self._tcp_pose[-1]
        next_grip[-1] = self._gripper[-1]
        self._gt_action = np.stack(
            [pc.robot_state_to_policy(next_tcp[t], next_grip[t]) for t in range(n)]
        )

        self._image_crop = image_crop
        self._prompt = prompt
        self._fps = fps
        self._state_history = state_history
        self._time_stride = int(time_stride)
        if self._time_stride < 1:
            raise ValueError("time_stride 必须 >= 1")
        self._frame = 0
        self._lock = threading.Lock()
        self._last_command: np.ndarray | None = None
        self.executed: list[np.ndarray] = []
        self.exec_frames: list[int] = []

    @property
    def done(self) -> bool:
        with self._lock:
            return self._frame >= len(self._tcp_pose) - 1

    def get_observation(self) -> dict:
        with self._lock:
            frame = self._frame
        jpeg = read_image_bytes(self._h5, self._cam_keys, frame)
        images_rgb = {dst: decode_rgb(buf) for dst, buf in jpeg.items()}
        state = self._states[frame]
        if self._state_history > 0:
            idx = np.clip(
                frame + self._time_stride * np.arange(-self._state_history, 1), 0, len(self._states) - 1
            )
            state = self._states[idx].reshape(-1)
        return {
            "images": pc.process_images(images_rgb, self._image_crop),
            "state": np.asarray(state, dtype=np.float32),
            "prompt": self._prompt,
        }

    def send_action(self, action: np.ndarray) -> None:
        with self._lock:
            frame = self._frame
            tcp = self._tcp_pose[frame]
        command = pc.policy_action_to_robot(action, tcp)
        with self._lock:
            self._last_command = command
            self.executed.append(np.asarray(action, dtype=np.float32))
            self.exec_frames.append(frame)
            self._frame = min(self._frame + self._time_stride, len(self._tcp_pose) - 1)

    def last_frame(self) -> dict:
        with self._lock:
            frame = min(self._frame, len(self._tcp_pose) - 1)
        return {
            "tcp_pose": self._tcp_pose[frame],
            "gripper": self._gripper[frame],
            "joints": self._joints[frame],
            "images_jpeg": read_image_bytes(self._h5, self._cam_keys, frame),
            "robot_command": self._last_command,
        }

    def reset(self) -> None:
        logger.info("[replay] 复位（回到第 0 帧）")

    def hold(self) -> None:
        pass

    def close(self) -> None:
        self._h5.close()

    def score(self) -> dict:
        """执行动作 vs 同帧真值：分组 MAE + 旋转角误差（度）。"""
        executed = np.stack(self.executed)
        gt = self._gt_action[np.asarray(self.exec_frames)]
        out = {}
        for name, sl in GROUPS.items():
            out[f"{name}_mae"] = float(np.abs(executed[:, sl] - gt[:, sl]).mean())
        for side in ("l", "r"):
            sl = GROUPS[f"{side}_rot6d"]
            rp = pc.Rotation.from_matrix(pc.rot6d_to_matrix(executed[:, sl]))
            rg = pc.Rotation.from_matrix(pc.rot6d_to_matrix(gt[:, sl]))
            out[f"{side}_rot_deg"] = float(np.degrees((rp * rg.inv()).magnitude()).mean())
        return out
