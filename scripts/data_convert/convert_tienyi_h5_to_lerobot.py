"""Convert Tienyi dual-arm HDF5 episodes into FastWAM's LeRobot v2.1 layout.

Raw layout (one file per episode):

    <root>/<task>/<date>[ _fail]/<batch>/<robot>/ep-*/tienkung_hdf5/trajectory.hdf5

Written layout (codebase_version v2.1, videos + parquet):

    <dst>/
      data/chunk-000/episode_000000.parquet
      meta/{info.json,episodes.jsonl,episodes_stats.jsonl,tasks.jsonl,stats.json}
      videos/chunk-000/observation.images.{cam_high,cam_left_wrist,cam_right_wrist}/episode_000000.mp4

FastWAM maps shape_meta keys as follows (see base_lerobot_dataset.py):

    cam_high        -> observation.images.cam_high
    cam_left_wrist  -> observation.images.cam_left_wrist
    cam_right_wrist -> observation.images.cam_right_wrist
    action.default  -> action                  # shape (20,)
    state.default   -> observation.state       # shape (16,)

state is a 16-D absolute EE pose in quaternion form:

    [left xyz, left xyzw, left gripper, right xyz, right xyzw, right gripper]

action is a 20-D absolute EE pose in rotation-6D form (Zhou, first two
rotation-matrix rows, matching FastWAM utils/rotation.py):

    [left xyz, left rot6d, left gripper, right xyz, right rot6d, right gripper]

state[t] is the puppet *_align sample at camera frame t.
action[t] is the 6D form of the same pose at frame t+1 (absolute target).
The last frame repeats the previous action so every camera frame has a row.

Per-task conversion uses `task.json` for data sources and writes
`./data/tienyi/<task>`. Shared training config `configs/data/tienyi.yaml`
then crops each camera with the boxes from `image_crop.json`.

Run `scan_data_stats.py` first. Conversion reads
`scripts/data_convert/data_stats/<task>.yaml` and keeps success episodes
whose qc is in `--qc-list` (default `[2]`). `episode_id` is the `ep-*`
directory name and is written to `meta/episodes.jsonl`.

Episodes are converted in parallel. Each worker writes that episode's
parquet and three mp4 files; the main process then writes `meta/`.
If `--dst` already exists, conversion resumes: complete episodes are kept,
incomplete parquet/video files are rewritten, and `meta/` is rebuilt.
Pass `--overwrite` to delete the destination and start over.

After conversion, set action raw_shape to 20 and state raw_shape to 16,
keep action_output_dim / proprio_output_dim at 20 / 16, point dataset_dirs
at this output, and clear pretrained_norm_stats so stats are recomputed.
Then rerun scripts/precompute_text_embeds.py.

Pass `--lerobot-dir` to copy `action_quality` from a matching OpenPI dataset.

启动方式
python scripts/data_convert/scan_data_stats.py --task install_handle
python scripts/data_convert/convert_tienyi_h5_to_lerobot.py --task install_handle --num-workers 16
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import av
import cv2
import datasets
import h5py
import numpy as np
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fastwam.datasets.lerobot.lerobot.datasets.compute_stats import compute_episode_stats  # noqa: E402
from fastwam.datasets.lerobot.lerobot.datasets.utils import (  # noqa: E402
    DEFAULT_CHUNK_SIZE,
    DEFAULT_FEATURES,
    DEFAULT_PARQUET_PATH,
    DEFAULT_VIDEO_PATH,
    append_jsonlines,
    get_hf_features_from_features,
    load_info,
    write_episode,
    write_episode_stats,
    write_info,
)
from fastwam.datasets.lerobot.lerobot.datasets.video_utils import get_video_info  # noqa: E402
from fastwam.datasets.lerobot.lerobot.lerobot_dataset import LeRobotDatasetMetadata  # noqa: E402

FPS = 30
IMAGE_HW = (480, 640)  # H, W. Matches camera_color_resolution in the HDF5.
ACTION_QUALITY_KEY = "action_quality"
POSE_MATCH_TOL_M = 0.01
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scan_data_stats import (  # noqa: E402
    load_task_registry,
    normalize_data_sources,
    resolve_episode_source,
)

TASK_CONFIG_PATH = SCRIPT_DIR / "task.json"
DATA_STATS_DIR = SCRIPT_DIR / "data_stats"
DEFAULT_NUM_WORKERS = min(32, os.cpu_count() or 1)
DEFAULT_QC_LIST = [2]
CONVERSION_PLAN_NAME = "conversion_plan.json"
CAMERAS = (
    ("cam_high", ("camera_head", "camera_camera")),
    ("cam_left_wrist", ("camera_left",)),
    ("cam_right_wrist", ("camera_right",)),
)
STATE_NAMES = [
    "left_x",
    "left_y",
    "left_z",
    "left_qx",
    "left_qy",
    "left_qz",
    "left_qw",
    "left_gripper",
    "right_x",
    "right_y",
    "right_z",
    "right_qx",
    "right_qy",
    "right_qz",
    "right_qw",
    "right_gripper",
]
ACTION_NAMES = [
    "left_x",
    "left_y",
    "left_z",
    "left_rot6d_0",
    "left_rot6d_1",
    "left_rot6d_2",
    "left_rot6d_3",
    "left_rot6d_4",
    "left_rot6d_5",
    "left_gripper",
    "right_x",
    "right_y",
    "right_z",
    "right_rot6d_0",
    "right_rot6d_1",
    "right_rot6d_2",
    "right_rot6d_3",
    "right_rot6d_4",
    "right_rot6d_5",
    "right_gripper",
]


def _as_text(value) -> str:
    value = value[()] if hasattr(value, "dtype") else value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        value = value.item() if value.shape == () else value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value).strip()


def _aligned(group, key: str, dtype=np.float32) -> np.ndarray:
    node = group[key]
    if isinstance(node, h5py.Group):
        node = node["data"]
    return np.asarray(node, dtype=dtype)


def _continuous_quaternions(poses: np.ndarray) -> np.ndarray:
    """Normalize xyzw quaternions and remove adjacent q / -q sign flips.

    Same algorithm as h5_lerobot_converter._continuous_quaternions.
    poses is (T, 7): xyz + xyzw.
    """
    poses = np.asarray(poses, dtype=np.float64).copy()
    for index in range(len(poses)):
        quaternion = poses[index, 3:7]
        norm = np.linalg.norm(quaternion)
        if norm < 1e-8:
            raise ValueError("proprio quaternion norm is too small")
        quaternion = quaternion / norm
        if index and np.dot(poses[index - 1, 3:7], quaternion) < 0:
            quaternion = -quaternion
        poses[index, 3:7] = quaternion
    return poses


def _quat_xyzw_to_matrix(quaternions: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternions to rotation matrices. Matches scipy from_quat."""
    quaternions = np.asarray(quaternions, dtype=np.float64)
    x, y, z, w = np.moveaxis(quaternions, -1, 0)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    matrix = np.empty(quaternions.shape[:-1] + (3, 3), dtype=np.float64)
    matrix[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    matrix[..., 0, 1] = 2.0 * (xy - wz)
    matrix[..., 0, 2] = 2.0 * (xz + wy)
    matrix[..., 1, 0] = 2.0 * (xy + wz)
    matrix[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    matrix[..., 1, 2] = 2.0 * (yz - wx)
    matrix[..., 2, 0] = 2.0 * (xz - wy)
    matrix[..., 2, 1] = 2.0 * (yz + wx)
    matrix[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return matrix


def _matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    """Zhou 6D: first two rotation-matrix rows, matching FastWAM utils/rotation.py."""
    return matrix[..., :2, :].reshape(matrix.shape[:-2] + (6,)).copy()


def _arm_pose_to_action_6d(pose: np.ndarray, gripper: np.ndarray) -> np.ndarray:
    rotation_6d = _matrix_to_rotation_6d(_quat_xyzw_to_matrix(pose[:, 3:7]))
    return np.concatenate((pose[:, :3], rotation_6d, gripper), axis=-1)


def _state16_to_action20(state: np.ndarray) -> np.ndarray:
    left = _arm_pose_to_action_6d(state[:, :7], state[:, 7:8])
    right = _arm_pose_to_action_6d(state[:, 8:15], state[:, 15:16])
    action = np.concatenate((left, right), axis=-1)
    if action.shape[1] != len(ACTION_NAMES):
        raise ValueError(f"expected action dim {len(ACTION_NAMES)}, got {action.shape}")
    return action.astype(np.float32)


def _decode_bgr(blob) -> np.ndarray:
    if isinstance(blob, np.ndarray) and blob.dtype == np.uint8 and blob.ndim == 1:
        buf = blob
    elif isinstance(blob, (bytes, bytearray)):
        buf = np.frombuffer(blob, dtype=np.uint8)
    else:
        raw = blob.tobytes() if hasattr(blob, "tobytes") else bytes(blob)
        buf = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("failed to decode a JPEG frame")
    if image.shape[:2] != IMAGE_HW:
        image = cv2.resize(image, (IMAGE_HW[1], IMAGE_HW[0]), interpolation=cv2.INTER_AREA)
    return image


def _instruction(
    h5_path: Path, root: h5py.File, task_description: str | None = None
) -> str:
    """Return the language instruction saved as the dataset task.

    `--task` conversion always uses `task.json` `task_description`.
    HDF5 `metadata/language_instruction` is only a fallback when that text
    is missing.
    """
    if task_description:
        return task_description
    language = ""
    if "metadata/language_instruction" in root:
        language = _as_text(root["metadata/language_instruction"])
    if language and language.lower() not in {"test01", "test", "none", "null"}:
        return language
    task_dir = h5_path.parents[5].name if len(h5_path.parents) > 5 else h5_path.parent.name
    coarse = task_dir.replace("_", " ").replace("-", " ")
    return " ".join(coarse.split())


def filter_qc(episodes: list[dict], qc_list: list[int]) -> list[dict]:
    allowed = set(qc_list)
    return [episode for episode in episodes if episode["qc"] in allowed]


def qc_counts(episodes: list[dict]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for episode in episodes:
        counts[episode["qc"]] = counts.get(episode["qc"], 0) + 1
    return dict(sorted(counts.items()))


def load_stats_episodes(task_name: str, stats_dir: Path) -> dict:
    stats_path = stats_dir / f"{task_name}.yaml"
    if not stats_path.exists():
        raise SystemExit(
            f"missing {stats_path}. Run: python scripts/data_convert/scan_data_stats.py --task {task_name}"
        )
    stats_doc = yaml.safe_load(stats_path.read_text()) or {}
    episodes = stats_doc.get("episodes") or {}
    if not episodes:
        raise SystemExit(f"{stats_path} has no episodes")
    return episodes


def episodes_from_stats(task_info: dict, stats_episodes: dict) -> list[dict]:
    sources = normalize_data_sources(task_info)
    episodes = []
    for episode_id, info in sorted(stats_episodes.items(), key=lambda item: item[1].get("path", "")):
        source_name, source = resolve_episode_source(sources, info, episode_id)
        task_dir = Path(source["data_dir"])
        relative_parts = Path(info["path"]).parts
        excluded = set(source.get("excluded_folders") or [])
        if any(part in excluded for part in relative_parts):
            continue
        hdf5 = task_dir / info["path"] / "tienkung_hdf5" / "trajectory.hdf5"
        episodes.append(
            {
                "episode_id": episode_id,
                "source": source_name,
                "h5_path": hdf5,
                "fail": bool(info.get("fail", False)),
                "qc": int(info.get("qc", 0)),
            }
        )
    return episodes


def filter_episodes(episodes: list[dict], include_fail: bool, qc_list: list[int]) -> list[dict]:
    kept = []
    for episode in episodes:
        if episode["fail"] and not include_fail:
            continue
        kept.append(episode)
    return filter_qc(kept, qc_list)


def resolve_camera_key(root: h5py.File, candidates: tuple[str, ...]) -> str:
    for key in candidates:
        if f"camera_observations/color_images/{key}" in root:
            return key
    raise KeyError(f"none of {candidates} exist in hdf5")


def build_features(include_action_quality: bool = False) -> dict:
    features = {
        "action": {
            "dtype": "float32",
            "shape": (len(ACTION_NAMES),),
            "names": ACTION_NAMES,
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (len(STATE_NAMES),),
            "names": STATE_NAMES,
        },
    }
    for cam_key, _hdf5_keys in CAMERAS:
        features[f"observation.images.{cam_key}"] = {
            "dtype": "video",
            "shape": (IMAGE_HW[0], IMAGE_HW[1], 3),
            "names": ["height", "width", "channels"],
        }
    if include_action_quality:
        features[ACTION_QUALITY_KEY] = {
            "dtype": "int64",
            "shape": (1,),
            "names": None,
        }
    return features


def dataset_features(include_action_quality: bool = False) -> dict:
    return {**build_features(include_action_quality), **DEFAULT_FEATURES}


def source_lerobot_has_action_quality(lerobot_dir: Path) -> bool:
    info_path = lerobot_dir / "meta" / "info.json"
    if not info_path.is_file():
        return False
    info = json.loads(info_path.read_text())
    return ACTION_QUALITY_KEY in (info.get("features") or {})


def source_episode_parquet(lerobot_dir: Path, episode_index: int) -> Path:
    return lerobot_dir / DEFAULT_PARQUET_PATH.format(
        episode_chunk=episode_index // DEFAULT_CHUNK_SIZE,
        episode_index=episode_index,
    )


def load_source_action_quality(parquet_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not parquet_path.is_file():
        raise FileNotFoundError(f"missing source parquet: {parquet_path}")
    table = pq.read_table(parquet_path, columns=[ACTION_QUALITY_KEY, "observation.state"])
    quality = np.asarray(table.column(ACTION_QUALITY_KEY).to_pylist(), dtype=np.int64)
    state = np.stack(table.column("observation.state").to_pylist()).astype(np.float64)
    if quality.ndim != 1 or len(quality) != len(state):
        raise ValueError(f"{parquet_path} action_quality length mismatch")
    return quality, state


def _source_xyz(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if state.shape[1] >= 20:
        return state[:, :3], state[:, 10:13]
    if state.shape[1] >= 16:
        return state[:, :3], state[:, 8:11]
    raise ValueError(f"unsupported source state dim {state.shape}")


def load_source_episode_index(lerobot_dir: Path) -> dict[str, int]:
    meta_path = lerobot_dir / "conversion_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing {meta_path}")
    meta = json.loads(meta_path.read_text())
    mapping = {}
    for episode_id, info in (meta.get("episodes") or {}).items():
        if "episode_index" not in info:
            raise ValueError(f"{meta_path} episode {episode_id} is missing episode_index")
        mapping[episode_id] = int(info["episode_index"])
    return mapping


def attach_action_quality(job: dict, lerobot_dir: Path, source_episode_index: int) -> dict:
    parquet_path = source_episode_parquet(lerobot_dir, source_episode_index)
    if not parquet_path.is_file():
        raise FileNotFoundError(
            f"missing action_quality parquet for {job['episode_id']}: {parquet_path}"
        )
    job["include_action_quality"] = True
    job["action_quality_parquet"] = str(parquet_path)
    job["source_episode_index"] = int(source_episode_index)
    return job


def align_action_quality(
    quality: np.ndarray,
    source_state: np.ndarray,
    ee_state: np.ndarray,
    n: int,
) -> np.ndarray:
    """Map source action_quality onto the converted frames.

    Equal lengths are copied by index. If the source episode was idle-trimmed,
    keep a monotone pose match and fill dropped frames with the previous label.
    """
    quality = np.asarray(quality, dtype=np.int64)
    full_n = len(ee_state)
    if len(quality) == full_n:
        return quality[:n].copy()
    left_src, right_src = _source_xyz(np.asarray(source_state, dtype=np.float64))
    left_h5 = ee_state[:n, :3]
    right_h5 = ee_state[:n, 8:11]
    aligned = np.empty((n,), dtype=np.int64)
    src_i = 0
    last = int(quality[0])
    for frame_i in range(n):
        if src_i < len(quality):
            dist = max(
                float(np.linalg.norm(left_h5[frame_i] - left_src[src_i])),
                float(np.linalg.norm(right_h5[frame_i] - right_src[src_i])),
            )
            if dist <= POSE_MATCH_TOL_M:
                last = int(quality[src_i])
                src_i += 1
        aligned[frame_i] = last
    if src_i == 0:
        raise ValueError("failed to match any source action_quality frames")
    if n >= full_n and src_i != len(quality):
        raise ValueError(
            f"aligned {src_i}/{len(quality)} action_quality frames onto {n} converted frames"
        )
    return aligned


def _ee_state(root: h5py.File) -> np.ndarray:
    """16-D absolute EE state: left xyz+xyzw+gripper, then the right arm."""
    puppet = root["puppet"]
    left_pose = _continuous_quaternions(
        _aligned(puppet, "end_effector_left_pose_align", dtype=np.float64)
    )
    right_pose = _continuous_quaternions(
        _aligned(puppet, "end_effector_right_pose_align", dtype=np.float64)
    )
    left_grip = _aligned(puppet, "end_effector_left_position_align", dtype=np.float64).reshape(-1, 1)
    right_grip = _aligned(puppet, "end_effector_right_position_align", dtype=np.float64).reshape(-1, 1)
    n = min(len(left_pose), len(right_pose), len(left_grip), len(right_grip))
    state = np.concatenate(
        [left_pose[:n], left_grip[:n], right_pose[:n], right_grip[:n]], axis=-1
    )
    if state.shape[1] != len(STATE_NAMES):
        raise ValueError(f"expected state dim {len(STATE_NAMES)}, got {state.shape}")
    return state.astype(np.float32)


def _episode_length(root: h5py.File, max_frames: int | None) -> tuple[int, dict[str, str]]:
    ee_state = _ee_state(root)
    n = len(ee_state)
    camera_keys = {
        cam_key: resolve_camera_key(root, hdf5_keys) for cam_key, hdf5_keys in CAMERAS
    }
    for hdf5_key in camera_keys.values():
        n = min(n, len(root[f"camera_observations/color_images/{hdf5_key}"]))
    if max_frames is not None:
        n = min(n, max_frames)
    if n < 2:
        raise ValueError(f"episode has only {n} aligned frames")
    return n, camera_keys


def _episode_chunk(episode_index: int) -> int:
    return episode_index // DEFAULT_CHUNK_SIZE


def _parquet_path(dst: Path, episode_index: int) -> Path:
    return dst / DEFAULT_PARQUET_PATH.format(
        episode_chunk=_episode_chunk(episode_index),
        episode_index=episode_index,
    )


def _video_path(dst: Path, episode_index: int, video_key: str) -> Path:
    return dst / DEFAULT_VIDEO_PATH.format(
        episode_chunk=_episode_chunk(episode_index),
        video_key=video_key,
        episode_index=episode_index,
    )


class _StreamingVideoWriter:
    """Encode BGR frames to mp4 without writing intermediate JPEGs."""

    def __init__(self, path: Path, fps: int, vcodec: str, thread_count: int):
        if vcodec not in {"h264", "hevc", "libsvtav1"}:
            raise ValueError(f"unsupported codec {vcodec}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.container = av.open(str(path), "w")
        self.stream = self.container.add_stream(vcodec, fps, options={"g": "2", "crf": "30"})
        self.stream.pix_fmt = "yuv420p"
        self.stream.width = IMAGE_HW[1]
        self.stream.height = IMAGE_HW[0]
        self.stream.thread_count = max(1, thread_count)

    def write_bgr(self, bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        packet = self.stream.encode(frame)
        if packet:
            self.container.mux(packet)

    def close(self) -> None:
        packet = self.stream.encode()
        if packet:
            self.container.mux(packet)
        self.container.close()
        if not self.path.exists():
            raise OSError(f"video encoding failed: {self.path}")


def _init_worker() -> None:
    cv2.setNumThreads(1)
    logging.getLogger("libav").setLevel(av.logging.ERROR)
    av.logging.set_level(av.logging.ERROR)


def probe_episode(job: dict) -> dict:
    h5_path = Path(job["h5_path"])
    with h5py.File(h5_path, "r") as root:
        task = _instruction(h5_path, root, job["task_description"])
        n, _camera_keys = _episode_length(root, job["max_frames"])
    return {
        "h5_path": str(h5_path),
        "episode_id": job["episode_id"],
        "n": n,
        "tags": [task],
        "episode_tasks": [task],
    }


def convert_episode_job(job: dict) -> dict:
    h5_path = Path(job["h5_path"])
    dst = Path(job["dst"])
    episode_index = int(job["episode_index"])
    index_start = int(job["index_start"])
    fps = int(job["fps"])
    max_frames = job["max_frames"]
    task_description = job["task_description"]
    task_to_index = job["task_to_index"]
    encoder_threads = int(job["encoder_threads"])

    with h5py.File(h5_path, "r") as root:
        task = _instruction(h5_path, root, task_description)
        ee_state = _ee_state(root)
        n, camera_keys = _episode_length(root, max_frames)
        if n != int(job["n"]):
            raise ValueError(f"{h5_path} frame count changed from {job['n']} to {n}")

        state = ee_state[:n]
        next_state = np.empty_like(state)
        next_state[:-1] = ee_state[1:n]
        next_state[-1] = next_state[-2]
        action = _state16_to_action20(next_state)
        action_quality = None
        if job.get("include_action_quality"):
            quality, source_state = load_source_action_quality(Path(job["action_quality_parquet"]))
            action_quality = align_action_quality(quality, source_state, ee_state, n)

        writers = {
            cam_key: _StreamingVideoWriter(
                _video_path(dst, episode_index, f"observation.images.{cam_key}"),
                fps=fps,
                vcodec=job["vcodec"],
                thread_count=encoder_threads,
            )
            for cam_key, _hdf5_key in CAMERAS
        }
        try:
            for frame_index in range(n):
                for cam_key, hdf5_key in camera_keys.items():
                    bgr = _decode_bgr(root[f"camera_observations/color_images/{hdf5_key}"][frame_index])
                    writers[cam_key].write_bgr(bgr)
        finally:
            for writer in writers.values():
                writer.close()

    task_index = task_to_index[task]
    episode_buffer = {
        "action": action,
        "observation.state": state,
        "timestamp": (np.arange(n, dtype=np.float32) / float(fps)),
        "frame_index": np.arange(n, dtype=np.int64),
        "episode_index": np.full((n,), episode_index, dtype=np.int64),
        "index": np.arange(index_start, index_start + n, dtype=np.int64),
        "coarse_task_index": np.full((n,), task_index, dtype=np.int64),
        "task_index": np.full((n,), task_index, dtype=np.int64),
        "coarse_quality_index": np.full((n,), task_index, dtype=np.int64),
        "quality_index": np.full((n,), task_index, dtype=np.int64),
    }
    include_action_quality = bool(job.get("include_action_quality"))
    if include_action_quality:
        if action_quality is None:
            raise ValueError(f"{h5_path} is missing aligned action_quality")
        episode_buffer[ACTION_QUALITY_KEY] = action_quality
    features = dataset_features(include_action_quality)
    hf_features = get_hf_features_from_features(features)
    parquet_path = _parquet_path(dst, episode_index)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    ep_dataset = datasets.Dataset.from_dict(
        {key: episode_buffer[key] for key in hf_features},
        features=hf_features,
        split="train",
    )
    ep_dataset.to_parquet(parquet_path)

    stats = compute_episode_stats(episode_buffer, features, is_compute_episode_stats_image=False)
    return {
        "episode_index": episode_index,
        "length": n,
        "tasks": [task],
        "stats": stats,
        "raw_file_name": str(h5_path),
        "episode_id": job["episode_id"],
    }


def _video_frame_count(path: Path) -> int | None:
    if not path.is_file() or path.stat().st_size <= 0:
        return None
    try:
        with av.open(str(path), "r") as container:
            stream = container.streams.video[0]
            if stream.frames:
                return int(stream.frames)
            return sum(1 for packet in container.demux(stream) if packet.dts is not None)
    except Exception:
        return None


def episode_outputs_complete(
    dst: Path,
    episode_index: int,
    expected_n: int,
    expected_index_start: int,
    include_action_quality: bool,
) -> bool:
    parquet_path = _parquet_path(dst, episode_index)
    if not parquet_path.is_file():
        return False
    try:
        table = pq.read_table(parquet_path)
    except Exception:
        return False
    if table.num_rows != int(expected_n):
        return False
    try:
        if int(table.column("episode_index")[0].as_py()) != int(episode_index):
            return False
        if int(table.column("index")[0].as_py()) != int(expected_index_start):
            return False
    except Exception:
        return False
    has_quality = ACTION_QUALITY_KEY in table.column_names
    if bool(include_action_quality) != has_quality:
        return False
    for cam_key, _hdf5_keys in CAMERAS:
        video_path = _video_path(dst, episode_index, f"observation.images.{cam_key}")
        if _video_frame_count(video_path) != int(expected_n):
            return False
    return True


def remove_episode_outputs(dst: Path, episode_index: int) -> None:
    paths = [_parquet_path(dst, episode_index)]
    for cam_key, _hdf5_keys in CAMERAS:
        paths.append(_video_path(dst, episode_index, f"observation.images.{cam_key}"))
    for path in paths:
        if path.exists():
            path.unlink()


def inspect_converted_episode(job: dict) -> dict:
    complete = episode_outputs_complete(
        Path(job["dst"]),
        int(job["episode_index"]),
        int(job["n"]),
        int(job["index_start"]),
        bool(job.get("include_action_quality")),
    )
    return {
        "episode_index": int(job["episode_index"]),
        "complete": complete,
        "h5_path": job["h5_path"],
        "episode_id": job["episode_id"],
    }


def _parquet_column_to_numpy(table, key: str) -> np.ndarray:
    values = table.column(key).to_pylist()
    array = np.asarray(values)
    if key in {"action", "observation.state"}:
        return np.stack(values).astype(np.float32)
    if key == ACTION_QUALITY_KEY:
        return np.asarray(values, dtype=np.int64).reshape(-1)
    if array.dtype == object:
        return np.asarray(values)
    return array


def load_converted_episode_result(job: dict, probe: dict) -> dict:
    dst = Path(job["dst"])
    episode_index = int(job["episode_index"])
    parquet_path = _parquet_path(dst, episode_index)
    table = pq.read_table(parquet_path)
    include_action_quality = bool(job.get("include_action_quality"))
    episode_buffer = {
        key: _parquet_column_to_numpy(table, key)
        for key in table.column_names
        if key in dataset_features(include_action_quality)
    }
    features = dataset_features(include_action_quality)
    stats = compute_episode_stats(episode_buffer, features, is_compute_episode_stats_image=False)
    return {
        "episode_index": episode_index,
        "length": int(table.num_rows),
        "tasks": list(probe["episode_tasks"]),
        "stats": stats,
        "raw_file_name": str(job["h5_path"]),
        "episode_id": job["episode_id"],
    }


def conversion_plan_path(dst: Path) -> Path:
    return dst / "meta" / CONVERSION_PLAN_NAME


def build_conversion_plan(
    convert_jobs: list[dict],
    fps: int,
    max_frames: int | None,
    include_action_quality: bool,
) -> dict:
    return {
        "fps": int(fps),
        "max_frames": max_frames,
        "include_action_quality": bool(include_action_quality),
        "episodes": [
            {
                "episode_index": int(job["episode_index"]),
                "episode_id": job["episode_id"],
                "h5_path": job["h5_path"],
                "n": int(job["n"]),
                "index_start": int(job["index_start"]),
            }
            for job in convert_jobs
        ],
    }


def write_conversion_plan(dst: Path, plan: dict) -> None:
    path = conversion_plan_path(dst)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")


def _episode_ids_from_jsonl(path: Path) -> list[str] | None:
    if not path.is_file():
        return None
    episode_ids = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        episode_id = item.get("episode_id")
        if not episode_id:
            return None
        episode_ids.append(str(episode_id))
    return episode_ids


def assert_resume_compatible(dst: Path, plan: dict) -> None:
    info = load_info(dst)
    if int(info.get("fps", -1)) != int(plan["fps"]):
        raise SystemExit(
            f"{dst} fps={info.get('fps')} does not match current fps={plan['fps']}. "
            "Pass --overwrite to rebuild."
        )
    has_quality = ACTION_QUALITY_KEY in (info.get("features") or {})
    if bool(has_quality) != bool(plan["include_action_quality"]):
        raise SystemExit(
            f"{dst} action_quality={has_quality} does not match current conversion. "
            "Pass --overwrite to rebuild."
        )

    plan_path = conversion_plan_path(dst)
    current_ids = [item["episode_id"] for item in plan["episodes"]]
    if plan_path.is_file():
        old = json.loads(plan_path.read_text())
        old_ids = [item["episode_id"] for item in old.get("episodes") or []]
        if old_ids != current_ids:
            raise SystemExit(
                f"{dst} conversion plan does not match the current episode list. "
                "Pass --overwrite to rebuild."
            )
        if old.get("max_frames") != plan.get("max_frames"):
            raise SystemExit(
                f"{dst} max_frames={old.get('max_frames')} does not match current "
                f"max_frames={plan.get('max_frames')}. Pass --overwrite to rebuild."
            )
        return

    existing_ids = _episode_ids_from_jsonl(dst / "meta" / "episodes.jsonl")
    if existing_ids is not None and existing_ids != current_ids:
        raise SystemExit(
            f"{dst} episodes.jsonl does not match the current episode list. "
            "Pass --overwrite to rebuild."
        )
    print(
        f"{dst} has no {CONVERSION_PLAN_NAME}; resume assumes the current command "
        "keeps the same episode order."
    )


def existing_episode_indices(dst: Path) -> set[int]:
    indices: set[int] = set()
    data_dir = dst / "data"
    video_dir = dst / "videos"
    if data_dir.exists():
        for path in data_dir.rglob("episode_*.parquet"):
            indices.add(int(path.stem.split("_")[-1]))
    if video_dir.exists():
        for path in video_dir.rglob("episode_*.mp4"):
            indices.add(int(path.stem.split("_")[-1]))
    return indices


def load_existing_dataset_meta(dst: Path, repo_id: str) -> LeRobotDatasetMetadata:
    meta = LeRobotDatasetMetadata.__new__(LeRobotDatasetMetadata)
    meta.repo_id = repo_id
    meta.root = Path(dst)
    meta.revision = None
    meta.info = load_info(dst)
    meta.tasks, meta.task_to_task_index = {}, {}
    meta.episodes, meta.episodes_stats, meta.stats = {}, {}, {}
    return meta


def prepare_output_dataset(
    dst: Path,
    repo_id: str,
    fps: int,
    overwrite: bool,
    include_action_quality: bool,
) -> tuple[LeRobotDatasetMetadata, bool]:
    if dst.exists() and overwrite:
        shutil.rmtree(dst)
    if not dst.exists():
        meta = create_empty_dataset(
            dst, repo_id, fps, include_action_quality=include_action_quality
        )
        return meta, False
    info_path = dst / "meta" / "info.json"
    if not info_path.is_file():
        raise SystemExit(f"{dst} exists but is missing meta/info.json. Pass --overwrite to replace it.")
    print(f"resuming conversion in {dst}")
    return load_existing_dataset_meta(dst, repo_id), True


def collect_resume_results(
    dst: Path,
    convert_jobs: list[dict],
    probes: list[dict],
    num_workers: int,
) -> tuple[list[dict | None], list[dict]]:
    inspections = _map_jobs(convert_jobs, num_workers, inspect_converted_episode, "checked")
    results: list[dict | None] = [None] * len(convert_jobs)
    pending_jobs = []
    kept = 0
    for job, probe, inspection in zip(convert_jobs, probes, inspections, strict=True):
        if inspection["complete"]:
            results[int(job["episode_index"])] = load_converted_episode_result(job, probe)
            kept += 1
            continue
        remove_episode_outputs(dst, int(job["episode_index"]))
        pending_jobs.append(job)
    print(f"resume: keep {kept} complete episodes, convert {len(pending_jobs)} remaining")
    return results, pending_jobs


def merge_convert_results(
    results: list[dict | None],
    pending_jobs: list[dict],
    pending_results: list[dict],
) -> list[dict]:
    for job, result in zip(pending_jobs, pending_results, strict=True):
        results[int(job["episode_index"])] = result
    missing = [index for index, result in enumerate(results) if result is None]
    if missing:
        raise RuntimeError(f"missing conversion results for episodes {missing[:8]}")
    return results  # type: ignore[return-value]


def _map_jobs(jobs: list[dict], num_workers: int, fn, desc: str) -> list[dict]:
    if num_workers <= 1 or len(jobs) == 1:
        results = []
        for index, job in enumerate(jobs, start=1):
            result = fn(job)
            print(f"[{index}/{len(jobs)}] {desc} {job['h5_path']}", flush=True)
            results.append(result)
        return results

    results = [None] * len(jobs)
    workers = min(num_workers, len(jobs))
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        mp_context=mp.get_context("spawn"),
    ) as executor:
        future_to_index = {executor.submit(fn, job): idx for idx, job in enumerate(jobs)}
        done = 0
        try:
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                results[idx] = future.result()
                done += 1
                print(f"[{done}/{len(jobs)}] {desc} {jobs[idx]['h5_path']}", flush=True)
        except Exception:
            for future in future_to_index:
                future.cancel()
            raise
    return results


def _intern_tasks(probes: list[dict]) -> dict[str, int]:
    task_to_index: dict[str, int] = {}
    for probe in probes:
        for tag in probe["tags"]:
            if tag not in task_to_index:
                task_to_index[tag] = len(task_to_index)
    return task_to_index


def create_empty_dataset(
    dst: Path, repo_id: str, fps: int, include_action_quality: bool = False
) -> LeRobotDatasetMetadata:
    return LeRobotDatasetMetadata.create(
        repo_id=repo_id,
        fps=fps,
        robot_type="tienyi_dual_arm_gripper",
        features=build_features(include_action_quality),
        root=dst,
        use_videos=True,
    )


def write_dataset_meta(
    dst: Path,
    meta: LeRobotDatasetMetadata,
    probes: list[dict],
    results: list[dict],
    task_to_index: dict[str, int],
) -> None:
    meta_dir = dst / "meta"
    for name in ("tasks.jsonl", "episodes.jsonl", "episodes_stats.jsonl"):
        path = meta_dir / name
        if path.exists():
            path.unlink()
    tasks_path = meta_dir / "tasks.jsonl"
    for task, task_index in sorted(task_to_index.items(), key=lambda item: item[1]):
        append_jsonlines({"task_index": task_index, "task": task}, tasks_path)

    total_frames = 0
    max_chunk = 0
    for probe, result in zip(probes, results, strict=True):
        episode_index = result["episode_index"]
        episode_length = result["length"]
        if episode_length != probe["n"]:
            raise RuntimeError(
                f"episode {episode_index} length mismatch: probe={probe['n']} written={episode_length}"
            )
        write_episode(
            {
                "episode_index": episode_index,
                "tasks": result["tasks"],
                "length": episode_length,
                "raw_file_name": result["raw_file_name"],
                "episode_id": result["episode_id"],
            },
            dst,
        )
        write_episode_stats(episode_index, result["stats"], dst)
        total_frames += episode_length
        max_chunk = max(max_chunk, episode_index // DEFAULT_CHUNK_SIZE)

    meta.info["total_episodes"] = len(results)
    meta.info["total_frames"] = total_frames
    meta.info["total_tasks"] = len(task_to_index)
    meta.info["total_videos"] = len(results) * len(CAMERAS)
    meta.info["total_chunks"] = max_chunk + 1
    meta.info["splits"] = {"train": f"0:{len(results)}"}
    first_video = _video_path(dst, 0, "observation.images.cam_high")
    video_info = get_video_info(first_video)
    for cam_key, _hdf5_keys in CAMERAS:
        meta.info["features"][f"observation.images.{cam_key}"]["info"] = video_info
    write_info(meta.info, dst)

    parquet_files = list((dst / "data").rglob("*.parquet"))
    video_files = list((dst / "videos").rglob("*.mp4"))
    if len(parquet_files) != len(results):
        raise RuntimeError(f"expected {len(results)} parquet files, found {len(parquet_files)}")
    if len(video_files) != len(results) * len(CAMERAS):
        raise RuntimeError(
            f"expected {len(results) * len(CAMERAS)} videos, found {len(video_files)}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dst",
        type=Path,
        default=ROOT / "data" / "tienyi" / "tienyi_dual_arm",
    )
    parser.add_argument("--repo-id", default=None)
    parser.add_argument(
        "--task",
        required=True,
        help="Task name in scripts/data_convert/task.json. Writes ./data/tienyi/<task>.",
    )
    parser.add_argument(
        "--task-config",
        type=Path,
        default=TASK_CONFIG_PATH,
        help="Task registry with data sources. Defaults to scripts/data_convert/task.json.",
    )
    parser.add_argument(
        "--stats-dir",
        type=Path,
        default=DATA_STATS_DIR,
        help="Directory of scan_data_stats.py outputs. Defaults to scripts/data_convert/data_stats.",
    )
    parser.add_argument("--include-fail", action="store_true")
    parser.add_argument(
        "--qc-list",
        nargs="+",
        type=int,
        default=DEFAULT_QC_LIST,
        help="Keep only episodes whose scanned qc is in this list. Default: 2.",
    )
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Truncate each episode. Only for a pipeline smoke test.",
    )
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--vcodec", default="h264", choices=["h264", "hevc", "libsvtav1"])
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete --dst and convert from scratch. Without this flag, an existing --dst is resumed.",
    )
    parser.add_argument(
        "--lerobot-dir",
        type=Path,
        default=None,
        help="Optional OpenPI LeRobot dataset. If it has action_quality, copy that field.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help=f"Episode conversion processes. Defaults to {DEFAULT_NUM_WORKERS}.",
    )
    args = parser.parse_args()
    if args.num_workers < 1:
        raise SystemExit("--num-workers must be >= 1")

    registry = load_task_registry(args.task_config)
    if args.task not in registry:
        available = ", ".join(sorted(registry))
        raise SystemExit(f"unknown task {args.task!r}. Available: {available}")
    task_info = registry[args.task]
    task_description = task_info.get("task_description")
    if not task_description:
        raise SystemExit(f"task {args.task!r} is missing task_description in {args.task_config}")
    if args.dst == ROOT / "data" / "tienyi" / "tienyi_dual_arm":
        args.dst = ROOT / "data" / "tienyi" / args.task
    if args.repo_id is None:
        args.repo_id = args.task

    stats_episodes = load_stats_episodes(args.task, args.stats_dir)
    episodes = episodes_from_stats(task_info, stats_episodes)
    discovered = len(episodes)
    print(f"loaded {discovered} scanned episodes qc={qc_counts(episodes)}")
    episodes = filter_episodes(episodes, args.include_fail, args.qc_list)
    print(
        f"filter include_fail={args.include_fail} qc={args.qc_list}: "
        f"kept {len(episodes)} / {discovered}"
    )

    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]
    if not episodes:
        raise SystemExit(f"no episodes for {args.task} after qc filter {args.qc_list}")
    missing = [str(episode["h5_path"]) for episode in episodes if not episode["h5_path"].is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} scanned hdf5 files are missing, e.g. {missing[0]}")
    print(f"converting {len(episodes)} episodes -> {args.dst} with {args.num_workers} workers")

    probe_jobs = [
        {
            "h5_path": str(episode["h5_path"]),
            "episode_id": episode["episode_id"],
            "max_frames": args.max_frames,
            "task_description": task_description,
        }
        for episode in episodes
    ]
    print(f"probing {len(probe_jobs)} episodes")
    probes = _map_jobs(probe_jobs, args.num_workers, probe_episode, "probed")
    task_to_index = _intern_tasks(probes)

    index_start = 0
    convert_jobs = []
    encoder_threads = 1 if args.num_workers > 1 else max(1, (os.cpu_count() or 1) // 4)
    for episode_index, probe in enumerate(probes):
        convert_jobs.append(
            {
                "h5_path": probe["h5_path"],
                "episode_id": probe["episode_id"],
                "dst": str(args.dst),
                "episode_index": episode_index,
                "index_start": index_start,
                "n": probe["n"],
                "fps": args.fps,
                "max_frames": args.max_frames,
                "task_description": task_description,
                "task_to_index": task_to_index,
                "vcodec": args.vcodec,
                "encoder_threads": encoder_threads,
            }
        )
        index_start += probe["n"]

    include_action_quality = False
    if args.lerobot_dir is not None:
        if source_lerobot_has_action_quality(args.lerobot_dir):
            source_index = load_source_episode_index(args.lerobot_dir)
            missing_quality = [
                job["episode_id"] for job in convert_jobs if job["episode_id"] not in source_index
            ]
            if missing_quality:
                raise SystemExit(
                    f"{len(missing_quality)} episodes are missing from {args.lerobot_dir}, "
                    f"e.g. {missing_quality[0]}"
                )
            for job in convert_jobs:
                attach_action_quality(job, args.lerobot_dir, source_index[job["episode_id"]])
            include_action_quality = True
            print(f"copying action_quality from {args.lerobot_dir}")
        else:
            print(f"{args.lerobot_dir} has no action_quality; skip that field")

    plan = build_conversion_plan(
        convert_jobs, args.fps, args.max_frames, include_action_quality
    )
    meta, resumed = prepare_output_dataset(
        args.dst,
        args.repo_id,
        args.fps,
        args.overwrite,
        include_action_quality,
    )
    if resumed:
        extra = sorted(index for index in existing_episode_indices(args.dst) if index >= len(convert_jobs))
        if extra:
            raise SystemExit(
                f"{args.dst} has episode files beyond the current list, e.g. {extra[0]}. "
                "Pass --overwrite to rebuild."
            )
        assert_resume_compatible(args.dst, plan)
    write_conversion_plan(args.dst, plan)

    results: list[dict | None]
    pending_jobs = convert_jobs
    if resumed:
        results, pending_jobs = collect_resume_results(
            args.dst, convert_jobs, probes, args.num_workers
        )
    else:
        results = [None] * len(convert_jobs)

    if pending_jobs:
        print(f"writing {len(pending_jobs)} episodes")
        pending_results = _map_jobs(pending_jobs, args.num_workers, convert_episode_job, "saved")
        results = merge_convert_results(results, pending_jobs, pending_results)
    else:
        print("all episodes already converted; rewriting meta")
        results = merge_convert_results(results, [], [])
    write_dataset_meta(
        dst=args.dst,
        meta=meta,
        probes=probes,
        results=results,
        task_to_index=task_to_index,
    )

    info = json.loads((args.dst / "meta" / "info.json").read_text())
    print(
        f"done. episodes={info['total_episodes']} frames={info['total_frames']} "
        f"codebase_version={info['codebase_version']} written={len(results)}"
    )


if __name__ == "__main__":
    main()
