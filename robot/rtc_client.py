"""tienkung RTC 客户端：本地实时控制环 + 云端异步推理查询。

架构（本地/云端分离）：
- 云端 GPU 服务器跑 scripts/serve_policy.py（websocket/TCP），只做推理；
- 本地（机器人控制机）跑本脚本：RTC 主线程以固定 servo 频率从 action chunk 缓冲区
  取动作下发（纯本地，不碰网络）；后台查询线程在缓冲区消耗到阈值以下时
  向云端请求新 chunk，未欠载时按「飞行步数+旧缓冲剩余」做时间对齐，欠载保持
  上一动作时只跳过查询时的实际缓冲量以优先连续性；新 chunk 前若干步再与旧轨迹
  末尾线性混合（拼接平滑，仅位姿维），下发前对位姿维施加逐 tick 速度上限；
- 时序集成模式支持独立的模型帧率、servo 频率和轨迹速度系数：每个 servo tick
  沿模型轨迹前进 speed_factor×fps/servo_fps 帧，小数帧在相邻动作间插值；
  缓冲区耗尽/查询失败时保持上一条动作（安全降级）。

云端启动（在 GPU 服务器上）：
    OPENPI_DATA_HOME=$PWD/.cache TIENKUNG_REPO_ID=assemble_bearings/success_abs \
    .venv/bin/python scripts/serve_policy.py policy:checkpoint \
        --policy.config=pi05_tienkung \
        --policy.dir=checkpoints/pi05_tienkung/ft_8gpu/49999 --port 8000
    # 若 checkpoint 训练时堆叠了历史 state，serve 需加 TIENKUNG_STATE_HISTORY=N（与训练一致），
    # 本地侧对应 --state-history N（rtc_client）或 config.yaml control.state_history（run_episode）。

本地回放冒烟（用 hdf5 当"机器人"，端到端验证链路/延迟/对齐）：
    .venv/bin/python robot/rtc_client.py --mode replay \
        --task-file data_convert/data_stats/assemble_bearings.yaml \
        --episode-id ep-rbt00001902-261101165321-6000064-fff7bccc \
        --policy-host localhost --policy-port 8000 --trace-out /tmp/rtc_trace.json

真实机器人：SDK 确定后实现 TienkungRobot 的两个方法（读观测/下发动作），
用 --mode robot 启动，其余逻辑不变。
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable
import concurrent.futures
import json
import logging
import pathlib
import sys
import threading
import time

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "data_convert"))  # 仅 replay 模式需要

from openpi_client import websocket_client_policy  # noqa: E402
from temporal_ensemble import TemporalEnsemble  # noqa: E402

# 注意：data_convert / rotation_utils 的导入在使用处惰性进行，
# 保证真机模式（run_episode.py）不依赖训练侧代码，可独立部署。


def _import_replay_deps():
    from replay_robot import CAMERA_CANDIDATES
    from replay_robot import decode_rgb
    from replay_robot import find_camera_key
    from replay_robot import load_task_stats
    from replay_robot import read_image_bytes
    from replay_robot import resolve_episode_hdf5

    return {
        "CAMERA_CANDIDATES": CAMERA_CANDIDATES,
        "decode_rgb": decode_rgb,
        "find_camera_key": find_camera_key,
        "load_task_stats": load_task_stats,
        "read_image_bytes": read_image_bytes,
        "resolve_episode_hdf5": resolve_episode_hdf5,
    }

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("rtc_client")


def fake_observation(prompt: str = "", state_history: int = 0) -> dict:
    """构造一帧符合 policy 输入契约的假观测（用于预热/连通性测试，不触碰机器人）。

    FastWAM 观测：图像 CHW 240x320，state 为 16 维 quat；堆叠模式下为 16*(N+1) 维。
    """
    return {
        "images": {
            "cam_high": np.zeros((3, 240, 320), dtype=np.uint8),
            "cam_left_wrist": np.zeros((3, 240, 320), dtype=np.uint8),
            "cam_right_wrist": np.zeros((3, 240, 320), dtype=np.uint8),
        },
        "state": np.zeros(16 * (state_history + 1), dtype=np.float32),
        "prompt": prompt,
    }


def warmup_policy(policy, prompt: str = "", state_history: int = 0) -> float:
    """发一帧假观测触发服务端 JIT 编译（首次约几十秒），返回耗时（秒）。

    server 对每个输入形状只需编译一次，契约固定所以一帧即可。
    """
    logger.info("发送假观测预热 server（触发 JIT 编译，首次可能几十秒）...")
    t0 = time.perf_counter()
    policy.infer(fake_observation(prompt, state_history=state_history))
    dt = time.perf_counter() - t0
    logger.info(f"预热完成，耗时 {dt:.1f}s（之后的查询应在百毫秒级）")
    return dt

GROUPS = {
    "l_xyz": slice(0, 3),
    "l_rot6d": slice(3, 9),
    "l_gripper": slice(9, 10),
    "r_xyz": slice(10, 13),
    "r_rot6d": slice(13, 19),
    "r_gripper": slice(19, 20),
}

# 20 维动作中夹爪的维索引：拼接混合与限速只作用于位姿维，夹爪始终直通（保夹闭时机）
_GRIPPER_DIMS = (9, 19)
_POSE_DIMS = np.array([i for i in range(20) if i not in _GRIPPER_DIMS])


def _rot6d_to_matrix(value: np.ndarray) -> np.ndarray | None:
    value = np.asarray(value, dtype=np.float64)
    first_norm = float(np.linalg.norm(value[:3]))
    if first_norm < 1e-8:
        return None
    first = value[:3] / first_norm
    second = value[3:6] - np.dot(first, value[3:6]) * first
    second_norm = float(np.linalg.norm(second))
    if second_norm < 1e-8:
        return None
    second /= second_norm
    return np.stack([first, second, np.cross(first, second)], axis=-2)


def _interpolate_action(left: np.ndarray, right: np.ndarray, fraction: float) -> np.ndarray:
    out = (1.0 - fraction) * left + fraction * right
    for arm_base in (0, 10):
        sl = slice(arm_base + 3, arm_base + 9)
        left_matrix = _rot6d_to_matrix(left[sl])
        right_matrix = _rot6d_to_matrix(right[sl])
        if left_matrix is None or right_matrix is None:
            continue
        left_rotation = Rotation.from_matrix(left_matrix)
        right_rotation = Rotation.from_matrix(right_matrix)
        delta = (left_rotation.inv() * right_rotation).as_rotvec()
        matrix = (left_rotation * Rotation.from_rotvec(fraction * delta)).as_matrix()
        out[sl] = matrix[:2, :].reshape(6)
    out[list(_GRIPPER_DIMS)] = left[list(_GRIPPER_DIMS)]
    return np.asarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# 机器人接口（SDK 确定后按此契约实现真实机器人）
# ---------------------------------------------------------------------------

class RobotInterface:
    """机器人 I/O 抽象。观测契约与 policy 输入一致（见 get_observation）。"""

    @property
    def done(self) -> bool:
        """回合是否应自然结束（回放数据耗尽等）；真机一般恒为 False。"""
        return False

    def get_observation(self) -> dict:
        """返回当前观测：
        {
            "images": {"cam_high": [3,240,320] uint8, "cam_left_wrist": ..., "cam_right_wrist": ...},
            "state": (16,) float32,   # (xyz + quat xyzw + 夹爪) x 2 臂，原始值；
                                      # 服务端开 state_history=N 时为 (16*(N+1),) 堆叠（最老帧在前）
            "prompt": str,
        }
        """
        raise NotImplementedError

    def send_action(self, action: np.ndarray) -> None:
        """下发一步 20 维 EE 位姿动作（已反归一化）。"""
        raise NotImplementedError

    def close(self) -> None:
        pass


class TienkungRobot(RobotInterface):
    """真实天工机器人（待 SDK 确定后填充）。

    实现要点：
    - get_observation: 读 3 路相机并转成 [C,H,W] uint8（和训练数据的 LeRobot 解码格式一致，
      需复用 data_convert 的裁剪/resize：image_crop.json + 224x224），读双臂 EE 位姿和夹爪，
      用 pose_grip_to_feature 拼 20 维 state；
    - send_action: 把 20 维动作（abs 模式为下一帧目标 EE 位姿）下发给控制器，
      注意 action 是"下一帧位姿"，高频伺服插值由你们控制器或这里自行处理；
    - 安全：急停、限幅、通信异常时保持当前位姿。
    """

    def get_observation(self) -> dict:
        raise NotImplementedError("等待天工 SDK：实现相机读取 + state 组装")

    def send_action(self, action: np.ndarray) -> None:
        raise NotImplementedError("等待天工 SDK：实现 EE 位姿下发")


# ---------------------------------------------------------------------------
# hdf5 回放 mock：把 recorded episode 当机器人，端到端测试 pipeline
# ---------------------------------------------------------------------------

class Hdf5ReplayRobot(RobotInterface):
    """回放一条 hdf5 episode。send_action 推进回放时钟（模拟时间流逝），
    并记录执行动作序列用于事后与真值对比。

    state_history > 0 时按 [t-N, ..., t]（最老在前，越界 clamp 到第 0 帧）堆叠 state，
    须与服务端训练 config 的 TIENKUNG_STATE_HISTORY 一致。"""

    def __init__(
        self,
        hdf5_path: pathlib.Path,
        crop_cfg: dict,
        prompt: str,
        action_type: str = "abs",
        state_history: int = 0,
        time_stride: int = 1,
    ):
        from policy_convert import process_images
        from policy_convert import robot_obs_state
        from policy_convert import robot_state_to_policy

        deps = _import_replay_deps()
        self._deps = deps
        self._process_images = process_images
        self._h5 = h5py.File(hdf5_path, "r")
        self._cam_keys = {
            dst: deps["find_camera_key"](self._h5, candidates)
            for dst, candidates in deps["CAMERA_CANDIDATES"].items()
        }
        puppet = self._h5["puppet"]
        pose_l = puppet["end_effector_left_pose_align/data"][:].astype(np.float64)
        pose_r = puppet["end_effector_right_pose_align/data"][:].astype(np.float64)
        grip_l = puppet["end_effector_left_position_align/data"][:].astype(np.float64).reshape(-1)
        grip_r = puppet["end_effector_right_position_align/data"][:].astype(np.float64).reshape(-1)
        n = min(len(pose_l), len(pose_r), len(grip_l), len(grip_r))
        tcp = np.concatenate([pose_l[:n], pose_r[:n]], axis=1)
        grip = np.stack([grip_l[:n], grip_r[:n]], axis=1)
        self._time_stride = int(time_stride)
        if self._time_stride < 1:
            raise ValueError("time_stride 必须 >= 1")
        if self._time_stride > 1 and action_type != "abs":
            raise ValueError("time_stride > 1 目前只支持 abs 回放")
        self._state = np.stack([robot_obs_state(tcp[t], grip[t]) for t in range(n)])
        next_tcp = np.empty_like(tcp)
        next_grip = np.empty_like(grip)
        next_tcp[:-1] = tcp[1:]
        next_grip[:-1] = grip[1:]
        next_tcp[-1] = tcp[-1]
        next_grip[-1] = grip[-1]
        self._gt_action = np.stack([robot_state_to_policy(next_tcp[t], next_grip[t]) for t in range(n)])
        if self._time_stride > 1:
            gt_idx = np.minimum(np.arange(len(self._state)) + self._time_stride, len(self._state) - 1)
            self._gt_action = self._gt_action[gt_idx]
        self._crop_cfg = crop_cfg
        self._prompt = prompt
        self._state_history = state_history
        self._frame = 0
        self._lock = threading.Lock()
        self.executed: list[np.ndarray] = []   # 实际下发的动作（按帧）
        self.exec_frames: list[int] = []       # 对应的回放帧号
        self.gt_action = self._gt_action       # 真值（同帧对齐比较用）

    @property
    def done(self) -> bool:
        with self._lock:
            return self._frame >= len(self._state) - 1

    def get_observation(self) -> dict:
        with self._lock:
            frame = self._frame
        jpeg = self._deps["read_image_bytes"](self._h5, self._cam_keys, frame)
        images_rgb = {dst: self._deps["decode_rgb"](buf) for dst, buf in jpeg.items()}
        images = self._process_images(images_rgb, self._crop_cfg)
        state = self._state[frame]
        if self._state_history > 0:
            idx = np.clip(
                frame + self._time_stride * np.arange(-self._state_history, 1), 0, len(self._state) - 1
            )
            state = self._state[idx].reshape(-1)
        return {"images": images, "state": np.asarray(state, dtype=np.float32).copy(), "prompt": self._prompt}

    def send_action(self, action: np.ndarray) -> None:
        with self._lock:
            self.executed.append(np.asarray(action, dtype=np.float32))
            self.exec_frames.append(self._frame)
            self._frame = min(self._frame + self._time_stride, len(self._state) - 1)

    def close(self) -> None:
        self._h5.close()


# ---------------------------------------------------------------------------
# RTC 核心：线程安全的 chunk 缓冲 + 后台异步查询
# ---------------------------------------------------------------------------

class ActionChunkBuffer:
    def __init__(self):
        self._dq: deque[np.ndarray] = deque()
        self._lock = threading.Lock()

    def extend(self, actions: np.ndarray) -> None:
        with self._lock:
            self._dq.extend(actions)

    def pop(self) -> np.ndarray | None:
        with self._lock:
            return self._dq.popleft() if self._dq else None

    def clear(self) -> None:
        with self._lock:
            self._dq.clear()

    def remaining(self) -> int:
        with self._lock:
            return len(self._dq)

    def peek_last(self) -> np.ndarray | None:
        with self._lock:
            return self._dq[-1] if self._dq else None


class RtcClient:
    """本地 RTC 循环：固定频率取动作执行；后台线程异步向云端补 chunk。

    set_policy() 可在运行中切换 Server：清空旧模型动作缓存，并丢弃切换前发出的
    过期推理结果；缓冲重新填满前由主循环保持上一动作，限速基准保持不变。

    时间/连续性对齐：查询在 t0 时刻采样观测，chunk 在 t0+Δt 到达。未欠载时丢弃
    「round(Δt*fps) + 旧缓冲剩余」步；若旧缓冲在飞行期间耗尽，机器人只保持上一动作，
    则最多丢弃查询时的实际缓冲量，不把欠载保持时间当作已执行轨迹，优先运动连续性。

    temporal_ensemble 开启时改用 ACT 风格集成：chunk[j] 锚定观测时的 obs_step+j，
    执行 step 时对所有覆盖该 step 的预测按 exp(-temperature*(step-obs_step)) 加权。
    apply_to_gripper=false 时仅位姿维加权，夹爪取最新有效预测；obs_step/step 可为小数，
    插值后再集成；速度系数只改变轨迹进度，servo 频率只改变
    指令采样密度，二者互不影响。普通 buffer 模式仍要求 servo_fps=fps、speed_factor=1。
    policy 可传 {Server 名称: policy} 字典，每轮并发查询并把全部结果加入同一个集成器。
    查询支持 continuous 或固定 tick 间隔；此模式不使用 query_threshold/blend_seconds。

    拼接平滑：生成式策略相邻两次推理对同一时刻的预测存在分歧，硬切换会产生
    指令阶跃（末端抖动/扭动）。新 chunk 前 blend_steps 步与旧轨迹末尾线性混合
    （仅位姿维，夹爪直通）；run() 下发前再对位姿维施加逐 tick 速度上限。
    blend_seconds / max_speed_* 传 0 可分别关闭。

    process_observation 可在每次查询前处理实际发给 policy 的观测；before_send 可在限速前
    修改每条新动作（例如叠加在线残差）。缓冲耗尽保持上一动作时不重复调用
    before_send，避免同一残差被反复累加。action_override 每 tick 优先于 buffer 提供完整动作，
    返回 None 时恢复 policy；人工动作同样经过逐 tick 限速，但不消费 policy buffer。

    执行步数：execute_steps 非 None 时，每次推理只保留观测锚点后的前 execute_steps 步。
    原 buffer 模式在时间对齐 skip 后截断，需 > query_threshold + 飞行步数；时序集成模式
    直接截断后再加入集成，不受 query_threshold 限制。
    """

    def __init__(
        self,
        policy,
        robot: RobotInterface,
        *,
        fps: int = 30,
        servo_fps: float | None = None,
        speed_factor: float = 1.0,
        query_threshold: int = 15,
        execute_steps: int | None = None,
        max_steps: int | None = None,
        blend_seconds: float = 0.15,
        max_speed_xyz: float = 0.3,
        max_speed_rot_deg: float = 90.0,
        on_tick: Callable[[int, np.ndarray], None] | None = None,
        on_query: Callable[..., None] | None = None,
        process_observation: Callable[[dict], dict] | None = None,
        before_send: Callable[[int, np.ndarray], np.ndarray] | None = None,
        action_override: Callable[[int], np.ndarray | None] | None = None,
        temporal_ensemble: dict | None = None,
        policy_name: str | None = None,
    ):
        self._policy = policy
        self._policy_name = policy_name
        self._policy_lock = threading.Lock()
        self._policy_revision = 0
        self._robot = robot
        self._query_threshold = query_threshold
        ensemble_cfg = temporal_ensemble or {}
        if not isinstance(ensemble_cfg, dict):
            raise ValueError("temporal_ensemble 必须是字典")
        self._ensemble_enabled = bool(ensemble_cfg.get("enabled", False))
        if isinstance(policy, dict) and (not self._ensemble_enabled or not policy):
            raise ValueError("多 Server policy 字典必须非空，且只能在 temporal_ensemble.enabled=true 时使用")
        self._ensemble_query_mode = str(ensemble_cfg.get("query_mode", "steps"))
        self._ensemble_query_interval_steps = int(ensemble_cfg.get("query_interval_steps", 5))
        self._ensemble_weight_temperature = float(ensemble_cfg.get("weight_temperature", 0.01))
        apply_to_gripper = bool(ensemble_cfg.get("apply_to_gripper", True))
        self._last_ensemble_query_step = 0.0
        self._temporal_ensemble = TemporalEnsemble(
            interpolator=_interpolate_action,
            apply_to_gripper=apply_to_gripper,
        )
        if self._ensemble_enabled:
            if self._ensemble_query_mode not in ("continuous", "steps"):
                raise ValueError("temporal_ensemble.query_mode 只能是 continuous 或 steps")
            if self._ensemble_query_interval_steps <= 0:
                raise ValueError("temporal_ensemble.query_interval_steps 必须 > 0")
            self._temporal_ensemble = TemporalEnsemble(
                weight_temperature=self._ensemble_weight_temperature,
                max_chunks=int(ensemble_cfg.get("max_chunks", 50)),
                interpolator=_interpolate_action,
                apply_to_gripper=apply_to_gripper,
            )
        if execute_steps is not None and execute_steps <= 0:
            raise ValueError("execute_steps 必须 > 0")
        if not self._ensemble_enabled and execute_steps is not None and execute_steps <= query_threshold:
            raise ValueError(
                f"execute_steps({execute_steps}) 必须 > query_threshold({query_threshold})，"
                "且需预留飞行步数（≈推理耗时×fps），否则新 chunk 有效段可能在到达前耗尽"
            )
        self._execute_steps = execute_steps
        self._max_steps = max_steps
        self._on_tick = on_tick
        self._on_query = on_query
        self._process_observation = process_observation
        self._before_send = before_send
        self._action_override = action_override
        # fps 是模型/采集帧率，servo_fps 是实际指令频率；轨迹进度以模型帧为单位。
        self._base_fps = float(fps)
        self._base_servo_fps = float(servo_fps if servo_fps is not None else fps)
        self._base_speed_factor = float(speed_factor)
        self._speed_factor = self._base_speed_factor
        if self._base_fps <= 0 or self._base_servo_fps <= 0 or self._speed_factor <= 0:
            raise ValueError("fps、servo_fps 和 speed_factor 必须 > 0")
        if not np.isfinite([self._base_fps, self._base_servo_fps, self._speed_factor]).all():
            raise ValueError("fps、servo_fps 和 speed_factor 必须是有限数")
        self._trajectory_clock_enabled = not (
            self._base_servo_fps == self._base_fps and self._speed_factor == 1.0
        )
        if self._trajectory_clock_enabled and not self._ensemble_enabled:
            raise ValueError("servo_fps 解耦和 speed_factor 时间缩放需要启用 temporal_ensemble")
        self._blend_seconds = blend_seconds
        self._max_speed_xyz = max_speed_xyz
        self._max_speed_rot_deg = max_speed_rot_deg
        self._fps_lock = threading.Lock()
        self._apply_fps(self._base_servo_fps)
        self._last_sent: np.ndarray | None = None  # 最近一次实际下发的动作（限速/混合基准）

        self._buffer = ActionChunkBuffer()
        self._stop = threading.Event()
        self._query_thread: threading.Thread | None = None
        self.infer_latencies: list[float] = []
        self.stall_ticks = 0
        self._consecutive_stall_ticks = 0
        self.overrun_ticks = 0
        self.query_errors = 0
        self._steps = 0
        self._trajectory_step = 0.0
        # 实测动作消费频率（pop 间隔 EMA），用于 chunk 时间对齐；run() 启动前为 None
        self._measured_rate: float | None = None
        self._tick_period_ema: float | None = None
        self._last_tick_t: float | None = None

    def set_policy(self, policy, *, policy_name: str | None = None) -> None:
        """切换到已就绪的 policy，并清空旧模型动作；切换前发出的过期查询会被丢弃。"""
        with self._policy_lock:
            self._policy = policy
            self._policy_name = policy_name
            self._policy_revision += 1
            self._buffer.clear()
            self._temporal_ensemble.clear()
            self._last_ensemble_query_step = -self._ensemble_query_interval_steps
        logger.info(f"policy 已切换为 {policy_name or '未命名 server'}，旧动作缓存已清空")

    def clear_action_buffer(self) -> None:
        """清空当前模型的动作缓存并重新查询，清空前发出的过期结果直接丢弃。"""
        with self._policy_lock:
            self._policy_revision += 1
            self._buffer.clear()
            self._temporal_ensemble.clear()
            self._last_ensemble_query_step = -self._ensemble_query_interval_steps
            policy_name = self._policy_name
        logger.info(f"[buffer] 已清空 {policy_name or '当前 policy'} 的动作缓存，等待重新查询")

    def rebase_last_action(self, action: np.ndarray) -> None:
        """把限速/保持基准改为给定动作（20 维）。

        外部接管期间 policy 动作没有真正下发，用实测位姿刷新基准，交还后从当前位置续接。
        只应在控制线程（on_tick）中调用。
        """
        self._last_sent = np.array(action, dtype=np.float32, copy=True)

    def stop(self) -> None:
        """外部请求停止 RTC 循环（当前 tick 完成后退出）。"""
        self._stop.set()

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def effective_speed_factor(self) -> float:
        if self._ensemble_enabled:
            return self._speed_factor
        return self._fps / self._base_fps

    def _current_trajectory_step(self) -> float:
        return self._trajectory_step if self._trajectory_clock_enabled else float(self._steps)

    def _trajectory_advance(self) -> float:
        return self._speed_factor * self._base_fps / self._fps

    def _apply_fps(self, fps: float) -> None:
        """设定当前控制频率，并按秒级配置重算派生量（混合步数/逐 tick 位姿限速）。

        限速（m/s、度/s）与混合时长（s）以物理时间配置，频率切换后按新 fps 重新
        换算，保证不同频率下的物理行为一致。
        """
        self._fps = fps
        self._blend_steps = max(0, int(round(self._blend_seconds * fps)))
        self._max_dxyz = (self._max_speed_xyz / fps) if self._max_speed_xyz > 0 else None
        self._max_drot = (np.radians(self._max_speed_rot_deg) / fps) if self._max_speed_rot_deg > 0 else None

    def set_fps(self, fps: float) -> None:
        """运行中切换 servo 频率（限速/混合等派生参数随之重算）。"""
        if fps <= 0:
            raise ValueError(f"fps 必须 > 0，got {fps}")
        with self._fps_lock:
            self._apply_fps(float(fps))
            if self._ensemble_enabled:
                self._trajectory_clock_enabled = True
        logger.info(f"servo 频率切换为 {fps:g}Hz")

    def toggle_slowdown(self, factor: float) -> float:
        """在基准速度与「基准速度/factor」之间切换，返回切换后的速度系数。"""
        if factor <= 0:
            raise ValueError("slowdown factor 必须 > 0")
        with self._fps_lock:
            if self._ensemble_enabled:
                slowed = self._speed_factor < self._base_speed_factor - 1e-6
                self._speed_factor = self._base_speed_factor if slowed else self._base_speed_factor / factor
                self._trajectory_clock_enabled = True
            else:
                target = (
                    self._base_servo_fps
                    if abs(self._fps - self._base_servo_fps) > 1e-6
                    else self._base_servo_fps / factor
                )
                self._apply_fps(target)
            speed = self.effective_speed_factor
        logger.info(f"执行速度切换为 {speed:g}x，servo {self._fps:g}Hz")
        return speed

    def _query_once_ensemble(self) -> None:
        with self._policy_lock:
            policy = self._policy
            policy_name = self._policy_name
            revision = self._policy_revision
        policies = list(policy.items()) if isinstance(policy, dict) else [(policy_name, policy)]
        if not policies:
            raise ValueError("多 Server 时序集成至少需要一个 policy")
        obs_step = self._current_trajectory_step()
        self._last_ensemble_query_step = self._steps
        t_obs = time.perf_counter()
        obs = self._robot.get_observation()
        if self._process_observation is not None:
            obs = self._process_observation(obs)

        def infer(entry):
            name, target = entry
            t0 = time.perf_counter()
            try:
                result = target.infer(obs)
                raw_actions = np.asarray(result["actions"])
            except Exception as e:
                return name, None, time.perf_counter() - t0, time.perf_counter() - t_obs, e
            return name, raw_actions, time.perf_counter() - t0, time.perf_counter() - t_obs, None

        if len(policies) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(policies)) as executor:
                results = list(executor.map(infer, policies))
        else:
            results = [infer(policies[0])]

        successes = 0
        for policy_name, raw_actions, dt, flight, error in results:
            if error is not None:
                if len(policies) == 1:
                    raise error
                with self._policy_lock:
                    if revision != self._policy_revision:
                        continue
                    self.query_errors += 1
                logger.warning(f"[ensemble] {policy_name or 'server'} 查询失败: {error}")
                continue
            end = len(raw_actions) if self._execute_steps is None else min(self._execute_steps, len(raw_actions))

            with self._policy_lock:
                if revision != self._policy_revision:
                    logger.info(f"[ensemble] 丢弃 {policy_name or '旧 server'} 的过期结果（Server 切换或手动清空）")
                    return
                self.infer_latencies.append(dt)
                self._temporal_ensemble.add(obs_step, raw_actions[:end])
                successes += 1
                current_step = self._current_trajectory_step()
                rate = self._measured_rate or self._fps
                query_data = {
                    "tick": self._steps,
                    "trajectory_step": obs_step,
                    "obs": obs,
                    "actions": raw_actions,
                    "infer_s": dt,
                    "flight_s": flight,
                    "skip": max(0.0, current_step - obs_step),
                    "buffer_remaining": 0,
                    "measured_rate": rate,
                }
                if policy_name is not None:
                    query_data["server"] = policy_name
            # logger.info(
            #     f"[ensemble] {policy_name or 'policy'} infer {dt * 1000:.0f}ms -> chunk {len(raw_actions)} 步, "
            #     f"观测 step={obs_step}, 当前 step={current_step}, 入集成 chunk[:{end}], "
            #     f"预测数={len(self._temporal_ensemble)}, temperature={self._ensemble_weight_temperature:g}"
            # )
            if self._on_query is not None:
                try:
                    self._on_query(**query_data)
                except Exception as e:
                    logger.warning(f"[ensemble] on_query 回调失败: {e}")
        if successes == 0 and len(policies) > 1:
            with self._policy_lock:
                if revision != self._policy_revision:
                    return
            raise RuntimeError(f"[ensemble] {len(policies)} 个 Server 均查询失败")

    def _query_once(self) -> None:
        if self._ensemble_enabled:
            self._query_once_ensemble()
            return
        with self._policy_lock:
            policy = self._policy
            policy_name = self._policy_name
            revision = self._policy_revision
        t_obs = time.perf_counter()
        buffer_at_query = self._buffer.remaining()
        obs = self._robot.get_observation()
        if self._process_observation is not None:
            obs = self._process_observation(obs)
        t0 = time.perf_counter()
        result = policy.infer(obs)
        dt = time.perf_counter() - t0
        actions = np.asarray(result["actions"])
        flight = time.perf_counter() - t_obs

        with self._policy_lock:
            if revision != self._policy_revision:
                logger.info(f"[query] 丢弃 {policy_name or '旧 server'} 的过期结果（Server 切换或手动清空）")
                return
            self.infer_latencies.append(dt)
            # 新 chunk 以观测采样时刻为锚点。未欠载时，飞行期间旧 buffer 持续消费，
            # 从「飞行步数 + 到达时旧缓冲剩余」之后接入即可保持时间对齐。若旧 buffer
            # 提前耗尽，机器人只是保持上一动作，没有继续沿轨迹前进；此时最多只跳过
            # 查询时的实际缓冲量，优先保证运动连续性，避免把欠载保持时间也丢弃。
            # 消费频率必须用实测值：实际频率低于目标 fps 时按目标值换算会多丢步。
            rate = self._measured_rate or self._fps
            flight_steps = int(round(flight * rate))
            remaining = self._buffer.remaining()
            progress_steps = min(flight_steps, buffer_at_query)
            skip = min(progress_steps + remaining, len(actions) - 1)
            # 执行步数截断：只保留 chunk 前 execute_steps 步（相对观测锚点，即 actions[skip:end]），
            # 超出部分丢弃不进 buffer。skip >= end 说明飞行+旧缓冲已吃掉整个有效段，
            # 退化为不截断以保证 buffer 能填充（配置应保证 execute_steps > threshold + 飞行步数）
            end = len(actions) if self._execute_steps is None else self._execute_steps
            if skip >= end:
                logger.warning(f"[query] skip({skip}) >= execute_steps({end})，本 chunk 不截断")
                end = len(actions)
            # 拼接混合：新 chunk 前 blend_steps 步向「即将执行的旧轨迹末尾」线性过渡，
            # 消除相邻 chunk 预测分歧造成的指令阶跃；copy 避免改动入录制/debug 的原始 chunk
            seg = np.array(actions[skip:end], dtype=np.float32, copy=True)
            ref = self._buffer.peek_last()
            if ref is None:
                ref = self._last_sent  # 缓冲已耗尽（欠载保持中）：从当前保持的动作过渡
            k = min(self._blend_steps, len(seg))
            if ref is not None and k > 0:
                w = (np.arange(1, k + 1, dtype=np.float32) / (k + 1.0))[:, None]
                seg[:k, _POSE_DIMS] = (1.0 - w) * ref[_POSE_DIMS] + w * seg[:k, _POSE_DIMS]
            self._buffer.extend(seg)
            query_data = {
                "tick": self._steps,
                "obs": obs,
                "actions": actions,
                "infer_s": dt,
                "flight_s": flight,
                "skip": skip,
                "buffer_remaining": remaining,
                "measured_rate": rate,
            }
            if policy_name is not None:
                query_data["server"] = policy_name
        # logger.info(
        #     f"[query] {policy_name or 'policy'} infer {dt * 1000:.0f}ms -> chunk {len(actions)} 步, "
        #     f"对齐丢弃前 {skip} 步（min(查询缓冲 {buffer_at_query}, 飞行 {flight_steps}) "
        #     f"+ 旧缓冲 {remaining}, 实测 {rate:.1f}Hz）, "
        #     f"入队 {len(seg)} 步（chunk[{skip}:{end}]）, 缓冲 {self._buffer.remaining()} 步"
        # )
        if self._on_query is not None:
            try:
                self._on_query(**query_data)
            except Exception as e:  # 调试录制失败不影响推理
                logger.warning(f"[query] on_query 回调失败: {e}")

    def _query_loop(self) -> None:
        while not self._stop.is_set():
            if not self._ensemble_enabled and self._buffer.remaining() >= self._query_threshold:
                time.sleep(0.005)
                continue
            if self._ensemble_enabled and self._ensemble_query_mode == "steps":
                if self._steps - self._last_ensemble_query_step < self._ensemble_query_interval_steps:
                    time.sleep(0.005)
                    continue
            try:
                self._query_once()
            except Exception as e:  # 网络/服务端异常：不崩，靠 buffer + 安全保持降级
                self.query_errors += 1
                logger.warning(f"[query] 失败（{self.query_errors} 次）: {e}")
                time.sleep(0.5)

    def _clamp_step(self, action: np.ndarray) -> np.ndarray:
        """位姿维逐 tick 增量限速（相对上一条实际下发的动作）；夹爪维直通。

        拼接残峰或策略偶发跳变超过演示数据的正常速度时，把指令增量按比例截断，
        避免给位置控制器下发物理上不可达的阶跃。限速 <=0 时在 __init__ 已置 None，此处直通。
        """
        prev = self._last_sent
        if prev is None:
            self._last_sent = action
            return action
        out = action
        for arm_base in (0, 10):
            for sl, lim in (
                (slice(arm_base, arm_base + 3), self._max_dxyz),
                (slice(arm_base + 3, arm_base + 9), self._max_drot),
            ):
                if lim is None:
                    continue
                d = out[sl] - prev[sl]
                n = float(np.linalg.norm(d))
                if n > lim:
                    if out is action:
                        out = action.copy()
                    out[sl] = prev[sl] + d * (lim / n)
        self._last_sent = out
        return out

    def run(self) -> None:
        logger.info("首次查询，初始化动作预测...")
        self._query_once()
        self._query_thread = threading.Thread(target=self._query_loop, daemon=True)
        self._query_thread.start()

        step = 0
        next_tick = time.perf_counter()
        try:
            while not self._stop.is_set():
                tick_dt = 1.0 / self._fps  # 每 tick 读取：频率可在运行中切换（按 t 降速）
                if self._max_steps is not None and step >= self._max_steps:
                    break
                if getattr(self._robot, "done", False):
                    break

                overridden = self._action_override(step) if self._action_override is not None else None
                if overridden is not None:
                    action = np.asarray(overridden, dtype=np.float32)
                    from_buffer = False
                    self._consecutive_stall_ticks = 0
                    self._last_tick_t = None
                else:
                    if self._ensemble_enabled:
                        action = self._temporal_ensemble.action_for_step(self._current_trajectory_step())
                    else:
                        action = self._buffer.pop()
                    from_buffer = action is not None
                    now = time.perf_counter()
                    if from_buffer:
                        self._consecutive_stall_ticks = 0
                        if self._last_tick_t is not None:
                            period = now - self._last_tick_t
                            self._tick_period_ema = (
                                period if self._tick_period_ema is None
                                else 0.9 * self._tick_period_ema + 0.1 * period
                            )
                            self._measured_rate = 1.0 / self._tick_period_ema
                        self._last_tick_t = now
                if action is None:
                    self.stall_ticks += 1
                    self._consecutive_stall_ticks += 1
                    action = self._last_sent  # 通常即上一动作；接管后为 rebase_last_action 的位姿
                    if action is None:  # 缓冲区从未填充（首次查询失败），等待
                        time.sleep(tick_dt)
                        continue
                    if self._consecutive_stall_ticks % self._fps == 1:
                        logger.warning(
                            f"[rtc] 缓冲区空，保持上一动作（本次已连续 {self._consecutive_stall_ticks} tick）"
                        )
                if self._before_send is not None and from_buffer:
                    action = self._before_send(step, np.asarray(action, dtype=np.float32))
                action = self._clamp_step(action)
                self._robot.send_action(np.asarray(action, dtype=np.float32))
                if self._on_tick:
                    self._on_tick(step, np.asarray(action))
                step += 1
                self._steps = step  # 实时更新，on_query 回调里要用当前步号
                self._trajectory_step += self._trajectory_advance()

                next_tick += tick_dt
                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
                else:
                    self.overrun_ticks += 1
                    next_tick = time.perf_counter()  # 重新对时，避免追时失控
        except KeyboardInterrupt:
            logger.info("收到中断，停止 RTC 循环")
        finally:
            # 只停循环，不碰 robot：回合制调用方每回合跑一次 run()（robot 要复用），
            # 硬件关闭/同构臂释放由调用方在程序退出时统一做
            self._stop.set()
        self._steps = step


# ---------------------------------------------------------------------------
# 回放结果评分
# ---------------------------------------------------------------------------

def score_replay(robot: Hdf5ReplayRobot) -> dict:
    from policy_convert import rot6d_to_matrix

    executed = np.stack(robot.executed)
    gt = robot.gt_action[np.asarray(robot.exec_frames)]
    out = {}
    for name, sl in GROUPS.items():
        out[f"{name}_mae"] = float(np.abs(executed[:, sl] - gt[:, sl]).mean())
    for side in ("l", "r"):
        sl = GROUPS[f"{side}_rot6d"]
        rp = rot6d_to_matrix(executed[:, sl])
        rg = rot6d_to_matrix(gt[:, sl])
        cos = (np.einsum("kij,kij->k", rp, rg) - 1.0) / 2.0
        out[f"{side}_rot_deg"] = float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["replay", "robot"], default="replay")
    p.add_argument("--policy-host", default="localhost")
    p.add_argument("--policy-port", type=int, default=8000)
    p.add_argument("--task-file", default=None, help="replay 模式必填：data_stats/<任务>.yaml")
    p.add_argument("--episode-id", default=None, help="回放指定 episode（默认第一条 qc 合格的 success）")
    p.add_argument("--action-type", choices=["abs", "delta_ee"], default="abs", help="与训练数据一致，仅用于真值对比")
    p.add_argument("--state-history", type=int, default=0,
                   help="堆叠过去 N 帧 state（0=仅当前帧）；须与服务端训练时的 TIENKUNG_STATE_HISTORY 一致")
    p.add_argument("--time-stride", type=int, default=1, help="与训练 TIME_STRIDE 一致（仅 abs 回放）")
    p.add_argument("--qc-list", nargs="+", type=int, default=[2])
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--query-threshold", type=int, default=15, help="缓冲低于该步数时触发新查询")
    p.add_argument("--execute-steps", type=int, default=None,
                   help="每个 chunk 实际执行的步数（相对其观测锚点的前 N 步，超出丢弃）；缺省执行完整 chunk")
    p.add_argument("--blend-seconds", type=float, default=0.15, help="新 chunk 与旧轨迹末尾的混合时长（秒），0=关闭")
    p.add_argument("--max-speed-xyz", type=float, default=0.3, help="位置指令速度上限 m/s，0=关闭")
    p.add_argument("--max-speed-rot-deg", type=float, default=90.0, help="姿态指令速度上限 度/s，0=关闭")
    p.add_argument("--max-steps", type=int, default=None, help="最多执行多少 RTC tick（默认整条 episode）")
    p.add_argument("--trace-out", default=None, help="保存执行轨迹/延迟统计到 json")
    p.add_argument("--no-warmup", dest="warmup", action="store_false", help="跳过启动时的假观测预热（默认开启）")
    return p.parse_args()


def build_replay_robot(args: argparse.Namespace) -> Hdf5ReplayRobot:
    if not args.task_file:
        raise SystemExit("replay 模式需要 --task-file")
    deps = _import_replay_deps()
    stats = deps["load_task_stats"](args.task_file)
    task_name = stats.get("task") or pathlib.Path(str(args.task_file)).stem
    prompt = stats.get("task_description", "")
    episodes = stats.get("episodes") or {}
    candidates = []
    for episode_id, info in episodes.items():
        if info.get("fail"):
            continue
        if args.qc_list and int(info.get("qc", 0)) not in set(args.qc_list):
            continue
        candidates.append(episode_id)
    candidates.sort()
    if args.episode_id:
        candidates = [eid for eid in candidates if eid == args.episode_id]
    if not candidates:
        raise SystemExit("筛选后没有可回放的 episode")
    episode_id = candidates[0]
    hdf5_path = deps["resolve_episode_hdf5"](stats.get("task") or task_name, episode_id)

    crop_all = {
        k: v
        for k, v in json.load(open(REPO_ROOT / "scripts" / "data_convert" / "image_crop.json")).items()
        if not k.startswith("_")
    }
    crop_cfg = crop_all[task_name]["image_crop"]
    logger.info(f"回放 {episode_id}（prompt: {prompt!r}）")
    return Hdf5ReplayRobot(
        hdf5_path, crop_cfg, prompt, args.action_type,
        state_history=args.state_history, time_stride=args.time_stride,
    )


def main() -> None:
    args = parse_args()

    robot = build_replay_robot(args) if args.mode == "replay" else TienkungRobot()
    policy = websocket_client_policy.WebsocketClientPolicy(host=args.policy_host, port=args.policy_port)
    logger.info(f"已连接 policy server: ws://{args.policy_host}:{args.policy_port} metadata={policy.get_server_metadata()}")
    if args.warmup:
        warmup_policy(policy, prompt=getattr(robot, "_prompt", ""), state_history=args.state_history)

    client = RtcClient(
        policy,
        robot,
        fps=args.fps,
        query_threshold=args.query_threshold,
        execute_steps=args.execute_steps,
        max_steps=args.max_steps,
        blend_seconds=args.blend_seconds,
        max_speed_xyz=args.max_speed_xyz,
        max_speed_rot_deg=args.max_speed_rot_deg,
    )
    t0 = time.perf_counter()
    client.run()
    wall = time.perf_counter() - t0
    robot.close()  # run() 不再代关 robot（回合制调用方要复用），单次模式这里自行收尾

    steps = client._steps
    print("\n===== RTC 运行统计 =====")
    print(f"执行 {steps} tick / {wall:.1f}s（{steps / max(wall, 1e-6):.1f} tick/s, 目标 {args.fps}）")
    print(f"推理查询 {len(client.infer_latencies)} 次: "
          f"avg={np.mean(client.infer_latencies) * 1000:.0f}ms "
          f"min={np.min(client.infer_latencies) * 1000:.0f}ms "
          f"max={np.max(client.infer_latencies) * 1000:.0f}ms")
    print(f"buffer 欠载 tick: {client.stall_ticks}（{client.stall_ticks / max(steps, 1):.1%}）, "
          f"查询失败: {client.query_errors} 次, RTC 超时 tick: {client.overrun_ticks}")

    if args.mode == "replay":
        scores = score_replay(robot)
        print("\n===== 回放闭环误差（执行动作 vs 同帧真值）=====")
        for k, v in scores.items():
            print(f"  {k:>16}: {v:.4f}")

    if args.trace_out:
        trace = {
            "args": vars(args),
            "steps": steps,
            "wall_seconds": wall,
            "infer_latencies_ms": [round(x * 1000, 1) for x in client.infer_latencies],
            "stall_ticks": client.stall_ticks,
            "query_errors": client.query_errors,
        }
        if args.mode == "replay":
            trace["scores"] = scores
            trace["executed"] = np.stack(robot.executed).tolist()
            trace["exec_frames"] = robot.exec_frames
        pathlib.Path(args.trace_out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(trace, open(args.trace_out, "w"), ensure_ascii=False, indent=1)
        print(f"trace -> {args.trace_out}")


if __name__ == "__main__":
    main()
