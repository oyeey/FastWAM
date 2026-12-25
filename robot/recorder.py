"""回合数据录制：逐 tick 增量写 hdf5（内存有界），结束时写元数据。

文件布局（trajectory-<时间戳>_<成败>.hdf5，finish 时按成败在文件名末尾追加 1/0 并归入对应状态目录）：
  /action/model_output   (T, 20) float32   模型实际下发的动作（policy 空间）
  /action/robot_command  (T, 16) float32   转换后下发给机器人的指令（xyz+quat+grip x2）
  online=True 时额外记录：
  /action/base / action/residual_normalized / action/residual_applied  ACT、原始和实际残差
  /policy_version      (T,) int64          每 tick 固定的 residual actor 版本
  attrs 另含 online_schema_version / episode_id / status / terminated
  /observations/tcp_pose (N, 14) float64   双臂 TCP 位姿（xyz+quat x2）
  /observations/gripper  (N, 2)  float64
  /observations/joints   (N, 14) float64   双臂关节角
  /observations/images/{head,left,right} (N,) vlen uint8  相机原始 JPEG 码流（640x480；mock 为 cv2 重编码）
  /timestamps            (T,)  float64     perf_counter 秒
  /is_intervention       (T,)  bool        该 tick 是否为键盘或同构臂人工接管执行
  /teleop/master_joints  (T, 16) float32   主臂原始关节+手柄（每臂 [j0..j6, hand]），仅接管 tick 有效，其余 NaN
  /teleop/waist          (T,)  float32     主臂腰关节，仅接管 tick 有效，其余 NaN
  /debug/query/*                       每次推理查询的调试信息（Q 条，由 rtc_client on_query 回调写入）：
    tick/trajectory_step/timestamp/infer_ms/flight_ms/skip/buffer_remaining/measured_rate  (Q,)
    server           (Q,) utf-8           本次查询使用的 Server 名称、类型与地址
    state            (Q, S) float32       发给 policy 的状态（未归一化；S=16，开 state_history 时为 16*(N+1)）
    chunk            (Q, H, 20) float32   policy 返回的原始动作块（时间对齐裁剪前）
    images/<cam>     (Q, C, H, W) uint8   发给 policy 的图像（与推理输入逐字节一致）
  attrs: task_name / prompt / success / action_type / fps / server / 时间信息 /
         intervention_ticks / obs_layout / query_count

观测与动作的对齐（obs 序列长度 N 与 action 长度 T 的关系）：
  - 未调 record_init（旧格式）：N == T，obs[t] 是 action[t] 执行后的观测，无初始帧；
  - 调用 record_init（新格式）：N == T+1，obs[0] 为回合初始观测 s_0，obs[t+1] 为
    action[t] 执行后的观测，(obs[t], action[t]) 即训练约定的 (state[t], action[t]=state[t+1])；
    attrs["obs_layout"] == "init+post_action" 标记（无此 attrs 的旧文件按旧格式处理）。

每秒（fps 个 tick）flush 一次，进程被异常终止时已录数据不丢。
"""

from __future__ import annotations

import datetime
import pathlib
import threading
import time

import cv2
import h5py
import numpy as np

IMAGE_KEYS = ("head", "left", "right")


class EpisodeRecorder:
    def __init__(
        self,
        record_dir: str | pathlib.Path,
        *,
        task_name: str,
        prompt: str,
        action_type: str,
        fps: int,
        server: str,
        jpeg_quality: int = 95,
        online: bool = False,
        episode_id: str | None = None,
        residual_dim: int = 4,
    ):
        self._dir = pathlib.Path(record_dir)
        self._online = online
        self._residual_dim = residual_dim
        self._meta = {
            "task_name": task_name,
            "prompt": prompt,
            "action_type": action_type,
            "fps": fps,
            "server": server,
            **({"episode_id": episode_id} if episode_id is not None else {}),
        }
        self._jpeg_quality = jpeg_quality
        self._flush_every = max(1, int(fps))  # 每秒 flush 一次
        self._h5: h5py.File | None = None
        self._path: pathlib.Path | None = None
        self._t0_wall = None
        self._n = 0
        self._n_obs = 0
        self._n_intervened = 0
        self._nq = 0
        # record_tick 在主线程、record_query 在 RTC 查询线程调用，h5py 写操作需互斥
        self._lock = threading.Lock()

    @property
    def path(self) -> pathlib.Path | None:
        return self._path

    def start(self, success_dir: str = "unmarked") -> None:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = self._dir / success_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        self._path = out_dir / f"trajectory-{ts}.hdf5"
        self._t0_wall = datetime.datetime.now().isoformat(timespec="seconds")
        self._h5 = h5py.File(self._path, "w")

        def resizable(group: str, shape: tuple, dtype, chunks: tuple | None = None):
            return self._h5.create_dataset(
                group, shape=(0, *shape), maxshape=(None, *shape), dtype=dtype, chunks=chunks
            )

        resizable("action/model_output", (20,), np.float32, (128, 20))
        resizable("action/robot_command", (16,), np.float32, (128, 16))
        if self._online:
            resizable("action/base", (20,), np.float32, (128, 20))
            resizable("action/residual_normalized", (self._residual_dim,), np.float32, (128, self._residual_dim))
            resizable("action/residual_applied", (self._residual_dim,), np.float32, (128, self._residual_dim))
            self._h5.create_dataset(
                "policy_version", shape=(0,), maxshape=(None,), dtype=np.int64, chunks=(1024,)
            )
            self._h5.attrs["online_schema_version"] = 1
        resizable("observations/tcp_pose", (14,), np.float64, (128, 14))
        resizable("observations/gripper", (2,), np.float64, (128, 2))
        resizable("observations/joints", (14,), np.float64, (128, 14))
        self._h5.create_dataset("timestamps", shape=(0,), maxshape=(None,), dtype=np.float64, chunks=(1024,))
        self._h5.create_dataset("is_intervention", shape=(0,), maxshape=(None,), dtype=np.bool_, chunks=(1024,))
        resizable("teleop/master_joints", (16,), np.float32, (128, 16))
        self._h5.create_dataset("teleop/waist", shape=(0,), maxshape=(None,), dtype=np.float32, chunks=(1024,))
        vlen_u8 = h5py.special_dtype(vlen=np.uint8)
        for key in IMAGE_KEYS:
            self._h5.create_dataset(
                f"observations/images/{key}", shape=(0,), maxshape=(None,), dtype=vlen_u8, chunks=(64,)
            )
        self._n = 0
        self._n_obs = 0
        self._n_intervened = 0

    def record_init(
        self,
        *,
        tcp_pose: np.ndarray,
        gripper: np.ndarray,
        joints: np.ndarray,
        images_jpeg: dict[str, np.ndarray] | None = None,
        images_rgb: dict[str, np.ndarray] | None = None,
    ) -> None:
        """录回合初始观测 s_0（只有观测，没有动作）。只能在回合开始调用一次。

        调用后 obs 序列比 action 长 1，(obs[t], action[t]) 按训练约定对齐。
        """
        if self._h5 is None:
            raise RuntimeError("recorder 未 start")
        if self._n_obs != 0 or self._n != 0:
            raise RuntimeError("record_init 只能在回合开始（record_tick 之前）调用一次")
        self._write_obs(0, tcp_pose, gripper, joints, self._encode_images(images_jpeg, images_rgb))
        self._n_obs = 1
        self._h5.attrs["obs_layout"] = "init+post_action"

    def record_tick(
        self,
        *,
        model_action: np.ndarray,
        robot_command: np.ndarray | None,
        tcp_pose: np.ndarray,
        gripper: np.ndarray,
        joints: np.ndarray,
        images_jpeg: dict[str, np.ndarray] | None = None,
        images_rgb: dict[str, np.ndarray] | None = None,
        intervention: bool = False,
        teleop_joints: np.ndarray | None = None,
        teleop_waist: float | None = None,
        base_action: np.ndarray | None = None,
        residual_normalized: np.ndarray | None = None,
        residual_applied: np.ndarray | None = None,
        policy_version: int = 0,
    ) -> None:
        """在 RTC tick 里调用。obs 写在动作执行后的位置（record_init 后为 t+1）。
        teleop_joints/teleop_waist 仅接管 tick 传入（主臂原始数据），否则记 NaN。"""
        if self._h5 is None:
            raise RuntimeError("recorder 未 start")
        with self._lock:
            i = self._n
            for group, value in (
                ("action/model_output", model_action),
                ("action/robot_command", robot_command if robot_command is not None else np.full(16, np.nan)),
            ):
                ds = self._h5[group]
                ds.resize((i + 1, *ds.shape[1:]))
                ds[i] = value
            if self._online:
                if base_action is None or residual_normalized is None or residual_applied is None:
                    raise ValueError("online 录制必须提供 base_action 和两组 residual")
                for group, value in (
                    ("action/base", base_action),
                    ("action/residual_normalized", residual_normalized),
                    ("action/residual_applied", residual_applied),
                ):
                    ds = self._h5[group]
                    ds.resize((i + 1, *ds.shape[1:]))
                    ds[i] = value
                version = self._h5["policy_version"]
                version.resize((i + 1,))
                version[i] = policy_version
            ts = self._h5["timestamps"]
            ts.resize((i + 1,))
            ts[i] = time.perf_counter()
            iv = self._h5["is_intervention"]
            iv.resize((i + 1,))
            iv[i] = intervention
            if intervention:
                self._n_intervened += 1
            tj = self._h5["teleop/master_joints"]
            tj.resize((i + 1, 16))
            tj[i] = teleop_joints if teleop_joints is not None else np.full(16, np.nan, dtype=np.float32)
            tw = self._h5["teleop/waist"]
            tw.resize((i + 1,))
            tw[i] = np.nan if teleop_waist is None else teleop_waist
            self._write_obs(self._n_obs, tcp_pose, gripper, joints, self._encode_images(images_jpeg, images_rgb))
            self._n_obs += 1
            self._n += 1
            if self._n % self._flush_every == 0:
                self._h5.flush()

    def record_query(
        self,
        *,
        tick: int,
        obs: dict,
        actions: np.ndarray,
        infer_s: float,
        flight_s: float,
        skip: float,
        buffer_remaining: int,
        measured_rate: float,
        trajectory_step: float | None = None,
        server: str = "unknown",
    ) -> None:
        """录一次推理查询的调试信息（由 RTC 查询线程经 on_query 回调调用，内部加锁）。

        obs 为实际发给 policy 的观测（images CHW uint8 + state(S)，
        S=16 或堆叠后的 16*(N+1)）；actions 为 policy 返回的原始动作块（时间对齐裁剪前，(H, 20)）。
        时序集成模式下 skip 是结果返回时已经过去的轨迹帧数（可为小数），buffer_remaining 固定为 0；
        trajectory_step 是查询观测对应的模型轨迹帧，普通 buffer 模式为 NaN。
        """
        if self._h5 is None:
            raise RuntimeError("recorder 未 start")
        actions = np.asarray(actions, dtype=np.float32)
        with self._lock:
            self._ensure_query_group(obs, actions)
            g = self._h5["debug/query"]
            i = self._nq

            def put(name: str, value) -> None:
                ds = g[name]
                ds.resize((i + 1, *ds.shape[1:]))
                ds[i] = value

            put("tick", tick)
            put("trajectory_step", np.nan if trajectory_step is None else trajectory_step)
            put("timestamp", time.perf_counter())
            put("server", server)
            put("infer_ms", infer_s * 1000.0)
            put("flight_ms", flight_s * 1000.0)
            put("skip", skip)
            put("buffer_remaining", buffer_remaining)
            put("measured_rate", measured_rate)
            put("state", np.asarray(obs["state"], dtype=np.float32))
            put("chunk", self._fit_chunk(g["chunk"], actions))
            for key, ds in g["images"].items():
                ds.resize((i + 1, *ds.shape[1:]))
                ds[i] = np.asarray(obs["images"][key])
            self._nq += 1

    def _ensure_query_group(self, obs: dict, actions: np.ndarray) -> None:
        """首次 record_query 时按实际形状创建 debug/query 数据集（后续查询形状需一致）。"""
        if "debug" in self._h5:
            return
        g = self._h5.create_group("debug/query")

        def rs(name: str, shape: tuple, dtype) -> None:
            chunks = (1024,) if not shape else (4, *shape)
            g.create_dataset(name, shape=(0, *shape), maxshape=(None, *shape), dtype=dtype, chunks=chunks)

        rs("tick", (), np.int32)
        rs("trajectory_step", (), np.float64)
        rs("timestamp", (), np.float64)
        rs("server", (), h5py.string_dtype(encoding="utf-8"))
        rs("infer_ms", (), np.float32)
        rs("flight_ms", (), np.float32)
        rs("skip", (), np.float32)
        rs("buffer_remaining", (), np.int32)
        rs("measured_rate", (), np.float32)
        rs("state", tuple(np.asarray(obs["state"]).shape), np.float32)  # 16 维，或堆叠模式 16*(N+1)
        rs("chunk", actions.shape, np.float32)  # (H, 20)
        imgs = g.create_group("images")
        for key, img in obs["images"].items():
            img = np.asarray(img)
            imgs.create_dataset(
                key, shape=(0, *img.shape), maxshape=(None, *img.shape), dtype=img.dtype, chunks=(1, *img.shape)
            )

    @staticmethod
    def _fit_chunk(ds: h5py.Dataset, actions: np.ndarray) -> np.ndarray:
        """动作块长度与数据集 H 对齐：过长截断，过短用最后一步补齐。"""
        horizon = ds.shape[1]
        if len(actions) >= horizon:
            return actions[:horizon]
        pad = np.repeat(actions[-1:], horizon - len(actions), axis=0)
        return np.concatenate([actions, pad], axis=0)

    def finish(self, success: bool, note: str = "", *, status: str | None = None, terminated: bool = True) -> pathlib.Path:
        """写入元数据并关闭文件。status 可显式指定 aborted/discarded 等归档目录。"""
        if self._h5 is None:
            raise RuntimeError("recorder 未 start")
        self._h5.attrs.update(
            {
                **self._meta,
                "success": bool(success),
                "note": note,
                "status": status or ("success" if success else "fail"),
                "terminated": bool(terminated),
                "num_frames": self._n,
                "intervention_ticks": self._n_intervened,
                "query_count": self._nq,
                "start_time": self._t0_wall,
                "end_time": datetime.datetime.now().isoformat(timespec="seconds"),
            }
        )
        self._h5.close()
        self._h5 = None
        final_dir = self._dir / (status or ("success" if success else "fail"))
        final_dir.mkdir(parents=True, exist_ok=True)
        # 文件名末尾追加成败标记：成功 _1，失败 _0
        final_path = final_dir / f"{self._path.stem}_{int(success)}{self._path.suffix}"
        if final_path != self._path:
            self._path.rename(final_path)
        self._path = final_path
        return final_path

    def abort(self) -> None:
        """丢弃本回合：关闭并删除半成品文件。"""
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None
        if self._path is not None and self._path.exists():
            self._path.unlink()

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _encode_images(
        self,
        images_jpeg: dict[str, np.ndarray] | None,
        images_rgb: dict[str, np.ndarray] | None,
    ) -> dict[str, np.ndarray]:
        """images_jpeg 为相机原始码流时直接使用（与采集数据集格式一致）；
        仅 images_rgb（mock 机器人）时回退 cv2 重编码，约 1~3ms/帧。"""
        if images_jpeg is None and images_rgb is None:
            raise ValueError("必须提供 images_jpeg 或 images_rgb")
        out = {}
        for key in IMAGE_KEYS:
            if images_jpeg is not None:
                buf = images_jpeg[key]
                jpg = np.frombuffer(buf, dtype=np.uint8) if isinstance(buf, (bytes, bytearray)) else np.asarray(buf, dtype=np.uint8)
                if jpg.ndim != 1 or jpg[0] != 0xFF or jpg[1] != 0xD8:
                    raise ValueError(f"images_jpeg[{key!r}] 不是 JPEG 码流（前字节 {bytes(jpg[:4]).hex()}）")
            else:
                img = cv2.cvtColor(np.asarray(images_rgb[key]), cv2.COLOR_RGB2BGR)
                jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality])[1].flatten()
            out[key] = jpg
        return out

    def _write_obs(
        self,
        i: int,
        tcp_pose: np.ndarray,
        gripper: np.ndarray,
        joints: np.ndarray,
        jpgs: dict[str, np.ndarray],
    ) -> None:
        for group, value in (
            ("observations/tcp_pose", tcp_pose),
            ("observations/gripper", gripper),
            ("observations/joints", joints),
        ):
            ds = self._h5[group]
            ds.resize((i + 1, *ds.shape[1:]))
            ds[i] = value
        for key in IMAGE_KEYS:
            ds = self._h5[f"observations/images/{key}"]
            ds.resize((i + 1,))
            ds[i] = jpgs[key]
