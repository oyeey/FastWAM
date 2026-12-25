"""tianyi2.5 真机接口：观测和动作都走 zmq_bridge.RobotClient。

同构臂（xtele）按需上电，状态流转：
  下电（policy 执行）--键盘 h--> 上电并对齐从臂（主臂随动从臂，等待接管）
  --右手 A 键--> 人工接管（主臂 FK 转 TCP 按绝对位姿下发）--右手 A 键--> 下电
上电对齐阶段再按 h 取消并下电；接管中按 h 等同 A 键交还。主臂下电时读不到手柄按键，
所以第一下信号只能走键盘。

关节和末端位姿不能出现在同一条消息里；没发的那一侧会回到遥操作，所以每次都带上左右臂。
"""

from __future__ import annotations

from collections import deque
import logging
import sys
import time

import cv2
import numpy as np

import policy_convert as pc

logger = logging.getLogger("tienyi25_robot")

_ARMS = ("left", "right")
_IMAGE_KEYS = ("head", "left", "right")
_POSE_ERR_M = 0.0005


def _red(msg: str) -> str:
    return f"\033[1;31m{msg}\033[0m" if sys.stdout.isatty() else msg


def _fmt_eepose(pose: np.ndarray) -> str:
    p = np.asarray(pose, dtype=np.float64).reshape(-1)
    xyz = ", ".join(f"{v:+.4f}" for v in p[:3])
    quat = ", ".join(f"{v:+.4f}" for v in p[3:7])
    return f"xyz=[{xyz}] quat=[{quat}]"


def _first(value) -> float:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("空的关节/夹爪数据")
    return float(arr[0])


def _ee_force(state: dict) -> np.ndarray:
    """左右末端六维力拼成 (12,): 每臂 [Fx, Fy, Fz, Tx, Ty, Tz]。缺测为 NaN。

    只给录制用，不进入 policy state。
    """
    raw = state.get("end_effector_force")
    out = np.full(12, np.nan, dtype=np.float64)
    if not isinstance(raw, dict):
        return out
    for i, name in enumerate(_ARMS):
        value = raw.get(name)
        if value is None:
            continue
        vec = np.asarray(value, dtype=np.float64).reshape(-1)
        if vec.size < 6:
            raise ValueError(f"{name} 末端力维度 {vec.size}，需要 6（Fx Fy Fz Tx Ty Tz）")
        out[i * 6 : (i + 1) * 6] = vec[:6]
    return out


def _rgb_and_jpeg(raw):
    """返回 (RGB HWC, JPEG 码流或 None)。码流按 BGR 解码。"""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(bytes(raw), dtype=np.uint8)
    else:
        buf = np.asarray(raw)
    if buf.ndim == 1:
        buf = np.ascontiguousarray(buf).copy()
        jpg = buf if buf.size >= 2 and buf[0] == 0xFF and buf[1] == 0xD8 else None
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("相机图像解码失败")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), jpg
    if buf.ndim == 3 and buf.shape[-1] == 3:
        return cv2.cvtColor(buf, cv2.COLOR_BGR2RGB), None
    raise ValueError(f"无法识别的图像形状 {getattr(buf, 'shape', None)}")


class Tienyi25Robot:
    """RobotInterface：20 维 policy 动作 <-> tianyi2.5 绝对末端位姿。"""

    def __init__(self, task_cfg: dict, teleop: bool = False):
        from zmq_bridge import RobotClient

        common = task_cfg["common"]
        robot_cfg = common["robot"]
        self._prompt = task_cfg["prompt"]
        self._image_crop = task_cfg["image_crop"]
        if common["control"].get("action_type", "abs") != "abs":
            raise NotImplementedError("tianyi2.5 只支持 action_type=abs")

        self._hz = float(robot_cfg.get("hz", 30.0))
        self._reach_tol = float(robot_cfg.get("reach_tol_joint", 0.06))
        self._reset_joint = task_cfg.get("reset_joint") or {}
        self._reset_duration = float(robot_cfg.get("reset_duration", 3.0))
        separate = robot_cfg.get("reset_separate") or {}
        self._reset_separate = bool(separate.get("enabled", False))
        self._reset_lift = float(separate.get("lift", 0.12))
        self._reset_spread = float(separate.get("spread", 0.10))
        self._grip_sleep = float(robot_cfg.get("gripper_sleep", 0.5))
        self._close_gripper = bool(robot_cfg.get("close_gripper", False))
        self._frame_name = robot_cfg.get("eepose_frame", "waist_yaw_link")
        self._low = robot_cfg.get("abs_pose_limit_low")
        self._high = robot_cfg.get("abs_pose_limit_high")
        self._state_history = int(common["control"].get("state_history", 0))
        self._state_hist: deque[np.ndarray] = deque(maxlen=max(1, self._state_history))
        self._override: dict[str, float | None] = {"left": None, "right": None}
        self._teleop_on = teleop
        self._teleop = None
        self._armed = False
        self._intervened = False
        self._teleop_request = False
        self._hold_cmd: np.ndarray | None = None
        self._hold_while_armed = bool(robot_cfg.get("teleop_hold_while_armed", True))
        self._last_button = False
        self._last_toggle = 0.0
        self._last_teleop: np.ndarray | None = None
        self._last_waist: float | None = None
        self._toggle_pause = float(robot_cfg.get("teleop_toggle_pause", 2.0))
        self._quat_ref: dict[str, np.ndarray] = {}
        self._pose_cmd: dict[str, np.ndarray] = {}
        self._pose_err: dict[str, float] = {}
        self._grip_cmd = {"left": 0.0, "right": 0.0}
        self._grip_time = 0.0
        self._snap: dict | None = None
        self._frame: dict | None = None
        self._command: np.ndarray | None = None
        self._warned_no_force = False

        camera_port = robot_cfg.get("camera_port")
        self._client = RobotClient(
            "tianyi2_5",
            host=robot_cfg.get("robot_ip", "192.168.41.2"),
            state_port=int(robot_cfg.get("state_port", 5566)),
            camera_port=None if camera_port is None else int(camera_port),
            action_port=int(robot_cfg.get("action_port", 7020)),
        )
        try:
            snap = self._read()
            if teleop:
                self._prepare_teleop(robot_cfg)
        except Exception:
            self.close()
            raise
        self._grip_cmd = dict(snap["grip"])
        self._pose_cmd = {name: snap["pose"][name].copy() for name in _ARMS}
        logger.info(
            "tianyi2.5 已连接 %s（state %s / action %s）",
            robot_cfg.get("robot_ip", "192.168.41.2"),
            robot_cfg.get("state_port", 5566),
            robot_cfg.get("action_port", 7020),
        )

    @property
    def done(self) -> bool:
        return False

    @property
    def intervened(self) -> bool:
        """policy 是否让出控制（上电对齐中或人工接管中）。"""
        return self._armed or self._intervened

    @property
    def policy_paused(self) -> bool:
        """policy 动作当前是否没有下发（保持不动等待接管，或人工接管中）。"""
        return self._intervened or (self._armed and self._hold_while_armed)

    @property
    def armed(self) -> bool:
        """同构臂已上电对齐、等待 A 键接管（这段不录制）。"""
        return self._armed

    def request_intervention(self) -> bool:
        """键盘干预信号：下电时上电对齐，已上电时下电交还 policy。下一拍 send_action 执行。
        未启用同构臂时返回 False。"""
        if self._teleop_on:
            self._teleop_request = True
        return self._teleop_on

    @property
    def gripper_override(self) -> dict:
        return dict(self._override)

    def force_gripper(self, side: str, value: float | None) -> None:
        self._override[side] = value

    def get_observation(self) -> dict:
        snap = self._read()
        state = pc.robot_obs_state(snap["tcp"], snap["gripper"])  # FastWAM state：16 维 quat
        if self._state_history > 0:
            hist = list(self._state_hist)
            while len(hist) < self._state_history:
                hist.insert(0, hist[0] if hist else state)
            state = np.concatenate([*hist[-self._state_history :], state]).astype(np.float32)
        # 查询线程也走这里，不能写录制帧，否则会盖掉 send_action 刚记下的那一帧。
        return {
            "images": pc.process_images(snap["images"], self._image_crop),
            "state": state,
            "prompt": self._prompt,
        }

    def send_action(self, action: np.ndarray) -> None:
        if self._teleop_on and self._update_teleop():
            time.sleep(self._toggle_pause)
        if self._intervened:
            snap = self._read()
            data = self._teleop.read(snap["joints"], snap["grip"])
            cmd = self._teleop_to_action(
                data, control_mode="pose", absolute_action=True, action_scale=(1.0, 1.0, 1.0)
            )
            self._last_teleop = np.asarray(
                list(data["joints"]["left"][:8]) + list(data["joints"]["right"][:8]), dtype=np.float32
            )
            self._last_waist = float(data["waist"])
        elif self._armed and self._hold_while_armed:
            cmd = self._hold_cmd.copy()
            self._last_teleop = None
            self._last_waist = None
        else:
            snap = self._snap or self._read()
            cmd = pc.policy_action_to_robot(action, snap["tcp"])
            self._last_teleop = None
            self._last_waist = None
        if self._low is not None and self._high is not None:
            cmd = self._clip(cmd)
        forced = []
        for i, name in enumerate(_ARMS):
            if self._override[name] is not None:
                forced.append(
                    f"{'左' if name == 'left' else '右'} {cmd[i * 8 + 7]:.2f}→{self._override[name]:g}"
                )
                cmd[i * 8 + 7] = self._override[name]
        # if forced:
        #     print(_red(f"[gripper] 强制输出：{'，'.join(forced)}"), flush=True)
        # self._pause_before_step(cmd)
        self._send_pose(cmd)
        self._command = np.asarray(cmd, dtype=np.float32)
        snap = self._read()
        self._cache(snap)
        self._report_pose_error(snap)
        if self._armed:
            self._sync_teleop()

    def offset_left_joint6_tcp(self, action: np.ndarray, delta_deg: float) -> np.ndarray:
        """以实测关节计算 FK 相对变换，并作用于模型给出的左臂 TCP。"""
        from scipy.spatial.transform import Rotation

        from tienyi25_fk import left_tcp_poses

        # 使用最近一次控制反馈，避免后台观测更新 _snap 时改变本步基准。
        frame = self._frame
        measured_joints = frame["joints"][:7] if frame is not None else self._read()["joints"]["left"]
        joints = np.stack((measured_joints, measured_joints))
        joints[1, 5] += np.deg2rad(delta_deg)
        nominal, shifted = left_tcp_poses(joints)
        if not np.all(np.isfinite((nominal, shifted))):
            raise ValueError("左臂 FK 返回了无效 TCP 位姿")
        nominal_rotation = Rotation.from_quat(nominal[3:7])
        model_rotation = Rotation.from_quat(pc.rot6d_to_quat(action[3:9]))
        model_from_fk = model_rotation * nominal_rotation.inv()
        adjusted = action.copy()
        adjusted[:3] += model_from_fk.apply(shifted[:3] - nominal[:3])
        adjusted[3:9] = pc.quat_to_6d((model_from_fk * Rotation.from_quat(shifted[3:7])).as_quat())
        return adjusted

    def reset(self) -> None:
        if self._teleop is not None:
            self._power_off_teleop(banner=False)
        self._teleop_request = False
        logger.info("机器人复位中...")
        self._state_hist.clear()
        if any(v is not None for v in self._override.values()):
            logger.info("复位：清除夹爪强制输出（u/i/j/k）")
            self._override = {"left": None, "right": None}
        default = 1.0 if self._close_gripper else 0.0
        snap = self._read()
        if self._reset_separate and self._reset_joint:
            logger.info("复位：先抬高 %.0fmm 并左右分开 %.0fmm", self._reset_lift * 1000, self._reset_spread * 1000)
            self._grip_cmd = {name: float(snap["grip"][name]) for name in _ARMS}
            self._grip_time = 0.0
            self._retract_apart(snap)
            snap = self._read()
        self._grip_cmd = {"left": default, "right": default}
        self._grip_time = 0.0
        if self._reset_joint:
            curr = {name: snap["joints"][name].copy() for name in _ARMS}
            target = {
                name: np.asarray(self._reset_joint[name], dtype=np.float64).reshape(-1)[:7]
                for name in _ARMS
            }

            n = max(2, int(self._reset_duration * self._hz))
            for t in np.linspace(0.0, 1.0, n):
                self._send_joints({name: (1.0 - t) * curr[name] + t * target[name] for name in _ARMS})
                time.sleep(1.0 / self._hz)
        snap = self._read()
        self._pose_cmd = {name: snap["pose"][name].copy() for name in _ARMS}
        # if self._reset_joint:
        #     err = max(
        #         float(np.abs(snap["joints"][name] - np.asarray(self._reset_joint[name])[:7]).max())
        #         for name in _ARMS
        #     )
        #     if err > self._reach_tol:
        #         raise RuntimeError(
        #             f"复位不到位：最大关节误差 {err:.4f} rad > 阈值 {self._reach_tol}，请检查机器人状态后重启"
        #         )
        logger.info("复位完成")

    def _retract_apart(self, snap: dict) -> None:
        """两手保持当前姿态，TCP 抬高并沿 Y 分开，夹爪保持不动。"""
        start = snap["pose"]
        goal = {}
        for name, sign in (("left", 1.0), ("right", -1.0)):
            pose = start[name].copy()
            pose[1] += sign * self._reset_spread
            pose[2] += self._reset_lift
            goal[name] = pose
        grip = {name: float(snap["grip"][name]) for name in _ARMS}
        n = max(2, int(self._reset_duration * self._hz))
        for t in np.linspace(0.0, 1.0, n):
            poses = {
                name: np.concatenate([(1.0 - t) * start[name][:3] + t * goal[name][:3], start[name][3:7]])
                for name in _ARMS
            }
            cmd = np.concatenate([poses["left"], [grip["left"]], poses["right"], [grip["right"]]])
            self._send_pose(cmd, update_grip=False)
            time.sleep(1.0 / self._hz)

    def hold(self) -> None:
        snap = self._snap or self._read()
        cmd = np.concatenate([
            snap["pose"]["left"], [snap["grip"]["left"]],
            snap["pose"]["right"], [snap["grip"]["right"]],
        ])
        self._grip_time = 0.0
        self._send_pose(cmd)

    def close(self) -> None:
        if self._teleop is not None:
            self._power_off_teleop(banner=False)
        if self._client is not None:
            self._client.close()
            self._client = None

    def last_frame(self) -> dict:
        frame = dict(self._frame)
        frame["robot_command"] = self._command
        frame["teleop_joints"] = self._last_teleop
        frame["teleop_waist"] = self._last_waist
        frame["eepose_error"] = dict(self._pose_err)
        return frame

    def capture_frame(self) -> None:
        self._cache(self._read())

    def _prepare_teleop(self, robot_cfg: dict) -> None:
        """只准备配置和 FK，不连接主臂；启动时 import xtele 以尽早暴露依赖缺失。"""
        from types import SimpleNamespace

        import xtele.equipment.tiansuo.tele_controller_with_hand  # noqa: F401
        from tienyi.teleop import PinKineFK, teleop_to_env_action

        self._teleop_cfg = SimpleNamespace(
            teleop_config_path=robot_cfg.get("teleop_config_path"),
            teleop_skip_sync_check=bool(robot_cfg.get("teleop_skip_sync_check", False)),
            teleop_freq=float(robot_cfg.get("teleop_freq", 30.0)),
            joint_dim=7,
        )
        self._teleop_fk = PinKineFK(robot_model="tienyi2.5")
        self._teleop_to_action = teleop_to_env_action

    def _sync_teleop(self, snap: dict | None = None) -> None:
        snap = snap or self._snap or self._read()
        self._teleop.sync(snap["joints"], snap["grip"])

    def _update_teleop(self) -> bool:
        """处理键盘请求和 A 键，推进同构臂状态。返回本拍是否需要停顿提示。"""
        if self._teleop_request:
            self._teleop_request = False
            if self._teleop is None:
                self._power_on_teleop()
                return False
            self._power_off_teleop()
            return True
        if self._teleop is None or not self._button_toggled():
            return False
        if self._armed:
            self._armed = False
            self._intervened = True
            logger.info("[teleop] 人工接管: ON")
            self._print_banner(
                f"  人工接管 ON（主臂控制中）—— 机器人停顿 {self._toggle_pause:.0f}s 提示，"
                "按 A 键交还 policy（同构臂随即下电）  ",
                "\033[1;33m",
            )
            return True
        self._power_off_teleop()
        return True

    def _power_on_teleop(self) -> None:
        """上电并把主臂对齐到从臂当前位姿，进入等待接管。"""
        from tienyi.teleop import TienYiTeleop

        snap = self._read()
        self._hold_cmd = np.concatenate([
            snap["pose"]["left"], [snap["grip"]["left"]],
            snap["pose"]["right"], [snap["grip"]["right"]],
        ])
        if self._hold_while_armed:
            self._send_pose(self._hold_cmd)
        logger.info("[teleop] 同构臂上电中...")
        try:
            self._teleop = TienYiTeleop(
                self._teleop_cfg,
                fk=self._teleop_fk,
                init_joints=snap["joints"],
                init_grippers=snap["grip"],
            )
            self._sync_teleop(snap)
            self._last_button = self._teleop.is_pressed("right")
        except Exception:
            logger.exception("[teleop] 同构臂上电失败，继续由 policy 控制")
            self._power_off_teleop(banner=False)
            return
        self._last_toggle = time.monotonic()
        self._armed = True
        robot_state = "机器人保持不动" if self._hold_while_armed else "policy 继续执行"
        self._print_banner(
            f"  同构臂已上电并对齐（{robot_state}）—— 握住主臂后按 A 键接管，按 h 取消并下电  ",
            "\033[1;36m",
        )

    def _power_off_teleop(self, banner: bool = True) -> None:
        """同构臂下电（断开 xtele、释放扭矩），控制权交还 policy。"""
        was_intervened = self._intervened
        self._armed = False
        self._intervened = False
        self._hold_cmd = None
        if self._teleop is not None:
            try:
                self._teleop.close()
            except Exception:
                logger.exception("[teleop] 同构臂下电异常")
            self._teleop = None
        if was_intervened:
            logger.info("[teleop] 人工接管: OFF")
        if banner:
            self._print_banner(
                f"  同构臂已下电，policy 自主执行 —— 机器人停顿 {self._toggle_pause:.0f}s 提示，按 h 请求干预  ",
                "\033[1;32m",
            )

    def _button_toggled(self) -> bool:
        """右手柄 A 键边沿触发（松开→按下），0.5s 防抖。"""
        pressed = self._teleop.is_pressed("right")
        toggled = pressed and not self._last_button and time.monotonic() - self._last_toggle > 0.5
        self._last_button = pressed
        if toggled:
            self._last_toggle = time.monotonic()
        return toggled

    def _print_banner(self, msg: str, color: str) -> None:
        line = "=" * 60
        if sys.stdout.isatty():
            print(f"\n{color}{line}\n{msg}\n{line}\033[0m\n", flush=True)
        else:
            print(f"\n{line}\n{msg}\n{line}\n", flush=True)

    def _read(self) -> dict:
        obs = self._client.get_obs(timeout=2.0, fresh=False)
        state = obs.robot_state
        pose, joints, grip = {}, {}, {}
        for name in _ARMS:
            raw = np.asarray(state["arm_pose"][name], dtype=np.float64).reshape(-1)
            quat = raw[3:7]
            norm = np.linalg.norm(quat)
            if norm < 1e-8:
                raise ValueError(f"{name} 姿态四元数无效")
            quat = quat / norm
            prev = self._quat_ref.get(name)
            if prev is not None and float(np.dot(quat, prev)) < 0:
                quat = -quat
            self._quat_ref[name] = quat
            pose[name] = np.hstack([raw[:3], quat])
            joints[name] = np.asarray(state["arm_joints"][name], dtype=np.float64).reshape(-1)[:7].copy()
            grip[name] = _first(state["hand_joints"][name])
        ee_force = _ee_force(state)
        if not self._warned_no_force and not np.isfinite(ee_force).any():
            logger.warning("robot_state 没有 end_effector_force，轨迹中的六维力记为 NaN")
            self._warned_no_force = True

        images, jpegs = {}, {}
        for key in _IMAGE_KEYS:
            raw = next((obs.images[n] for n in (key, f"camera_{key}") if n in obs.images), None)
            if raw is None:
                raise KeyError(f"缺少相机 {key}，现有: {sorted(obs.images)}")
            images[key], jpg = _rgb_and_jpeg(raw)
            if jpg is not None:
                jpegs[key] = jpg
        snap = {
            "pose": pose,
            "joints": joints,
            "grip": grip,
            "tcp": np.concatenate([pose[name] for name in _ARMS]),
            "gripper": np.array([grip[name] for name in _ARMS], dtype=np.float64),
            "joint_vec": np.concatenate([joints[name] for name in _ARMS]),
            "ee_force": ee_force,
            "images": images,
            "jpegs": jpegs if len(jpegs) == len(_IMAGE_KEYS) else None,
        }
        self._snap = snap
        return snap

    def _cache(self, snap: dict) -> None:
        self._frame = {
            "tcp_pose": snap["tcp"],
            "gripper": snap["gripper"],
            "joints": snap["joint_vec"],
            "ee_force": snap["ee_force"],
            "images_jpeg": snap["jpegs"],
            "images_rgb": None if snap["jpegs"] is not None else snap["images"],
        }
        if self._state_history > 0:
            self._state_hist.append(pc.robot_obs_state(snap["tcp"], snap["gripper"]))

    def _hands(self, grips: dict, update: bool) -> dict:
        if update and time.monotonic() - self._grip_time >= self._grip_sleep:
            for name, value in grips.items():
                self._grip_cmd[name] = float(np.clip(value, 0.0, 1.0))
            self._grip_time = time.monotonic()
        return {f"hand_{name}": [self._grip_cmd[name]] for name in _ARMS}

    def _pause_before_step(self, cmd: np.ndarray) -> None:
        """下发前打印当前/目标末端位姿，并等到回车才执行这一步。"""
        snap = self._read()
        for i, name in enumerate(_ARMS):
            label = "左" if name == "left" else "右"
            current = snap["pose"][name]
            target = np.asarray(cmd[i * 8 : i * 8 + 7], dtype=np.float64)
            print(f"  {label}臂 当前 {_fmt_eepose(current)}", flush=True)
            print(f"  {label}臂 目标 {_fmt_eepose(target)}", flush=True)
            input("按 Enter 执行这一步: ")

    def _report_pose_error(self, snap: dict) -> None:
        """记录下发末端位置与读回位置的误差，超过 5 mm 时红字打印。"""
        msgs = []
        errs: dict[str, float] = {}
        for name in _ARMS:
            cmd = self._pose_cmd.get(name)
            if cmd is None:
                continue
            actual = snap["pose"][name][:3]
            err = float(np.linalg.norm(cmd[:3] - actual))
            errs[name] = err
            if err > _POSE_ERR_M:
                label = "左" if name == "left" else "右"
                c = cmd[:3]
                msgs.append(
                    f"{label} {err * 1000:.1f}mm "
                    f"执行[{c[0]:.3f},{c[1]:.3f},{c[2]:.3f}] "
                    f"实际[{actual[0]:.3f},{actual[1]:.3f},{actual[2]:.3f}]"
                )
        self._pose_err = errs
        # if msgs:
        #     print(_red(f"[eepose] 位置误差 > {_POSE_ERR_M * 1000:.0f}mm：{'；'.join(msgs)}"), flush=True)

    def _send_pose(self, cmd16: np.ndarray, update_grip: bool = True) -> None:
        grips = {}
        for i, name in enumerate(_ARMS):
            pose = np.asarray(cmd16[i * 8 : i * 8 + 7], dtype=np.float64).copy()
            if np.linalg.norm(pose[3:7]) >= 0.5:
                self._pose_cmd[name] = pose
            elif name not in self._pose_cmd:
                raise ValueError(f"{name} 位姿四元数无效")
            grips[name] = float(cmd16[i * 8 + 7])
        fields = {
            "eepose_frame": self._frame_name,
            **{
                f"eepose_{name}": {"pos": self._pose_cmd[name][:3], "quat": self._pose_cmd[name][3:7]}
                for name in _ARMS
            },
        }
        fields.update(self._hands(grips, update_grip))
        self._client.execute_action(**fields)

    def _send_joints(self, joints: dict) -> None:
        fields = {f"arm_{name}": np.asarray(q, dtype=np.float64).reshape(-1)[:7] for name, q in joints.items()}
        fields.update(self._hands({}, update=False))
        self._client.execute_action(**fields)

    def _clip(self, cmd16: np.ndarray) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        out = np.array(cmd16, dtype=np.float64, copy=True)
        for i, name in enumerate(_ARMS):
            euler = Rotation.from_quat(out[i * 8 + 3 : i * 8 + 7]).as_euler("xyz")
            vec = np.clip(np.concatenate([out[i * 8 : i * 8 + 3], euler]), self._low[name], self._high[name])
            out[i * 8 : i * 8 + 3] = vec[:3]
            out[i * 8 + 3 : i * 8 + 7] = Rotation.from_euler("xyz", vec[3:6]).as_quat()
        return out
