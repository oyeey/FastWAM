"""tienyi 真机适配器：把 TienYiEnv 包成 rtc_client 的 RobotInterface。

- get_observation: env 观测 -> policy 输入（图像裁剪/缩放/CHW + 16 维 quat state + prompt）
- send_action: 模型 20 维动作 -> 可选安全盒裁剪 -> env 绝对位姿指令(16)
- reset: 关节插值复位（task 配置 reset_joint 时），并做到位校验；teleop 时主臂随动复位
- hold: 以当前 TCP 位姿下发一次保持指令（停止动作时用）
- teleop（同构臂接管）: 回合中按主臂右手柄 A 键切换接管/交还；接管时主臂关节 FK
  转成 TCP pose，按绝对位姿下发（与 policy 同一条 pose 通道），安全盒同样生效
- 夹爪强制输出（force_gripper）: run_episode 非键盘接管时按 u/i/j/k 强制左/右夹爪输出
  0(张开)/1(闭合)，覆盖 policy 与主臂通道的夹爪维；再按同键解除，reset 或 h 接管时自动清除

只在机器人控制机上可用（依赖 xrocs/gymnasium，TienYiEnv 初始化时连接站点）。
"""

from __future__ import annotations

from collections import deque
import logging
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

import policy_convert as pc

logger = logging.getLogger("tienyi_robot")

_ARMS = ("left", "right")


def _red(msg: str) -> str:
    """终端红色加粗（非 tty 返回原文，避免日志混入 ANSI 转义）。"""
    return f"\033[1;31m{msg}\033[0m" if sys.stdout.isatty() else msg


class TienyiPolicyRobot:
    """RobotInterface 实现（见 robot/rtc_client.py 的契约）。"""

    def __init__(self, task_cfg: dict, teleop: bool = False):
        from tienyi.env import TienYiEnv  # 延迟导入：本机无 gymnasium/xrocs 时不影响 mock
        from tienyi.config import TienYiConfig

        common = task_cfg["common"]
        robot_cfg = common["robot"]

        self._prompt = task_cfg["prompt"]
        self._image_crop = task_cfg["image_crop"]
        self._action_type = common["control"].get("action_type", "abs")
        if self._action_type != "abs":
            raise NotImplementedError(f"action_type={self._action_type} 暂不支持（模型需为 abs 训练）")
        self._reach_tol = float(robot_cfg.get("reach_tol_joint", 0.05))
        self._reset_joint = task_cfg.get("reset_joint")
        self._safety_low = robot_cfg.get("abs_pose_limit_low")
        self._safety_high = robot_cfg.get("abs_pose_limit_high")
        self._teleop_enabled = teleop
        self._intervened = False
        # 非键盘接管时强制夹爪输出（u/i/j/k）：None=不强制，0/1=强制张开/闭合
        self._gripper_override: dict[str, float | None] = {"left": None, "right": None}
        self._last_toggle = 0.0
        self._last_button = False
        self._teleop_debounce = 0.5  # 边沿触发后的防抖间隔（秒），防止触点抖动连发
        self._toggle_pause = float(robot_cfg.get("teleop_toggle_pause", 2.0))  # 切换提示停顿（秒），期间不录制
        # 历史帧按模型采集周期采样，servo 提频后不缩短历史窗口。
        self._state_history = int(common["control"].get("state_history", 0))
        self._model_fps = float(common["control"].get("fps", 30))
        self._servo_fps = float(common["control"].get("servo_fps", self._model_fps))
        if self._model_fps <= 0 or self._servo_fps <= 0:
            raise ValueError("control.fps 和 control.servo_fps 必须 > 0")
        history_len = max(1, int(np.ceil((self._state_history + 2) * self._servo_fps / self._model_fps)) + 1)
        self._state_hist: deque[tuple[float, np.ndarray]] = deque(maxlen=history_len)

        env_config = TienYiConfig(
            station_config_path=robot_cfg["station_config_path"],
            control_mode="pose",
            absolute_action=True,  # 16 维: [xyz + quat + gripper] x 2
            hz=self._servo_fps,
            reset_joint=self._reset_joint or {},
            reset_duration=float(robot_cfg.get("reset_duration", 3.0)),
            close_gripper=bool(robot_cfg.get("close_gripper", False)),
            gripper_sleep=float(robot_cfg.get("gripper_sleep", 0.5)),
            activate_controllers_on_reset=bool(robot_cfg.get("activate_controllers_on_reset", False)),
            ego_mode=teleop,  # 启用同构臂时 env init 即连接主臂
            teleop_config_path=robot_cfg.get("teleop_config_path"),
            teleop_freq=float(robot_cfg.get("teleop_freq", 30.0)),
            teleop_skip_sync_check=bool(robot_cfg.get("teleop_skip_sync_check", False)),
            robot_model=robot_cfg.get("robot_model", "tienyi2.0"),
            max_episode_length=10**9,  # 回合由人工/RTC 控制，不用 env 的截断
        )
        self._env = TienYiEnv(env_config)
        if teleop:
            from tienyi.teleop import teleop_to_env_action

            self._teleop_to_env_action = teleop_to_env_action
        self._last_frame: dict | None = None
        self._last_command: np.ndarray | None = None
        self._last_teleop: np.ndarray | None = None   # 接管 tick 的主臂原始关节+手柄(16)
        self._last_waist: float | None = None         # 接管 tick 的主臂腰关节

    # ------------------------------------------------------------------ #
    # RobotInterface
    # ------------------------------------------------------------------ #
    @property
    def done(self) -> bool:
        return False

    def get_observation(self) -> dict:
        obs = self._env._get_obs()
        images = pc.process_images(obs["images"], self._image_crop)
        state = pc.robot_obs_state(obs["state"]["tcp_pose"], obs["state"]["gripper_pose"])
        if self._state_history > 0:
            hist = list(self._state_hist)
            if self._servo_fps == self._model_fps:
                past_states = [past_state for _, past_state in hist]
                while len(past_states) < self._state_history:
                    past_states.insert(0, past_states[0] if past_states else state)
                past_states = past_states[-self._state_history :]
            else:
                now = time.perf_counter()
                past_states = []
                for offset in range(self._state_history, 0, -1):
                    target = now - offset / self._model_fps
                    selected = hist[0][1] if hist else state
                    for timestamp, past_state in hist:
                        if timestamp > target:
                            break
                        selected = past_state
                    past_states.append(selected)
            state = np.concatenate([*past_states, state]).astype(np.float32)
        # 注意：此处不写 last_frame/历史缓存。后台查询线程也走这个函数，若在此缓存会覆盖
        # send_action 写入的录制帧（竞态）。录制帧只由 send_action / capture_frame 更新。
        return {"images": images, "state": state, "prompt": self._prompt}

    def send_action(self, action: np.ndarray) -> None:
        if self._teleop_enabled and self._poll_intervention():
            # 切换提示停顿：机器人保持不动，让操作员明确感知状态已切换。
            # RTC 循环在此阻塞，停顿期间不产生 tick，录制自然跳过（/timestamps 可见 ~2s 空洞）。
            time.sleep(self._toggle_pause)
        if self._intervened:
            # 同构臂接管：主臂关节 FK 转 TCP pose，走与 policy 相同的绝对位姿通道
            data = self._env.get_teleop_action()
            cmd16 = self._teleop_to_env_action(
                data,
                control_mode="pose",
                absolute_action=True,
                action_scale=self._env.config.action_scale,
                currpos=self._env.currpos,
            )
            # 主臂原始数据入录制帧（非接管 tick 置 None，recorder 记 NaN）
            self._last_teleop = np.asarray(
                list(data["joints"]["left"][:8]) + list(data["joints"]["right"][:8]), dtype=np.float32
            )
            self._last_waist = float(data["waist"])
        else:
            curr_tcp = self._env_state()["tcp_pose"]
            cmd16 = pc.policy_action_to_robot(action, curr_tcp)
            self._last_teleop = None
            self._last_waist = None
        if self._safety_low is not None and self._safety_high is not None:
            cmd16 = self._clip_safety(cmd16)
        forced = []
        for i, name in enumerate(_ARMS):  # 键盘强制夹爪输出：覆盖 policy/主臂通道的夹爪维
            if self._gripper_override[name] is not None:
                forced.append(
                    f"{'左' if name == 'left' else '右'} {cmd16[i * 8 + 7]:.2f}→{self._gripper_override[name]:g}"
                )
                cmd16[i * 8 + 7] = self._gripper_override[name]
        if forced:  # 每次替换输出一行（每 tick，红色），帮助确认强制状态
            print(_red(f"[gripper] 强制输出：{'，'.join(forced)}"), flush=True)
        # env.step 内部已 _get_obs 并通过返回值给出，直接复用；再调一次会让每 tick
        # 多做一遍 ROS 状态读取 + 3 路图像解码，控制环从 30Hz 掉到 ~15Hz。
        # sleep=False：跳过 step 内部的 1/hz 休眠，节拍完全由外层 RTC 环控制
        # （双重节拍使 tick=33ms休眠+开销，结构上到不了 30Hz）。
        obs, *_ = self._env.step(cmd16, sleep=False)
        self._last_command = cmd16
        self._cache_frame(obs)
        if self._teleop_enabled and not self._intervened:
            self._env.sync_teleop()  # 主臂随动从臂，保证下次接管无跳变

    @property
    def intervened(self) -> bool:
        """当前是否处于同构臂人工接管。"""
        return self._intervened

    @property
    def gripper_override(self) -> dict:
        """当前夹爪强制输出状态：{"left": 值|None, "right": 值|None}（None=不强制）。"""
        return dict(self._gripper_override)

    def force_gripper(self, side: str, value: float | None) -> None:
        """强制一侧夹爪输出（0=张开 1=闭合），value=None 解除（恢复 policy/主臂控制）。"""
        self._gripper_override[side] = value

    def _poll_intervention(self) -> bool:
        """轮询主臂右手柄 A 键（button["right"][0]），边沿触发：松开->按下的瞬间切换接管。

        按住不重复触发；切换后 teleop_debounce 秒内的再次按下忽略（防触点抖动）。
        返回本 tick 是否发生了切换（调用方据此停顿 teleop_toggle_pause 秒作提示）。
        """
        pressed = self._env.teleop.is_pressed("right")
        toggled = (
            pressed
            and not self._last_button
            and time.monotonic() - self._last_toggle > self._teleop_debounce
        )
        self._last_button = pressed
        if toggled:
            self._intervened = not self._intervened
            self._last_toggle = time.monotonic()
            logger.info(f"[teleop] 人工接管: {'ON' if self._intervened else 'OFF'}")
            self._print_toggle_banner()
        return toggled

    def _print_toggle_banner(self) -> None:
        """接管状态切换的醒目终端横幅（tty 下加粗彩色，非 tty 输出纯文本）。"""
        if self._intervened:
            msg = f"  人工接管 ON（主臂控制中）—— 机器人停顿 {self._toggle_pause:.0f}s 提示，按 A 键交还 policy  "
            color = "\033[1;33m"  # 加粗黄
        else:
            msg = f"  人工接管 OFF（policy 自主执行）—— 机器人停顿 {self._toggle_pause:.0f}s 提示，按 A 键接管  "
            color = "\033[1;32m"  # 加粗绿
        line = "=" * 60
        if sys.stdout.isatty():
            print(f"\n{color}{line}\n{msg}\n{line}\033[0m\n", flush=True)
        else:
            print(f"\n{line}\n{msg}\n{line}\n", flush=True)

    def last_frame(self) -> dict:
        """最近一次观测+指令（recorder 用）。"""
        frame = dict(self._last_frame)
        frame["robot_command"] = self._last_command
        frame["teleop_joints"] = self._last_teleop
        frame["teleop_waist"] = self._last_waist
        return frame

    def capture_frame(self) -> None:
        """主动抓一帧原始观测写入 last_frame（recorder 录回合初始帧 s_0 用）。"""
        self._cache_frame(self._env._get_obs())

    def reset(self) -> None:
        logger.info("机器人复位中...")
        self._state_hist.clear()  # 历史不跨回合（对齐训练数据 episode 边界 clamp 语义）
        if any(v is not None for v in self._gripper_override.values()):
            logger.info("复位：清除夹爪强制输出（u/i/j/k）")
            self._gripper_override = {"left": None, "right": None}
        self._env.reset()
        if self._reset_joint:
            errs = []
            for name in _ARMS:
                curr = np.asarray(self._env.curr_arm_joints[name])[:7]
                target = np.asarray(self._reset_joint[name])[:7]
                errs.append(float(np.abs(curr - target).max()))
            if max(errs) > self._reach_tol:
                raise RuntimeError(
                    f"复位不到位：最大关节误差 {max(errs):.4f} rad > 阈值 {self._reach_tol}，"
                    f"请检查机器人状态后重启程序"
                )
        if self._teleop_enabled:
            self._intervened = False
            self._env.sync_teleop()  # 主臂随动到复位位姿（接管前必须对齐）
            logger.info("同构臂已同步到复位位姿")
        logger.info("复位完成")

    
    def raise_tcps(self, dz: float = 0.05, duration: float = 1.0) -> None:
        """左右 TCP 同时沿基座 z 抬高 dz 米，姿态与夹爪保持不变。

        按控制频率线性插值下发，避免单步跳变；随后的关节复位从抬高后的位姿出发。
        """
        logger.info(f"左右 TCP 抬高 {dz:.3f} m ...")
        self._env._update_currpos()
        state = self._env_state()
        tcp = np.asarray(state["tcp_pose"], dtype=np.float64)
        gripper = np.asarray(state["gripper_pose"], dtype=np.float64).reshape(-1)
        n = max(2, int(duration * self._env.hz))
        start_z = np.array([tcp[2], tcp[9]], dtype=np.float64)
        for z in np.linspace(start_z, start_z + dz, n):
            cmd = np.concatenate([tcp[:7], [gripper[0]], tcp[7:], [gripper[1]]])
            cmd[2] = z[0]
            cmd[10] = z[1]
            if self._safety_low is not None and self._safety_high is not None:
                cmd = self._clip_safety(cmd)
            self._env.step(cmd, sleep=True)
        logger.info("TCP 抬高完成")

    


    def hold(self) -> None:
        """保持当前 TCP 位姿（停止动作时调用）。"""
        tcp = self._env_state()["tcp_pose"]
        gripper = self._env_state()["gripper_pose"]
        self._env.step(np.concatenate([tcp[:7], [gripper[0]], tcp[7:], [gripper[1]]]))

    def close(self) -> None:
        self._env.close()

    # ------------------------------------------------------------------ #
    # 内部
    # ------------------------------------------------------------------ #
    def _env_state(self) -> dict:
        return {
            "tcp_pose": np.concatenate([self._env.currpos[name] for name in _ARMS]),
            "gripper_pose": np.concatenate(
                [np.atleast_1d(self._env.curr_gripper_joints[name]) for name in _ARMS]
            ).astype(np.float64),
        }

    def _cache_frame(self, obs: dict) -> None:
        self._last_frame = {
            "tcp_pose": obs["state"]["tcp_pose"],
            "gripper": obs["state"]["gripper_pose"],
            "joints": obs["state"]["joints"],
            "images_jpeg": dict(self._env.curr_images_jpeg),
        }
        if self._state_history > 0:
            state = pc.robot_obs_state(obs["state"]["tcp_pose"], obs["state"]["gripper_pose"])
            self._state_hist.append((time.perf_counter(), state))

    def _clip_safety(self, cmd16: np.ndarray) -> np.ndarray:
        """绝对位姿安全盒（env 在 absolute 模式下不裁剪，这里补上）。"""
        out = cmd16.copy()
        for i, name in enumerate(_ARMS):
            pose = out[i * 8 : i * 8 + 7].copy()
            euler = Rotation.from_quat(pose[3:7]).as_euler("xyz")
            vec = np.concatenate([pose[:3], euler])
            vec = np.clip(vec, self._safety_low[name], self._safety_high[name])
            out[i * 8 : i * 8 + 3] = vec[:3]
            out[i * 8 + 3 : i * 8 + 7] = Rotation.from_euler("xyz", vec[3:6]).as_quat()
        return out
