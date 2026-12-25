"""tienyi 真机推理回合主程序。

流程（--task-name 指定任务，配置见 robot/config.yaml + config.yaml.local 覆盖）：

    启动 → 自动复位 → [等待 Enter / 按配置自动开始] → 回合（云端推理 + RTC 执行 + 录制）
      ├─ 按 s → 停止并保持，标记成功，保存 hdf5
      ├─ 按 f → 停止并保持，标记失败，保存 hdf5
      ├─ 按 1～9 → 切换 Server；列表集成中只允许切入列表外 Server，下一回合恢复集成
      ├─ 按 c → 清空当前动作 buffer，丢弃在途旧结果并用最新观测重新查询
      ├─ 按 t → 轨迹速度降速/恢复（speed_factor ↔ speed_factor/slowdown_factor；降速期间每 tick 红色提示）
      ├─ 按 h → 键盘人工接管/交还 policy；切换时清空 buffer，接管期间忽略 policy 动作
      ├─ 接管中 wasd/qe → 左臂基坐标系平移，方向键/PageUp/PageDown → 右臂平移
      ├─ 接管中 u/i/j/k → 左开/左关/右开/右关，每按一次调整 0.1 并限制在 0～1
      ├─ 非接管中 u/i、j/k → 左右夹爪缓动强制开/关，到位保持，再按同键解除（复位时清除）
      ├─ 任务配置 auto_stop 时 → 左臂 TCP y > 阈值且左夹爪张开，连续保持 hold_seconds
      │   （按 tick 数 × 当前频率换算）自动按成功结束（人工接管期间不检测、计数清零）
      └─ Ctrl+C → 停止，按失败保存后退出程序
    → 自动复位 → [等待 Enter / 按配置自动开始] → 下一回合 ...  等待时按 b 退出。

机型（--robot-model，默认取 common.robot.robot_model）：
  tienyi2.0 → tienyi_robot.TienyiPolicyRobot（xrocs）；tienyi2.5 → tienyi25_robot.Tienyi25Robot（zmq_bridge）。
tienyi2.5 启用 --teleop 时主臂平时下电：按 h 上电并对齐（机器人保持不动、不录制）→ 按 A 键接管
→ 再按 A 键或 h 交还并下电；此时 h 不再进入键盘接管。以下为 tienyi2.0 的同构臂流程。

同构臂人工接管（--teleop，仅真机）：复位后主臂随动到复位位姿；回合中按一下主臂
右手柄 A 键（边沿触发，按住不重复触发）→ 机器人停顿 2s 提示 → 切换为接管
（主臂关节 FK 转 TCP pose 下发，policy 动作被忽略）；再按一下同样停顿 2s 后交还
policy。停顿期间不产生 tick、不录制（/timestamps 可见空洞）；接管段的 tick 在录制
hdf5 的 /is_intervention 中标记。停顿时长可用 robot.teleop_toggle_pause 配置。
程序退出（b / Ctrl+C / 回合数达标）时统一经 robot.close() → TeleController.close()
释放同构臂。

用法：
    python robot/run_episode.py --task-name assemble_bearings
    python robot/run_episode.py --task-name assemble_bearings --teleop       # 启用同构臂接管
    python robot/run_episode.py --task-name assemble_bearings --mock-robot   # 本机无真机时验证流程

依赖：真机模式 tienyi2.0 需 xrocs/gymnasium，tienyi2.5 需 zmq_bridge；--teleop 另需 xtele（及 xrocs FK）；
--mock-robot 仅需 numpy/openpi_client。
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import re
import sys
import threading
import time

import numpy as np

ROBOT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROBOT_DIR))

import config_loader  # noqa: E402
from key_listener import KeyListener  # noqa: E402
from openpi_client import websocket_client_policy  # noqa: E402
from recorder import EpisodeRecorder  # noqa: E402
from rtc_client import RobotInterface  # noqa: E402
from rtc_client import RtcClient  # noqa: E402

logger = logging.getLogger("run_episode")

# 非接管时按键强制夹爪输出（0=张开 1=闭合）：u/i=左开/左关，j/k=右开/右关。
# 全程 0→1 或 1→0 用 2 秒，按实际行程等比例缩短；到位后保持，再按同键解除，复位时自动清除。
_GRIPPER_KEYS = {"u": ("left", 0.0), "i": ("left", 1.0), "j": ("right", 0.0), "k": ("right", 1.0)}
_GRIPPER_FULL_TRAVEL_SECONDS = 2.0
_KEYBOARD_MOVEMENT_KEYS = {
    "w": ("left", 0, 1.0),
    "a": ("left", 1, 1.0),
    "s": ("left", 0, -1.0),
    "d": ("left", 1, -1.0),
    "q": ("left", 2, 1.0),
    "e": ("left", 2, -1.0),
    "up": ("right", 0, 1.0),
    "left": ("right", 1, 1.0),
    "down": ("right", 0, -1.0),
    "right": ("right", 1, -1.0),
    "pageup": ("right", 2, 1.0),
    "pagedown": ("right", 2, -1.0),
}
_KEYBOARD_GRIPPER_DELTAS = {"u": ("left", -0.1), "i": ("left", 0.1), "j": ("right", -0.1), "k": ("right", 0.1)}
_ARM_BASE = {"left": 0, "right": 10}
# common.robot.robot_model / --robot-model 可选机型
_ROBOT_MODELS = ("tienyi2.0", "tienyi2.5")


class _GripperRamp:
    def __init__(self, key: str, start: float, target: float, started_at: float):
        self.key = key
        self.start = start
        self.target = target
        self.started_at = started_at
        self.duration = _GRIPPER_FULL_TRAVEL_SECONDS * abs(target - start)
        self.hold_announced = False

    def value(self, now: float) -> float:
        if self.duration == 0:
            return self.target
        progress = min(1.0, max(0.0, (now - self.started_at) / self.duration))
        return self.start + (self.target - self.start) * progress

    def complete(self, now: float) -> bool:
        return now - self.started_at >= self.duration - 1e-9


class _KeyboardTakeover:
    def __init__(self, step_xyz: float):
        self.step_xyz = step_xyz
        self.active = False
        self._action: np.ndarray | None = None

    def start(self, frame: dict) -> None:
        from policy_convert import robot_state_to_policy

        self._action = robot_state_to_policy(frame["tcp_pose"], frame["gripper"]).astype(np.float64)
        self.active = True

    def stop(self) -> None:
        self.active = False
        self._action = None

    @property
    def action(self) -> np.ndarray | None:
        return self._action.copy() if self.active and self._action is not None else None

    def move(self, key: str) -> None:
        side, axis, sign = _KEYBOARD_MOVEMENT_KEYS[key]
        self._action[_ARM_BASE[side] + axis] += sign * self.step_xyz

    def adjust_gripper(self, key: str) -> None:
        side, delta = _KEYBOARD_GRIPPER_DELTAS[key]
        dim = _ARM_BASE[side] + 9
        self._action[dim] = np.clip(self._action[dim] + delta, 0.0, 1.0)

    def gripper(self, side: str) -> float:
        return float(self._action[_ARM_BASE[side] + 9])


def _red(msg: str) -> str:
    """终端红色加粗（非 tty 返回原文，避免日志混入 ANSI 转义）。"""
    return f"\033[1;31m{msg}\033[0m" if sys.stdout.isatty() else msg


def _green(msg: str) -> str:
    """终端绿色加粗（非 tty 返回原文）。"""
    return f"\033[1;32m{msg}\033[0m" if sys.stdout.isatty() else msg


def _resolve_server_configs(common: dict, control: dict, args: argparse.Namespace) -> tuple[dict, str]:
    """解析多 Server 配置；旧版扁平 policy_server 自动视为 server1。"""
    raw = common.get("policy_server") or {}
    if not isinstance(raw, dict):
        raise SystemExit("common.policy_server 必须是字典")
    default_name = str(raw.get("default", "server1"))
    flat_keys = {"host", "port", "type", "warmup"}
    servers = {k: v for k, v in raw.items() if k != "default" and k not in flat_keys}
    if not servers:
        servers = {"server1": {k: raw[k] for k in flat_keys if k in raw}}
    else:
        # 兼容旧 config.yaml.local：扁平 host/port 等覆盖默认 Server，不影响其他 Server。
        legacy = {k: raw[k] for k in flat_keys if k in raw}
        if legacy:
            servers[default_name] = {**(servers.get(default_name) or {}), **legacy}
    if default_name not in servers:
        raise SystemExit(f"默认 policy server {default_name!r} 没有对应配置")
    if args.policy_host is not None:
        servers[default_name] = {**servers[default_name], "host": args.policy_host}
    if args.policy_port is not None:
        servers[default_name] = {**servers[default_name], "port": args.policy_port}

    normalized = {}
    for name, cfg in servers.items():
        if not re.fullmatch(r"server[1-9]", name):
            raise SystemExit(f"policy server 名称 {name!r} 无效：应为 server1～server9，对应数字按键 1～9")
        if not isinstance(cfg, dict):
            raise SystemExit(f"common.policy_server.{name} 必须是字典")
        server_type = str(cfg.get("type", "pi")).lower()
        if server_type not in ("pi", "act", "fastwam"):
            raise SystemExit(f"{name}.type 只能是 pi、act 或 fastwam，实际为 {server_type!r}")
        host = cfg.get("host")
        if not host:
            raise SystemExit(f"{name}.host 不能为空")
        try:
            port = int(cfg["port"])
        except (KeyError, TypeError, ValueError) as e:
            raise SystemExit(f"{name}.port 必须是有效整数") from e
        normalized[name] = {
            "host": str(host),
            "port": port,
            "type": server_type,
            "warmup": bool(cfg.get("warmup", control.get("warmup", True))),
        }
    return normalized, default_name


def _resolve_ensemble_servers(control: dict, available_servers=None) -> list[str]:
    ensemble_cfg = control.get("temporal_ensemble") or {}
    if not isinstance(ensemble_cfg, dict):
        return []
    names = ensemble_cfg.get("ensemble_servers") or []
    if isinstance(names, str) and names.strip().lower() == "all":
        if available_servers is None:
            raise ValueError("解析 ensemble_servers=all 时需要提供已配置 Server 列表")
        names = list(available_servers)
    if not isinstance(names, list) or not all(isinstance(name, str) and name for name in names):
        raise ValueError("temporal_ensemble.ensemble_servers 必须是 Server 名称列表或 all")
    if len(set(names)) != len(names):
        raise ValueError("temporal_ensemble.ensemble_servers 不能包含重复 Server")
    if names and not ensemble_cfg.get("enabled", False):
        raise ValueError("配置 ensemble_servers 时必须同时启用 temporal_ensemble.enabled")
    return list(names)


def _describe_chunk(horizon: int | None, control: dict) -> str:
    """chunk size 说明：服务端每次返回的步数，以及按 execute_steps 截断后执行的步数。"""
    limit = int(control.get("execute_steps") or 0)
    if horizon is None:
        return f"模型输出步数未知（服务端未提供 action_horizon），执行 {f'前 {limit} 步' if limit else '完整 chunk'}"
    steps = min(limit, horizon) if limit else horizon
    seconds = steps / (float(control.get("fps", 30)) * float(control.get("speed_factor", 1.0)))
    scope = "完整 chunk" if steps == horizon else f"execute_steps={limit} 截断"
    return f"模型输出 {horizon} 步，执行 {steps} 步（{scope}，约 {seconds:.2f}s）"


class PolicyServerPool:
    """维护多个已连接的 Server；非默认 Server 在后台连接并按配置预热。"""

    def __init__(
        self, configs: dict, default_name: str, *, prompt: str, state_history: int, time_stride: int, warmup_override
    ):
        self._configs = configs
        self.default_name = default_name
        self._prompt = prompt
        self._state_history = state_history
        self._time_stride = time_stride
        self._warmup_override = warmup_override
        self._clients = {}
        self._horizons: dict[str, int | None] = {}
        self._errors = {}
        self._lock = threading.Lock()
        self.key_to_server = {name.removeprefix("server"): name for name in configs}

    def start(self) -> None:
        try:
            self._initialize(self.default_name)
        except Exception as e:
            raise SystemExit(f"默认 Server {self.default_name} 初始化失败：{e}") from e
        for name in self._configs:
            if name == self.default_name:
                continue
            thread = threading.Thread(target=self._initialize_background, args=(name,), daemon=True)
            thread.start()

    def _initialize(self, name: str) -> None:
        cfg = self._configs[name]
        logger.info(f"正在连接 {self.description(name)}")
        policy = websocket_client_policy.WebsocketClientPolicy(host=cfg["host"], port=cfg["port"])
        metadata = policy.get_server_metadata() or {}
        server_hist = int(metadata.get("state_history", 0))
        if server_hist != self._state_history:
            raise RuntimeError(
                f"state_history 不一致：本地 control.state_history={self._state_history}，服务端为 {server_hist}。"
                "请统一 config.yaml 与服务端 TIENKUNG_STATE_HISTORY 后重启。"
            )
        server_stride = int(metadata.get("time_stride", 1))
        if server_stride != self._time_stride:
            raise RuntimeError(
                f"time_stride 不一致：本地 control.time_stride={self._time_stride}，服务端为 {server_stride}。"
                "请统一 config.yaml 与服务端 TIME_STRIDE 后重启。"
            )
        actual_type = str(metadata.get("model_type", "")).lower()
        if actual_type:
            expected = cfg["type"]
            type_ok = (
                (actual_type == "act" and expected == "act")
                or (actual_type.startswith("pi") and expected == "pi")
                or (actual_type == "fastwam" and expected == "fastwam")
            )
            if not type_ok:
                raise RuntimeError(f"配置类型为 {cfg['type']}，但服务端 metadata.model_type={actual_type!r}")
        logger.info(
            f"{name} 已连接：type={cfg['type']}, state_history={server_hist}, time_stride={server_stride}, "
            f"chunkwise_delta_ee={bool(metadata.get('chunkwise_delta_ee', False))}"
        )
        horizon = metadata.get("action_horizon")
        warmup = cfg["warmup"] if self._warmup_override is None else self._warmup_override
        if warmup:
            from rtc_client import warmup_policy

            logger.info(f"{name} 开始预热")
            warmup_policy(policy, prompt=self._prompt, state_history=self._state_history)
        with self._lock:
            self._clients[name] = policy
            self._horizons[name] = int(horizon) if horizon else None
        logger.info(f"{name} 已就绪（warmup={warmup}），按 {name.removeprefix('server')} 切换")

    def _initialize_background(self, name: str) -> None:
        try:
            self._initialize(name)
        except Exception as e:
            with self._lock:
                self._errors[name] = str(e)
            logger.error(f"{name} 初始化失败，该 Server 不可切换：{e}")

    def get(self, name: str):
        with self._lock:
            return self._clients.get(name)

    def get_many(self, names: list[str]) -> dict:
        unknown = [name for name in names if name not in self._configs]
        if unknown:
            raise RuntimeError("ensemble_servers 包含未配置的 Server：" + "、".join(unknown))
        with self._lock:
            clients = {name: self._clients.get(name) for name in names}
        unavailable = [f"{name}（{self.status(name)}）" for name, policy in clients.items() if policy is None]
        if unavailable:
            raise RuntimeError("时序集成列表中的 Server 尚未就绪：" + "、".join(unavailable))
        return clients

    def action_horizon(self, name: str) -> int | None:
        """服务端 metadata 声明的 chunk 步数；未提供时为 None。"""
        with self._lock:
            return self._horizons.get(name)

    def status(self, name: str) -> str:
        with self._lock:
            if name in self._errors:
                return f"初始化失败：{self._errors[name]}"
            if name not in self._clients:
                return "仍在连接或预热，请稍后重试"
        return "就绪"

    def description(self, name: str) -> str:
        cfg = self._configs[name]
        return f"{name} ({cfg['type']}, ws://{cfg['host']}:{cfg['port']})"

    @property
    def default_policy(self):
        policy = self.get(self.default_name)
        if policy is None:
            raise RuntimeError(f"默认 Server {self.default_name} 尚未初始化")
        return policy


class MockRobot(RobotInterface):
    """本机流程验证用的假机器人：固定观测，动作只记录不下发。"""

    def __init__(self, prompt: str, fps: int, state_history: int = 0):
        self._prompt = prompt
        self._fps = fps
        self._state_dim = 16 * (state_history + 1)
        self._tick = 0
        self._last_command = None
        self._gripper_override: dict[str, float | None] = {"left": None, "right": None}
        self._images_rgb = {
            "head": np.zeros((480, 640, 3), dtype=np.uint8),
            "left": np.zeros((480, 640, 3), dtype=np.uint8),
            "right": np.zeros((480, 640, 3), dtype=np.uint8),
        }

    def get_observation(self) -> dict:
        return {
            "images": {
                "cam_high": np.zeros((3, 240, 320), dtype=np.uint8),
                "cam_left_wrist": np.zeros((3, 240, 320), dtype=np.uint8),
                "cam_right_wrist": np.zeros((3, 240, 320), dtype=np.uint8),
            },
            "state": np.zeros(self._state_dim, dtype=np.float32),
            "prompt": self._prompt,
        }

    def send_action(self, action: np.ndarray) -> None:
        from policy_convert import policy_action_to_robot

        cmd = policy_action_to_robot(action, np.zeros(14))  # 与真机一致的 16 维指令
        forced = []
        for i, side in enumerate(("left", "right")):  # 键盘强制夹爪输出（u/i/j/k）
            if self._gripper_override[side] is not None:
                forced.append(f"{'左' if side == 'left' else '右'} {cmd[i * 8 + 7]:.2f}→{self._gripper_override[side]:g}")
                cmd[i * 8 + 7] = self._gripper_override[side]
        if forced:  # 每次替换输出一行（每 tick，红色），帮助确认强制状态
            print(_red(f"[gripper] 强制输出：{'，'.join(forced)}"), flush=True)
        self._last_command = cmd
        self._tick += 1  # 节拍由 RTC 调度，mock 与真机一致不在此 sleep

    @property
    def gripper_override(self) -> dict:
        return dict(self._gripper_override)

    def force_gripper(self, side: str, value: float | None) -> None:
        self._gripper_override[side] = value

    def last_frame(self) -> dict:
        return {
            "tcp_pose": np.array([0, 0, 0, 0, 0, 0, 1] * 2, dtype=np.float64),
            "gripper": np.zeros(2),
            "joints": np.zeros(14),
            "images_rgb": self._images_rgb,
            "robot_command": self._last_command,
        }

    def capture_frame(self) -> None:
        pass

    def reset(self) -> None:
        logger.info("[mock] 复位完成")

    def hold(self) -> None:
        logger.info("[mock] 保持当前姿态")

    def close(self) -> None:
        pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task-name", required=True, help="config.yaml 里 tasks 下的任务名")
    p.add_argument("--config", default=None, help="默认 robot/config.yaml（.local 自动合并）")
    p.add_argument("--robot-model", choices=_ROBOT_MODELS, default=None,
                   help="真机机型（默认取 config 的 robot.robot_model，缺省 tienyi2.0）")
    p.add_argument("--mock-robot", action="store_true", help="用假机器人验证流程（不连真机）")
    p.add_argument("--replay-hdf5", default=None, help="回放模式：直接给 episode 的 hdf5 路径")
    p.add_argument("--replay-episode-id", default=None, help="回放模式：按 episode id 从 data_stats 解析路径")
    p.add_argument("--policy-host", default=None, help="覆盖默认 server 的 host")
    p.add_argument("--policy-port", type=int, default=None, help="覆盖默认 server 的 port")
    p.add_argument("--max-episodes", type=int, default=0, help="最多跑几个回合（0=不限）")
    p.add_argument("--no-warmup", dest="warmup", action="store_false", default=None,
                   help="跳过所有 server 的预热（默认取各 server 的 warmup 配置）")
    p.add_argument("--teleop", dest="teleop", action="store_true", default=None,
                   help="启用同构臂（主臂）人工接管：回合中按主臂右手 A 键切换接管/交还"
                        "（默认取 config 的 robot.teleop，仅真机）")
    p.add_argument("--no-teleop", dest="teleop", action="store_false", help="禁用同构臂接管")
    return p.parse_args()


def _resolve_robot_model(robot_cfg: dict, override: str | None) -> str:
    """命令行优先，其次 common.robot.robot_model，缺省 tienyi2.0。"""
    model = override or str(robot_cfg.get("robot_model") or "tienyi2.0")
    if model not in _ROBOT_MODELS:
        raise SystemExit(f"common.robot.robot_model 只能是 {' 或 '.join(_ROBOT_MODELS)}，实际为 {model!r}")
    return model


def _create_robot(robot_model: str, task_cfg: dict, teleop: bool):
    """按机型创建真机适配器；延迟导入，互不依赖对方的 SDK。"""
    if robot_model == "tienyi2.5":
        from tienyi25_robot import Tienyi25Robot

        return Tienyi25Robot(task_cfg, teleop=teleop)
    from tienyi_robot import TienyiPolicyRobot

    return TienyiPolicyRobot(task_cfg, teleop=teleop)


def _resolve_episode_run_config(control_cfg: dict, max_episodes: int) -> tuple[int, int]:
    """返回自动开始配置和实际回合上限。"""
    auto_start_episodes = control_cfg.get("auto_start_episodes", 0)
    if (
        isinstance(auto_start_episodes, bool)
        or not isinstance(auto_start_episodes, int)
        or auto_start_episodes < -1
    ):
        raise SystemExit("common.control.auto_start_episodes 必须是 0、正整数或 -1")
    if auto_start_episodes > 0:
        max_episodes = min(max_episodes, auto_start_episodes) if max_episodes > 0 else auto_start_episodes
    return auto_start_episodes, max_episodes


def wait_start(keys: KeyListener, episode_idx: int, auto_start: bool = False) -> bool:
    """True=开始回合；False=按 b 退出。auto_start=True 时不等待 Enter。"""
    if auto_start:
        print(f"\n===== 回合 {episode_idx} 就绪：自动开始（按 b 退出） =====", flush=True)
        return keys.get_key() not in ("b", "B")
    print(f"\n===== 回合 {episode_idx} 就绪：按 Enter 开始，按 b 退出 =====", flush=True)
    while True:
        key = keys.get_key(timeout=0.2)
        if key == "\n":
            return True
        if key in ("b", "B"):
            return False


def run_one_episode(server_pool: PolicyServerPool, server_name: str, robot, recorder: EpisodeRecorder,
                    keys: KeyListener, control_cfg: dict, auto_stop_cfg: dict | None = None) -> dict:
    """跑一个回合：RTC 推理 + 逐 tick 录制，支持多 Server 集成和单 Server 切换。"""
    fps = int(control_cfg.get("fps", 30))
    servo_fps = float(control_cfg.get("servo_fps", fps))
    speed_factor = float(control_cfg.get("speed_factor", 1.0))
    keyboard_step_xyz = float(control_cfg.get("keyboard_step_xyz", 0.005))
    if not np.isfinite(keyboard_step_xyz) or keyboard_step_xyz <= 0:
        raise ValueError("control.keyboard_step_xyz 必须是 > 0 的有限数（米）")
    ensemble_names = _resolve_ensemble_servers(control_cfg, server_pool.key_to_server.values())
    ensemble_active = bool(ensemble_names)
    if ensemble_active:
        policies = server_pool.get_many(ensemble_names)
        policy = {server_pool.description(name): target for name, target in policies.items()}
    else:
        policy = server_pool.get(server_name)
        if policy is None:
            raise RuntimeError(f"Server {server_name} 未就绪：{server_pool.status(server_name)}")
    active_name = "ensemble" if ensemble_active else server_name
    max_secs = float(control_cfg.get("max_episode_seconds", 0))
    # 按 t 降速倍数：>1 时回合中按 t 在 speed_factor 与 speed_factor/slowdown_factor 之间切换
    slowdown = float(control_cfg.get("slowdown_factor", 0) or 0)
    # 任务自动结束识别（tasks.<任务>.auto_stop，enabled 才生效）：左臂 TCP y > left_y 且
    # 左夹爪张开（值 < gripper_open），连续保持 hold_seconds（按 tick 数 × 当前频率换算，
    # 降速时随 rtc._fps 自动伸缩）→ 自动按成功结束
    auto_stop = None
    if auto_stop_cfg and auto_stop_cfg.get("enabled", False):
        auto_stop = {
            "left_y": float(auto_stop_cfg.get("left_y", 0.4)),
            "gripper_open": float(auto_stop_cfg.get("gripper_open", 0.2)),
            "hold_seconds": float(auto_stop_cfg.get("hold_seconds", 0.5)),
        }
    auto_hold = [0]  # 连续满足自动结束条件的 tick 数（中断清零）
    recorder.start()
    # 录回合初始观测 s_0：obs 序列由此比 action 长 1，(obs[t], action[t]) 按训练约定对齐
    capture = getattr(robot, "capture_frame", None)
    if capture is not None:
        capture()
    frame0 = robot.last_frame()
    if frame0 is not None:
        recorder.record_init(
            tcp_pose=frame0["tcp_pose"],
            gripper=frame0["gripper"],
            joints=frame0["joints"],
            images_jpeg=frame0.get("images_jpeg"),
            images_rgb=frame0.get("images_rgb"),
        )
    result = {
        "success": None,
        "note": "",
        "active_server": active_name,
        "ensemble_servers": ensemble_names,
        "server_switches": [],
    }
    t0 = time.perf_counter()
    rtc: RtcClient | None = None
    keyboard_gripper_ramps: dict[str, _GripperRamp | None] = {"left": None, "right": None}
    keyboard_takeover = _KeyboardTakeover(keyboard_step_xyz)

    def action_override(_step: int) -> np.ndarray | None:
        return keyboard_takeover.action

    def update_keyboard_grippers() -> None:
        now = time.perf_counter()
        for side, ramp in keyboard_gripper_ramps.items():
            if ramp is None:
                continue
            robot.force_gripper(side, ramp.value(now))
            if ramp.complete(now) and not ramp.hold_announced:
                ramp.hold_announced = True
                arm = "左" if side == "left" else "右"
                print(_red(
                    f"[gripper] {arm}夹爪已到 {ramp.target:g}，保持强制输出，再按 {ramp.key} 解除"
                ), flush=True)

    def before_send(_step: int, action: np.ndarray) -> np.ndarray:
        update_keyboard_grippers()
        return action

    policy_was_paused = [False]

    def on_tick(step: int, action: np.ndarray) -> None:
        nonlocal active_name
        update_keyboard_grippers()
        frame = robot.last_frame()
        # tienyi2.5：主臂上电对齐（保持不动）或接管期间 policy 动作没有真正下发
        policy_paused = getattr(robot, "policy_paused", False)
        if policy_paused:
            # 限速基准跟随实测位姿，否则交还时会从接管前的旧动作继续，产生跳变
            from policy_convert import robot_state_to_policy

            rtc.rebase_last_action(robot_state_to_policy(frame["tcp_pose"], frame["gripper"]))
        elif policy_was_paused[0]:
            rtc.clear_action_buffer()  # 刚交还：丢弃接管期间的预测，用当前观测重新查询
        policy_was_paused[0] = policy_paused
        if not (policy_paused and robot.armed):  # 对齐等待段机器人不动，不录制
            recorder.record_tick(
                model_action=action,
                robot_command=frame["robot_command"],
                tcp_pose=frame["tcp_pose"],
                gripper=frame["gripper"],
                joints=frame["joints"],
                images_jpeg=frame.get("images_jpeg"),
                images_rgb=frame.get("images_rgb"),
                intervention=keyboard_takeover.active or getattr(robot, "intervened", False),
                teleop_joints=frame.get("teleop_joints"),
                teleop_waist=frame.get("teleop_waist"),
            )
        key = keys.get_key()
        key_name = key.lower() if key is not None else None
        request_teleop = getattr(robot, "request_intervention", None)
        if (
            key_name == "h"
            and not keyboard_takeover.active
            and request_teleop is not None
            and request_teleop()  # 未启用同构臂时返回 False，回落到键盘接管
        ):
            print(_red(f"[teleop] 第 {step} 步：已请求切换同构臂（上电对齐 / 取消或交还并下电）"), flush=True)
        elif key_name == "h":
            if keyboard_takeover.active:
                keyboard_takeover.stop()
                print(_green(
                    f"[keyboard] 第 {step} 步：退出人工接管，清空动作缓存并交还 policy"
                ), flush=True)
            else:
                force = getattr(robot, "force_gripper", None)
                for side in keyboard_gripper_ramps:
                    keyboard_gripper_ramps[side] = None
                    if force is not None:
                        force(side, None)
                keyboard_takeover.start(frame)
                print(_red(
                    f"[keyboard] 第 {step} 步：进入人工接管，清空并忽略 policy 动作；"
                    f"单步 {keyboard_step_xyz * 1000:g}mm，再按 h 交还"
                ), flush=True)
            rtc.clear_action_buffer()
        elif keyboard_takeover.active and key_name in _KEYBOARD_MOVEMENT_KEYS:
            keyboard_takeover.move(key_name)
            side, axis, sign = _KEYBOARD_MOVEMENT_KEYS[key_name]
            arm = "左" if side == "left" else "右"
            print(f"[keyboard] {arm}臂目标：基坐标系 {'xyz'[axis]}{'+' if sign > 0 else '-'} "
                  f"{keyboard_step_xyz * 1000:g}mm", flush=True)
        elif keyboard_takeover.active and key_name in _KEYBOARD_GRIPPER_DELTAS:
            keyboard_takeover.adjust_gripper(key_name)
            side, delta = _KEYBOARD_GRIPPER_DELTAS[key_name]
            arm = "左" if side == "left" else "右"
            print(_red(
                f"[gripper] {arm}夹爪目标 {delta:+.1f} → {keyboard_takeover.gripper(side):.2f}（范围 0～1）"
            ), flush=True)
        elif key in ("s", "S", "f", "F"):
            result["success"] = key.lower() == "s"
            rtc.stop()
        elif key in ("c", "C"):
            rtc.clear_action_buffer()
            print(_green(f"[buffer] 第 {step} 步：动作缓存已清空，保持上一动作并重新查询"), flush=True)
        elif key in server_pool.key_to_server:
            target_name = server_pool.key_to_server[key]
            if active_name == "ensemble" and target_name in ensemble_names:
                print(f"[server] {target_name} 正在参与列表集成，不能单独切换", flush=True)
            elif target_name == active_name:
                print(f"[server] 当前已是 {server_pool.description(active_name)}", flush=True)
            else:
                target_policy = server_pool.get(target_name)
                if target_policy is None:
                    print(_red(
                        f"[server] {target_name} 不可用（{server_pool.status(target_name)}），"
                        f"继续使用 {active_name}"
                    ), flush=True)
                else:
                    previous_name = active_name
                    rtc.set_policy(target_policy, policy_name=server_pool.description(target_name))
                    active_name = target_name
                    result["active_server"] = active_name
                    result["server_switches"].append(
                        {"tick": step, "from": previous_name, "to": target_name}
                    )
                    print(_green(
                        f"[server] 第 {step} 步：{previous_name} → {target_name}；"
                        "旧动作缓存已清空，等待新模型动作"
                    ), flush=True)
                    print(_green(
                        f"[chunk] {target_name}：{_describe_chunk(server_pool.action_horizon(target_name), control_cfg)}"
                    ), flush=True)
        elif key in ("t", "T") and slowdown > 1:
            new_speed = rtc.toggle_slowdown(slowdown)
            base_speed = rtc._base_speed_factor
            msg = (f"[speed] {'降速' if new_speed < base_speed else '恢复'}：执行速度 {new_speed:g}x"
                   f"（基准 {base_speed:g}x，servo {rtc._fps:g}Hz）")
            print(_red(msg) if new_speed < base_speed else msg, flush=True)
        elif key is not None and key.lower() in _GRIPPER_KEYS:
            key_name = key.lower()
            side, target = _GRIPPER_KEYS[key_name]
            force = getattr(robot, "force_gripper", None)  # replay 模式无此接口
            if force is None:
                print(f"[gripper] 当前模式不支持夹爪强制（{key} 已忽略）", flush=True)
            else:
                arm = "左" if side == "left" else "右"
                ramp = keyboard_gripper_ramps[side]
                if ramp is not None and ramp.key == key_name:
                    keyboard_gripper_ramps[side] = None
                    force(side, None)
                    print(f"[gripper] {arm}夹爪解除强制，恢复 policy 输出", flush=True)
                else:
                    current = robot.gripper_override.get(side)
                    if current is None:
                        current = frame["gripper"][0 if side == "left" else 1]
                    start = float(np.clip(current, 0.0, 1.0))
                    now = time.perf_counter()
                    ramp = _GripperRamp(key_name, start, target, now)
                    keyboard_gripper_ramps[side] = ramp
                    force(side, ramp.value(now))
                    label = "打开" if target == 0.0 else "关闭"
                    print(_red(
                        f"[gripper] {arm}夹爪从 {start:.2f} 缓慢{label}到 {target:g}"
                        f"（{ramp.duration:.2f}s），到位后保持，再按 {key_name} 解除"
                    ), flush=True)
        elif max_secs > 0 and time.perf_counter() - t0 > max_secs:
            result["success"] = False
            result["note"] = "timeout"
            rtc.stop()
        current_speed = getattr(rtc, "effective_speed_factor", rtc._fps / fps)
        if current_speed < speed_factor - 1e-6:  # 降速期间每 tick 红色提示
            print(_red(
                f"[speed] 降速中：{current_speed:g}x（基准 {speed_factor:g}x，按 t 恢复）"
            ), flush=True)
        # 任务自动结束识别：条件连续保持够 tick 数（hold_seconds × 当前频率）即触发；
        # 键盘/同构臂接管期间不检测（结束时机由人按键决定），计数随之清零
        if auto_stop and result["success"] is None:
            cond = (
                not keyboard_takeover.active
                and not getattr(robot, "intervened", False)
                and float(frame["tcp_pose"][1]) > auto_stop["left_y"]
                and float(frame["gripper"][0]) < auto_stop["gripper_open"]
            )
            if cond:
                auto_hold[0] += 1
                need = max(1, int(round(auto_stop["hold_seconds"] * rtc._fps)))
                if auto_hold[0] >= need:
                    result["success"] = True
                    result["note"] = "auto_stop"
                    print(_green(
                        f"[auto] 检测到任务结束位姿：左臂 y={float(frame['tcp_pose'][1]):.3f} "
                        f"> {auto_stop['left_y']:g}，左夹爪 {float(frame['gripper'][0]):.3f} "
                        f"< {auto_stop['gripper_open']:g}，已连续保持 {auto_hold[0]} tick"
                        f"（≈{auto_stop['hold_seconds']:g}s）→ 自动按成功结束"), flush=True)
                    rtc.stop()
            else:
                auto_hold[0] = 0

    # 每个 chunk 实际执行的步数（相对其观测锚点的前 N 步）；0/缺省 = 执行完整 chunk
    execute_steps = int(control_cfg.get("execute_steps") or 0) or None
    rtc = RtcClient(
        policy,
        robot,
        fps=fps,
        servo_fps=servo_fps,
        speed_factor=speed_factor,
        query_threshold=int(control_cfg.get("query_threshold", 15)),
        execute_steps=execute_steps,
        blend_seconds=float(control_cfg.get("blend_seconds", 0.15)),
        max_speed_xyz=float(control_cfg.get("max_speed_xyz", 0.3)),
        max_speed_rot_deg=float(control_cfg.get("max_speed_rot_deg", 90.0)),
        on_tick=on_tick,
        on_query=recorder.record_query,
        before_send=before_send,
        action_override=action_override,
        temporal_ensemble=control_cfg.get("temporal_ensemble"),
        policy_name=None if active_name == "ensemble" else server_pool.description(active_name),
    )

    switch_tip = "/".join(
        f"{key}={name}" for key, name in sorted(server_pool.key_to_server.items()) if name not in ensemble_names
    )
    server_tip = f"，{switch_tip}" if switch_tip else ""
    policy_label = (
        f"多 Server 联合集成：{'、'.join(ensemble_names)}"
        if active_name == "ensemble" else server_pool.description(active_name)
    )
    slow_tip = f"，t=降速 {speed_factor:g}→{speed_factor / slowdown:g}x" if slowdown > 1 else ""
    auto_tip = (f"，左臂 y>{auto_stop['left_y']:g}+左夹爪<{auto_stop['gripper_open']:g}"
                f" 保持 {auto_stop['hold_seconds']:g}s 自动成功") if auto_stop else ""
    for name in ensemble_names if active_name == "ensemble" else [active_name]:
        print(_green(f"[chunk] {name}：{_describe_chunk(server_pool.action_horizon(name), control_cfg)}"), flush=True)
    print(f"轨迹执行：模型 {fps:g}Hz，servo {servo_fps:g}Hz，速度 {speed_factor:g}x", flush=True)
    print(f"回合开始：{policy_label}（s=成功结束，f=失败结束，c=清空缓存并重新查询"
          f"{server_tip}{slow_tip}，h=键盘接管/交还，u/i=缓动强制左夹爪开/关，j/k=右夹爪开/关"
          f"（到位保持，同键解除）{auto_tip}，Ctrl+C=中止）", flush=True)
    print("键盘接管中：wasd/qe=左臂 x+/y+/x-/y-/z+/z-，方向键/PageUp/PageDown=右臂同顺序，"
          "u/i/j/k=左开/左关/右开/右关（每次 0.1），h=交还 policy", flush=True)
    rtc.run()  # 内部捕获 KeyboardInterrupt：停止循环，result 保持 None
    result["steps"] = rtc._steps
    result["wall"] = time.perf_counter() - t0
    result["stall_ticks"] = rtc.stall_ticks
    result["query_errors"] = rtc.query_errors
    if rtc.infer_latencies:
        result["avg_infer_ms"] = float(np.mean(rtc.infer_latencies) * 1000)
    return result


def _resolve_replay_hdf5(task_name: str, episode_id: str) -> pathlib.Path:
    """按 episode id 从 scripts/data_convert/data_stats/<任务>.yaml 解析 hdf5 路径。"""
    from replay_robot import resolve_episode_hdf5

    try:
        return resolve_episode_hdf5(task_name, episode_id)
    except (FileNotFoundError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = config_loader.load_config(args.config)
    task_cfg = config_loader.get_task_config(config, args.task_name)
    common = task_cfg["common"]
    control = common["control"]
    auto_start_episodes, max_episodes = _resolve_episode_run_config(control, args.max_episodes)
    server_configs, default_server = _resolve_server_configs(common, control, args)

    robot_model = _resolve_robot_model(common["robot"], args.robot_model)
    common["robot"]["robot_model"] = robot_model
    replay_mode = bool(args.replay_hdf5 or args.replay_episode_id)
    teleop_enabled = bool(common["robot"].get("teleop", False)) if args.teleop is None else args.teleop
    if teleop_enabled and (replay_mode or args.mock_robot):
        raise SystemExit("--teleop 仅真机模式可用（mock/replay 不支持同构臂）")
    state_history = int(control.get("state_history", 0))
    time_stride = int(control.get("time_stride", 1))
    if time_stride < 1:
        raise SystemExit("common.control.time_stride 必须 >= 1")
    if replay_mode:
        from replay_robot import EpisodeReplayRobot

        hdf5_path = args.replay_hdf5 or _resolve_replay_hdf5(args.task_name, args.replay_episode_id)
        robot = EpisodeReplayRobot(
            hdf5_path,
            task_cfg["image_crop"],
            task_cfg["prompt"],
            fps=int(control.get("fps", 30)),
            state_history=state_history,
            time_stride=time_stride,
        )
        logger.info(f"回放模式: {hdf5_path}")
    elif args.mock_robot:
        robot = MockRobot(task_cfg["prompt"], int(control.get("fps", 30)), state_history=state_history)
    else:
        logger.info(f"真机机型: {robot_model}")
        robot = _create_robot(robot_model, task_cfg, teleop_enabled)
        if teleop_enabled and robot_model == "tienyi2.5":
            logger.info("同构臂接管已启用：回合中按 h 上电对齐，再按主臂右手 A 键接管/交还（交还后下电）")
        elif teleop_enabled:
            logger.info("同构臂接管已启用：回合中按主臂右手 A 键切换接管/交还")
    logger.info(f"任务 {args.task_name} | prompt: {task_cfg['prompt']!r}")

    server_pool = PolicyServerPool(
        server_configs,
        default_server,
        prompt=task_cfg["prompt"],
        state_history=state_history,
        time_stride=time_stride,
        warmup_override=args.warmup,
    )
    server_pool.start()
    ensemble_names = _resolve_ensemble_servers(control, server_configs)
    if ensemble_names:
        logger.info(f"每个新回合都会并发查询集成列表：{'、'.join(ensemble_names)}；列表外 Server 可手动切换")
    else:
        logger.info(f"每个新回合都会恢复使用 {server_pool.description(default_server)}")
        logger.info(f"[chunk] {default_server}：{_describe_chunk(server_pool.action_horizon(default_server), control)}")

    keys = KeyListener()
    keys.start()

    record_dir = pathlib.Path(common["recording"]["dir"])
    if not record_dir.is_absolute():
        record_dir = ROBOT_DIR / record_dir

    def make_recorder(server_name: str) -> EpisodeRecorder:
        server = server_pool.description(server_name)
        if ensemble_names:
            server = "ensemble[" + ", ".join(server_pool.description(name) for name in ensemble_names) + "]"
        return EpisodeRecorder(
            record_dir,
            task_name=args.task_name,
            prompt=task_cfg["prompt"],
            action_type=control.get("action_type", "abs"),
            fps=int(control.get("servo_fps", control.get("fps", 30))),
            server=server,
            jpeg_quality=int(common["recording"].get("jpeg_quality", 95)),
        )

    robot.reset()  # 启动自动复位
    episode_idx = 0
    interrupted = False
    try:
        while True:
            if max_episodes and episode_idx >= max_episodes:
                break
            if not wait_start(keys, episode_idx + 1, auto_start=auto_start_episodes != 0):
                break
            episode_idx += 1
            initial_server = "ensemble" if ensemble_names else default_server
            recorder = make_recorder(default_server)
            result = run_one_episode(
                server_pool,
                default_server,
                robot,
                recorder,
                keys,
                control,
                task_cfg.get("auto_stop"),
            )

            robot.hold()
            if result["success"] is None:
                if replay_mode and getattr(robot, "done", False):
                    result["success"] = True  # 回放自然结束
                    result["note"] = "completed"
                else:  # Ctrl+C 中止：按失败保存并退出程序
                    interrupted = True
            success = bool(result["success"])
            path = recorder.finish(success, note=result["note"])
            note = f"[{result['note']}] " if result["note"] else ""
            print(
                f"回合 {episode_idx} 结束：{'成功' if success else '失败'}{note}"
                f"（{result['steps']} 步 / {result['wall']:.1f}s，欠载 {result['stall_ticks']}，"
                f"推理 {result.get('avg_infer_ms', 0):.0f}ms）-> {path}",
                flush=True,
            )
            if result["server_switches"]:
                server_path = " → ".join(
                    [initial_server, *(switch["to"] for switch in result["server_switches"])]
                )
                print(f"[server] 本回合模型路径：{server_path}", flush=True)
            if replay_mode:
                scores = robot.score()
                print("===== 回放评分（执行动作 vs 同帧真值，可与离线评估对比）=====")
                for k, v in scores.items():
                    print(f"  {k:>16}: {v:.4f}")
            if interrupted:
                break
            robot.reset()  # 回合间自动复位
    except KeyboardInterrupt:
        interrupted = True
    finally:
        try:
            robot.hold()
        except Exception:
            pass
        keys.stop()
        robot.close()

    print(f"\n程序退出（{'Ctrl+C 中止' if interrupted else '正常'}），共完成 {episode_idx} 个回合")


if __name__ == "__main__":
    main()
