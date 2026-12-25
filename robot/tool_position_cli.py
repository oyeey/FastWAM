"""按 assemble_bearings 配置复位后，交互式移动左/右夹爪工具点。

用法：
    python robot/tool_position_cli.py
    python robot/tool_position_cli.py --right-tool-offset 0 0 -0.28 --speed 0.03

输入：
    l;x:0.35;y:-0.20;z:0.06   左臂工具点移动到指定 xyz（单位：米）
    r;z:0.06                 只改右臂工具点 z，x/y 保持当前值
    s                         查询两臂实际工具点与 TCP，不移动
    h / help                  显示本帮助
    q                         退出
    ↑ / ↓                     查看本次会话中历史输入的上一/下一条命令

缺省坐标沿用当前工具点；工具姿态保持不变。移动时按 --speed 限速插值，
结束后打印实际工具点、TCP 位置和目标误差。启动不需要 policy server。
历史命令仅保留在本次交互进程内。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
import math
import pathlib
import readline
import sys
import time

import numpy as np

ROBOT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROBOT_DIR))

import config_loader  # noqa: E402
from policy_convert import robot_state_to_policy  # noqa: E402
from tienyi_robot import TienyiPolicyRobot  # noqa: E402
from tool_pose import TOOL_ROTATION  # noqa: E402
from tool_pose import TOOL_TRANSLATION  # noqa: E402
from tool_pose import tcp_from_tool  # noqa: E402
from tool_pose import tool_from_dual_tcp  # noqa: E402
from tool_pose import tool_from_tcp  # noqa: E402

logger = logging.getLogger("tool_position_cli")
TASK_NAME = "assemble_bearings"
ARM_NAMES = {"left": "左臂", "right": "右臂"}
ARM_ALIASES = {"l": "left", "r": "right"}
ARM_TCP_SLICES = {"left": slice(0, 7), "right": slice(7, 14)}
AXES = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class MovePlan:
    arm: str
    target_tool: np.ndarray
    target_tcp: np.ndarray
    actions: np.ndarray


def parse_command(text: str) -> tuple[str, dict[str, float]]:
    parts = [part.strip() for part in text.strip().replace("；", ";").split(";") if part.strip()]
    if len(parts) < 2 or parts[0].lower() not in ARM_ALIASES:
        raise ValueError("格式应为 l 或 r 开头，并至少包含一个 x/y/z，例如 r;z:0.06")
    arm = ARM_ALIASES[parts[0].lower()]
    updates: dict[str, float] = {}
    for part in parts[1:]:
        if ":" not in part:
            raise ValueError(f"无法解析 {part!r}，坐标格式应为 x:数值")
        axis, raw_value = part.split(":", 1)
        axis = axis.strip().lower()
        if axis not in AXES:
            raise ValueError(f"未知坐标 {axis!r}，只支持 x/y/z")
        if axis in updates:
            raise ValueError(f"坐标 {axis!r} 重复")
        value = float(raw_value.strip())
        if not math.isfinite(value):
            raise ValueError(f"坐标 {axis!r} 必须是有限数值")
        updates[axis] = value
    if not updates:
        raise ValueError("至少需要指定一个 x/y/z 坐标")
    return arm, updates


def plan_move(
    frame: dict,
    arm: str,
    updates: dict[str, float],
    *,
    tool_translation=TOOL_TRANSLATION,
    tool_rotation=TOOL_ROTATION,
    speed: float = 0.05,
    fps: float = 30.0,
) -> MovePlan:
    if arm not in ARM_NAMES:
        raise ValueError(f"未知机械臂 {arm!r}")
    if speed <= 0 or fps <= 0:
        raise ValueError("speed 和 fps 必须大于 0")
    tcp_all = np.asarray(frame["tcp_pose"], dtype=float)
    gripper = np.asarray(frame["gripper"], dtype=float)
    arm_slice = ARM_TCP_SLICES[arm]
    current_tcp = tcp_all[arm_slice]
    current_tool = tool_from_tcp(current_tcp, tool_translation, tool_rotation)
    target_tool = current_tool.copy()
    for axis, value in updates.items():
        target_tool[AXES[axis]] = value
    target_tcp = tcp_from_tool(target_tool, tool_translation, tool_rotation)

    target_tcp_all = tcp_all.copy()
    target_tcp_all[arm_slice] = target_tcp
    start_action = robot_state_to_policy(tcp_all, gripper)
    target_action = robot_state_to_policy(target_tcp_all, gripper)
    distance = float(np.linalg.norm(target_tcp[:3] - current_tcp[:3]))
    steps = max(1, math.ceil(distance / speed * fps))
    alphas = np.linspace(0.0, 1.0, steps + 1)[1:, None]
    actions = start_action + alphas * (target_action - start_action)
    return MovePlan(arm=arm, target_tool=target_tool, target_tcp=target_tcp, actions=actions)


def _wait_tick(next_tick: float, fps: float) -> float:
    next_tick += 1.0 / fps
    sleep_s = next_tick - time.perf_counter()
    if sleep_s > 0:
        time.sleep(sleep_s)
    else:
        next_tick = time.perf_counter()
    return next_tick


def execute_move(
    robot: TienyiPolicyRobot,
    plan: MovePlan,
    tool_translation,
    *,
    fps: float,
    tolerance: float,
    timeout: float,
) -> tuple[bool, float]:
    next_tick = time.perf_counter()
    for action in plan.actions:
        robot.send_action(action.astype(np.float32))
        next_tick = _wait_tick(next_tick, fps)

    deadline = time.perf_counter() + timeout
    while True:
        actual_tool = tool_from_dual_tcp(robot.last_frame()["tcp_pose"], plan.arm, tool_translation)
        error = float(np.linalg.norm(actual_tool[:3] - plan.target_tool[:3]))
        if error <= tolerance:
            return True, error
        if time.perf_counter() >= deadline:
            return False, error
        robot.send_action(plan.actions[-1].astype(np.float32))
        next_tick = _wait_tick(next_tick, fps)


def print_positions(robot: TienyiPolicyRobot, tool_offsets: dict[str, tuple], arm: str | None = None) -> None:
    frame = robot.last_frame()
    for name in (arm,) if arm else ARM_NAMES:
        tcp = np.asarray(frame["tcp_pose"], dtype=float)[ARM_TCP_SLICES[name]]
        tool = tool_from_tcp(tcp, tool_offsets[name])
        print(
            f"{ARM_NAMES[name]} | 工具点 xyz={np.round(tool[:3], 5).tolist()} m | "
            f"TCP xyz={np.round(tcp[:3], 5).tolist()} m | TCP quat(XYZW)={np.round(tcp[3:], 5).tolist()}",
            flush=True,
        )


def run_interactive(robot: TienyiPolicyRobot, args: argparse.Namespace, fps: float, speed: float) -> None:
    readline.set_history_length(100)
    readline.set_auto_history(True)
    tool_offsets = {"left": tuple(args.left_tool_offset), "right": tuple(args.right_tool_offset)}
    print(
        f"已按 {TASK_NAME} 复位。速度={speed:.3f}m/s，到位容差={args.tolerance:.3f}m；"
        "输入示例 r;x:-0.25;z:0.06，s=查询，h=帮助，q=退出，↑=上一条命令",
        flush=True,
    )
    print_positions(robot, tool_offsets)
    while True:
        try:
            text = input("\n工具点指令> ").strip()
        except EOFError:
            break
        command = text.lower()
        if command in ("q", "quit", "exit"):
            break
        if not command:
            continue
        if command in ("s", "show"):
            robot.capture_frame()
            print_positions(robot, tool_offsets)
            continue
        if command in ("h", "help"):
            print(__doc__, flush=True)
            continue
        try:
            arm, updates = parse_command(text)
            robot.capture_frame()
            plan = plan_move(
                robot.last_frame(),
                arm,
                updates,
                tool_translation=tool_offsets[arm],
                speed=speed,
                fps=fps,
            )
            print(
                f"{ARM_NAMES[arm]}目标工具点={np.round(plan.target_tool[:3], 5).tolist()}，"
                f"解算 TCP={np.round(plan.target_tcp[:3], 5).tolist()}，插值 {len(plan.actions)} 步",
                flush=True,
            )
            reached, error = execute_move(
                robot,
                plan,
                tool_offsets[arm],
                fps=fps,
                tolerance=args.tolerance,
                timeout=args.timeout,
            )
            print_positions(robot, tool_offsets, arm)
            print(f"目标误差={error * 1000:.2f}mm（{'已到位' if reached else '未在超时内到位'}）", flush=True)
        except (ValueError, KeyError) as e:
            print(f"输入错误：{e}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="默认 robot/config.yaml（自动合并 config.yaml.local）")
    parser.add_argument("--speed", type=float, default=None, help="TCP 平移速度 m/s，默认取 control.max_speed_xyz")
    parser.add_argument("--tolerance", type=float, default=0.003, help="到位判定误差，单位米，默认 0.003")
    parser.add_argument("--timeout", type=float, default=2.0, help="插值结束后的到位等待秒数，默认 2.0")
    parser.add_argument("--left-tool-offset", type=float, nargs=3, default=TOOL_TRANSLATION, metavar=("X", "Y", "Z"))
    parser.add_argument("--right-tool-offset", type=float, nargs=3, default=TOOL_TRANSLATION, metavar=("X", "Y", "Z"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.speed is not None and args.speed <= 0:
        raise SystemExit("--speed 必须大于 0")
    if args.tolerance <= 0 or args.timeout <= 0:
        raise SystemExit("--tolerance 和 --timeout 必须大于 0")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = config_loader.load_config(args.config)
    task_cfg = config_loader.get_task_config(config, TASK_NAME)
    control = task_cfg["common"]["control"]
    fps = float(control.get("fps", 30))
    configured_speed = float(control.get("max_speed_xyz", 0.05))
    speed = args.speed if args.speed is not None else (configured_speed if configured_speed > 0 else 0.05)
    if configured_speed > 0 and speed > configured_speed:
        raise SystemExit(f"速度 {speed:.3f} 超过配置上限 {configured_speed:.3f}m/s")

    robot = None
    try:
        robot = TienyiPolicyRobot(task_cfg, teleop=False)
        robot.reset()
        robot.capture_frame()
        run_interactive(robot, args, fps, speed)
    except KeyboardInterrupt:
        print("\n收到中断，停止当前动作", flush=True)
    finally:
        if robot is not None:
            try:
                robot.hold()
            except Exception:
                logger.exception("保持机器人姿态失败")
            robot.close()


if __name__ == "__main__":
    main()
