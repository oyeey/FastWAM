# tienyi — TienYi 双臂机器人最小控制环境

从 `HIL-RL/rl_envs/{base_env,tienyi_env}.py` 抽取的最小独立模块，只保留真机控制，可直接当作 Gym 环境使用。含同构臂（xtele 天梭主臂）遥操作支持。

## 结构

```
tienyi/
├── __init__.py         # 导出 TienYiEnv / TienYiConfig / 同构臂相关类
├── config.py           # 配置 dataclass（默认值取自 HIL-RL/cfg/robot_type/tienyi.yaml）
├── env.py              # TienYiEnv(gym.Env)，含同构臂入口方法
├── teleop.py           # 同构臂：PinKineFK(JOINT->pose) / TienYiTeleop / TeleopIntervention
├── utils.py            # 相机图像解码
├── example.py          # 最小使用示例
└── example_teleop.py   # 同构臂遥操作示例
```

## 依赖

- 本机 Python 包：`gymnasium`、`numpy`、`scipy`、`opencv-python`（`pyyaml` 仅 `from_yaml` 需要）
- 机器人站点机器上的 `xrocs`（不在本仓库 venv 中），以及站点配置 `~/Documents/configuration-cosmos.toml`（可用 `TienYiConfig.station_config_path` 修改）
- 同构臂（`ego_mode=True`）额外需要站点机器上的 `xtele`（天梭主臂驱动）
- 假设 `jointspace_arm_L/R_controller`（joint 模式）或 `endpose_single_arm_qp_L/R_controller`（pose 模式）已激活；如需 reset 时自动激活，设 `activate_controllers_on_reset=True`

## 用法

```python
from tienyi import TienYiConfig, TienYiEnv

env = TienYiEnv(TienYiConfig(
    control_mode="pose",       # "pose" | "joint"
    absolute_action=False,     # pose 模式：False=增量 xyz+rpy，True=绝对 xyz+quat
    reset_joint={"left": [...7], "right": [...7]},
))
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action)
```

## 动作布局（左右臂拼接，各一半）

| 模式 | 总维度 | 每臂布局 |
|---|---|---|
| pose + 增量 | 14 | `[dx,dy,dz,dr,dp,dyaw, gripper]`，增量 ∈ [-1,1]，乘 `action_scale` |
| pose + 绝对 | 16 | `[x,y,z,qx,qy,qz,qw, gripper]` |
| joint | 16 | `[j0..j6, gripper]` |

夹爪 ∈ [0,1]，按 `gripper_sleep` 限频；`fix_gripper=True` 时不响应动作中的夹爪维。

## 观测

- `obs["images"]`：`{head, left, right}` 相机图像（`bgr2rgb` 默认开启）
- `obs["state"]`：`tcp_pose (14,)`（xyz+quat ×2）、`gripper_pose (2,)`、`joints (14,)`
- 原始 dict 形式可直接读 `env.currpos` / `env.curr_arm_joints` / `env.curr_gripper_joints` / `env.curr_ee_force`

## 同构臂遥操作（xtele 主臂）

设 `ego_mode=True` 后，环境在 init 时连接主臂（对应原 `init_xtele`）。核心接口：

| 方法 | 说明 | 对应原代码 |
|---|---|---|
| `env.sync_teleop()` | 主臂同步到从臂当前关节（接管前防跳变） | `sync_xtele` |
| `env.get_teleop_action()` | 读主臂：`{joints: 每臂[j0..j6,gripper], pose: FK 出的 TCP pose, waist}` | `get_xtele` |
| `env.joints_to_tcp_pose(q, arm)` | JOINT -> pose 正运动学（7 维关节 -> xyz+quat） | `pin_kine.get_*_tcp_pose` |
| `env.teleop_reposition_loop()` | 主臂直接驱动从臂摆位，按右手 A 键结束 | `base_env.reset` 的 ego_mode 段 |
| `env.teleop.get_button()` | 手柄按键状态 dict（`["right"][0]` 为右手柄 A 键） | `get_button_value()["button"]` |
| `env.teleop.get_button_raw()` | 完整原始按键消息（`get_button_value()`） | `get_button_value()` |
| `env.teleop.is_pressed(name)` | 某按键是否按下，默认右手 A 键 `is_pressed("right")` | — |
| `env.close()` | 退出时释放同构臂（内部调 `TeleController.close()`，幂等） | `BaseEnv.close` 的 `tele_agent.close()` |

**按键**：接管键是**右手柄上的 A 键**（commit 1ad572a "use A in right hand to control intervention"），代码信号为 `button["right"][0]`——git 全历史只用过这一个键；原代码注释里的"右踏板/中间踏板"是沿袭旧硬件的文字，实际信号都来自右手 A 键。`TeleopIntervention(env, toggle_button="right")` 默认即 A 键，可换成 `get_button()` 返回的其他键名；`wrapper.intervened` 可读当前接管状态。要确认硬件上的全部键名，可跑 `example_teleop.py` 的 `watch_buttons()` 实时打印按键消息。

JOINT -> pose 默认用站点 robot 句柄的 `pin_kine`；离线（无站点）可单独实例化：

```python
from tienyi import PinKineFK
fk = PinKineFK(robot_model="tienyi2.0")   # tienyi2.5 用 TienYi2ProPinKinematics
pose = fk.joints_to_tcp_pose(q7, arm="left")        # (7,) xyz+quat
traj = fk.batch_joints_to_tcp_pose(q_tx7, arm="left")  # (T,7)
```

policy 训练中的人工接管用 `TeleopIntervention` wrapper（对应原 `HumanIntervention`）：右手柄 A 键切换接管，接管时动作为主臂动作（按当前 control_mode 转换：joint 直接用主臂关节；pose 绝对用主臂 FK pose；pose 增量用从臂当前 pose -> 主臂目标 pose 的相对变换归一化），`info["is_intervention"] / ["intervene_action"] / ["xtele_joints"]` 记录接管信息；未接管时 step 后自动 `sync_teleop()`。

其他配置：`teleop_config_path`（主臂驱动配置文件）、`teleop_freq`、`teleop_skip_sync_check`、`teleop_reposition_on_reset`（reset 后先用主臂摆位）、`robot_model`（FK 机型）。完整示例见 `example_teleop.py`。

## 安全特性（可选）

- `abs_pose_limit_low/high`：绝对位姿安全盒 `[x,y,z,roll,pitch,yaw]`，按臂配置（值见各任务 yaml）
- `cam_clip` + `camera_extrinsics_file`：腕部相机距桌面 z 下限保护

## 与原代码的差异

- 移除 fake_env 轨迹回放、轨迹回放（replay_trajectory）、reward classifier / wrappers、`shared_state` 及调试用的 `input()` 暂停
- 同构臂从训练框架中解耦：手柄按键状态改为轮询返回（原经 `shared_state` 线程通信），接管逻辑收敛到 `TeleopIntervention` wrapper；xtele/xrocs 均延迟 import，不用同构臂时不引入硬件依赖
- `state` 观测拼接为扁平向量，与声明的 `observation_space` 一致（原代码返回 dict-of-dicts，由下游 wrapper 拼接）
- pose 模式下绝对/增量动作均会经过已配置的安全盒裁剪（原代码中 `clip_safety_box` 被注释掉）
