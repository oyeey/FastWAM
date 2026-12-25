# robot — tienyi/tienkung 双臂机器人推理控制模块

从 openpi 训练侧隔离出来的机器人侧模块：连接云端 policy server（websocket/TCP）做推理，
本地以 30Hz RTC 循环执行动作，支持回合式人工评估（成功/失败标记）并自动录制 hdf5 数据。

## 架构

```
云端 GPU 服务器                       本地（机器人控制机）
serve_policy.sh (1×A100)   <─TCP─>   run_episode.py
websocket :50051                     ├── rtc_client.RtcClient   30Hz 控制环 + 异步查询 + 延迟对齐
只做推理                              ├── tienyi_robot           TienYiEnv 适配（pose 绝对位姿 16 维）
                                      ├── recorder               逐 tick 录制 hdf5
                                      └── config.yaml(.local)    分层配置
```

- **推理在云端**：一次请求返回 50 步 action chunk（30Hz 下 1.67s 动作），稳态 ~95ms/次。
- **控制在本地**：RTC 循环从 chunk 缓冲取动作下发，不碰网络；缓冲低于阈值时后台异步补 chunk。
  未欠载时，新 chunk 按实测延迟与旧缓冲剩余步数做时间对齐；欠载保持上一动作时，只跳过查询时
  实际缓冲量，优先运动连续性。新 chunk 前 `blend_seconds` 与旧轨迹末尾线性混合（拼接平滑，仅位姿维）；
  下发前对位姿维施加逐 tick 速度上限（`max_speed_xyz`/`max_speed_rot_deg`）；缓冲耗尽则保持上一动作（安全降级）。
- **可选时序集成**：`temporal_ensemble.enabled: true` 时按观测 step 对齐重叠 chunk，以可配置温度加权，
  支持连续查询或固定 tick 间隔查询；关闭时完全沿用上述 buffer 逻辑。

## 文件

| 文件 | 说明 |
|---|---|
| `run_episode.py` | 主程序：复位 → Enter 开始回合 → s/f 结束并标记 → 自动复位循环，b 退出 |
| `run_online_train_client.py` | 在线 RL：数据集 EE 复位、两次 Enter、外置 base+残差执行、s/f/d 结束并上传 |
| `online_client.py` / `online_action.py` | online 协议客户端；右臂残差、train/eval 左臂保持及复位扰动 |
| `rtc_client.py` | RTC 核心（缓冲/异步查询/对齐/欠载降级/可选时序集成）+ hdf5 回放模式（--mode replay） |
| `temporal_ensemble.py` | ACT 风格按观测 step 对齐的线程安全 chunk 集成器 |
| `tool_pose.py` | 可复用 TCP↔工具点坐标/逆变换（NumPy 四元数运算，支持左/右臂与自定义工具偏移） |
| `tool_position_cli.py` | 按 assemble 复位后交互移动/查询左右工具点，显示实际工具点与 TCP |
| `tienyi_robot.py` | 真机适配器：TienYiEnv(pose+absolute) 封装、复位校验、绝对位姿安全盒 |
| `tienyi25_robot.py` | tienyi2.5 真机适配器：经 zmq_bridge.RobotClient 收发观测与绝对位姿 |
| `policy_convert.py` | 模型 20 维 ↔ 机器人 16 维（6D↔quat、指令四元数符号连续性）、图像裁剪缩放 |
| `recorder.py` | 逐 tick 增量写 hdf5，结束写 attrs 并归档到 success/ 或 fail/ |
| `key_listener.py` | 非阻塞单键监听（tty cbreak；管道可脚本化测试） |
| `config.yaml` | 默认配置：common（server/控制/机器人/录制/安全盒）+ tasks（prompt/reset_joint/image_crop） |
| `config.yaml.local` | 本地覆盖（deep-merge，gitignore，放 server IP 等机器相关项） |
| `config_loader.py` | 分层配置加载 |
| `tienyi/` | 机器人 Gym 环境包（xrocs 封装，见其自带 README） |
| `episodes/` | 录制输出（gitignore） |

## 依赖

- **真机模式**：机器人控制机上的 `xrocs`（站点 SDK）、`gymnasium`、`scipy`、`opencv-python`、`numpy`、`pyyaml`、`h5py`、`websockets`、`msgpack`
- **mock / replay 模式**：只需 `numpy`/`websockets`/`msgpack`（replay 另需仓库的 data_convert 与 h5py/cv2，惰性导入，真机模式不依赖）
- `robot/openpi_client/`：**已 vendor 进本目录**（源自 `packages/openpi-client`，纯 Python），无需 pip 安装。
  如需刷新：`cp -r packages/openpi-client/src/openpi_client robot/openpi_client`。
  注意我们只用其 websocket 客户端；`action_chunk_broker`（需 dm-tree）与 `image_tools`（需 pillow）未使用。

## 独立部署（只拷 robot/ 文件夹）

`robot/` 是自包含的（含 vendored `openpi_client`）：拷到机器人控制机后，装好依赖即可运行
`run_episode.py`（真机与 mock 模式）。

```bash
pip install numpy scipy opencv-python h5py pyyaml gymnasium websockets msgpack
# 真机另需：xrocs SDK（厂商提供）+ station_config_path 指向的站点配置 toml
python run_episode.py --task-name assemble_bearings --mock-robot   # 验证流程
```

注意：
- **replay 模式（rtc_client.py --mode replay）依赖训练仓库的 data_convert，独立拷贝后不可用**——它本就属于训练侧的评估工具，真机部署用不到。
- 配置文件路径均相对于 `robot/` 目录解析（config.yaml/.local、episodes/ 输出），拷出后无需改动。

## 快速开始

### 1. 启动云端推理 server（GPU 机器上，仓库根目录）

```bash
bash serve_policy.sh                                             # 无参数：交互选择任务/模型/端口/显卡
bash serve_policy.sh checkpoints/pi05_tienkung/ft_8gpu/49999        # 默认 :50051
```

日志自动写入 `log/serve_policy_<实验>_<步数>_p<端口>_<时间戳>.log`。

### 2. 配置

`config.yaml` 提交仓库，`config.yaml.local`（gitignore）只放本地覆盖，启动时 deep-merge。
上真机前至少确认：

- `common.policy_server`：默认 Server 与各模型的地址、类型、预热开关（见下节）
- `tasks.<任务>.reset_joint`：每臂 7 关节复位角（`null` = 原地复位）
- `common.robot.station_config_path`：xrocs 配置文件路径
- 建议先配 `common.robot.abs_pose_limit_low/high` 绝对位姿安全盒

### 多模型 Server 与运行时切换

```yaml
common:
  policy_server:
    default: server1          # 每个新回合开始时使用的模型
    server1:
      host: 10.10.25.174
      port: 50051
      type: pi                # pi 或 act
      warmup: true
    server2:
      host: 10.10.25.174
      port: 50052
      type: act
      warmup: true
```

- 名称使用 `server1`～`server9`，回合中按对应数字键切换。例如按 **2** 切换到 `server2`，按 **1** 切回。
- 如需多模型联合集成，设置 `control.temporal_ensemble.ensemble_servers: [server1, server2]`；只有列表内 Server 参与并发查询。填写 `all` 则自动继承 `common.policy_server` 中所有已配置 Server。
- 集成进行中，列表外 Server 仍可按数字键切入单模型模式，切换会清空旧预测；下一回合恢复列表集成。列表内成员在集成进行中不能单独切换。
- 未配置 `ensemble_servers` 或配置为 `[]` 时，每个新回合恢复 `default` 指定的 Server，所有已就绪 Server 均可手动切换。
- 默认 Server 在启动时同步连接；其他 Server 在后台连接，并按各自的 `warmup` 配置预热。
  未完成连接/预热或初始化失败的 Server 不可切换，按键后会提示原因并继续使用当前模型。
- `warmup: true` 会发送一帧假观测触发 JIT 编译，建议需要快速切换的模型开启；
  `--no-warmup` 可跳过所有 Server 的预热。各 Server 都会校验 `state_history` 和 `time_stride`，
  若提供 `metadata.model_type` 也会校验 `type`，防止误接不兼容模型。
- 切换时立即清空旧模型的动作缓存，切换前尚未返回的推理结果会被丢弃；新动作到达前保持
  上一动作，原有拼接平滑与速度限制继续生效。因此切换瞬间可能有短暂停顿，不会在主控制线程里等待预热。
- 每次查询的 Server 会写入 HDF5 的 `/debug/query/server`，便于事后还原模型切换过程。
- 旧版扁平配置（`policy_server: {host, port}`）仍视为 `server1`，默认类型为 `pi`。

### 3. 跑回合

```bash
bash run_episode.sh                              # 仓库根目录启动脚本：激活 conda RL 环境，交互选择任务与 teleop
bash run_episode.sh assemble_bearings            # 直接指定任务（teleop 取配置默认，可用 --teleop/--no-teleop 覆盖，其余参数透传）

bash run_episode.sh assemble_bearings --robot-model tienyi2.5   # 指定机型（默认取 common.robot.robot_model）

python robot/run_episode.py --task-name assemble_bearings            # 真机
python robot/run_episode.py --task-name assemble_bearings --mock-robot   # 无真机验证流程

# 数据集回放：用采集的 episode 当"机器人"，走与真机完全相同的转换链路
# （图像裁剪/state 转换/动作转换/归一化），回合结束打印"执行动作 vs 同帧真值"评分，
# 可直接与 scripts/eval_tienkung_offline.py 在同一 episode 的结果对比（应接近其 k 中后段均值）
python robot/run_episode.py --task-name assemble_bearings \
    --replay-episode-id ep-rbt00001902-261101165321-6000064-fff7bccc
python robot/run_episode.py --task-name assemble_bearings --replay-hdf5 /path/to/trajectory.hdf5
```

按键：

| 时机 | 键 | 行为 |
|---|---|---|
| 回合等待中 | Enter | 开始本回合（推理 + 执行 + 录制） |
| 回合等待中 | b | 退出程序（启用 teleop 时同时释放同构臂） |
| 回合进行中 | s | 停止并保持姿态，标记**成功**，保存数据 |
| 回合进行中 | f | 停止并保持姿态，标记**失败**，保存数据 |
| 回合进行中 | 1～9 | 切换到对应 Server；列表集成中只能切入列表外 Server，下一回合恢复集成 |
| 回合进行中 | c | 清空当前动作 buffer，丢弃在途旧推理结果，用最新观测重新查询；等待期间保持上一动作 |
| 回合进行中 | t | 降速切换：`speed_factor` ↔ `speed_factor/slowdown_factor`（默认 1→1/3 倍速）；时序集成下 servo 频率不变 |
| 回合进行中 | h | 进入键盘人工接管；再按一次退出。进入和退出都会清空 buffer，退出后交还 policy |
| 键盘接管中 | w / a / s / d | 左臂沿基坐标系 x+ / y+ / x- / y- 平移，姿态保持不变 |
| 键盘接管中 | q / e | 左臂沿基坐标系 z+ / z- 平移 |
| 键盘接管中 | ↑ / ← / ↓ / → | 右臂沿基坐标系 x+ / y+ / x- / y- 平移，姿态保持不变 |
| 键盘接管中 | PageUp / PageDown | 右臂沿基坐标系 z+ / z- 平移 |
| 键盘接管中 | u / i / j / k | 左夹爪 -0.1 / +0.1，右夹爪 -0.1 / +0.1；每次按键触发并限制在 0～1 |
| 非接管时 | u / i | 强制左夹爪打开（输出 0）/ 关闭（输出 1），再按同键解除强制（复位时自动清除） |
| 非接管时 | j / k | 强制右夹爪打开（输出 0）/ 关闭（输出 1），再按同键解除强制（复位时自动清除） |
| 回合进行中 | Ctrl+C | 停止，按失败保存后退出程序 |
| 回合进行中 | 主臂右手柄 A 键 | 切换同构臂人工接管/交还 policy（仅 `--teleop`） |

键盘接管不依赖 `--teleop`。每个移动按键每按一次平移 `control.keyboard_step_xyz`（默认 0.005 米），
持续按住时按终端键盘重复频率连续移动；接管动作仍受 `max_speed_xyz` 和绝对位姿安全盒限制。
接管段的 `/is_intervention` 记为 true，接管期间不进行任务自动结束检测。接管中
**s** 已用于左臂 x-，需要标记成功时先按 **h** 交还，再按 **s**；**f** 在接管中仍可直接标记失败并结束。

每个回合结束后自动复位，默认等待下一次 Enter。可在 `robot/config.yaml` 或 `config.yaml.local` 中配置自动开始：

```yaml
common:
  control:
    auto_start_episodes: 3  # 0=每次等待 Enter；正整数=自动运行指定回合数后退出；-1=持续自动开始
```

持续自动开始时，可在复位后的回合就绪阶段按 **b** 退出，或按 **Ctrl+C** 中止。命令行 `--max-episodes N` 仍可限制总回合数；与正整数 `auto_start_episodes` 同时设置时，以较小的上限为准。

### 工具点位置交互工具

```bash
python robot/tool_position_cli.py
# 可选：分别指定左右工具偏移、限速和到位容差
python robot/tool_position_cli.py \
    --left-tool-offset 0 0 -0.28 \
    --right-tool-offset 0 0 -0.28 \
    --speed 0.03 --tolerance 0.003 --timeout 2.0
```

脚本不连接 policy server，启动后直接按 `assemble_bearings` 的 `reset_joint` 复位，并打印两臂实际位置。
输入 `l` 控制左臂、`r` 控制右臂，坐标单位为米；x/y/z 至少提供一个，缺省坐标保留当前工具点值：

```text
l;x:0.35;y:-0.20;z:0.06   # 左臂工具点移动到指定位置
r;z:0.06                 # 只修改右臂工具点 z
s                         # 查询两臂实际工具点与 TCP，不移动
h / help                  # 显示帮助
q                         # 退出
↑ / ↓                     # 查看本次会话中历史输入的上一/下一条命令
```

脚本通过 `tool_pose.tcp_from_tool()` 逆解 TCP，保持当前工具姿态和夹爪开合状态，另一只手臂保持原位。
移动按 `--speed` 限速插值，默认取 `control.max_speed_xyz`；到位或超时后打印实际工具点、TCP xyz/quat 和目标误差。
绝对位姿安全盒仍生效，Ctrl+C/退出时保持当前姿态。

### 时序集成（ACT 风格）

```yaml
common:
  control:
    temporal_ensemble:
      enabled: true                  # false=原有 buffer；true=启用时序集成
      ensemble_servers: all            # all=全部已配置 Server；[server1,server2]=子集；[]=仅默认 Server
      query_mode: steps              # continuous=返回后立即查询；steps=固定 tick 间隔
      query_interval_steps: 5        # steps 模式间隔；推理慢时返回后立即补下一次
      weight_temperature: 0.01       # 0=平均，越大越偏向新 chunk
      max_chunks: 50                 # 最多保留的预测 chunk 总数（多 Server 时可按 Server 数放大）
```

开启后，每次查询记录观测时的 `obs_step`，`chunk[j]` 对应全局 `obs_step+j`。执行某个 step 时，
只使用覆盖该 step 的预测，并按 `exp(-weight_temperature×(step-obs_step))` 加权平均，因此推理飞行期间
经过的 tick 不会与新预测错位。过期 chunk 自动移除，没有可用预测时保持上一动作。

查询轮次由单个后台线程串行调度；同一轮内只有列表集成会并发多个请求，steps 模式按实际 RTC tick 计数。
`ensemble_servers` 非空时，每轮用线程池同时请求列表内的 Server，所有成功返回的 chunk 以同一个
`obs_step` 加入同一个集成器；同批 Server 等权，跨批仍按预测年龄加权。回合开始只要求列表内 Server
已连接并预热完成；单个 Server 查询失败时继续使用其他 Server 的结果。列表外 Server 可按数字键切入
单模型模式，列表内成员在集成进行中不能单独切换；任何切换都会清空旧预测，下一回合恢复列表集成。
此模式不使用 `query_threshold` 和 `blend_seconds`，但 `execute_steps`、`before_send` 和
`max_speed_xyz/max_speed_rot_deg` 仍然生效。手动清 buffer 也会清空集成预测。
调试 HDF5 按 Server 分别保存原始 chunk；其中 `skip` 在集成模式下表示结果返回时已经过去的 obs_step 步数。

### 同构臂人工接管（--teleop，仅真机）

`--teleop`（或 `common.robot.teleop: true`）启用同构臂（天梭主臂）：

- **复位随动**：每次复位（含回合间自动复位）后，主臂同步到从臂当前关节（即复位位姿），保证接管无跳变
- **A 键切换**：回合中按一下主臂右手柄 A 键（边沿触发，按住不重复触发）→ 机器人**停顿 2 秒**
  提示状态切换 → 进入接管：policy 动作被忽略，主臂关节经 FK 转成 TCP pose 后按绝对位姿下发
  （与 policy 同一条 pose 通道，安全盒同样生效）；再按一下同样停顿 2 秒后交还 policy。
  切换时终端打印醒目横幅（ON 黄色 / OFF 绿色）。停顿期间不产生 tick、**不录制**
  （`/timestamps` 中可见 ~2s 空洞）；时长用 `common.robot.teleop_toggle_pause` 配置
- **随动**：未接管的每个 tick 后主臂自动同步到从臂位置
- **退出释放**：仅在程序退出（b / Ctrl+C / 回合数达标）时经 `robot.close()` → `TeleController.close()` 释放同构臂；回合结束、回合间复位都不释放，主臂保持连接
- **录制标记**：接管段的 tick 在 hdf5 的 `/is_intervention` 中为 `true`，`robot_command` 记录实际执行的主臂指令

以上为 tienyi2.0 的流程。**tienyi2.5** 的主臂平时下电：回合中按 **h** 上电并对齐（机器人保持不动，
该段不录制）→ 按 **A** 接管 → 再按 **A** 或 **h** 交还并下电；对齐阶段再按 h 取消。启用 `--teleop`
时 h 不进入键盘接管，未启用时 h 仍为键盘接管。

硬件连接/按键/FK 细节见 `tienyi/README.md` 的同构臂一节。

## 录制数据

输出到 `episodes/success|fail/trajectory-<yyyymmdd_HHMMSS>_<成败>.hdf5`（文件名末尾 1=成功，0=失败）：

```
/action/model_output   (T,20)  实际下发的动作（平滑/限速后，xyz+6D+grip x2，policy 空间）
/action/robot_command  (T,16)  机器人指令（xyz+quat+grip x2，接管时为主臂实际指令）
/action/base           (T,20)  online 模式：残差合成前的 ACT 动作
/action/residual_normalized (T,4) online 模式：Actor 原始 xyz+gripper 残差
/action/residual_applied    (T,4) online 模式：限速后的实际物理残差
/policy_version        (T,)    online 模式：回合内固定的 Actor 版本
/observations/tcp_pose (T+1,14)  双臂 TCP 位姿（xyz+quat x2，obs[0] 为回合初始观测 s_0）
/observations/gripper  (T+1,2)
/observations/joints   (T+1,14)
/observations/images/{head,left,right} (T+1,) 相机原始 JPEG 码流（与采集数据集同格式）
/timestamps            (T,)
/is_intervention       (T,)    bool，该 tick 是否为同构臂人工接管执行
/teleop/master_joints  (T,16)  主臂原始关节+手柄（每臂 [j0..j6, hand]），仅接管 tick 有效，其余 NaN
/teleop/waist          (T,)    主臂腰关节，仅接管 tick 有效，其余 NaN
/debug/query/tick,timestamp,infer_ms,flight_ms,skip,buffer_remaining,measured_rate (Q,)  每次推理查询的时序/对齐信息
/debug/query/server    (Q,)       本次查询的 Server 名称、类型与地址（模型切换记录）
/debug/query/state     (Q,20)    发给 policy 的 20 维状态（未归一化）
/debug/query/chunk     (Q,H,20)  policy 返回的原始动作块（时间对齐裁剪前）
/debug/query/images/{cam_high,cam_left_wrist,cam_right_wrist} (Q,3,224,224) uint8  发给 policy 的图像（与推理输入一致）
attrs: task_name / prompt / success / action_type / fps / server / num_frames /
       intervention_ticks / obs_layout / query_count / start_time / end_time
```

对齐约定：obs 比 action 长 1（obs[0]=s_0 无动作），`(obs[t], action[t])` 即训练约定的
`(state[t], action[t]=state[t+1])`；attrs `obs_layout="init+post_action"` 为标记，
无此标记的旧录制文件 obs 与 action 同长（obs[t] 是 action[t] 执行后的观测）。

可用于失败案例分析或转换后回灌训练（DAgger 式迭代）。

## 回放模式（无真机/无 server 时的链路验证）

用采集的 hdf5 episode 当"机器人"，验证 RTC/对齐/延迟统计并给执行动作打分：

```bash
python robot/rtc_client.py --mode replay \
    --task-file data_convert/data_stats/assemble_bearings.yaml \
    --episode-id <episode_id> --policy-host <IP> --policy-port 50051 \
    --trace-out rtc_trace.json
```

## 关键约定

- **状态/动作空间**：模型输入状态与输出动作都是 20 维绝对 EE 位姿（每臂 xyz + 旋转 6D + 夹爪），与训练数据一致；
  下发前转成机器人 16 维（xyz + 四元数 xyzw + 夹爪），四元数相对当前姿态做符号连续化，防姿态跳变。
  `control.action_type` 目前只支持 `abs`。
- **坐标系一致性（重要）**：训练数据的 EE 位姿来自采集端 FK 管线（量级疑似 base 系，数据内无法自证）。
  训练只需全数据集一致，但**部署推理时 state 必须用同一 FK、同一坐标系计算**，否则输入分布偏移。
- **夹爪语义**：0=张开，1=闭合，值域 [0,1]（policy_convert 已 clip）；采集数据直接使用原始值，未做重归一化。
- **四元数符号**：原始数据四元数帧间存在符号跳变（q/-q），转 6D 不受影响（符号不变性）；
  但若对四元数做插值必须先连续化——下发的指令侧已由 `policy_convert.rot6d_to_quat` 相对当前姿态做符号对齐。
- **图像**：env 输出 {head,left,right} HWC RGB，按任务 `image_crop` 裁剪、resize 224×224、转 CHW 后
  映射为 {cam_high,cam_left_wrist,cam_right_wrist}（与训练数据格式一致，部署时对齐实际相机安装）。
- **夹爪**：值域 [0,1]，超限自动 clip；env 侧另有 `gripper_sleep` 限频。
- **复位校验**：配置了 `reset_joint` 时，复位后逐关节核对误差（阈值 `reach_tol_joint`），不到位则报错退出。
- **控制节拍**：由 RTC 绝对调度统一管理（默认 33.3ms/tick，可由 `control.servo_fps` 修改）；
  `env.step` 以 `sleep=False` 调用不自带节拍（否则双重节拍叠加），且 step 返回的观测直接复用，
  每 tick 只读一次硬件观测。提高 servo 频率前需确认真机控制、状态读取与通信链路能跟上。
- **轨迹时间缩放**：`control.fps` 固定为模型/采集帧率，`control.servo_fps` 是实际指令频率，
  `control.speed_factor` 是路径播放速度。每个 servo tick 沿预测轨迹前进
  `speed_factor×fps/servo_fps` 个模型帧；小数帧对 XYZ 线性插值、旋转沿 SO(3) 短弧插值，
  夹爪取左侧离散值。只提高 servo_fps 不会提速，真正提速由 speed_factor 决定。
  该功能要求启用 temporal_ensemble；默认 30Hz/1.0 倍速保持原行为，建议从 1.2 倍速开始验证，
  并同步检查 max_speed_*、跟踪误差和接触阶段成功率。真机 state_history 仍按 fps 的物理时间窗口采样。
- **训练时压缩时间轴**：训练脚本支持 `TIME_STRIDE=2`，从原 abs 数据构造
  `[x(t+2),x(t+4),...]` 动作标签，并同步扩大 state_history 的帧间隔。部署这种 checkpoint 时，
  本地 `control.time_stride` 必须设为 2，保持 `fps=servo_fps=30`、`speed_factor=1`，每个控制 tick
  消费一条压缩动作；不要再设 speed_factor=2，否则会重复加速。serve_policy.sh 会从 checkpoint
  assets 的 `__strideN` 后缀自动恢复 TIME_STRIDE，客户端与服务端不一致时拒绝连接。
- **欠载保护**：推理/网络异常时保持上一动作并计数报警，恢复后自动继续。
- **拼接平滑与限速**：生成式策略相邻 chunk 对同一时刻的预测存在分歧（实测姿态差 5°+），硬切换
  会产生指令阶跃、末端明显抖动。新 chunk 前 `blend_seconds`×servo_fps 步与旧轨迹末尾线性混合，
  且位姿维逐 tick 限速（`max_speed_xyz` 米/秒、`max_speed_rot_deg` 度/秒，内部按 servo_fps 换算成
  每 tick 增量，不同 servo 频率下物理上限一致）；**夹爪维不做混合/限速**，避免破坏夹闭时机。
  设 0 可分别关闭。时序集成模式不使用 blend_seconds。
- **运行时降速**：时序集成下按 t 在 `control.speed_factor` 与
  `speed_factor/control.slowdown_factor` 之间切换（0/1=关闭），servo 频率保持不变；
  普通 buffer 模式仍通过降低控制频率实现。降速期间每 tick 红色打印 `[speed] 降速中`，恢复后停止。
  时间缩放或频率切换后的录制数据与原始采集时间轴不一致，不建议直接回灌训练。
- **执行步数截断**：`control.execute_steps`（默认 0=不截断）设置后，每次推理只保留 chunk 前 N 步
  （相对其观测锚点，时间对齐 skip 之后再截断），超出部分直接丢弃不进 buffer——避免执行
  chunk 尾部的陈旧预测，查询节奏随 buffer 峰值降低自动加快。需 > `query_threshold` + 飞行步数
  （≈推理耗时×fps），否则新 chunk 的有效段可能在到达前耗尽（代码会告警并退化为不截断）。
- **录制语义**：`/action/model_output` 是平滑/限速后实际下发的动作序列；policy 返回的原始
  chunk（混合前）在 `/debug/query/chunk`，两者对比可评估平滑带来的偏差。
- **夹爪强制输出**：回合中按 u/i/j/k 强制左/右夹爪输出 0(张开)/1(闭合)（下发前覆盖 16 维指令的
  夹爪维，policy 与同构臂接管通道都生效），再按同键解除；复位时自动清除。强制生效期间每 tick
  红色打印 `[gripper] 强制输出` 行（原值→强制值），解除后停止。强制段录制照常——
  `/action/robot_command` 记录的是实际下发的强制值，`/action/model_output` 仍是 policy 原始输出，
  回灌训练前注意该段两者在夹爪维不一致。
- **任务自动结束识别**（`tasks.<任务>.auto_stop`，目前三个轴承任务已配置）：回合中检测到
  左臂 TCP y > `left_y` 且左夹爪张开（值 < `gripper_open`，0=张开 1=闭合），连续保持
  `hold_seconds` 秒（按连续 tick 数 × 当前 servo 频率换算）→ 自动按成功
  结束回合（note=auto_stop，回合摘要与录制 attrs 可见），触发时绿色打印检测结果。
  同构臂接管期间不检测、保持计数清零（人工控制中，结束时机由人按 s/f 决定）。
  `enabled: false` 或删除整段即关闭；每个任务可单独调这三个阈值。
