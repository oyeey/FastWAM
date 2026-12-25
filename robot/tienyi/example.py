"""TienYiEnv 最小使用示例。

在连接 TienYi 机器人的站点机器上运行（需要 xrocs 与 configuration.toml）：
    python -m tienyi.example
"""
from tienyi import TienYiConfig, TienYiEnv

config = TienYiConfig(
    control_mode="pose",        # 或 "joint"
    absolute_action=False,      # 增量位姿动作: 每臂 [dx,dy,dz,dr,dp,dyw, gripper]
    hz=30,
    # 任务相关的 reset 关节（双臂各 7 维），取自任务 yaml，如 cfg/task/pick_bearing_dual_arm.yaml
    reset_joint={
        "left": [0.55569, 0.07864, -0.06692, -2.09652, -1.41522, 0.00118, 0.08376],
        "right": [0.47194, 0.06853, -0.07442, -1.99406, 1.52775, -0.03271, -0.10646],
    },
    # 安全盒（可选，同样取自任务 yaml）
    # abs_pose_limit_low={"left": [...], "right": [...]},
    # abs_pose_limit_high={"left": [...], "right": [...]},
    max_episode_length=200,
)

env = TienYiEnv(config)
obs, info = env.reset()
print("tcp_pose:", obs["state"]["tcp_pose"])
print("images:", {k: v.shape for k, v in obs["images"].items()})

for i in range(10):
    action = env.action_space.sample() * 0.0  # 零动作：保持当前位姿
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"step {i}: joints={obs['state']['joints']}")
    if terminated or truncated:
        obs, info = env.reset()

env.close()
