"""TienYi 同构臂（xtele 主臂）遥操作示例。

在连接 TienYi 机器人与同构臂的站点机器上运行（需要 xrocs / xtele）：
    python -m tienyi.example_teleop

三种用法：
  1. 纯手动遥操作：主臂直接驱动从臂（采数据/摆场景）
  2. 人工接管 wrapper：policy 运行时按右手柄 A 键接管，再按一下交还
  3. 只读主臂数据 + FK：JOINT -> pose，不控制从臂
  4. 按键监听：实时打印主臂手柄按键消息（确认键位用）
"""
from tienyi import PinKineFK, TeleopIntervention, TienYiConfig, TienYiEnv

config = TienYiConfig(
    control_mode="pose",
    absolute_action=False,
    hz=30,
    ego_mode=True,                      # 连接同构臂
    teleop_freq=30,
    # teleop_reposition_on_reset=True,  # reset 后先用主臂摆初始位，按右手 A 键结束
    reset_joint={
        "left": [0.55569, 0.07864, -0.06692, -2.09652, -1.41522, 0.00118, 0.08376],
        "right": [0.47194, 0.06853, -0.07442, -1.99406, 1.52775, -0.03271, -0.10646],
    },
    robot_model="tienyi2.0",            # FK 机型，tienyi2.5 用 TienYi2ProPinKinematics
)


def manual_teleop():
    """1. 纯手动遥操作：主臂逐帧驱动从臂，按右手柄 A 键退出。"""
    env = TienYiEnv(config)
    env.reset()
    env.teleop_reposition_loop()        # 内部：sync 主臂 -> 循环下发主臂关节 -> A 键结束
    env.close()


def policy_with_intervention():
    """2. 人工接管：未接管时跑 policy（此处为零动作占位），接管时用主臂动作。"""
    env = TeleopIntervention(TienYiEnv(config))  # 默认右手柄 A 键切接管；换键: TeleopIntervention(env, toggle_button="...")
    obs, info = env.reset()
    for _ in range(1000):
        policy_action = env.action_space.sample() * 0.0
        obs, reward, terminated, truncated, info = env.step(policy_action)
        if info["is_intervention"]:
            # info["intervene_action"] 为实际执行的主臂动作，info["xtele_joints"] 为主臂原始关节
            print("人工接管中:", info["intervene_action"][:7])
        if terminated or truncated:
            obs, info = env.reset()
    env.close()


def read_only_and_fk():
    """3. 只读主臂数据：关节 + 夹爪 + 腰，以及 FK 出的 TCP pose。"""
    env = TienYiEnv(config)
    env.reset()
    data = env.get_teleop_action()
    print("主臂关节:", data["joints"])          # {"left": [j0..j6, gripper], "right": [...]}
    print("主臂 TCP pose:", data["pose"])       # {"left": xyz+quat, "right": xyz+quat}
    print("腰:", data["waist"])

    # JOINT -> pose（不经过 env 也可以，离线只依赖 xrocs）：
    # fk = PinKineFK(robot_model="tienyi2.0")
    # pose = fk.joints_to_tcp_pose(data["joints"]["left"][:7], arm="left")
    pose = env.joints_to_tcp_pose(data["joints"]["left"][:7], arm="left")
    print("左臂 FK 校验:", pose)
    env.close()


def watch_buttons():
    """4. 按键监听：实时打印主臂按键消息（不控制从臂），Ctrl+C 退出。

    用来确认硬件上的键名（已知 "right" = 右手柄 A 键，即接管键）。
    """
    import time

    env = TienYiEnv(config)
    env.reset()
    prev = None
    print("监听主臂手柄按键，Ctrl+C 退出...")
    while True:
        raw = env.teleop.get_button_raw()   # 完整按键消息
        if raw != prev:                     # 只在状态变化时打印
            print("button:", raw)
            prev = raw
        time.sleep(0.02)


if __name__ == "__main__":
    read_only_and_fk()
    # watch_buttons()
    # manual_teleop()
    # policy_with_intervention()
