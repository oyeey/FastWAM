"""TienYi 双臂机器人环境配置。

默认值取自 HIL-RL/cfg/robot_type/tienyi.yaml，不依赖 OmegaConf，
可直接构造，也可用 from_dict / from_yaml 从任务配置覆盖。
"""
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional


@dataclass
class TienYiConfig:
    # --- 机器人站点 (xrocs) ---
    station_config_path: str = "~/Documents/configuration-cosmos.toml"  # xrocs configuration.toml
    robot_identify: str = "robot"          # robot_station.get_robot_handle() 的 key
    gripper_identify: List[str] = field(default_factory=lambda: ["left", "right"])

    # --- 控制 ---
    control_mode: str = "pose"             # "joint" | "pose"
    absolute_action: bool = False          # pose 模式: True=绝对位姿 xyz+quat, False=增量 xyz+rpy
    hz: float = 30.0                       # 控制频率
    joint_dim: int = 7                     # 单臂关节数
    action_scale: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])  # [位置, 旋转, 夹爪]

    # --- 夹爪 ---
    close_gripper: bool = False            # reset 时夹爪默认闭合
    fix_gripper: bool = False              # True 时夹爪不响应动作指令
    gripper_sleep: float = 0.01            # 两次夹爪指令的最小间隔(秒)

    # --- reset ---
    reset_joint: Dict[str, List[float]] = field(default_factory=dict)  # {"left": [7], "right": [7]}，空则原地 reset
    reset_duration: float = 3.0            # 关节插值回 reset_joint 的时长(秒)
    random_reset: bool = False             # reset 后给 TCP xy 加随机偏移
    random_xy_range: float = 0.02

    # --- 观测 ---
    image_keys: List[str] = field(default_factory=lambda: ["head", "left", "right"])
    bgr2rgb: bool = True

    # --- 安全盒 ---
    # [x,y,z,roll,pitch,yaw]，按臂配置；None 表示不裁剪
    abs_pose_limit_low: Optional[Dict[str, List[float]]] = None
    abs_pose_limit_high: Optional[Dict[str, List[float]]] = None
    # 腕部相机 z 下限保护：需要保护的臂名列表，如 ["left", "right"]；None 关闭
    cam_clip: Optional[List[str]] = None
    cam_z_min_left: float = 0.0275
    cam_z_min_right: float = 0.0275
    camera_extrinsics_file: Optional[str] = None  # 含 camera_extrinsics_base 的 json

    # --- 控制器激活（默认关闭，与线上行为一致：假设控制器已激活） ---
    activate_controllers_on_reset: bool = False

    # --- 同构臂遥操作（xtele 主臂，仅 ego_mode=True 时连接） ---
    ego_mode: bool = False                   # 是否启用同构臂（天梭主臂）
    teleop_config_path: Optional[str] = None  # TeleController 配置文件；None 用 xtele 默认
    teleop_freq: float = 30.0                # 同构臂采集/同步频率
    teleop_skip_sync_check: bool = False     # TeleController skip_sync_check
    teleop_reposition_on_reset: bool = False  # reset 后用同构臂把从臂摆到新初始位，按右手 A 键结束
    # 正运动学（JOINT -> TCP pose）机型：决定 fallback 时加载哪个 PinKinematics 类
    robot_model: str = "tienyi2.0"           # "tienyi2.0" | "tienyi2.5"

    # --- episode ---
    max_episode_length: int = 200

    def __post_init__(self):
        assert self.control_mode in ("joint", "pose"), f"invalid control_mode: {self.control_mode}"
        assert len(self.gripper_identify) == 2, "TienYi 为双臂，需要 left/right 两个夹爪"
        assert self.robot_model in ("tienyi2.0", "tienyi2.5"), f"invalid robot_model: {self.robot_model}"

    @classmethod
    def from_dict(cls, cfg: Dict[str, Any]) -> "TienYiConfig":
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in cfg.items() if k in valid})

    @classmethod
    def from_yaml(cls, path: str) -> "TienYiConfig":
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cls.from_dict(cfg or {})
