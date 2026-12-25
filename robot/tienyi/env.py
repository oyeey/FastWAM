"""TienYi 双臂机器人 Gym 环境（最小独立模块）。

从 HIL-RL/rl_envs/{base_env,tienyi_env}.py 抽取，仅保留真机控制：
  - xrocs 站点连接（ros2controller + 左右夹爪）
  - joint / pose 两种控制模式，pose 支持绝对位姿与增量
  - 夹爪限频控制、位姿安全盒、腕部相机 z 保护
  - 观测：相机图像 + 本体状态（tcp_pose / gripper_pose / joints）

已移除：fake_env 轨迹回放、reward classifier、shared_state 等训练框架耦合。
同构臂（xtele 主臂）遥操作保留在 tienyi.teleop，本类持有其入口
（init_teleop / sync_teleop / get_teleop_action / teleop_reposition_loop）。

机器人接口（与线上代码一致）：
  - ros2controller.direct_ctrler.pub_jointspace_commands_l/r(target=[7])
  - ros2controller.direct_ctrler.pub_endposetarget_l/r(to_frame, from_frame, target=[7], offset)
  - gripper.sync_target_joint(value)  value ∈ [0, 1]
  - robot.pin_kine.get_left/right_tcp_pose(joints)  正运动学（JOINT -> TCP pose）
"""
import json
import os
import time
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

from .config import TienYiConfig
from .teleop import PinKineFK, TienYiTeleop
from .utils import decode_image

_ARMS = ("left", "right")


class TienYiEnv(gym.Env):
    """TienYi 双臂机器人环境。

    动作布局（左右臂各一半，拼接传入）：
      - pose + 增量(absolute_action=False): 14 维，每臂 [dx,dy,dz,dr,dp,dyw, gripper]
      - pose + 绝对(absolute_action=True):  16 维，每臂 [x,y,z,qx,qy,qz,qw, gripper]
      - joint:                              16 维，每臂 [j0..j6, gripper]

    观测：
      images: {image_key: HxWx3 uint8}
      state:  {"tcp_pose": (14,), "gripper_pose": (2,), "joints": (14,)}
      未拼接的原始 dict 形式见 self.currpos / self.curr_gripper_joints / self.curr_arm_joints。
    """

    def __init__(self, config: Optional[TienYiConfig] = None):
        self.config = config = config or TienYiConfig()
        self.hz = config.hz
        self.joint_dim = config.joint_dim

        # ---------- gym spaces ----------
        per_arm_action = (self.joint_dim + 1) if config.control_mode == "joint" else (8 if config.absolute_action else 7)
        if config.control_mode == "pose" and not config.absolute_action:
            low = np.array([-1.0] * 6 + [0.0] * 1, dtype=np.float32)
            high = np.array([1.0] * 6 + [1.0], dtype=np.float32)
            self.action_space = gym.spaces.Box(np.tile(low, 2), np.tile(high, 2), dtype=np.float32)
        else:
            self.action_space = gym.spaces.Box(
                -np.inf, np.inf, shape=(per_arm_action * 2,), dtype=np.float32
            )
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "tcp_pose": gym.spaces.Box(-np.inf, np.inf, shape=(14,)),
                        "gripper_pose": gym.spaces.Box(0, 1, shape=(2,)),
                        "joints": gym.spaces.Box(-np.inf, np.inf, shape=(14,)),
                    }
                ),
                "images": gym.spaces.Dict(
                    {key: gym.spaces.Box(0, 255, shape=(480, 640, 3), dtype=np.uint8) for key in config.image_keys}
                ),
            }
        )

        # ---------- 相机安全盒（可选） ----------
        self.clip_arms = {side: side in (config.cam_clip or []) for side in _ARMS}
        self.cam_z_min = {"left": float(config.cam_z_min_left), "right": float(config.cam_z_min_right)}
        self.wrist_extrinsics: Dict[str, np.ndarray] = {}
        if any(self.clip_arms.values()):
            if not config.camera_extrinsics_file:
                raise ValueError("cam_clip 已开启，但未配置 camera_extrinsics_file")
            with open(os.path.expanduser(str(config.camera_extrinsics_file)), encoding="utf-8") as f:
                base = json.load(f)["camera_extrinsics_base"]
            keys = {"left": "camera_left_arm_left", "right": "camera_right_arm_right"}
            self.wrist_extrinsics = {side: np.asarray(base[key], dtype=np.float64) for side, key in keys.items()}

        # ---------- 连接机器人（xrocs，仅在机器人站点机器上可用） ----------
        from xrocs.core.config_loader import ConfigLoader
        from xrocs.core.station_loader import StationLoader

        cfg_loader = ConfigLoader(os.path.expanduser(config.station_config_path))
        station_loader = StationLoader(cfg_loader.get_config())
        self.robot_station = station_loader.generate_station_handle()
        self.robot_station.connect()

        robot = self.robot_station.get_robot_handle()[config.robot_identify]
        self.robot = robot
        self.ros2controller = robot.ros2controller
        grippers = self.robot_station.get_gripper_handle()
        self.left_gripper = grippers[config.gripper_identify[0]]
        self.right_gripper = grippers[config.gripper_identify[1]]

        # ---------- 同构臂（xtele 主臂，ego_mode 时连接） ----------
        self.fk: Optional[PinKineFK] = None          # JOINT -> TCP pose 正运动学
        self.teleop: Optional[TienYiTeleop] = None
        if config.ego_mode:
            self.init_teleop()

        # ---------- 运行状态 ----------
        self.currpos: Optional[Dict[str, np.ndarray]] = None          # {arm: xyz+quat(7)}
        self.curr_arm_joints: Optional[Dict[str, np.ndarray]] = None  # {arm: (7,)}
        self.curr_gripper_joints: Optional[Dict[str, np.ndarray]] = None
        self.curr_ee_force: Optional[Dict[str, np.ndarray]] = None
        self.curr_images_jpeg: Dict[str, np.ndarray] = {}             # 相机原始 JPEG 码流（录制直存，避免重编码）
        default_gripper = 1.0 if config.close_gripper else 0.0
        self.last_gripper_value = {"left": default_gripper, "right": default_gripper}
        self.last_gripper_act = time.time()
        self.curr_path_length = 0

        self._update_currpos()

    # ------------------------------------------------------------------ #
    # gym API                                                             #
    # ------------------------------------------------------------------ #
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        super().reset(seed=seed)
        self.curr_path_length = 0

        if self.config.activate_controllers_on_reset:
            ok = self.ros2controller.activate_controllers(
                ["jointspace_arm_L_controller", "jointspace_arm_R_controller"],
                via_http=True,
                timeout_sec=3.0,
            )
            if not ok:
                raise RuntimeError("jointspace_arm_L/R_controller 激活失败，停止 reset")

        default_gripper = 1.0 if self.config.close_gripper else 0.0
        self.last_gripper_value = {"left": default_gripper, "right": default_gripper}
        self.last_gripper_act = time.time()

        # 同构臂摆位：主臂直接驱动从臂重新摆场景/初始位，按右手 A 键结束（对应原 ego_mode reset 流程）
        if self.config.ego_mode and self.config.teleop_reposition_on_reset:
            self.teleop_reposition_loop()

        # 关节插值回 reset_joint
        if self.config.reset_joint:
            self._update_currpos()
            n = max(2, int(self.config.reset_duration * self.hz))
            for name in _ARMS:
                curr = np.asarray(self.curr_arm_joints[name], dtype=np.float64)[: self.joint_dim]
                target = np.asarray(self.config.reset_joint[name], dtype=np.float64)[: self.joint_dim]
                for p in np.linspace(curr, target, n):
                    self._send_joint_command({name: p}, include_gripper=False)
                    time.sleep(1.0 / self.hz)

        self._update_currpos()

        if self.config.random_reset:
            reset_pose = {}
            for name in _ARMS:
                reset_pose[name] = self.currpos[name].copy()
                reset_pose[name][:2] += np.random.uniform(-self.config.random_xy_range, self.config.random_xy_range, (2,))
            self._send_pose_command(reset_pose, include_gripper=False)
            self._update_currpos()

        obs = self._get_obs()
        return obs, {"success": False, "is_intervention": False}

    def step(self, action: np.ndarray, *, sleep: bool = True) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        half = action.shape[0] // 2
        action_dict = {"left": action[:half], "right": action[half : 2 * half]}

        # 夹爪动作需要一定时间完成，频繁控制可能导致问题：距上次超过 gripper_sleep 秒才允许更新
        include_gripper = (time.time() - self.last_gripper_act > self.config.gripper_sleep) and not self.config.fix_gripper

        if self.config.control_mode == "joint":
            cmd_joints = {name: a[: self.joint_dim] for name, a in action_dict.items()}
            cmd_gripper = {name: a[self.joint_dim] for name, a in action_dict.items()}
            self._send_joint_command(cmd_joints, cmd_gripper, include_gripper)
        else:
            cmd_pose, cmd_gripper = {}, {}
            for name, arm_action in action_dict.items():
                if self.config.absolute_action:
                    pose = arm_action[0:7]
                    cmd_gripper[name] = arm_action[7]
                else:
                    arm_action = np.clip(arm_action, -1.0, 1.0)
                    pose = self.compute_next_pose(self.currpos[name], arm_action[0:6])
                    pose = self.clip_safety_box(pose, arm_name=name)
                    cmd_gripper[name] = arm_action[6]
                cmd_pose[name] = self.clip_camera_safety_box(pose, arm_name=name)
            self._send_pose_command(cmd_pose, cmd_gripper, include_gripper)

        if include_gripper:
            self.last_gripper_act = time.time()

        self.curr_path_length += 1
        if sleep:
            time.sleep(1.0 / self.hz)

        obs = self._get_obs()
        truncated = self.curr_path_length >= self.config.max_episode_length
        return obs, 0.0, False, truncated, {"is_intervention": False}

    def close(self) -> None:
        # 释放同构臂（对应原 BaseEnv.close 的 tele_agent.close()）；未连接主臂时为空操作
        if self.teleop is not None:
            self.teleop.close()
            self.teleop = None

    # ------------------------------------------------------------------ #
    # 机器人指令下发                                                       #
    # ------------------------------------------------------------------ #
    def _send_joint_command(
        self, cmd_joints: Dict[str, np.ndarray], cmd_gripper: Optional[Dict[str, float]] = None, include_gripper: bool = False
    ) -> None:
        for name, joints in cmd_joints.items():
            if name == "left":
                self.ros2controller.direct_ctrler.pub_jointspace_commands_l(target=list(joints))
            else:
                self.ros2controller.direct_ctrler.pub_jointspace_commands_r(target=list(joints))

            if include_gripper and cmd_gripper is not None:
                self.last_gripper_value[name] = cmd_gripper[name]
            self.last_gripper_value[name] = float(np.clip(self.last_gripper_value[name], 0.0, 1.0))
            self._gripper(name).sync_target_joint(self.last_gripper_value[name])

    def _send_pose_command(
        self, cmd_pose: Dict[str, np.ndarray], cmd_gripper: Optional[Dict[str, float]] = None, include_gripper: bool = False
    ) -> None:
        for name, pose in cmd_pose.items():
            pose = np.asarray(pose, dtype=np.float64)
            assert pose.shape[0] == 7, f"invalid pose shape for {name}: {pose.shape}, expected xyz+quat"
            kwargs = dict(from_frame="body_yaw_link", target=pose.tolist(), offset=[0.0, 0.0, 0.0])
            if name == "left":
                self.ros2controller.direct_ctrler.pub_endposetarget_l(to_frame="left_tcp_link", **kwargs)
            else:
                self.ros2controller.direct_ctrler.pub_endposetarget_r(to_frame="right_tcp_link", **kwargs)

            if include_gripper and cmd_gripper is not None:
                self.last_gripper_value[name] = cmd_gripper[name]
            self.last_gripper_value[name] = float(np.clip(self.last_gripper_value[name], 0.0, 1.0))
            self._gripper(name).sync_target_joint(self.last_gripper_value[name])

    def _gripper(self, name: str):
        return self.left_gripper if name == "left" else self.right_gripper

    # ------------------------------------------------------------------ #
    # 同构臂（xtele 主臂）                                                  #
    # ------------------------------------------------------------------ #
    def init_teleop(self) -> None:
        """初始化同构臂与正运动学（对应原 init_xtele，tienyi 分支）。"""
        if self.fk is None:
            self.fk = PinKineFK(robot_handle=self.robot, robot_model=self.config.robot_model)
        if self.teleop is None:
            self.teleop = TienYiTeleop(self.config, fk=self.fk)

    def sync_teleop(self) -> None:
        """主臂同步到从臂当前关节（对应原 sync_xtele）。用最近一次 _update_currpos 的值。"""
        if self.teleop is None:
            self.init_teleop()
        self.teleop.sync(self.curr_arm_joints, self.curr_gripper_joints)

    def get_teleop_action(self) -> Dict[str, Any]:
        """读取同构臂状态（对应原 get_xtele）。

        返回:
          joints: {"left": [j0..j6, gripper], "right": [...]}   每臂 8 维
          pose:   {"left": (7,) xyz+quat, "right": (7,)}        主臂关节 FK 出的 TCP pose
          waist:  float
        """
        if self.teleop is None:
            self.init_teleop()
        self._update_currpos()  # TeleController 需要从臂当前关节做安全校验
        return self.teleop.read(self.curr_arm_joints, self.curr_gripper_joints)

    def joints_to_tcp_pose(self, joints: np.ndarray, arm: str) -> np.ndarray:
        """JOINT -> TCP pose 正运动学：单臂 7 维关节 -> (7,) [x,y,z,qx,qy,qz,qw]。

        离线场景（无站点连接）可直接用 tienyi.teleop.PinKineFK(robot_model=...)。
        """
        if self.fk is None:
            self.fk = PinKineFK(robot_handle=self.robot, robot_model=self.config.robot_model)
        return self.fk.joints_to_tcp_pose(joints, arm)

    def teleop_reposition_loop(self) -> None:
        """同构臂直接驱动从臂（摆场景/摆初始位），按右手柄 A 键结束并返回。

        对应原 base_env.reset 中 ego_mode 的等待循环（原注释"踩右踏板"与 A 键是
        同一个信号 button["right"][0]）；主臂关节逐帧下发给从臂，夹爪同步跟随。
        开始前会先把主臂 sync 到从臂当前位置，避免跳变。
        """
        if self.teleop is None:
            self.init_teleop()
        self._update_currpos()
        self.sync_teleop()
        print("[teleop] 同构臂摆位中，按右手 A 键结束...")
        while True:
            if self.teleop.is_pressed("right"):
                break
            data = self.get_teleop_action()
            cmd_joints = {name: np.asarray(data["joints"][name])[: self.joint_dim] for name in _ARMS}
            cmd_gripper = {name: float(np.asarray(data["joints"][name])[-1]) for name in _ARMS}
            self._send_joint_command(cmd_joints, cmd_gripper, include_gripper=True)
            time.sleep(1.0 / self.hz)
        # 按键是边沿触发，等操作员松手，避免同一次按下被后续逻辑再读成一次
        time.sleep(0.5)

    # ------------------------------------------------------------------ #
    # 观测                                                                #
    # ------------------------------------------------------------------ #
    def _update_currpos(self) -> Dict[str, Any]:
        obs = self.robot_station.get_obs()

        arm_pose = obs["arm_pose"]
        prev = self.currpos
        for name, pose in arm_pose.items():
            pose_t, pose_quat = pose[:3], np.asarray(pose[3:], dtype=np.float64)
            norm = np.linalg.norm(pose_quat)
            if norm < 1e-8:
                raise ValueError("proprio quaternion norm is too small")
            pose_quat /= norm
            # q 与 -q 是同一姿态，与上一帧点积为负就翻号，保证四元数连续
            if prev is not None and name in prev and np.dot(pose_quat, prev[name][3:]) < 0:
                pose_quat = -pose_quat
            arm_pose[name] = np.hstack([pose_t, pose_quat])

        # 拷贝一份，避免观测缓冲被下一帧原地改写后丢掉上一帧
        self.currpos = {name: np.asarray(pose, dtype=np.float64).copy() for name, pose in arm_pose.items()}
        self.curr_gripper_joints = obs["hand_joints"]
        self.curr_arm_joints = obs["arm_joints"]
        self.curr_ee_force = obs.get("end_effector_force")
        return obs

    def _get_obs(self) -> Dict[str, Any]:
        obs = self._update_currpos()

        images = {}
        raw = {}
        for key, cap in obs["images"].items():
            if key not in self.config.image_keys:
                continue
            raw[key] = cap
            rgb, _ = decode_image(cap, None, bgr2rgb=self.config.bgr2rgb)
            images[key] = rgb
        self.curr_images_jpeg = raw

        state = {
            "tcp_pose": np.concatenate([self.currpos[name] for name in _ARMS]),
            "gripper_pose": np.concatenate([np.atleast_1d(self.curr_gripper_joints[name]) for name in _ARMS]).astype(np.float64),
            "joints": np.concatenate([np.asarray(self.curr_arm_joints[name])[: self.joint_dim] for name in _ARMS]),
        }
        return dict(images=images, state=state)

    # ------------------------------------------------------------------ #
    # 位姿工具                                                            #
    # ------------------------------------------------------------------ #
    def compute_next_pose(self, curr_pose: np.ndarray, delta_action: np.ndarray) -> np.ndarray:
        """curr_pose: (7,) xyz+quat；delta_action: (6,) xyz+rpy -> next_pose: (7,) xyz+quat"""
        assert curr_pose.shape[0] == 7, f"invalid curr_pose shape: {curr_pose.shape}, expected (7,), xyz+quat"
        assert delta_action.shape[0] == 6, f"invalid delta_action shape: {delta_action.shape}, expected (6,), xyz+rpy"

        curr_mat = np.eye(4)
        curr_mat[:3, :3] = Rotation.from_quat(curr_pose[3:7]).as_matrix()
        curr_mat[:3, 3] = curr_pose[0:3]

        delta_mat = np.eye(4)
        delta_mat[:3, :3] = Rotation.from_euler("xyz", delta_action[3:6] * self.config.action_scale[1]).as_matrix()
        delta_mat[:3, 3] = delta_action[0:3] * self.config.action_scale[0]

        tar_mat = curr_mat @ delta_mat
        tar_quat = Rotation.from_matrix(tar_mat[:3, :3]).as_quat(canonical=True)
        return np.hstack([tar_mat[:3, 3], tar_quat])

    @staticmethod
    def pose_quat2euler(pose: np.ndarray) -> np.ndarray:
        euler = Rotation.from_quat(pose[3:7]).as_euler("xyz")
        return np.hstack([pose[0:3], euler])

    @staticmethod
    def pose_euler2quat(pose: np.ndarray) -> np.ndarray:
        quat = Rotation.from_euler("xyz", pose[3:6]).as_quat(canonical=True)
        return np.hstack([pose[0:3], quat])

    # ------------------------------------------------------------------ #
    # 安全盒                                                              #
    # ------------------------------------------------------------------ #
    def clip_safety_box(self, pose: np.ndarray, arm_name: str) -> np.ndarray:
        """按 abs_pose_limit_low/high [x,y,z,r,p,y] 裁剪绝对位姿；未配置则原样返回。"""
        if self.config.abs_pose_limit_low is None or self.config.abs_pose_limit_high is None:
            return pose
        pose = self.pose_quat2euler(pose)
        pose[:3] = np.clip(pose[:3], self.config.abs_pose_limit_low[arm_name][:3], self.config.abs_pose_limit_high[arm_name][:3])
        pose[3:6] = np.clip(pose[3:6], self.config.abs_pose_limit_low[arm_name][3:6], self.config.abs_pose_limit_high[arm_name][3:6])
        return self.pose_euler2quat(pose)

    def clip_camera_safety_box(self, pose: np.ndarray, arm_name: str) -> np.ndarray:
        """腕部相机 z 低于下限时只抬高 TCP z。p_cam = R @ t_tcp_cam + t_tcp。"""
        pose = np.array(pose, dtype=np.float64, copy=True)
        if not self.clip_arms.get(arm_name):
            return pose
        t_cam = self.wrist_extrinsics[arm_name][:3, 3]
        cam_z = float(Rotation.from_quat(pose[3:7]).apply(t_cam)[2] + pose[2])
        z_min = self.cam_z_min[arm_name]
        if cam_z < z_min:
            print(f"[safety_box] {arm_name} cam_z {cam_z:.4f} -> {z_min:.4f}")
            pose[2] += z_min - cam_z
        return pose
