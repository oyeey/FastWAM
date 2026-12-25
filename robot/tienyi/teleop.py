"""TienYi 同构臂（天梭主臂，xtele）遥操作模块。

从 HIL-RL/rl_envs/{base_env,tienyi_env}.py 的 init_xtele / sync_xtele / get_xtele
以及 wrappers.HumanIntervention 抽取，包含：

  - PinKineFK:          正运动学，主/从臂 7 维关节 -> TCP pose（xyz+quat xyzw）
  - TienYiTeleop:       同构臂连接、位置同步、数据读取、手柄按键
  - teleop_to_env_action: 同构臂数据 -> env 动作布局（joint / pose 绝对 / pose 增量）
  - TeleopIntervention: gym.Wrapper，按右手柄 A 键切换人工接管（对应原 HumanIntervention）

依赖 xtele / xrocs（仅机器人站点机器上可用），均为延迟 import，
不启用同构臂时 import 本模块不会触发硬件依赖。

同构臂数据布局（与线上 get_xtele 一致）：
  action (15,): [0:7] 左臂关节 | [7:14] 右臂关节 | [14] 腰
  left_hand / right_hand: 各 1 维夹爪开度
"""
import time
from typing import Any, Dict, Optional, Sequence

import gymnasium as gym
import numpy as np
from scipy.spatial.transform import Rotation

_ARMS = ("left", "right")

# 离线 FK（不经过 robot_station）时按机型加载的 PinKinematics 类，
# 与 HIL-RL/data_convertor_new/tools/master_joint_to_ee.py 一致
_ROBOT_KINEMATICS = {
    "tienyi2.0": (
        "xrocs.entity.robot.TienYi2.tienyi2_pin_kinematics",
        "TienYi2PinKinematics",
    ),
    "tienyi2.5": (
        "xrocs.entity.robot.TienYi2Pro.tienyi2_pro_pin_kinematics",
        "TienYi2ProPinKinematics",
    ),
}


class PinKineFK:
    """JOINT -> TCP pose 正运动学。

    优先使用站点 robot 句柄自带的 pin_kine（与线上 get_xtele 一致）；
    没有站点连接时（如离线数据处理），按 robot_model 从 xrocs 加载
    TienYi2PinKinematics / TienYi2ProPinKinematics。
    """

    def __init__(self, robot_handle: Any = None, robot_model: str = "tienyi2.0"):
        self._kine = getattr(robot_handle, "pin_kine", None) if robot_handle is not None else None
        if self._kine is None:
            import importlib

            module_name, class_name = _ROBOT_KINEMATICS[robot_model]
            cls = getattr(importlib.import_module(module_name), class_name)
            self._kine = cls()

    def joints_to_tcp_pose(self, joints: Sequence[float], arm: str) -> np.ndarray:
        """单臂 7 维关节 -> (7,) TCP pose [x,y,z, qx,qy,qz,qw]。"""
        assert arm in _ARMS, f"invalid arm: {arm}"
        q = np.asarray(joints, dtype=np.float64).reshape(-1)[:7]
        assert q.shape[0] == 7, f"invalid joints shape: {q.shape}, expected (7,)"
        getter = self._kine.get_left_tcp_pose if arm == "left" else self._kine.get_right_tcp_pose
        pose = np.asarray(getter(q).get_xyz_m_xyzw_ndarray(), dtype=np.float64).reshape(-1)
        assert pose.shape[0] == 7, f"invalid FK pose shape: {pose.shape}"
        return pose

    def batch_joints_to_tcp_pose(self, joints: np.ndarray, arm: str) -> np.ndarray:
        """(T, 7) 关节轨迹 -> (T, 7) TCP pose 轨迹（离线批量 FK）。"""
        q = np.asarray(joints, dtype=np.float64)
        assert q.ndim == 2 and q.shape[1] == 7, f"期望关节 shape=(T, 7)，实际 {q.shape}"
        return np.stack([self.joints_to_tcp_pose(q[i], arm) for i in range(q.shape[0])])


class TienYiTeleop:
    """同构臂（主臂）设备封装：连接、同步、读取、手柄按键。

    TeleController 接口（与线上代码一致）：
      - set_sync_pos(robot_pos, [left_hand], [right_hand])  主臂跟随从臂当前关节
      - get_intervention_action(robot_pos, [left_hand], [right_hand])
            -> (action(15,), left_hand, right_hand)
      - get_button_value()["button"]["right"][0]            右手柄 A 键（按下为 True）
      - close()                                             断开连接、释放主臂（对应原 BaseEnv.close）
    """

    def __init__(
        self,
        config,
        fk: Optional[PinKineFK] = None,
        init_joints: Optional[Dict[str, np.ndarray]] = None,
        init_grippers: Optional[Dict[str, Any]] = None,
    ):
        """init_joints / init_grippers：连接时从臂的当前值 {"left", "right"}；缺省为全零。"""
        from xtele.equipment.tiansuo.tele_controller_with_hand import TeleController

        robot_init_pos = [0.0] * 14
        if init_joints is not None:
            robot_init_pos = [
                float(v)
                for name in _ARMS
                for v in np.asarray(init_joints[name], dtype=np.float64).reshape(-1)[: config.joint_dim]
            ]
        hand_init = {name: [0.0] for name in _ARMS}
        if init_grippers is not None:
            hand_init = {name: [float(np.asarray(init_grippers[name]).reshape(-1)[0])] for name in _ARMS}

        self.tele_agent = TeleController(
            config_path=config.teleop_config_path,      # None 使用默认配置文件
            robot_init_pos=robot_init_pos,
            left_hand_init_pos=hand_init["left"],
            right_hand_init_pos=hand_init["right"],
            skip_sync_check=config.teleop_skip_sync_check,
            freq=config.teleop_freq,
        )
        self.joint_dim = config.joint_dim
        self.fk = fk

    # ------------------------------------------------------------------ #
    # 同步：主臂移动到从臂当前关节（接管前必须先同步，避免跳变）              #
    # ------------------------------------------------------------------ #
    def sync(self, arm_joints: Dict[str, np.ndarray], gripper_joints: Dict[str, Any]) -> None:
        robot_pos = [
            np.asarray(arm_joints[name], dtype=np.float64).flatten()[: self.joint_dim]
            for name in _ARMS
        ]
        self.tele_agent.set_sync_pos(
            robot_pos,
            [gripper_joints["left"]],
            [gripper_joints["right"]],
        )

    # ------------------------------------------------------------------ #
    # 读取：主臂关节 + 夹爪 + 腰，并用 FK 转成 TCP pose                      #
    # ------------------------------------------------------------------ #
    def read(self, arm_joints: Dict[str, np.ndarray], gripper_joints: Dict[str, Any]) -> Dict[str, Any]:
        """读取同构臂当前状态。

        arm_joints / gripper_joints 为从臂当前值（TeleController 需要它做安全校验）。
        返回:
          joints: {"left": [j0..j6, gripper], "right": [...]}   每臂 8 维
          pose:   {"left": (7,) xyz+quat, "right": (7,)}        FK 结果（需 self.fk）
          waist:  float
        """
        robot_pos = [
            np.asarray(arm_joints[name], dtype=np.float64).flatten()[: self.joint_dim]
            for name in _ARMS
        ]
        action, left_hand, right_hand = self.tele_agent.get_intervention_action(
            robot_pos, [gripper_joints["left"]], [gripper_joints["right"]]
        )
        action = np.asarray(action, dtype=np.float64).flatten()
        assert action.shape[0] == 15, f"expect 15-dim, got {action.shape}"
        # 布局: [0:7] 左臂 | [7:14] 右臂 | [14] 腰

        joints = {
            "left": list(action[0:7]) + list(np.atleast_1d(left_hand)),
            "right": list(action[7:14]) + list(np.atleast_1d(right_hand)),
        }
        pose = {}
        if self.fk is not None:
            pose = {
                "left": self.fk.joints_to_tcp_pose(action[0:7], "left"),
                "right": self.fk.joints_to_tcp_pose(action[7:14], "right"),
            }
        return {"joints": joints, "pose": pose, "waist": float(action[14])}

    def get_button(self) -> Dict[str, Any]:
        """手柄按键状态 dict（原 get_button_value()["button"]）。

        已知键位（与线上代码一致，git 全历史仅使用过这一个键）：
          - "right": 右手柄 A 键，[0] 为按下（commit 1ad572a "use A in right hand
            to control intervention"；原 HumanIntervention 用它切接管，
            base_env.reset 里"踩右踏板(pause)继续"也是同一个信号，注释中的
            "踏板"是沿袭旧硬件的文字，实际信号来自右手 A 键）
        其余键名以真机 get_button_raw() 实际返回为准。
        """
        return self.tele_agent.get_button_value()["button"]

    def get_button_raw(self) -> Dict[str, Any]:
        """原始按键消息：完整的 get_button_value() 返回（含 "button" 及其他顶层键）。"""
        return self.tele_agent.get_button_value()

    def is_pressed(self, name: str = "right", index: int = 0) -> bool:
        """某个按键当前是否按下；默认右手柄 A 键 is_pressed("right")。"""
        return bool(self.get_button()[name][index])

    def close(self) -> None:
        """释放同构臂：TeleController.close() 断开连接、释放主臂扭矩。幂等。"""
        agent = getattr(self, "tele_agent", None)
        if agent is not None:
            agent.close()
            self.tele_agent = None
            print("[teleop] 同构臂已释放")


# ---------------------------------------------------------------------- #
# 同构臂数据 -> env 动作                                                   #
# ---------------------------------------------------------------------- #
def teleop_to_env_action(
    teleop_data: Dict[str, Any],
    control_mode: str,
    absolute_action: bool,
    action_scale: Sequence[float],
    currpos: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """把 TienYiTeleop.read() 的结果转成 TienYiEnv 当前控制模式下的扁平动作。

      - joint:            16 维，每臂 [j0..j6, gripper]（直接用主臂关节）
      - pose + 绝对:      16 维，每臂 [x,y,z,qx,qy,qz,qw, gripper]（主臂 FK pose）
      - pose + 增量:      14 维，每臂 [dx,dy,dz,dr,dp,dyaw, gripper]，
                          增量 = 从臂当前 pose -> 主臂目标 pose 的相对变换，
                          除以 action_scale 归一化并裁剪到 [-1,1]（对应原 HumanIntervention）
    """
    joints, pose = teleop_data["joints"], teleop_data["pose"]

    if control_mode == "joint":
        per_arm = [np.asarray(joints[name], dtype=np.float64).reshape(-1)[:8] for name in _ARMS]
        return np.concatenate(per_arm)

    assert pose, "pose 模式需要 FK 结果：请给 TienYiTeleop 传入 fk=PinKineFK(...)"

    if absolute_action:
        per_arm = [
            np.hstack([np.asarray(pose[name], dtype=np.float64).reshape(-1)[:7], joints[name][-1]])
            for name in _ARMS
        ]
        return np.concatenate(per_arm)

    # pose + 增量：T_diff = inv(T_curr) @ T_target
    assert currpos is not None, "pose 增量模式需要从臂当前 pose（env.currpos）"
    epsilon = 1e-6
    per_arm = []
    for name in _ARMS:
        curr_mat = np.eye(4)
        curr_mat[:3, :3] = Rotation.from_quat(currpos[name][3:7]).as_matrix()
        curr_mat[:3, 3] = currpos[name][0:3]

        tar_mat = np.eye(4)
        tar_mat[:3, :3] = Rotation.from_quat(pose[name][3:7]).as_matrix()
        tar_mat[:3, 3] = pose[name][0:3]

        diff = np.linalg.inv(curr_mat) @ tar_mat
        tmp = np.zeros(7, dtype=np.float64)
        tmp[:3] = diff[:3, 3] / action_scale[0]
        tmp[3:6] = Rotation.from_matrix(diff[:3, :3]).as_euler("xyz") / action_scale[1]
        tmp[6] = joints[name][-1] / action_scale[2]
        tmp = np.clip(
            tmp,
            [-1.0 + epsilon] * 6 + [0.0],
            [1.0 - epsilon] * 6 + [1.0],
        )
        per_arm.append(tmp)
    return np.concatenate(per_arm)


class TeleopIntervention(gym.Wrapper):
    """同构臂人工接管 wrapper（对应原 wrappers.HumanIntervention）。

    按键（默认右手柄 A 键，即 button["right"][0]，同原代码）切换接管状态：
      - 接管中：忽略 policy 动作，用同构臂动作控制机器人，
                info["is_intervention"]=True，info["intervene_action"] 为实际执行的动作，
                info["xtele_joints"] 为主臂原始关节（供数据录制）
      - 未接管：执行 policy 动作，并在 step 后把主臂同步到从臂当前位置

    用法:
        env = TienYiEnv(TienYiConfig(ego_mode=True, ...))
        env = TeleopIntervention(env)                     # 右手 A 键切接管（同原代码）
        # env = TeleopIntervention(env, toggle_button="...")  # 换其他按键
        obs, info = env.reset()
        obs, r, term, trunc, info = env.step(policy_action)
    """

    def __init__(self, env: gym.Env, toggle_button: str = "right", debounce: float = 2.0):
        super().__init__(env)
        self.toggle_button = toggle_button  # get_button() 里的键名，"right" = 右手柄 A 键
        self.debounce = debounce
        self._intervened = False
        self._last_toggle = 0.0
        if self.unwrapped.teleop is None:
            self.unwrapped.init_teleop()

    @property
    def intervened(self) -> bool:
        """当前是否处于人工接管状态。"""
        return self._intervened

    def reset(self, **kwargs):
        self._intervened = False
        obs, info = self.env.reset(**kwargs)
        self.unwrapped.sync_teleop()
        info["is_intervention"] = False
        return obs, info

    def _poll_intervention(self) -> bool:
        # 按键是边沿触发开关，防抖间隔内直接沿用当前状态
        if time.time() - self._last_toggle < self.debounce:
            return self._intervened
        if self.unwrapped.teleop.is_pressed(self.toggle_button):
            self._intervened = not self._intervened
            self._last_toggle = time.time()
            print(f"[teleop] 人工接管: {'ON' if self._intervened else 'OFF'}")
        return self._intervened

    def step(self, action: np.ndarray):
        env = self.unwrapped
        replaced = self._poll_intervention()

        xtele_joints = None
        if replaced:
            data = env.get_teleop_action()
            xtele_joints = data["joints"]
            action = teleop_to_env_action(
                data,
                control_mode=env.config.control_mode,
                absolute_action=env.config.absolute_action,
                action_scale=env.config.action_scale,
                currpos=env.currpos,
            )

        obs, rew, terminated, truncated, info = self.env.step(action)
        info["is_intervention"] = replaced
        if replaced:
            info["intervene_action"] = action
            info["xtele_joints"] = xtele_joints
        else:
            env.sync_teleop()
        return obs, rew, terminated, truncated, info
