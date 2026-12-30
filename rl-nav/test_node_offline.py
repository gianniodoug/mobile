"""Closed-loop test of the ROS node rl_controller.py WITHOUT ROS.

ROS packages (rclpy, msgs, geometry_msgs...) are replaced by small stand-ins, then the
real node code is driven by the realistic simulator exactly as the robot would drive it:

    simulator -> /robot/lidar (360 beams, 1 per degree, like the ROS simulation),
                 /robot/pos (with noise), /robot/encoders (wheel RPM)
    node.loop() -> /robot/command (wheel RPM) -> forward kinematics -> simulator

It checks the whole chain: LiDAR angles, frames, observation, policy, safety filter,
heading hold and mecanum kinematics. Usage (from rl-nav):

    python test_node_offline.py --policy policy_real.npz --episodes 50
    python test_node_offline.py --policy policy_vxwz.npz --episodes 50 --v2   # (vx, wz) policy, real wheels
"""
import argparse
import math
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..", "robot_ws", "src", "robot")


# ------------------------------------------------------------------ ROS stand-ins

class _Msg:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _install_fake_ros():
    def mod(name, **attrs):
        m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m

    class RPMs(_Msg):
        def __init__(self):
            super().__init__(front_left_rpm=0.0, front_right_rpm=0.0, back_right_rpm=0.0, back_left_rpm=0.0)

    class Lidar(_Msg):
        def __init__(self):
            super().__init__(angles=[], distances=[])

    class Param:
        def __init__(self, v):
            self.value = v

    class Logger:
        def __init__(self):
            self.lines = []

        def info(self, s, **kw):
            self.lines.append(("info", s))

        def warn(self, s, **kw):
            self.lines.append(("warn", s))

    class Pub:
        def __init__(self):
            self.last = None

        def publish(self, m):
            self.last = m

    class FakeNode:
        def __init__(self, name):
            self.subs, self.pubs, self._logger = {}, {}, Logger()
            self.params = getattr(self, "params", {})

        def declare_parameter(self, name, default):
            return Param(self.params.get(name, default))

        def create_subscription(self, typ, topic, cb, qos):
            self.subs[topic] = cb

        def create_publisher(self, typ, topic, qos):
            self.pubs[topic] = Pub(); return self.pubs[topic]

        def create_timer(self, period, cb):
            pass

        def get_logger(self):
            return self._logger

        def destroy_node(self):
            pass

    mod("rclpy", init=lambda: None, spin=lambda n: None, ok=lambda: False, shutdown=lambda: None)
    mod("msgs"); mod("msgs.msg", Lidar=Lidar, RPMs=RPMs)
    mod("geometry_msgs"); mod("geometry_msgs.msg", Point=_Msg, Pose2D=_Msg)
    mod("nav_msgs"); mod("nav_msgs.msg", Path=_Msg)
    mod("std_msgs"); mod("std_msgs.msg", Bool=_Msg)
    mod("robot.steady_node", SteadyNode=FakeNode)
    sys.path.insert(0, PKG)
    import robot  # noqa: F401  real package (rl_policy, robot_config, rl_controller)
    return RPMs, Lidar


RPMs, Lidar = _install_fake_ros()
from robot import rl_controller, rl_policy  # noqa: E402
from robot.robot_config import LX, LY, WHEEL_RADIUS  # noqa: E402

sys.path.insert(0, HERE)
from sim_real import RealNavEnv  # noqa: E402


def forward_kinematics(cmd):
    k = 2 * math.pi / 60
    fl, fr, br, bl = cmd.front_left_rpm * k, cmd.front_right_rpm * k, cmd.back_right_rpm * k, cmd.back_left_rpm * k
    r = WHEEL_RADIUS / 4
    return (r * (fl + fr + bl + br), r * (-fl + fr + bl - br), WHEEL_RADIUS / (4 * (LX + LY)) * (-fl + fr - bl + br))


def run_episode(policy_path, seed, difficulty=1.0, safety=True, lidar_flip=False, compensate=True, v2=False):
    # v2: wheel model of the real robot (dead zone etc.); min_rpm is applied by the node itself
    env = RealNavEnv(1, seed=seed, realistic=True, max_steps=300, v2=v2)
    env.reset(np.array([0]), difficulty)
    env.ray_ang = np.radians(np.arange(360.0))             # 1 beam per degree, like the ROS simulation
    node = rl_controller.RLController.__new__(rl_controller.RLController)
    rl_controller.SteadyNode.__init__(node, "rl_controller")
    node.params = {"policy_path": policy_path, "safety": safety, "speed_scale": 1.0, "log_dir": "/tmp/rl_logs_test",
                   "lidar_angle_sign": -1.0 if (lidar_flip and compensate) else 1.0}
    rl_controller.RLController.__init__(node)
    node._open_log = lambda: None
    # the timestamps of the node use time.monotonic(): freeze "now" so nothing is stale
    node.subs["/robot/automatic_goal"](_Msg(x=float(env.goal[0, 0]), y=float(env.goal[0, 1]), z=0.0))
    result = "timeout"
    for step in range(env.max_steps):
        r = env.true_ranges()[0]
        r = r + np.random.default_rng(seed * 1000 + step).normal(0, 1, r.shape) * (0.01 + 0.01 * np.minimum(r, 10))
        r = np.where(np.isfinite(r), np.minimum(r, 6.0), 6.0)
        scan = Lidar()
        ang = np.radians(np.arange(360.0))
        scan.angles = list(-ang if lidar_flip else ang)
        scan.distances = list(r)
        node.subs["/robot/lidar"](scan)
        node.subs["/robot/pos"](_Msg(x=float(env.pos[0, 0] + np.random.normal(0, 0.02)),
                                     y=float(env.pos[0, 1] + np.random.normal(0, 0.02)), theta=float(env.theta[0])))
        enc = RPMs()
        rpm = rl_policy.mecanum_ik(env.v_act[0, 0], env.v_act[0, 1], env.v_act[0, 2] if v2 else 0.0,
                                   WHEEL_RADIUS, LX, LY)
        enc.front_left_rpm, enc.front_right_rpm, enc.back_right_rpm, enc.back_left_rpm = rpm
        node.subs["/robot/encoders"](enc)
        if step == 0:
            node.subs["/robot/enable_auto"](_Msg(data=True))
        node.loop()
        if not node.active:
            result = "REACHED"
            break
        vx, vy, wz = forward_kinematics(node.pubs["/robot/command"].last)
        if v2:          # rotation goes through the wheel model too
            env.apply_velocity(np.array([[vx, vy, wz]]))
        else:           # as before: rotation applied directly
            env.apply_velocity(np.array([[vx, vy]]))
            env.theta += wz * env.dt
        if env.collided()[0]:
            result = "COLLISION"
            break
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=os.path.join(HERE, "policy_real.npz"))
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--no-safety", action="store_true")
    ap.add_argument("--flip-lidar", action="store_true", help="publish mirrored angles (LiDAR turning the other way)")
    ap.add_argument("--no-calibration", action="store_true", help="with --flip-lidar: do NOT set lidar_angle_sign=-1")
    ap.add_argument("--v2", action="store_true", help="simulate the real wheels (dead zone, gains, delays)")
    a = ap.parse_args()
    res = [run_episode(a.policy, s, safety=not a.no_safety, lidar_flip=a.flip_lidar,
                       compensate=not a.no_calibration, v2=a.v2) for s in range(a.episodes)]
    for k in ("REACHED", "COLLISION", "timeout"):
        print(f"{k:9s} {res.count(k):3d}/{len(res)}")
    return res


if __name__ == "__main__":
    main()
