"""ROS 2 node: local navigation with the trained RL policy (replaces the DWA of `automatic`).

Run INSTEAD of the `automatic` node (both listen to the same console topics and both
publish /robot/command): use `ros2 launch robot robot_rl_launch.py`, or stop `automatic`.

Subscribes
  /robot/lidar           msgs/Lidar         full scan (angles, distances) -> 24 sectors
  /robot/pos             geometry_msgs/Pose2D   pose estimated by the localization node
  /robot/encoders        msgs/RPMs          measured wheel speeds -> body velocity (policy input)
  /robot/automatic_goal  geometry_msgs/Point    goal, sent by the console command `automatic x y`
  /robot/enable_auto     std_msgs/Bool      start / stop (console `automatic` / `manual`)
  /robot/nav_path        nav_msgs/Path      optional: path of the global planner (A*); if recent,
                                            the policy aims at a point `lookahead` m ahead on it
Publishes
  /robot/command         msgs/RPMs          wheel speed targets for the `control` node

Every 0.1 s (same period as in training):
  1. scan -> 24 sectors (rl_policy.scan_to_sectors, with the LiDAR calibration parameters),
  2. goal and velocity expressed in the robot frame -> observation (rl_policy.build_obs),
  3. policy -> two commands, read according to the policy file (key `action_mode`):
       "vxvy" (policies of 2026): forward and lateral speed in [-0.4, 0.4] m/s, the rotation
              comes from the heading hold (keeps the orientation the robot had at start);
       "vxwz" (January 2027):     forward speed in [-0.4, 0.4] m/s and rotation in [-1, 1] rad/s,
              no heading hold (the policy steers by itself),
  4. safety filter: speed towards obstacles closer than ~0.65 m is limited, zero at ~0.22 m;
     with the arc filter (key `arc_safety` of the policy file) the directions the robot is
     turning towards are checked too, and with min_rpm the translation is stopped instead of
     creeping at the minimum wheel speed (the same rules as in training, rl_nav_real.make_safety),
  5. mecanum inverse kinematics -> 4 wheel RPM targets, optional min_rpm (motor dead zone).
min_rpm = -1 (default) takes the value stored in the policy file (40 for the (vx, wz) policies, 0 = off
for older policies).
The robot stops if the goal is reached, if the LiDAR or the pose is older than `stale_s`,
or if auto mode is switched off.

A CSV log of every control step is written in `log_dir` (one file per run) so real tests
can be analysed afterwards (pose, goal, closest obstacle, raw and filtered commands).
"""
import csv
import math
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose2D
from msgs.msg import Lidar, RPMs
from nav_msgs.msg import Path
from std_msgs.msg import Bool

from robot import rl_policy
from robot.robot_config import LX, LY, WHEEL_RADIUS
from robot.steady_node import SteadyNode


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _default_policy_path(name="policy_vxwz3.npz"):
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory("robot"), "rl", name)
    except Exception:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "rl", name)


def policy_settings(path):
    """Settings stored in the policy file by rl_nav_real.save_policy (defaults = 2026 policies)."""
    with np.load(path) as z:
        mode = str(z["action_mode"]) if "action_mode" in z.files else "vxvy"
        min_rpm = float(z["min_rpm"]) if "min_rpm" in z.files else 0.0
        arc = bool(z["arc_safety"]) if "arc_safety" in z.files else False
    return mode, min_rpm, arc


def lookahead_point(path_xy, x, y, lookahead):
    """Point of the path at least `lookahead` m from the robot, after the closest point."""
    d = np.hypot(path_xy[:, 0] - x, path_xy[:, 1] - y)
    m = int(np.argmin(d))
    far = np.flatnonzero(d[m:] >= lookahead)
    return path_xy[m + far[0]] if far.size else path_xy[-1]


class RLController(SteadyNode):

    def __init__(self):
        super().__init__("rl_controller")
        p = self.declare_parameter
        self.policy_path = p("policy_path", _default_policy_path()).value
        self.rate_hz = float(p("rate_hz", 10.0).value)
        self.lidar_offset = math.radians(float(p("lidar_angle_offset_deg", 0.0).value))
        self.lidar_sign = float(p("lidar_angle_sign", 1.0).value)
        self.robot_radius = float(p("robot_radius", 0.17).value)
        self.use_safety = bool(p("safety", True).value)
        self.speed_scale = float(p("speed_scale", 1.0).value)       # < 1 for the first real tests
        self.goal_tol = float(p("goal_tolerance", 0.15).value)
        self.lookahead = float(p("lookahead", 0.8).value)
        self.path_timeout = float(p("path_timeout_s", 3.0).value)
        self.heading_hold = bool(p("heading_hold", True).value)
        self.k_heading = float(p("heading_gain", 1.0).value)
        self.max_wz = float(p("max_wz", 0.5).value)
        self.max_rpm = float(p("max_rpm", 130.0).value)
        self.min_rpm = float(p("min_rpm", -1.0).value)             # motor dead zone; -1 = from the policy file
        self.stale_s = float(p("stale_s", 0.5).value)
        self.log_dir = os.path.expanduser(str(p("log_dir", "~/rl_logs").value))

        self.policy = rl_policy.Policy(self.policy_path)
        self.mode, file_min_rpm, self.arc_safety = policy_settings(self.policy_path)
        if self.min_rpm < 0:
            self.min_rpm = file_min_rpm
        if self.mode == "vxwz":
            self.heading_hold = False                                # the policy itself controls the rotation
        self.get_logger().info(f"RL policy loaded: {self.policy_path}  (actions {self.mode}, min_rpm "
                               f"{self.min_rpm:.0f}, arc safety filter {self.arc_safety})")

        self.create_subscription(Lidar, "/robot/lidar", self.lidar_cb, 1)
        self.create_subscription(Pose2D, "/robot/pos", self.pos_cb, 10)
        self.create_subscription(RPMs, "/robot/encoders", self.enc_cb, 10)
        self.create_subscription(Point, "/robot/automatic_goal", self.goal_cb, 10)
        self.create_subscription(Bool, "/robot/enable_auto", self.enable_cb, 10)
        self.create_subscription(Path, "/robot/nav_path", self.path_cb, 10)
        self.pub_cmd = self.create_publisher(RPMs, "/robot/command", 10)

        self.sectors = None; self.t_lidar = 0.0
        self.pose = None; self.t_pose = 0.0
        self.vel = np.zeros(3)                                       # measured (vx, vy, wz)
        self.goal = None; self.path = None; self.t_path = 0.0
        self.active = False; self.theta_ref = None
        self._csv = None; self._writer = None; self._t0 = 0.0
        self.create_timer(1.0 / self.rate_hz, self.loop)
        self.get_logger().info("rl_controller ready (do not run the `automatic` node at the same time)")

    # ------------------------------------------------------------------ callbacks

    def lidar_cb(self, msg: Lidar):
        self.sectors = rl_policy.scan_to_sectors(msg.angles, msg.distances, self.lidar_offset, self.lidar_sign)
        self.t_lidar = time.monotonic()

    def pos_cb(self, msg: Pose2D):
        self.pose = (msg.x, msg.y, msg.theta)
        self.t_pose = time.monotonic()

    def enc_cb(self, msg: RPMs):
        # forward kinematics, same as the localization node
        k = 2.0 * math.pi / 60.0
        fl, fr, br, bl = (msg.front_left_rpm * k, msg.front_right_rpm * k,
                          msg.back_right_rpm * k, msg.back_left_rpm * k)
        r = WHEEL_RADIUS / 4.0
        self.vel = np.array([r * (fl + fr + bl + br), r * (-fl + fr + bl - br),
                             r / (LX + LY) * (-fl + fr + br - bl)])

    def goal_cb(self, msg: Point):
        self.goal = (msg.x, msg.y)
        self.path = None
        self.get_logger().info(f"new goal ({msg.x:.2f}, {msg.y:.2f})")

    def path_cb(self, msg: Path):
        if msg.poses:
            self.path = np.array([(q.pose.position.x, q.pose.position.y) for q in msg.poses])
            self.t_path = time.monotonic()

    def enable_cb(self, msg: Bool):
        if msg.data and not self.active:
            self.active = True
            self.theta_ref = self.pose[2] if self.pose is not None else None
            self._open_log()
            self.get_logger().info("RL auto mode ON")
        elif not msg.data and self.active:
            self.active = False
            self.stop()
            self._close_log()
            self.get_logger().info("RL auto mode OFF")

    # ------------------------------------------------------------------ control loop

    def loop(self):
        if not self.active:
            return
        now = time.monotonic()
        if self.goal is None:
            return
        if self.sectors is None or self.pose is None or now - self.t_lidar > self.stale_s \
                or now - self.t_pose > self.stale_s:
            self.get_logger().warn("LiDAR or pose missing/stale: stopping", throttle_duration_sec=1.0)
            self.stop()
            return
        x, y, th = self.pose
        if self.theta_ref is None:
            self.theta_ref = th
        gx, gy = self.goal
        # a fresh A* path that ends at the goal: the policy follows it and aims at its last point,
        # which is snapped to the planner grid (up to a few cm from the goal)
        path_ok = (self.path is not None and now - self.t_path < self.path_timeout
                   and math.hypot(self.path[-1, 0] - gx, self.path[-1, 1] - gy) < 0.2)
        # goal reached near the goal OR near the last path point, so that the stop test uses the
        # same point the policy is driving to
        d_goal = math.hypot(gx - x, gy - y)
        if path_ok:
            d_goal = min(d_goal, math.hypot(self.path[-1, 0] - x, self.path[-1, 1] - y))
        if d_goal < self.goal_tol:
            self.get_logger().info("goal reached")
            self.stop()
            self.active = False
            self._close_log()
            return
        tx, ty = gx, gy
        if path_ok:
            tx, ty = lookahead_point(self.path, x, y, self.lookahead)

        goal_rob = np.array(rl_policy.rotate_to_robot(tx - x, ty - y, th))
        if self.mode == "vxwz":   # velocity input (vx, wz) with wz scaled like a speed, as in training
            vel_obs = np.array([self.vel[0], self.vel[2] * rl_policy.VMAX / rl_policy.WMAX])
        else:
            vel_obs = self.vel[:2]
        obs = rl_policy.build_obs(self.sectors, goal_rob, vel_obs)
        a = self.policy(obs)
        if self.mode == "vxwz":
            v_raw = np.array([a[0] * rl_policy.VMAX, 0.0])
            wz_raw = float(a[1] * rl_policy.WMAX)
        else:
            v_raw = a * rl_policy.VMAX
            wz_raw = 0.0
        v = v_raw * self.speed_scale
        wz = wz_raw * self.speed_scale
        if self.heading_hold:
            wz = float(np.clip(-self.k_heading * _wrap(th - self.theta_ref), -self.max_wz, self.max_wz))
        changed = False
        if self.use_safety:
            if self.arc_safety:
                v_f, changed = rl_policy.safety_filter_arc(v, wz, self.sectors, robot_radius=self.robot_radius)
                if self.min_rpm > 0 and changed:
                    # same rule as in training: below the speed that min_rpm would impose, stop the
                    # translation instead of creeping towards the obstacle at the minimum speed
                    v_min = self.min_rpm * 2.0 * math.pi * WHEEL_RADIUS / 60.0
                    if np.linalg.norm(v_f) < v_min:
                        v_f = np.zeros(2)
                v = v_f
            else:
                v, changed = rl_policy.safety_filter(v, self.sectors, robot_radius=self.robot_radius)
        self.publish(v[0], v[1], wz)
        if self._writer is not None:
            self._writer.writerow([f"{now - self._t0:.3f}", f"{x:.3f}", f"{y:.3f}", f"{th:.3f}", f"{tx:.3f}",
                                   f"{ty:.3f}", f"{float(self.sectors.min()):.3f}", int(np.argmin(self.sectors)),
                                   f"{v_raw[0]:.3f}", f"{v_raw[1]:.3f}", f"{v[0]:.3f}", f"{v[1]:.3f}",
                                   f"{wz:.3f}", int(changed), f"{wz_raw:.3f}", self.mode])

    # ------------------------------------------------------------------ output

    def publish(self, vx, vy, wz):
        rpm = rl_policy.mecanum_ik(vx, vy, wz, WHEEL_RADIUS, LX, LY, max_rpm=self.max_rpm)
        if self.min_rpm > 0:
            rpm = np.where(np.abs(rpm) < 1.0, 0.0, np.sign(rpm) * np.maximum(np.abs(rpm), self.min_rpm))
        cmd = RPMs()
        cmd.front_left_rpm, cmd.front_right_rpm, cmd.back_right_rpm, cmd.back_left_rpm = (float(r) for r in rpm)
        self.pub_cmd.publish(cmd)

    def stop(self):
        self.pub_cmd.publish(RPMs())

    def _open_log(self):
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            path = os.path.join(self.log_dir, time.strftime("rl_%Y%m%d_%H%M%S.csv"))
            self._csv = open(path, "w", newline="")
            self._writer = csv.writer(self._csv)
            self._writer.writerow(["t", "x", "y", "theta", "target_x", "target_y", "min_obstacle_m", "min_sector",
                                   "vx_policy", "vy_policy", "vx_sent", "vy_sent", "wz_sent", "safety_active",
                                   "wz_policy", "action_mode"])
            self._t0 = time.monotonic()
            self.get_logger().info(f"logging to {path}")
        except OSError as e:
            self.get_logger().warn(f"cannot write log: {e}")
            self._csv = self._writer = None

    def _close_log(self):
        if self._csv is not None:
            self._csv.close()
        self._csv = self._writer = None


def main():
    rclpy.init()
    node = RLController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node._close_log()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
