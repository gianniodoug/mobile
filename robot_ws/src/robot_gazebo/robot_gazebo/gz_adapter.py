"""Adapter between Gazebo and the robot stack.

Gazebo moves the robot body with the VelocityControl system (body velocities vx, vy, wz) and gives
a LiDAR scan and the odometry. This node turns them into the same topics as the real robot and
as the pygame simulation (simulation/simulation.py), so localization, global_planner, rl_controller
and the console run unchanged:

    /robot/command  (msgs/RPMs, from the controllers)  -> mecanum forward kinematics -> /gz/cmd_vel
    /gz/odom        (nav_msgs/Odometry, measured body velocity) -> inverse kinematics -> /robot/encoders
    /gz/scan        (sensor_msgs/LaserScan)              -> /robot/lidar, /robot/lidar_obstacles
    optional: /gz/odom pose -> /robot/pos (ground truth, like PUBLISH_GT_POSE in simulation.py)

As in simulation.py the wheel speeds follow the command with a first-order lag (tau = 0.1 s), and
the encoders come from the measured motion, so they read ~0 when the robot is pushed against a wall.
The LiDAR angles are in the robot frame, 0 = front, counter-clockwise, in [0, 2 pi), and only the
finite ranges are kept (as robot/lidar.py does with the real RPLidar).

Optional realism (all off by default): command delay, dead zone of the wheels.
"""
import math
from collections import deque

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose2D, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

from msgs.msg import Lidar, RPMs
from robot.robot_config import WHEEL_RADIUS, LX, LY

RPM_TO_RADS = 2.0 * math.pi / 60.0


def forward_kinematics(fl, fr, br, bl):
    """Wheel rpm -> body velocities (vx, vy, wz), same formulas as simulation.py."""
    w = [v * RPM_TO_RADS for v in (fl, fr, br, bl)]
    fl, fr, br, bl = w
    vx = WHEEL_RADIUS / 4.0 * (fl + fr + bl + br)
    vy = WHEEL_RADIUS / 4.0 * (-fl + fr + bl - br)
    wz = WHEEL_RADIUS / (4.0 * (LX + LY)) * (-fl + fr - bl + br)
    return vx, vy, wz


def inverse_kinematics(vx, vy, wz):
    """Body velocities -> wheel rpm (fl, fr, br, bl)."""
    k, r = LX + LY, WHEEL_RADIUS
    fl = (vx - vy - k * wz) / r
    fr = (vx + vy + k * wz) / r
    bl = (vx + vy - k * wz) / r
    br = (vx - vy + k * wz) / r
    return tuple(v / RPM_TO_RADS for v in (fl, fr, br, bl))


class GzAdapter(Node):
    def __init__(self):
        super().__init__("gz_adapter")
        self.declare_parameter("rate_hz", 50.0)           # command update rate towards Gazebo
        self.declare_parameter("encoder_rate_hz", 10.0)   # /robot/encoders rate (10 Hz like the robot)
        self.declare_parameter("tau", 0.1)                # wheel lag (s), 0 = none
        self.declare_parameter("delay_s", 0.0)            # extra command delay (s)
        self.declare_parameter("dead_zone_rpm", 0.0)      # wheels below this rpm do not turn
        self.declare_parameter("obstacle_range", 2.0)     # /robot/lidar_obstacles: points closer than this
        self.declare_parameter("publish_gt", False)       # publish the true pose on /robot/pos
        p = lambda n: self.get_parameter(n).value
        self.dt = 1.0 / float(p("rate_hz"))
        self.tau, self.delay = float(p("tau")), float(p("delay_s"))
        self.dead_zone, self.obs_range = float(p("dead_zone_rpm")), float(p("obstacle_range"))
        self.publish_gt = bool(p("publish_gt"))

        self.target = [0.0] * 4            # commanded rpm, fl fr br bl
        self.wheels = [0.0] * 4            # wheel rpm after the lag
        self.queue = deque()               # (time, rpm) for the optional delay
        self.meas = (0.0, 0.0, 0.0)        # measured body velocity from Gazebo

        self.pub_cmd = self.create_publisher(Twist, "/gz/cmd_vel", 10)
        self.pub_enc = self.create_publisher(RPMs, "/robot/encoders", 1)
        self.pub_lidar = self.create_publisher(Lidar, "/robot/lidar", 10)
        self.pub_obs = self.create_publisher(Lidar, "/robot/lidar_obstacles", 10)
        self.pub_pos = self.create_publisher(Pose2D, "/robot/pos", 10) if self.publish_gt else None
        self.create_subscription(RPMs, "/robot/command", self.cmd_cb, 10)
        self.create_subscription(Odometry, "/gz/odom", self.odom_cb, 10)
        self.create_subscription(LaserScan, "/gz/scan", self.scan_cb, 10)
        self.create_timer(self.dt, self.step)
        self.create_timer(1.0 / float(p("encoder_rate_hz")), self.publish_encoders)
        self.get_logger().info(
            f"gz_adapter ready (tau {self.tau} s, delay {self.delay} s, dead zone {self.dead_zone} rpm, "
            f"ground truth pose {self.publish_gt})")

    def cmd_cb(self, msg):
        rpm = [msg.front_left_rpm, msg.front_right_rpm, msg.back_right_rpm, msg.back_left_rpm]
        self.queue.append((self.get_clock().now().nanoseconds * 1e-9, rpm))

    def step(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        while self.queue and now - self.queue[0][0] >= self.delay:
            self.target = self.queue.popleft()[1]
        a = 1.0 if self.tau <= 0 else min(1.0, self.dt / self.tau)
        self.wheels = [w + a * (t - w) for w, t in zip(self.wheels, self.target)]
        eff = [0.0 if abs(w) < self.dead_zone else w for w in self.wheels]
        vx, vy, wz = forward_kinematics(*eff)
        tw = Twist()
        tw.linear.x, tw.linear.y, tw.angular.z = vx, vy, wz
        self.pub_cmd.publish(tw)

    def odom_cb(self, msg):
        t = msg.twist.twist
        self.meas = (t.linear.x, t.linear.y, t.angular.z)
        if self.pub_pos is not None:
            q = msg.pose.pose.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            self.pub_pos.publish(Pose2D(x=msg.pose.pose.position.x, y=msg.pose.pose.position.y, theta=yaw))

    def publish_encoders(self):
        fl, fr, br, bl = inverse_kinematics(*self.meas)
        self.pub_enc.publish(RPMs(front_left_rpm=float(fl), front_right_rpm=float(fr),
                                  back_right_rpm=float(br), back_left_rpm=float(bl)))

    def scan_cb(self, scan):
        all_msg, obs_msg = Lidar(), Lidar()
        a = scan.angle_min
        for r in scan.ranges:
            if math.isfinite(r) and scan.range_min <= r <= scan.range_max:
                ang = float(a % (2.0 * math.pi))
                all_msg.angles.append(ang)
                all_msg.distances.append(float(r))
                if r <= self.obs_range:
                    obs_msg.angles.append(ang)
                    obs_msg.distances.append(float(r))
            a += scan.angle_increment
        self.pub_lidar.publish(all_msg)
        self.pub_obs.publish(obs_msg)


def main():
    rclpy.init()
    node = GzAdapter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub_cmd.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
