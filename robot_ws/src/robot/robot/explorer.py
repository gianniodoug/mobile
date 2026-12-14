import numpy as np
import math
from robot.steady_node import SteadyNode
import rclpy
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Pose2D, Point, Polygon
from std_msgs.msg import Bool, Empty
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy

map_qos = QoSProfile(depth=1,
                     reliability=QoSReliabilityPolicy.RELIABLE,
                     durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)


class Explorer(SteadyNode):

    def __init__(self):
        super().__init__("explorer")

        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_theta = 0.0

        self.goal_x = None
        self.goal_y = None

        self.grid = None
        self.map_origin_x, self.map_origin_y = 0.0, 0.0
        self.map_res = 0.0
        self.bounds = None

        self.state = "IDLE"
        self.start_pos = None

        self.create_subscription (Pose2D, '/robot/pos', self.pos_callback, 10)
        self.create_subscription(Bool,   '/robot/enable_auto',       self.enable_auto_callback, 10)
        self.create_subscription (OccupancyGrid, '/robot/map', self.map_callback, map_qos)
        self.create_subscription (Polygon, '/robot/explore', self.explore_callback, 10)
        
        self.pub_goal = self.create_publisher (Point, '/robot/automatic_goal', 10)
        self.pub_auto = self.create_publisher (Bool, '/robot/enable_auto', 10)
        self.pub_save_map = self.create_publisher (Empty, '/robot/save_map', 1)

        self.create_timer(1.0, self.explore_loop)




    def pos_callback(self, msg: Pose2D):
        self.robot_x, self.robot_y, self.robot_theta = msg.x, msg.y, msg.theta

    def enable_auto_callback(self, msg: Bool):
        if msg.data == False:
            if self.state != "IDLE":
                self.get_logger().info("exploration mode stopped")
            self.state = "IDLE"
            self.goal_x = None
            self.goal_y = None


    def map_callback(self, msg: OccupancyGrid):
        self.grid = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        self.map_res = msg.info.resolution
        self.map_origin_x = msg.info.origin.position.x
        self.map_origin_y = msg.info.origin.position.y


    def explore_callback(self, msg: Polygon):
        if len(msg.points) == 0:
            self.bounds = None
        else:
            self.bounds = np.array([(p.x, p.y) for p in msg.points])

        self.start_pos = self.robot_x, self.robot_y, self.robot_theta

        self.goal_x, self.goal_y = None, None
        self.state = "SELECT"
        self.get_logger().info(f"Exploration started, bounds: {self.bounds}")

    def explore_loop(self):
        if self.state == "IDLE" or self.state == "DONE":
            return
        
        elif self.state == "SELECT":
            if self.grid is None:
                self.get_logger().info("waiting for the map")
                return
            else:
                self.get_logger().info("selecting a frontier")

        elif self.state == "GOING":
            self.get_logger().info("going")
            
        elif self.state == "RETURN":
            self.get_logger().info("returning")
    
def main():
    rclpy.init()
    node = Explorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()





