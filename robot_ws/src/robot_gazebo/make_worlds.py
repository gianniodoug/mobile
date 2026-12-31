"""Writes the Gazebo worlds in worlds/ (run it again after changing a scenario, then colcon build).

    python3 make_worlds.py

Every world has the 7 x 7 m room of simulation/simulation.py (walls at +-3.5 m) and the robot at
the origin facing +x. The obstacles of the four test scenarios are the segments of
create_map_in_meters() in simulation.py (a segment with radius r becomes a box of length L + 2r and
width 2r). "warehouse" is a small piece of a warehouse: shelf rows 0.4 m deep, aisles 1.2 m wide,
an opening, pallets and pillars.
"""
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
WALL_H = 0.4          # height of walls and shelves (m); the LiDAR is at 0.15 m

# segments (x1, y1, x2, y2, radius), as in simulation.py
ROOM = [(-3.5, 3.5, 3.5, 3.5, 0.03), (3.5, 3.5, 3.5, -3.5, 0.03),
        (3.5, -3.5, -3.5, -3.5, 0.03), (-3.5, -3.5, -3.5, 3.5, 0.03)]
SCENARIOS = {
    "empty": [],
    "box": [(1.0, -0.05, 1.0, 0.05, 0.15)],
    "u": [(1.0, 0.8, 2.0, 0.8, 0.15), (1.0, -0.8, 2.0, -0.8, 0.15), (2.0, 0.8, 2.0, -0.8, 0.15)],
    "passage": [(1.0, 0.5, 1.0, 2.0, 0.05), (1.0, -0.5, 1.0, -2.0, 0.05)],   # 0.9 m free
}
# warehouse: boxes (cx, cy, size_x, size_y, height) and pillars (cx, cy, radius)
WAREHOUSE_BOXES = [
    # shelf rows, 0.4 m deep; main aisle y in (-0.6, 0.6), side aisles 1.2 m wide
    (-1.25, 0.8, 2.5, 0.4, WALL_H), (2.2, 0.8, 1.0, 0.4, WALL_H),   # row A, opening x in (0.0, 1.7)
    (-0.25, -0.8, 4.5, 0.4, WALL_H),                                 # row B, x in (-2.5, 2.0)
    (0.25, 2.4, 5.5, 0.4, WALL_H),                                   # row C, x in (-2.5, 3.0)
    (0.25, -2.4, 4.5, 0.4, WALL_H),                                  # row D, x in (-2.0, 2.5)
    # pallets against the shelves (0.3 m high, so the LiDAR at 0.15 m sees them)
    (1.5, -0.45, 0.6, 0.3, 0.3), (-1.0, 0.45, 0.6, 0.3, 0.3), (-0.5, 2.05, 0.8, 0.3, 0.3),
]
WAREHOUSE_PILLARS = [(0.5, 1.6, 0.1), (2.9, -1.6, 0.1), (-3.0, 0.0, 0.12)]

ROBOT = """
    <model name="robot">
      <pose>0 0 0.01 0 0 0</pose>
      <link name="base">
        <gravity>false</gravity>
        <inertial><mass>3.0</mass>
          <inertia><ixx>0.02</ixx><iyy>0.02</iyy><izz>0.03</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
        </inertial>
        <collision name="body">
          <pose>0 0 0.07 0 0 0</pose>
          <geometry><cylinder><radius>0.15</radius><length>0.12</length></cylinder></geometry>
        </collision>
        <visual name="body">
          <pose>0 0 0.07 0 0 0</pose>
          <geometry><box><size>0.26 0.26 0.12</size></box></geometry>
          <material><ambient>0.2 0.4 0.8 1</ambient><diffuse>0.2 0.4 0.8 1</diffuse></material>
        </visual>
        <visual name="front">
          <pose>0.12 0 0.135 0 0 0</pose>
          <geometry><box><size>0.04 0.08 0.01</size></box></geometry>
          <material><ambient>1 0.3 0 1</ambient><diffuse>1 0.3 0 1</diffuse></material>
        </visual>
        <visual name="lidar_case">
          <pose>0 0 0.15 0 0 0</pose>
          <geometry><cylinder><radius>0.03</radius><length>0.03</length></cylinder></geometry>
          <material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.1 0.1 0.1 1</diffuse></material>
        </visual>
        <sensor name="lidar" type="gpu_lidar">
          <pose>0 0 0.15 0 0 0</pose>
          <topic>scan</topic>
          <update_rate>10</update_rate>
          <always_on>1</always_on>
          <visualize>true</visualize>
          <lidar>
            <scan>
              <!-- like the RPLidar C1: about 500 points per turn (0.72 deg), 10 Hz -->
              <horizontal><samples>500</samples><resolution>1</resolution>
                <min_angle>0</min_angle><max_angle>6.270619</max_angle></horizontal>
              <vertical><samples>1</samples><resolution>1</resolution>
                <min_angle>0</min_angle><max_angle>0</max_angle></vertical>
            </scan>
            <range><min>0.05</min><max>12.0</max><resolution>0.015</resolution></range>
            <noise><type>gaussian</type><mean>0.0</mean><stddev>0.01</stddev></noise>
          </lidar>
        </sensor>
      </link>
      <!-- moves the robot with body velocities (vx, vy, wz) from /model/robot/cmd_vel -->
      <plugin filename="gz-sim-velocity-control-system" name="gz::sim::systems::VelocityControl"/>
      <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
        <odom_frame>odom</odom_frame>
        <robot_base_frame>base</robot_base_frame>
        <odom_publish_frequency>50</odom_publish_frequency>
        <dimensions>2</dimensions>
      </plugin>
    </model>
"""


def box(name, cx, cy, sx, sy, h, yaw=0.0, color="0.6 0.6 0.6 1"):
    return f"""      <link name="{name}">
        <pose>{cx:.4f} {cy:.4f} {h / 2:.4f} 0 0 {yaw:.5f}</pose>
        <collision name="c"><geometry><box><size>{sx:.4f} {sy:.4f} {h:.4f}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>{sx:.4f} {sy:.4f} {h:.4f}</size></box></geometry>
          <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material></visual>
      </link>
"""


def cylinder(name, cx, cy, r, h=1.0, color="0.5 0.5 0.5 1"):
    return f"""      <link name="{name}">
        <pose>{cx:.4f} {cy:.4f} {h / 2:.4f} 0 0 0</pose>
        <collision name="c"><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry></collision>
        <visual name="v"><geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry>
          <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material></visual>
      </link>
"""


def segment_box(name, x1, y1, x2, y2, r, color):
    L = math.hypot(x2 - x1, y2 - y1)
    return box(name, (x1 + x2) / 2, (y1 + y2) / 2, L + 2 * r, 2 * r, WALL_H,
               math.atan2(y2 - y1, x2 - x1), color)


def world(name, segments=(), boxes=(), pillars=()):
    links = "".join(segment_box(f"room{i}", *s, "0.8 0.8 0.8 1") for i, s in enumerate(ROOM))
    links += "".join(segment_box(f"obstacle{i}", *s, "0.8 0.4 0.2 1") for i, s in enumerate(segments))
    links += "".join(box(f"block{i}", *b, color="0.55 0.45 0.3 1") for i, b in enumerate(boxes))
    links += "".join(cylinder(f"pillar{i}", *c) for i, c in enumerate(pillars))
    return f"""<?xml version="1.0" ?>
<!-- generated by make_worlds.py: edit that file, not this one -->
<sdf version="1.9">
  <world name="{name}">
    <physics name="1ms" type="ignored">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <direction>-0.5 0.1 -0.9</direction>
    </light>
    <model name="ground">
      <static>true</static>
      <link name="link">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry></collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry>
          <material><ambient>0.9 0.9 0.9 1</ambient><diffuse>0.9 0.9 0.9 1</diffuse></material></visual>
      </link>
    </model>
    <model name="map">
      <static>true</static>
{links}    </model>
{ROBOT}  </world>
</sdf>
"""


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "worlds"), exist_ok=True)
    for name, segs in SCENARIOS.items():
        with open(os.path.join(HERE, "worlds", f"{name}.sdf"), "w") as f:
            f.write(world(name, segs))
    with open(os.path.join(HERE, "worlds", "warehouse.sdf"), "w") as f:
        f.write(world("warehouse", boxes=WAREHOUSE_BOXES, pillars=WAREHOUSE_PILLARS))
    print("written:", sorted(os.listdir(os.path.join(HERE, "worlds"))))
