"""Gazebo instead of the pygame simulation: world + ROS bridge + adapter node.

    ros2 launch robot_gazebo gz_sim_launch.py                      # world:=box
    ros2 launch robot_gazebo gz_sim_launch.py world:=warehouse
    ros2 launch robot_gazebo gz_sim_launch.py world:=passage delay_s:=0.3 dead_zone_rpm:=35.0

Worlds: empty, box, u, passage, warehouse (see make_worlds.py). Then start the rest of the stack as
with `ros2 run simulation simulation` (localization, global_planner, rl_controller, console).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, TextSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare('robot_gazebo')
    world = PathJoinSubstitution([pkg, 'worlds', [LaunchConfiguration('world'), TextSubstitution(text='.sdf')]])
    gz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare('ros_gz_sim'), 'launch',
                                                            'gz_sim.launch.py'])),
        launch_arguments={'gz_args': ['-r ', world]}.items())       # -r: start running
    bridge = Node(package='ros_gz_bridge', executable='parameter_bridge', name='gz_bridge', output='screen',
                  parameters=[{'config_file': PathJoinSubstitution([pkg, 'config', 'bridge.yaml'])}])
    adapter = Node(package='robot_gazebo', executable='gz_adapter', name='gz_adapter', output='screen',
                   emulate_tty=True,
                   parameters=[{'delay_s': LaunchConfiguration('delay_s'),
                                'dead_zone_rpm': LaunchConfiguration('dead_zone_rpm'),
                                'publish_gt': LaunchConfiguration('publish_gt')}])
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='box', description='empty, box, u, passage, warehouse'),
        DeclareLaunchArgument('delay_s', default_value='0.0', description='extra command delay (s)'),
        DeclareLaunchArgument('dead_zone_rpm', default_value='0.0', description='wheel dead zone (rpm)'),
        DeclareLaunchArgument('publish_gt', default_value='false', description='true pose on /robot/pos'),
        gz, bridge, adapter,
    ])
