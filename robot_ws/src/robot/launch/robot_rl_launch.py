"""Same robot stack as robot_launch.py, but with the RL controller instead of `automatic` (DWA).

    ros2 launch robot robot_rl_launch.py                       # policy_vxwz3.npz (31 Dec 2026)
    ros2 launch robot robot_rl_launch.py policy:=policy_vxwz.npz   # the first (vx, wz) policy
    ros2 launch robot robot_rl_launch.py speed_scale:=0.5 lidar_angle_offset_deg:=180.0
    ros2 launch robot robot_rl_launch.py policy:=policy_real.npz   # the December 2026 policy

Arguments (besides the serial ports):
    speed_scale             0..1 (write it with a dot, e.g. 1.0), multiplies the policy commands. 1.0 for
                            the (vx, wz) policies (trained with the real wheel limits); 0.5 was for the first tests
    safety                  true/false, safety filter on the commands (keep true on the robot)
    lidar_angle_offset_deg  LiDAR calibration: robot angle = sign * scan angle + offset
    lidar_angle_sign        1.0 or -1.0
    min_rpm                 smallest wheel speed sent (rpm); -1.0 (default) = the value stored in the
                            policy file (40 for the (vx, wz) policies), 0.0 = off
    policy                  name of a policy installed with the package (rl/ folder), default policy_vxwz3.npz
    policy_path             full path of a trained policy (.npz); overrides `policy`
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    args = [
        DeclareLaunchArgument('lidar_serial_port', default_value='/dev/ttyUSB0', description='RPLidar C1 serial port'),
        DeclareLaunchArgument('arduino_serial_port', default_value='/dev/ttyACM0', description='Arduino serial port'),
        DeclareLaunchArgument('speed_scale', default_value='1.0', description='policy speed multiplier (0..1)'),
        DeclareLaunchArgument('safety', default_value='true', description='safety filter on/off'),
        DeclareLaunchArgument('lidar_angle_offset_deg', default_value='0.0', description='LiDAR angle offset (deg)'),
        DeclareLaunchArgument('lidar_angle_sign', default_value='1.0', description='LiDAR angle sign (1 or -1)'),
        DeclareLaunchArgument('policy_path', default_value='', description='policy .npz (empty = installed one)'),
        DeclareLaunchArgument('min_rpm', default_value='-1.0',
                              description='minimum wheel rpm sent, -1.0 = from the policy file, 0.0 = off'),
        DeclareLaunchArgument('policy', default_value='policy_vxwz3.npz',
                              description='policy installed in share/robot/rl (ignored if policy_path is given)'),
    ]

    rplidar_driver = Node(
        package='rplidar_ros', executable='rplidar_node', name='rplidar_node', output='screen',
        parameters=[{
            'serial_port': LaunchConfiguration('lidar_serial_port'),
            'serial_baudrate': 460800,
            'scan_mode': 'DenseBoost',
            'frame_id': 'laser',
            'inverted': False,
            'angle_compensate': True,
        }],
    )
    serial_node = Node(package='robot', executable='serial', name='serial', output='screen', emulate_tty=True,
                       parameters=[{'serial_port': LaunchConfiguration('arduino_serial_port')}])

    rl_params = {
        'speed_scale': LaunchConfiguration('speed_scale'),
        'safety': LaunchConfiguration('safety'),
        'lidar_angle_offset_deg': LaunchConfiguration('lidar_angle_offset_deg'),
        'lidar_angle_sign': LaunchConfiguration('lidar_angle_sign'),
        'min_rpm': LaunchConfiguration('min_rpm'),
    }
    # policy_path is only passed when given, so the node keeps its default otherwise
    has_policy = PythonExpression(["'", LaunchConfiguration('policy_path'), "' != ''"])
    installed = PathJoinSubstitution([FindPackageShare('robot'), 'rl', LaunchConfiguration('policy')])
    rl_node = Node(package='robot', executable='rl_controller', name='rl_controller', output='screen',
                   emulate_tty=True, parameters=[dict(rl_params, policy_path=installed)],
                   condition=UnlessCondition(has_policy))
    rl_node_custom = Node(package='robot', executable='rl_controller', name='rl_controller', output='screen',
                          emulate_tty=True, condition=IfCondition(has_policy),
                          parameters=[dict(rl_params, policy_path=LaunchConfiguration('policy_path'))])

    ld = LaunchDescription(args)
    ld.add_action(rplidar_driver)
    ld.add_action(serial_node)
    for name in ['control', 'lidar', 'encoders', 'localization']:      # no `automatic` here
        ld.add_action(Node(package='robot', executable=name, name=name, output='screen', emulate_tty=True))
    ld.add_action(rl_node)
    ld.add_action(rl_node_custom)
    return ld
