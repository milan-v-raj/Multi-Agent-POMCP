"""
ROS 2 Humble Multi-TurtleBot3 Gazebo Launch File for Option C Validation.

Launches:
  1. Gazebo Classic / Ignition with the 8.0m x 6.0m `arena_u_trap.world` SDF layout
     matching the MuJoCo `u_trap` benchmark geometry.
  2. Two namespaced `PomcpRos2Node` pursuer controllers (`/hunter_0`, `/hunter_1`)
     communicating over the 24-byte `/hunter_i/intention` ROS 2 topic at 20 Hz.
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_world = os.path.join(pkg_dir, "worlds", "arena_u_trap.world")

    world_arg = DeclareLaunchArgument("world", default_value=default_world)
    enable_intent_arg = DeclareLaunchArgument("enable_intention_sharing", default_value="true")
    freq_arg = DeclareLaunchArgument("control_freq_hz", default_value="20.0")

    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("gazebo_ros"), "launch", "gazebo.launch.py")
        ),
        launch_arguments={"world": LaunchConfiguration("world")}.items(),
    )

    hunter_0 = Node(
        package="deep_pomcp_ros2",
        executable="pomcp_ros2_node",
        name="pomcp_pursuer_0",
        namespace="hunter_0",
        output="screen",
        parameters=[{
            "agent_id": 0,
            "control_freq_hz": LaunchConfiguration("control_freq_hz"),
            "enable_intention_sharing": LaunchConfiguration("enable_intention_sharing"),
        }],
    )

    hunter_1 = Node(
        package="deep_pomcp_ros2",
        executable="pomcp_ros2_node",
        name="pomcp_pursuer_1",
        namespace="hunter_1",
        output="screen",
        parameters=[{
            "agent_id": 1,
            "control_freq_hz": LaunchConfiguration("control_freq_hz"),
            "enable_intention_sharing": LaunchConfiguration("enable_intention_sharing"),
        }],
    )

    return LaunchDescription([
        world_arg,
        enable_intent_arg,
        freq_arg,
        gazebo_launch,
        hunter_0,
        hunter_1,
    ])
