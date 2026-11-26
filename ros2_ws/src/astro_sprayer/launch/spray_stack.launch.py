#!/usr/bin/env python3
"""Launch spray_logic, with optional simulated valve board and bench targets."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    default_profile = os.path.join(get_package_share_directory("astro_sprayer"), "config", "bench_setup.yaml")
    profile = LaunchConfiguration("profile")
    hardware = LaunchConfiguration("hardware")
    log_level = LaunchConfiguration("log_level")

    return LaunchDescription([
        DeclareLaunchArgument("profile", default_value=default_profile, description="Tractor profile YAML"),
        DeclareLaunchArgument("hardware", default_value="fake", description="fake | external"),
        DeclareLaunchArgument("bench_targets", default_value="false", description="Start simulated targets"),
        DeclareLaunchArgument("log_level", default_value="info", description="ROS log level"),

        Node(package="astro_sprayer", executable="spray_logic", name="sprayer_control",
             parameters=[profile], arguments=["--ros-args", "--log-level", log_level],
             output="screen", respawn=True, respawn_delay=2.0),
        Node(package="astro_sprayer", executable="valve_board", name="fake_valve_board",
             arguments=["--ros-args", "--log-level", log_level], output="screen",
             condition=IfCondition(PythonExpression(["'", hardware, "' == 'fake'"]))),
        Node(package="astro_sprayer", executable="sim_targets", name="bench_targets",
             parameters=[profile], arguments=["--ros-args", "--log-level", log_level], output="screen",
             condition=IfCondition(LaunchConfiguration("bench_targets"))),
    ])
