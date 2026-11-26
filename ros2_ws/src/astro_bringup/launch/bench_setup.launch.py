#!/usr/bin/env python3
"""Desk demo of the sprayer stack without cameras or tractor hardware."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def _bench(context):
    tractor = context.launch_configurations["tractor"]
    profile = os.path.join(get_package_share_directory("astro_bringup"), "config", tractor, "spray_logic.yaml")
    if not os.path.isfile(profile):
        raise RuntimeError(f"Tractor '{tractor}': {profile} not found")
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory("astro_sprayer"), "launch", "spray_stack.launch.py")),
            launch_arguments={"profile": profile, "hardware": context.launch_configurations["hardware"],
                              "bench_targets": context.launch_configurations["targets"]}.items()),
        Node(package="astro_console", executable="web_console", name="web_console", output="screen",
             parameters=[profile, {"port": int(context.launch_configurations["ui_port"])}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("tractor", default_value="intel", description="Profile folder under config/"),
        DeclareLaunchArgument("hardware", default_value="fake", description="fake | external"),
        DeclareLaunchArgument("targets", default_value="true", description="Publish simulated weed targets"),
        DeclareLaunchArgument("ui_port", default_value="8080", description="Web console HTTP port"),
        OpaqueFunction(function=_bench),
    ])
