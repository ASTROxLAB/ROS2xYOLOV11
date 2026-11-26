#!/usr/bin/env python3
"""Desk demo of the sprayer stack without cameras or tractor hardware."""

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def trigger_line(vision_yaml):
    # factory trigger line height from the vision profile
    if not os.path.isfile(vision_yaml):
        return 0.65
    with open(vision_yaml) as f:
        params = yaml.safe_load(f) or {}
    for node in params.values():
        value = ((node or {}).get("ros__parameters") or {}).get("trigger_line_ratio")
        if value is not None:
            return float(value)
    return 0.65


def _bench(context):
    tractor = context.launch_configurations["tractor"]
    cfg = os.path.join(get_package_share_directory("astro_bringup"), "config", tractor)
    profile = os.path.join(cfg, "spray_logic.yaml")
    if not os.path.isfile(profile):
        raise RuntimeError(f"Tractor '{tractor}': {profile} not found")
    settings = context.launch_configurations.get("settings_file", "") or f"~/.config/astro_sprayer/{tractor}.json"
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory("astro_sprayer"), "launch", "spray_stack.launch.py")),
            launch_arguments={"profile": profile, "hardware": context.launch_configurations["hardware"],
                              "bench_targets": context.launch_configurations["targets"]}.items()),
        Node(package="astro_console", executable="web_console", name="web_console", output="screen",
             parameters=[profile, {"port": int(context.launch_configurations["ui_port"]),
                                   "settings_file": settings,
                                   "trigger_line_ratio": trigger_line(os.path.join(cfg, "vision_node.yaml"))}]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("tractor", default_value="intel", description="Profile folder under config/"),
        DeclareLaunchArgument("hardware", default_value="fake", description="fake | external"),
        DeclareLaunchArgument("targets", default_value="true", description="Publish simulated weed targets"),
        DeclareLaunchArgument("ui_port", default_value="8080", description="Web console HTTP port"),
        DeclareLaunchArgument("settings_file", default_value="",
                              description="Saved app settings, default ~/.config/astro_sprayer/<tractor>.json"),
        OpaqueFunction(function=_bench),
    ])
