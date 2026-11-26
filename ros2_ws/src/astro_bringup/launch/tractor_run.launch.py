#!/usr/bin/env python3
"""Launch the full tractor stack: vision, spray control, web console, and optional CAN bridge."""

import os
import shlex

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def trigger_line(vision_yaml):
    # factory trigger line height from the vision profile
    with open(vision_yaml) as f:
        params = yaml.safe_load(f) or {}
    for node in params.values():
        value = ((node or {}).get("ros__parameters") or {}).get("trigger_line_ratio")
        if value is not None:
            return float(value)
    return 0.65


def settings_file(context, tractor):
    path = context.launch_configurations.get("settings_file", "")
    return path or f"~/.config/astro_sprayer/{tractor}.json"


def _tractor(context):
    tractor = context.launch_configurations["tractor"]
    hardware = context.launch_configurations["hardware"]
    bridge = context.launch_configurations["bridge_launch"]
    bridge_cmd = context.launch_configurations["bridge_cmd"].strip()
    workspace = context.launch_configurations["workspace_root"]

    cfg = os.path.join(get_package_share_directory("astro_bringup"), "config", tractor)
    vision_yaml = os.path.join(cfg, "vision_node.yaml")
    sprayer_yaml = os.path.join(cfg, "spray_logic.yaml")
    for path in (vision_yaml, sprayer_yaml):
        if not os.path.isfile(path):
            raise RuntimeError(f"Tractor '{tractor}': {path} not found")
    if hardware not in ("external", "fake"):
        raise RuntimeError(f"hardware must be 'external' or 'fake', got '{hardware}'")
    if not workspace:
        ros2_ws_dir = os.path.abspath(os.path.join(get_package_share_directory("astro_bringup"),
                                                   "..", "..", "..", ".."))
        nvidia_lab = os.path.abspath(os.path.join(ros2_ws_dir, "..", "..", "NVIDIAxLAB"))
        if tractor == "intel" and os.path.isdir(os.path.join(ros2_ws_dir, "weights")):
            workspace = ros2_ws_dir
        elif os.path.isdir(nvidia_lab):
            workspace = nvidia_lab
        elif os.path.isdir(os.path.join(ros2_ws_dir, "weights")):
            workspace = ros2_ws_dir
        else:
            raise RuntimeError("Set workspace_root:=<folder containing weights/> or export ASTRO_WORKSPACE")

    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory("astro_vision"), "launch", "vision_node.launch.py")),
            launch_arguments={"params": vision_yaml, "workspace_root": workspace}.items()),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory("astro_sprayer"), "launch", "spray_stack.launch.py")),
            launch_arguments={"profile": sprayer_yaml, "hardware": hardware}.items()),
    ]
    if context.launch_configurations["ui"].lower() in ("true", "1", "yes"):
        actions.append(Node(
            package="astro_console", executable="web_console", name="web_console", output="screen",
            parameters=[sprayer_yaml, {"port": int(context.launch_configurations["ui_port"]),
                                       "access_code": context.launch_configurations["ui_access_code"],
                                       "allow_poweroff": context.launch_configurations["ui_allow_poweroff"].lower()
                                       in ("true", "1", "yes"),
                                       "settings_file": settings_file(context, tractor),
                                       "trigger_line_ratio": trigger_line(vision_yaml)}],
            respawn=True, respawn_delay=2.0))
    if bridge:
        if not os.path.isfile(bridge):
            raise RuntimeError(f"bridge_launch {bridge} not found")
        actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(bridge)))
    if bridge_cmd:
        actions.append(ExecuteProcess(cmd=shlex.split(bridge_cmd), output="screen", respawn=True, respawn_delay=2.0))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("tractor", default_value="intel", description="Profile folder in config/"),
        DeclareLaunchArgument("hardware", default_value="external", description="external | fake"),
        DeclareLaunchArgument("bridge_launch", default_value="", description="Hardware CAN bridge launch file"),
        DeclareLaunchArgument("bridge_cmd", default_value="",
                              description="Hardware CAN bridge command (e.g. 'ros2 run can_pkg can_node')"),
        DeclareLaunchArgument("ui", default_value="true", description="Start the operator web console"),
        DeclareLaunchArgument("ui_port", default_value="8080", description="Web console port"),
        DeclareLaunchArgument("ui_access_code", default_value="", description="Optional command access code"),
        DeclareLaunchArgument("ui_allow_poweroff", default_value="false",
                              description="Allow poweroff command from the System tab"),
        DeclareLaunchArgument("settings_file", default_value="",
                              description="Saved app settings, default ~/.config/astro_sprayer/<tractor>.json"),
        DeclareLaunchArgument("workspace_root", default_value=os.environ.get("ASTRO_WORKSPACE", ""),
                              description="Folder containing weights/"),
        OpaqueFunction(function=_tractor),
    ])
