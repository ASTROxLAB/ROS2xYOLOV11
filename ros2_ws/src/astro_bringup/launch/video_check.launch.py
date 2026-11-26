#!/usr/bin/env python3
"""Replay a recorded video through vision + spray control + fake valve board + web console.

  ros2 launch astro_bringup video_check.launch.py video:=/path/to/recording.mp4

The video holds both camera views stacked in one frame (camera_mode "stacked").
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource


def _demo(context):
    cfg = context.launch_configurations
    if not cfg["video"]:
        raise RuntimeError("Pass the recording to replay: video:=/path/to/recording.mp4")
    workspace = cfg["workspace_root"]
    if not workspace:
        ros2_ws_dir = os.path.abspath(os.path.join(get_package_share_directory("astro_bringup"),
                                                   "..", "..", "..", ".."))
        if os.path.isdir(os.path.join(ros2_ws_dir, "weights")):
            workspace = ros2_ws_dir
        else:
            raise RuntimeError("Set workspace_root:=<folder containing weights/> or export ASTRO_WORKSPACE")

    vision = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("astro_vision"), "launch", "vision_node.launch.py")),
        launch_arguments={"camera_mode": "stacked", "source": cfg["video"], "model_path": cfg["model"],
                          "video_realtime": "true", "video_loop": cfg["loop"], "viz_rate_hz": "15",
                          "workspace_root": workspace}.items())
    sprayer_and_app = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("astro_bringup"), "launch", "bench_setup.launch.py")),
        launch_arguments={"targets": "false", "hardware": "fake", "ui_port": cfg["ui_port"]}.items())
    return [vision, sprayer_and_app]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("video", default_value="", description="Recording to replay (required)"),
        DeclareLaunchArgument("model", default_value="weights/ASTROx_b2.fp16.xml"),
        DeclareLaunchArgument("loop", default_value="true"),
        DeclareLaunchArgument("workspace_root", default_value=os.environ.get("ASTRO_WORKSPACE", "")),
        DeclareLaunchArgument("ui_port", default_value="8080"),
        OpaqueFunction(function=_demo),
    ])
