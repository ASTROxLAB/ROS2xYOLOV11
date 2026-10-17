#!/usr/bin/env python3
"""ASTROx perception in a component container (intra-process), configured by config/perception.yaml.

  ros2 launch astro_perception astro_perception_container.launch.py                      # defaults from the YAML
  ros2 launch astro_perception astro_perception_container.launch.py params:=/path/field.yaml
  ros2 launch astro_perception astro_perception_container.launch.py camera_mode:=stacked \\
      source:=MEDIAxLAB/videos/TRACTOR_ITC/TRACTOR_ITC.mp4 model_path:=WEIGHTSxLAB/MODELxLAB/<model>.engine

Launch arguments given on the command line override the YAML (only those listed below).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

_OVERRIDABLE = ["model_path", "workspace_root", "camera_mode", "source", "source2", "camera_width",
                "camera_height", "camera_fps", "batch_size", "target_classes", "timing_csv", "record_dir",
                "viz_rate_hz", "enable_masks", "video_realtime"]


def _container(context):
    overrides = {}
    for name in _OVERRIDABLE:
        value = LaunchConfiguration(name).perform(context)
        if value != "":
            if name == "target_classes":
                overrides[name] = [v.strip() for v in value.split(",") if v.strip()]
            elif name in ("camera_width", "camera_height", "batch_size"):
                overrides[name] = int(value)
            elif name in ("camera_fps", "viz_rate_hz"):
                overrides[name] = float(value)
            elif name in ("enable_masks", "video_realtime"):
                overrides[name] = value.lower() in ("1", "true", "yes")
            else:
                overrides[name] = value
    node = ComposableNode(
        package="astro_perception",
        plugin="astro::AstroPerceptionComponent",
        name="astro_perception_node",
        parameters=[LaunchConfiguration("params").perform(context), overrides],
        extra_arguments=[{"use_intra_process_comms": True}],
    )
    return [ComposableNodeContainer(
        name="astro_perception_container", namespace="astro", package="rclcpp_components",
        executable="component_container_mt", composable_node_descriptions=[node], output="screen")]


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory("astro_perception"), "config", "perception.yaml")
    args = [DeclareLaunchArgument("params", default_value=default_params, description="Parameter YAML")]
    args += [DeclareLaunchArgument(n, default_value="", description=f"Override '{n}' from the YAML")
             for n in _OVERRIDABLE]
    return LaunchDescription(args + [OpaqueFunction(function=_container)])
