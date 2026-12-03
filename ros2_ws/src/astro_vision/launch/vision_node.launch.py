#!/usr/bin/env python3
"""Launch astro::VisionNode inside a multi-threaded component container."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode

_OVERRIDABLE = [
    "model_path", "workspace_root", "backend", "ov_device", "ov_cache_dir",
    "camera_mode", "source", "source2", "camera_width", "camera_height",
    "camera_fps", "batch_size", "target_classes", "timing_csv", "record_dir",
    "viz_rate_hz", "enable_masks", "use_gpu_preprocess", "video_realtime", "video_loop",
]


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
            elif name in ("enable_masks", "use_gpu_preprocess", "video_realtime", "video_loop"):
                overrides[name] = value.lower() in ("1", "true", "yes")
            else:
                overrides[name] = value

    if "workspace_root" not in overrides and not os.environ.get("ASTRO_WORKSPACE"):
        ros2_ws_dir = os.path.abspath(os.path.join(get_package_share_directory("astro_vision"),
                                                   "..", "..", "..", ".."))
        if os.path.isdir(os.path.join(ros2_ws_dir, "weights")):
            overrides["workspace_root"] = ros2_ws_dir

    node = ComposableNode(
        package="astro_vision",
        plugin="astro::VisionNode",
        name="astro_vision_node",
        parameters=[LaunchConfiguration("params").perform(context), overrides],
        extra_arguments=[{"use_intra_process_comms": True}],
    )
    return [ComposableNodeContainer(
        name="astro_vision_container",
        namespace="astro",
        package="rclcpp_components",
        executable="component_container_mt",
        composable_node_descriptions=[node],
        output="screen",
    )]


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory("astro_vision"), "config", "vision_node.yaml")
    args = [DeclareLaunchArgument("params", default_value=default_params, description="Parameter YAML")]
    args += [DeclareLaunchArgument(n, default_value="", description=f"Override '{n}'") for n in _OVERRIDABLE]
    return LaunchDescription(args + [OpaqueFunction(function=_container)])
