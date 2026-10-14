#!/usr/bin/env python3
"""
ASTROx Production Real-Time Perception Component Container Launch File.

Supports:
  - Jetson Single & Dual CSI cameras (camera_mode:=dual_csi)
  - USB Cameras (camera_mode:=dual_usb)
  - Stacked Dual Video (camera_mode:=stacked)
  - Batch Size 1 vs Batch Size 2 (batch_size:=1 or batch_size:=2)
  - Zero-copy intra-process container deployment
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    # 1. Declare Launch Arguments
    camera_mode_arg = DeclareLaunchArgument(
        'camera_mode',
        default_value='stacked',
        description='Camera mode: single, dual_csi, dual_usb, stacked, or video'
    )
    batch_size_arg = DeclareLaunchArgument(
        'batch_size',
        default_value='1',
        description='Batch size: 1 (sequential) or 2 (batched parallel)'
    )
    source_arg = DeclareLaunchArgument(
        'source',
        default_value='MEDIAxLAB/videos/TRACTOR_ITC/RUA_Record_October_7.mp4',
        description='Primary camera device URI or video path (e.g. 0, /dev/video0, csi:0, or video file)'
    )
    source2_arg = DeclareLaunchArgument(
        'source2',
        default_value='1',
        description='Secondary camera URI for dual mode (e.g. 1, /dev/video1, or csi:1)'
    )
    model_path_arg = DeclareLaunchArgument(
        'model_path',
        default_value='WEIGHTSxLAB/MODELxLAB/best.engine',
        description='Path to TensorRT .engine model file'
    )
    target_fps_arg = DeclareLaunchArgument(
        'target_fps',
        default_value='30.0',
        description='Target inference rate in Hz'
    )
    camera_fps_arg = DeclareLaunchArgument(
        'camera_fps',
        default_value=LaunchConfiguration('target_fps'),
        description='Camera hardware ingestion frame rate in Hz'
    )
    publish_image_arg = DeclareLaunchArgument(
        'publish_annotated_image',
        default_value='true',
        description='Publish annotated RViz2 / visual debug image to /astro/annotated_image'
    )
    camera_width_arg = DeclareLaunchArgument(
        'camera_width',
        default_value='1280',
        description='Camera capture width in pixels'
    )
    camera_height_arg = DeclareLaunchArgument(
        'camera_height',
        default_value='720',
        description='Camera capture height in pixels'
    )

    # 2. Configure Composable Node in Container
    container = ComposableNodeContainer(
        name='astro_perception_container',
        namespace='astro',
        package='rclcpp_components',
        executable='component_container',
        composable_node_descriptions=[
            ComposableNode(
                package='astro_perception',
                plugin='astro::AstroPerceptionComponent',
                name='astro_perception_node',
                parameters=[{
                    'model_path': LaunchConfiguration('model_path'),
                    'camera_mode': LaunchConfiguration('camera_mode'),
                    'source': LaunchConfiguration('source'),
                    'source2': LaunchConfiguration('source2'),
                    'batch_size': LaunchConfiguration('batch_size'),
                    'conf_thresh': 0.25,
                    'iou_thresh': 0.50,
                    'enable_clahe': True,
                    'use_gpu_preprocess': True,
                    'spray_line_ratio': 0.65,
                    'spray_lockout_radius': 75.0,
                    'publish_annotated_image': LaunchConfiguration('publish_annotated_image'),
                    'target_fps': LaunchConfiguration('target_fps'),
                    'camera_fps': LaunchConfiguration('camera_fps'),
                    'camera_width': LaunchConfiguration('camera_width'),
                    'camera_height': LaunchConfiguration('camera_height'),
                    'use_intra_process_comms': True
                }],
                extra_arguments=[{'use_intra_process_comms': True}]
            )
        ],
        output='screen',
    )

    return LaunchDescription([
        camera_mode_arg,
        batch_size_arg,
        source_arg,
        source2_arg,
        model_path_arg,
        target_fps_arg,
        camera_fps_arg,
        camera_width_arg,
        camera_height_arg,
        publish_image_arg,
        container,
    ])
