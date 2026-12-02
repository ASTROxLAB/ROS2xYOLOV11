"""Unit tests for the ROS 2 benchmark's own helpers (launch arguments, finding a running vision node)."""

import os

from astro_console.hw_benchmark import launch_args, vision_running


def _write(root, rel, text):
    full = os.path.join(root, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(text)


def test_launch_args_videos_cameras_and_overrides():
    args = launch_args("/ws", "/cfg/intel/vision_node.yaml", "NPU", model="/m/ASTROx_b2.fp16.engine",
                       overrides=["batch_size:=1", "ov_device:=CPU"])
    assert args[0] == "params:=/cfg/intel/vision_node.yaml"
    assert "backend:=auto" in args
    assert "model_path:=/m/ASTROx_b2.fp16.engine" in args
    assert "source:=/ws/videos/field_left.mp4" in args
    assert "source2:=/ws/videos/field_right.mp4" in args
    assert "video_realtime:=false" in args and "video_loop:=true" in args
    assert "batch_size:=1" in args
    assert "ov_device:=CPU" in args and "ov_device:=NPU" not in args

    cams = launch_args("/ws", "/cfg/rua/vision_node.yaml", "GPU", cameras=True)
    assert not any(a.startswith(("source", "video_", "camera_mode", "model_path")) for a in cams)


def test_finds_a_running_vision_container(tmp_path):
    proc = str(tmp_path)
    _write(proc, "1/cmdline", "/sbin/init\0")
    _write(proc, "self/cmdline", "python3\0")
    assert not vision_running(proc)
    _write(proc, "4242/cmdline", "/opt/ros/jazzy/lib/rclcpp_components/component_container_mt\0--ros-args\0"
                                 "-r\0__node:=astro_vision_container\0-r\0__ns:=/astro\0")
    assert vision_running(proc)
