#!/usr/bin/env python3
"""The vision node starts with a broken model and without camera 2, then camera 2 stops after 3 s and comes back.

/sprayer/targets is also the spray control's vision heartbeat: it must start once the model loads and both cameras
send, pause while camera 2 sends nothing (spray control then blocks spraying), and start again when it is back.
Needs weights/ASTROx_b2.fp16.xml and OpenVINO (CMakeLists.txt registers it only then).

Run alone: launch_test src/astro_vision/test/test_vision.py
"""

import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import launch
import launch_testing.actions
import launch_testing.asserts
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sprayer_msgs.msg import SprayTargetArray

WS = Path(__file__).resolve().parents[3]  # ros2_ws
MODEL = WS / "weights" / "ASTROx_b2.fp16.xml"
TMP = tempfile.mkdtemp(prefix="vision_test_")  # removed in TestShutdown
MODEL_FILE = os.path.join(TMP, "model.xml")  # broken until the test links the real model
CAM2_FILE = os.path.join(TMP, "cam2.raw")  # camera 2 is "plugged in" when the test writes it
W, H, FPS, CAM2_FRAMES = 64, 48, 30, 90  # camera 2 sends 3 s, then its stream ends
CAM1 = (f"gst:videotestsrc is-live=true ! video/x-raw,width=640,height=360,framerate={FPS}/1"
        " ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1")
CAM2 = (f"gst:filesrc location={CAM2_FILE} ! rawvideoparse width={W} height={H} format=bgr framerate={FPS}/1"
        " ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1")


@pytest.mark.launch_test
def generate_test_description():
    """vision_node.launch.py (component container) on OpenVINO CPU with the broken model and the two test cameras."""
    with open(MODEL_FILE, "w") as f:
        f.write("not a model")  # loads like a model that fails at boot (GPU driver not ready, ...)
    launch_file = os.path.join(get_package_share_directory("astro_vision"), "launch", "vision_node.launch.py")
    vision = IncludeLaunchDescription(PythonLaunchDescriptionSource(launch_file), launch_arguments={
        "model_path": MODEL_FILE, "backend": "openvino", "ov_device": "CPU",
        "ov_cache_dir": os.path.join(TMP, "ov_cache"), "camera_mode": "dual",
        "source": CAM1, "source2": CAM2, "camera_fps": str(float(FPS)), "viz_rate_hz": "0.0",
    }.items())
    return launch.LaunchDescription([vision, launch_testing.actions.ReadyToTest()])


def repair_model():
    """Link the real model in place: the weights first, then the .xml in one step."""
    os.symlink(MODEL.with_suffix(".bin"), os.path.join(TMP, "model.bin"))
    os.symlink(MODEL, MODEL_FILE + ".new")
    os.replace(MODEL_FILE + ".new", MODEL_FILE)


def plug_in_camera_2():
    """Write camera 2's picture: CAM2_FRAMES gray frames, renamed into place so it never opens half-written."""
    part = CAM2_FILE + ".part"
    with open(part, "wb") as f:
        f.write(bytes([128]) * (W * H * 3 * CAM2_FRAMES))
    os.replace(part, CAM2_FILE)


class TestVisionCameras(unittest.TestCase):
    """Model late, camera 2 late, lost and back."""

    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = rclpy.create_node("vision_camera_test")
        self.beats = []  # receive time of each /sprayer/targets message
        self.node.create_subscription(SprayTargetArray, "/sprayer/targets", lambda m: self.beats.append(time.monotonic()),
                                      QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))

    def tearDown(self):
        self.node.destroy_node()

    def spin_until(self, condition, timeout_s):
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.01)
            if condition():
                return True
        return False

    def silent_s(self):
        """Seconds since the newest heartbeat (inf before the first)."""
        return time.monotonic() - self.beats[-1] if self.beats else float("inf")

    def test_model_and_camera_2_late_lost_and_back(self, proc_output):
        proc_output.assertWaitFor("Failed to load model", timeout=90)
        repair_model()

        proc_output.assertWaitFor("Camera/source 1 could not be opened", timeout=60)
        self.assertFalse(self.spin_until(lambda: self.beats, 1.0), "heartbeat without camera 2")

        plug_in_camera_2()
        self.assertTrue(self.spin_until(lambda: self.beats, 20.0), "vision did not start once camera 2 was there")

        self.assertTrue(self.spin_until(lambda: self.silent_s() > 0.8, 10.0), "heartbeat went on without camera 2")

        self.assertTrue(self.spin_until(lambda: self.silent_s() < 0.2, 10.0), "heartbeat did not come back with camera 2")


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    """The container exits cleanly; the test files go."""

    def test_exit_codes(self, proc_info):
        shutil.rmtree(TMP, ignore_errors=True)
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15])
