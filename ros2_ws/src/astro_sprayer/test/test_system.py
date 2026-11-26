#!/usr/bin/env python3
"""System test: sprayer_control + fake_valve_board, driven like the Spraying App and the vision program would.

Checks, in order: starts OFF; switches on; one weed opens the right valve at the right time; a new distance from the
app changes that time and a bad one is rejected; vision stop closes the valves and spraying resumes when vision is
back; the emergency stop switches spraying off until switched on again; switching off closes everything.

Run alone:  launch_test src/astro_sprayer/test/test_system.py   (after colcon build + source install/setup.bash)
"""

import os
import tempfile
import time
import unittest

import launch
import launch_ros.actions
import launch_testing.actions
import launch_testing.asserts
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from diagnostic_msgs.msg import DiagnosticArray
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sprayer_msgs.msg import SprayTarget, SprayTargetArray, TriggerLine, TriggerLineArray, ValveCommand
from std_msgs.msg import Bool, String

RECORD_DIR = os.path.join(tempfile.gettempdir(), "sprayer_test_records")  # not created: the test does not record
CHANNEL_2 = 1 << 1  # nozzle 2 = channel 2 in bench_setup.yaml


@pytest.mark.launch_test
def generate_test_description():
    """Starts the control node with the bench profile and the fake board.

    Returns:
        LaunchDescription ending with ReadyToTest.
    """
    profile = os.path.join(get_package_share_directory("astro_sprayer"), "config", "bench_setup.yaml")
    control = launch_ros.actions.Node(
        package="astro_sprayer", executable="spray_logic", name="sprayer_control",
        parameters=[profile, {"record_dir": RECORD_DIR}], output="screen")
    board = launch_ros.actions.Node(
        package="astro_sprayer", executable="valve_board", name="fake_valve_board", output="screen")
    return launch.LaunchDescription([control, board, launch_testing.actions.ReadyToTest()])


class TestSprayerSystem(unittest.TestCase):
    """Drives the running nodes through one full field cycle."""

    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.node = rclpy.create_node("sprayer_system_test")
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        reliable = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.valves = []  # (receive time s, open_mask)
        self.enable_state = None
        self.status = ""
        self.node.create_subscription(ValveCommand, "/sprayer/hw/valve_cmd",
                                      lambda m: self.valves.append((self.now(), m.open_mask)), reliable)
        self.node.create_subscription(Bool, "/sprayer/enable_state", self._on_state, latched)
        self.node.create_subscription(String, "/sprayer/status_text", self._on_status, latched)
        self.diag = {}
        self.diag_message = ""
        self.node.create_subscription(DiagnosticArray, "/diagnostics", self._on_diag, 10)
        self.enable_pub = self.node.create_publisher(Bool, "/sprayer/enable", 10)
        self.targets_pub = self.node.create_publisher(SprayTargetArray, "/sprayer/targets", reliable)
        self.lines_pub = self.node.create_publisher(TriggerLineArray, "/sprayer/config/trigger_lines", latched)
        self.vision_on = True
        self.node.create_timer(1.0 / 30.0, self._vision_heartbeat)
        self.param_client = self.node.create_client(SetParameters, "/fake_valve_board/set_parameters")

    def tearDown(self):
        self.node.destroy_node()

    # helpers

    def _on_state(self, m):
        self.enable_state = m.data

    def _on_status(self, m):
        self.status = m.data

    def _on_diag(self, m):
        for st in m.status:
            if st.name == "sprayer_control":
                self.diag = {kv.key: kv.value for kv in st.values}
                self.diag_message = st.message

    def send_lines(self, distances):
        """Trigger lines like the app sends them, one distance (m) per camera."""
        msg = TriggerLineArray()
        msg.lines = [TriggerLine(camera_id=c, y_ratio=0.65, distance_to_nozzle_m=d) for c, d in enumerate(distances)]
        self.lines_pub.publish(msg)

    def weed_valve_times(self):
        """One weed at x=500 on camera 0 (channel 2). Returns open and close time after capture."""
        self.valves.clear()
        t0 = self.now()
        msg = SprayTargetArray()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.targets.append(SprayTarget(capture_stamp=msg.header.stamp, camera_id=0, track_id=7,
                                       class_name="weed", score=0.9, x_px=500.0, y_px=300.0))
        self.targets_pub.publish(msg)
        self.spin_for(2.4)
        on = [t for t, mask in self.valves if mask & CHANNEL_2]
        self.assertTrue(on, "channel 2 never opened")
        self.assertTrue(all(mask & ~CHANNEL_2 == 0 for _, mask in self.valves), "another channel opened")
        self.assertEqual(self.valves[-1][1], 0, "valve did not close")
        return on[0] - t0, on[-1] - t0

    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def _vision_heartbeat(self):
        if self.vision_on:
            msg = SprayTargetArray()
            msg.header.stamp = self.node.get_clock().now().to_msg()
            self.targets_pub.publish(msg)

    def spin_until(self, condition, timeout_s):
        end = time.time() + timeout_s
        while time.time() < end:
            rclpy.spin_once(self.node, timeout_sec=0.01)
            if condition():
                return True
        return False

    def spin_for(self, seconds):
        self.spin_until(lambda: False, seconds)

    def switch(self, on):
        """Publishes /sprayer/enable until the node reports the expected state (covers discovery delay)."""
        for _ in range(20):
            self.enable_pub.publish(Bool(data=on))
            if self.spin_until(lambda: self.enable_state is on, 0.5):
                return True
        return False

    def set_board_param(self, name, value):
        self.assertTrue(self.param_client.wait_for_service(timeout_sec=5.0))
        req = SetParameters.Request()
        req.parameters = [Parameter(name=name, value=ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=value))]
        future = self.param_client.call_async(req)
        self.assertTrue(self.spin_until(future.done, 5.0))
        self.assertTrue(future.result().results[0].successful)

    # test cases

    def test_field_cycle(self):
        # 1. Starts OFF, valves closed, heartbeat running.
        self.assertTrue(self.spin_until(lambda: self.enable_state is False and len(self.valves) > 5, 15.0),
                        f"no OFF state / valve heartbeat (status '{self.status}')")
        self.assertTrue(all(mask == 0 for _, mask in self.valves))

        # 2. Switch on (fake board: boom lowered, no fault; vision heartbeat running; fixed speed).
        self.assertTrue(self.switch(True), f"did not switch on, status '{self.status}'")
        self.assertTrue(self.spin_until(lambda: self.status == "Spraying", 2.0), f"status '{self.status}'")

        # 3. One weed at x = 500 px of camera 0 -> nozzle 2 -> channel 2,
        #    open 1.07 s after capture for 0.20 s (0.6 m, 0.1 m, 0.5 m/s, 0.03 s latency in bench_setup.yaml).
        opened, closed = self.weed_valve_times()
        self.assertGreater(opened, 0.95, f"opened too early: {opened:.3f} s")
        self.assertLess(opened, 1.20, f"opened too late: {opened:.3f} s")
        self.assertGreater(closed - opened, 0.10, f"open too short: {closed - opened:.3f} s")
        self.assertLess(closed - opened, 0.30, f"open too long: {closed - opened:.3f} s")

        # 3b. Distance 0.9 m from the app -> opens at (0.9 - 0.05) / 0.5 - 0.03 = 1.67 s
        self.send_lines([0.9, 0.6])
        self.assertTrue(self.spin_until(lambda: self.diag.get("camera_to_nozzle_m") == "0.900 0.600", 4.0),
                        f"distance not applied: {self.diag.get('camera_to_nozzle_m')}")
        opened, closed = self.weed_valve_times()
        self.assertGreater(opened, 1.55, f"opened too early for 0.9 m: {opened:.3f} s")
        self.assertLess(opened, 1.80, f"opened too late for 0.9 m: {opened:.3f} s")
        self.assertGreater(closed - opened, 0.10, f"open too short: {closed - opened:.3f} s")

        # 3c. 0.02 m is too short and must be rejected, then back to 0.6 m
        self.send_lines([0.02, 0.6])
        self.assertTrue(self.spin_until(lambda: "rejected" in self.diag_message, 4.0),
                        f"bad distance not reported: '{self.diag_message}'")
        self.assertEqual(self.diag.get("camera_to_nozzle_m"), "0.900 0.600")
        self.send_lines([0.6, 0.6])
        self.assertTrue(self.spin_until(lambda: self.diag.get("camera_to_nozzle_m") == "0.600 0.600"
                                        and "rejected" not in self.diag_message, 4.0),
                        f"distance not restored: {self.diag.get('camera_to_nozzle_m')} '{self.diag_message}'")

        # 4. Vision stops -> blocked, valves closed; vision back -> spraying again (still switched on).
        self.vision_on = False
        self.assertTrue(self.spin_until(lambda: self.enable_state is False and "vision" in self.status, 3.0),
                        f"vision stop not detected, status '{self.status}'")
        self.vision_on = True
        self.assertTrue(self.spin_until(lambda: self.enable_state is True, 3.0), "did not resume after vision came back")

        # 5. Emergency stop -> OFF; after release it stays OFF until switched on again.
        self.set_board_param("estop", True)
        self.assertTrue(self.spin_until(lambda: self.enable_state is False, 3.0), "emergency stop not detected")
        self.set_board_param("estop", False)
        self.spin_for(1.0)
        self.assertFalse(self.enable_state, "spraying came back by itself after the emergency stop")
        self.assertEqual(self.status, "Off")
        self.assertTrue(self.switch(True), f"could not switch on after the emergency stop, status '{self.status}'")

        # 6. Switch off -> everything closed.
        self.assertTrue(self.switch(False))
        self.valves.clear()
        self.spin_for(0.3)
        self.assertTrue(self.valves and all(mask == 0 for _, mask in self.valves))
        self.assertTrue(self.spin_until(lambda: self.status == "Off", 2.0), f"status '{self.status}'")


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    """Both nodes must exit cleanly."""

    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15])
