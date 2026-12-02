#!/usr/bin/env python3
"""The web app over HTTP like the tablet uses it: sprayer, fake board, fake weeds and web_console on port 18080.

Run alone: launch_test src/astro_console/test/test_webapp.py
"""

import http.client
import json
import os
import shutil
import socket
import threading
import time
import unittest

import launch
import launch_ros.actions
import launch_testing.actions
import launch_testing.asserts
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage

PORT = 18080
POWEROFF_MARK = "/tmp/operator_ui_test_poweroff"  # the test's stand-in for "systemctl poweroff"


@pytest.mark.launch_test
def generate_test_description():
    """Sprayer, fake board, fake weeds and the web app."""
    profile = os.path.join(get_package_share_directory("astro_sprayer"), "config", "bench_setup.yaml")
    if os.path.exists(POWEROFF_MARK):
        os.remove(POWEROFF_MARK)
    nodes = [
        launch_ros.actions.Node(package="astro_sprayer", executable="spray_logic", name="sprayer_control",
                                parameters=[profile, {"record_dir": "/tmp/operator_ui_test_records"}]),
        launch_ros.actions.Node(package="astro_sprayer", executable="valve_board", name="fake_valve_board"),
        launch_ros.actions.Node(package="astro_sprayer", executable="sim_targets", name="bench_targets",
                                parameters=[profile, {"period_s": 0.5}]),
        launch_ros.actions.Node(package="astro_console", executable="web_console", name="web_console",
                                parameters=[profile, {"port": PORT, "ui_loss_timeout_s": 1.0, "allow_poweroff": True,
                                                      "poweroff_command": f"touch {POWEROFF_MARK}",
                                                      "telemetry_dir": "/tmp/operator_ui_test_telemetry"}],
                                output="screen"),
    ]
    return launch.LaunchDescription(nodes + [launch_testing.actions.ReadyToTest()])


def request(method, path, body=None):
    conn = http.client.HTTPConnection("localhost", PORT, timeout=5)
    conn.request(method, path, body=None if body is None else json.dumps(body) if not isinstance(body, bytes) else body,
                 headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    data = r.read()
    conn.close()
    return r.status, data


def raw_post(body, headers):
    conn = http.client.HTTPConnection("localhost", PORT, timeout=5)
    conn.request("POST", "/api/cmd", body=body, headers=headers)
    r = conn.getresponse()
    data = r.read()
    conn.close()
    return r.status, data


def cmd(body):
    status, data = request("POST", "/api/cmd", body)
    return status, json.loads(data)


def state():
    return json.loads(request("GET", "/api/state")[1])


def wait_for(condition, timeout_s, every=0.1):
    end = time.time() + timeout_s
    while time.time() < end:
        try:
            if condition(state()):
                return True
        except (ConnectionError, OSError):
            pass
        time.sleep(every)
    return False


class EventStream:
    """Keeps /api/events open like an open app page, and remembers the last state it received."""

    def __init__(self):
        self.last = None
        self.count = 0
        self.sock = socket.create_connection(("localhost", PORT), timeout=5)
        self.sock.sendall(b"GET /api/events HTTP/1.1\r\nHost: localhost\r\n\r\n")
        self.file = self.sock.makefile("rb")
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            for line in self.file:
                if line.startswith(b"data: "):
                    self.last = json.loads(line[6:])
                    self.count += 1
        except (OSError, ValueError):
            pass

    def close(self):
        """Closes the page: the server notices on its next write."""
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


class TestOperatorUi(unittest.TestCase):
    """Drives the app through a short field session."""

    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node("operator_ui_test")
        cls.views = cls.node.create_publisher(CompressedImage, "/astro/camera_view/compressed",
                                              QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def show_pictures(self, cams, condition, timeout_s=5.0):
        """Send a picture from each camera in cams (0 = camera 1) every 0.1 s until condition(state) holds."""
        end = time.time() + timeout_s
        while time.time() < end:
            for c in cams:
                picture = CompressedImage(format="jpeg", data=b"\xff\xd8\xff\xd9")
                picture.header.frame_id = f"astro_cam{c}"
                self.views.publish(picture)
            if condition(state()):
                return True
            time.sleep(0.1)
        return False

    def test_operator_session(self):
        self.assertTrue(wait_for(lambda s: True, 15.0), "web_console did not answer")
        status, page = request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b'id="power"', page)
        self.assertIn(b'id="rotate-btn"', page)
        self.assertEqual(request("GET", "/app.css")[0], 200)
        for module in ("/js/app.js", "/js/controls.js", "/js/setup.js", "/css/run.css", "/css/setup.css"):  # every page module is installed and served
            self.assertEqual(request("GET", module)[0], 200, module)
        self.assertEqual(request("GET", "/src/app.ts")[0], 404)  # TypeScript sources are not served
        self.assertEqual(request("GET", "/../package.xml")[0], 404)
        self.assertEqual(request("GET", "/js/../../setup.py")[0], 404)
        self.assertEqual(request("GET", "/frame.jpg?cam=9")[0], 404)  # no camera 9
        self.assertEqual(request("GET", "/frame.jpg?cam=0&after=0")[0], 204)  # no picture yet: empty answer after 1 s

        for probe_path, probe_host in (
            ("/generate_204", "connectivitycheck.gstatic.com"),
            ("/hotspot-detect.html", "captive.apple.com"),
            ("/connecttest.txt", "www.msftconnecttest.com"),
            ("/custom_check", "connect.rom.miui.com"),
        ):
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
            conn.request("GET", probe_path, headers={"Host": probe_host})
            resp = conn.getresponse()
            resp.read()
            loc = resp.getheader("Location", "")
            conn.close()
            self.assertEqual(resp.status, 302, probe_path)
            self.assertEqual(loc, f"http://127.0.0.1:{PORT}/", probe_path)

        self.assertTrue(wait_for(lambda s: s["connected"] and s["status"] == "Off", 10.0), state())
        s = state()
        self.assertEqual(len(s["nozzles"]), 6)
        self.assertTrue(all(c["ok"] for c in s["checks"] if c["name"] in ("Spray control", "Vision", "Valve board")),
                        s["checks"])
        self.assertTrue(all(c["live"] is False for c in s["cameras"]), s["cameras"])

        def camera_check(s):
            return next(c for c in s["checks"] if c["name"] == "Camera view")
        self.assertTrue(self.show_pictures([0], lambda s: s["cameras"][0]["live"]), "camera 1 picture not received")
        s = state()
        self.assertFalse(s["cameras"][1]["live"], s["cameras"])
        self.assertFalse(camera_check(s)["ok"], camera_check(s))
        self.assertIn("camera 2", camera_check(s)["detail"])
        self.assertTrue(self.show_pictures([0, 1], lambda s: camera_check(s)["ok"]), camera_check(state()))

        screen = EventStream()  # an open app page
        try:
            self.assertTrue(wait_for(lambda s: s["screens"] == 1 and screen.count > 0, 3.0), "event stream not counted")

            self.assertEqual(cmd({"cmd": "fly"})[0], 400)
            self.assertEqual(cmd({"cmd": "enable", "on": "yes"})[0], 400)
            self.assertEqual(cmd({"cmd": "mode", "mode": "rice"})[0], 400)
            self.assertEqual(request("POST", "/api/cmd", b"{not json")[0], 400)
            self.assertEqual(raw_post(b'{"cmd":"reset_job"}', {"Content-Type": "text/plain"})[0], 415)
            self.assertEqual(raw_post(b'{"cmd":"reset_job"}', {
                "Content-Type": "application/json", "Origin": "http://evil.example"
            })[0], 403)
            self.assertEqual(raw_post(b'{"cmd":"reset_job"}', {
                "Content-Type": "application/json", "Origin": f"http://localhost:{PORT}"
            })[0], 200)
            with socket.create_connection(("localhost", PORT), timeout=3) as sock:
                sock.sendall(b"POST /api/cmd HTTP/1.0\r\nHost: localhost\r\n"
                             b"Content-Type: application/json\r\nContent-Length: -1\r\n\r\n")
                first_line = sock.makefile("rb").readline()
            self.assertIn(b" 400 ", first_line, first_line)

            self.assertEqual(cmd({"cmd": "test_nozzle", "nozzle": 3})[0], 200)
            self.assertTrue(wait_for(lambda s: s["nozzles"][2]["open"], 1.5, every=0.03), "test nozzle 3 did not open")
            self.assertTrue(wait_for(lambda s: not s["nozzles"][2]["open"], 1.5, every=0.03), "test nozzle 3 stayed open")

            # Invalid configs are refused with 400 (duplicate channel, out-of-bounds strip).
            self.assertEqual(cmd({"cmd": "set_solenoid_map", "channels": [
                {"nozzle_id": 1, "channel": 1, "enabled": True},
                {"nozzle_id": 2, "channel": 1, "enabled": True},
            ]})[0], 400)
            self.assertEqual(cmd({"cmd": "set_nozzle_zones", "zones": [
                {"nozzle_id": 1, "zone_id": 1, "camera_id": 0, "zone_start_x": 1000.0, "zone_width": 400.0},
            ]})[0], 400)

            # Remap nozzle 3 to channel 7 and disable nozzle 4 -> testing nozzle 3 must open channel 7 on the board.
            self.assertEqual(cmd({"cmd": "set_solenoid_map", "channels": [
                {"nozzle_id": 1, "channel": 1, "enabled": True},
                {"nozzle_id": 2, "channel": 2, "enabled": True},
                {"nozzle_id": 3, "channel": 7, "enabled": True},
                {"nozzle_id": 4, "channel": 4, "enabled": False},
                {"nozzle_id": 5, "channel": 5, "enabled": True},
                {"nozzle_id": 6, "channel": 6, "enabled": True},
            ]})[0], 200)
            self.assertTrue(wait_for(lambda s: s["nozzles"][2]["channel"] == 7 and not s["nozzles"][3]["enabled"], 2.0))
            self.assertEqual(cmd({"cmd": "test_nozzle", "nozzle": 4})[0], 409)  # disabled nozzle refused
            self.assertEqual(cmd({"cmd": "test_nozzle", "nozzle": 3})[0], 200)
            self.assertTrue(wait_for(lambda s: s["nozzles"][2]["open"], 1.5, every=0.03),
                            "remapped nozzle 3 (ch 7) did not open")
            self.assertTrue(wait_for(lambda s: not s["nozzles"][2]["open"], 1.5, every=0.03),
                            "remapped nozzle 3 (ch 7) stayed open")

            # Full combined config (zones + channels) adding a 7th nozzle, then reset back to the 6-nozzle profile.
            nozzles_7 = [
                {"id": 1, "zone_id": 1, "camera": 0, "channel": 1, "enabled": True, "x": 0.0, "w": 320.0},
                {"id": 2, "zone_id": 2, "camera": 0, "channel": 2, "enabled": True, "x": 320.0, "w": 320.0},
                {"id": 3, "zone_id": 3, "camera": 0, "channel": 3, "enabled": True, "x": 640.0, "w": 320.0},
                {"id": 7, "zone_id": 4, "camera": 0, "channel": 7, "enabled": True, "x": 960.0, "w": 320.0},
                {"id": 4, "zone_id": 5, "camera": 1, "channel": 4, "enabled": True, "x": 0.0, "w": 426.7},
                {"id": 5, "zone_id": 6, "camera": 1, "channel": 5, "enabled": True, "x": 426.7, "w": 426.6},
                {"id": 6, "zone_id": 7, "camera": 1, "channel": 6, "enabled": True, "x": 853.3, "w": 426.7},
            ]
            self.assertEqual(cmd({"cmd": "set_nozzle_config", "nozzles": nozzles_7})[0], 200)
            self.assertTrue(wait_for(lambda s: len(s["nozzles"]) == 7 and s["settings"]["source"] == "unsaved", 2.0))
            self.assertEqual(cmd({"cmd": "reset_config"})[0], 200)
            self.assertTrue(wait_for(lambda s: len(s["nozzles"]) == 6 and s["settings"]["source"] == "factory", 2.0))

            self.assertEqual(cmd({"cmd": "enable", "on": True})[0], 200)
            self.assertTrue(wait_for(lambda s: s["status"] == "Spraying", 3.0), state()["status"])
            self.assertTrue(wait_for(lambda s: s["job"]["sprays"] >= 3 and s["job"]["targets"] >= 3, 6.0), state()["job"])
            s = state()
            self.assertIsNotNone(s["job"]["saving_pct"])
            self.assertGreater(s["job"]["saving_pct"], 50.0)  # 0.2 s per 0.5 s on 1 of 6 nozzles -> ~93 %
            self.assertEqual(cmd({"cmd": "test_nozzle", "nozzle": 1})[0], 409)  # no test while spraying
            self.assertEqual(cmd({"cmd": "reset_config"})[0], 409)  # no config changes while spraying
            self.assertEqual(cmd({"cmd": "poweroff"})[0], 409)  # no turning off while spraying
            time.sleep(1.5)
            self.assertFalse(os.path.exists(POWEROFF_MARK), "turned off while spraying")

            self.assertEqual(cmd({"cmd": "record", "on": True})[0], 200)
            self.assertTrue(wait_for(lambda s: s["record"]["active"] and s["record"]["count"] >= 3
                                     and s["record"]["last"] is not None, 3.0), state()["record"])
            rec = state()["record"]
            self.assertIn(rec["last"]["target_mode"], ("weed", "crop"))
            self.assertGreater(rec["last"]["speed_mps"], 0.0)
            self.assertEqual(cmd({"cmd": "record", "on": False})[0], 200)
            self.assertTrue(wait_for(lambda s: not s["record"]["active"], 2.0))

            self.assertTrue(wait_for(lambda s: s["telemetry"]["samples"] >= 1, 2.5), state()["telemetry"])
            csv_status, csv_bytes = request("GET", "/api/telemetry.csv")
            self.assertEqual(csv_status, 200)
            csv_lines = csv_bytes.decode("utf-8").strip().splitlines()
            self.assertGreaterEqual(len(csv_lines), 2, csv_lines)
            self.assertTrue(csv_lines[0].startswith("timestamp,elapsed_s,backend,device,batch2,pipeline_fps,"), csv_lines[0])
            self.assertEqual(cmd({"cmd": "reset_telemetry"})[0], 200)
            self.assertTrue(wait_for(lambda s: s["telemetry"]["samples"] <= 1, 1.5))

            self.assertEqual(cmd({"cmd": "mode", "mode": "crop"})[0], 200)
            self.assertTrue(wait_for(lambda s: s["mode"] == "crop", 2.0))
            self.assertEqual(cmd({"cmd": "mode", "mode": "weed"})[0], 200)

            cmd({"cmd": "boom", "dir": "stop", "press": 42})
            status, reply = cmd({"cmd": "boom", "dir": "raise", "press": 42})
            self.assertEqual((status, reply["key"]), (200, "boom_late"), reply)
            time.sleep(0.5)
            self.assertEqual(state()["boom"], "lowered")

            self.assertEqual(cmd({"cmd": "boom", "dir": "raise"})[0], 200)
            self.assertTrue(wait_for(lambda s: s["boom"] == "moving", 1.0, every=0.05), state()["boom"])
            self.assertTrue(wait_for(lambda s: s["boom"] == "unknown", 1.5, every=0.05),
                            f"boom not stopped: {state()['boom']}")
            self.assertTrue(wait_for(lambda s: s["status"].startswith("Blocked"), 1.0), "raised boom should block")

            self.assertEqual(cmd({"cmd": "enable", "on": False})[0], 200)
            self.assertTrue(wait_for(lambda s: s["status"] == "Off" and not s["switched_on"], 1.5),
                            f"STOP while blocked not shown: {state()['status']}")
            self.assertEqual(cmd({"cmd": "enable", "on": True})[0], 200)
            self.assertTrue(wait_for(lambda s: s["status"].startswith("Blocked") and s["switched_on"], 1.5),
                            f"Start while blocked not shown: {state()['status']}")

            self.assertEqual(cmd({"cmd": "boom", "dir": "lower"})[0], 200)  # hold lower until lowered
            end = time.time() + 4.0
            while time.time() < end and state()["boom"] != "lowered":
                cmd({"cmd": "boom", "dir": "lower"})
                time.sleep(0.2)
            cmd({"cmd": "boom", "dir": "stop"})
            self.assertTrue(wait_for(lambda s: s["status"] == "Spraying", 2.0), state()["status"])
        finally:
            screen.close()

        self.assertTrue(wait_for(lambda s: s["screens"] == 0, 2.0))
        self.assertTrue(wait_for(lambda s: s["status"] == "Off", 3.0), f"still {state()['status']}")

        self.assertEqual(state()["poweroff"], "ready")
        status, reply = cmd({"cmd": "poweroff"})
        self.assertEqual((status, reply["key"]), (200, "poweroff"), reply)
        end = time.time() + 4.0
        while time.time() < end and not os.path.exists(POWEROFF_MARK):
            time.sleep(0.1)
        self.assertTrue(os.path.exists(POWEROFF_MARK), "power-off command did not run")


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    """All nodes must exit cleanly."""

    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15])
        for p in (POWEROFF_MARK, "/tmp/operator_ui_test_records", "/tmp/operator_ui_test_telemetry"):
            if os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
            elif os.path.exists(p):
                os.remove(p)
