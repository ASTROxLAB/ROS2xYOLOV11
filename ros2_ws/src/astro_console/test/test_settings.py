#!/usr/bin/env python3
"""Saved settings: loaded at start, Save writes the file, bad values are refused, Factory reset goes back."""

import http.client
import json
import os
import shutil
import tempfile
import time
import unittest

import launch
import launch_ros.actions
import launch_testing.actions
import launch_testing.asserts
import pytest
from ament_index_python.packages import get_package_share_directory

PORT = 18081
FOLDER = tempfile.mkdtemp(prefix="astro_settings_test_")
SETTINGS = os.path.join(FOLDER, "bench.json")
SAVED = {
    "version": 1,
    "saved_at": "2026-11-27 08:00",
    "rows": [{"zone_id": 1, "x": 0.0, "w": 400.0}, {"zone_id": 2, "x": 400.0, "w": 480.0},
             {"zone_id": 3, "x": 880.0, "w": 400.0}, {"zone_id": 4, "x": 0.0, "w": 426.7},
             {"zone_id": 5, "x": 426.7, "w": 426.6}, {"zone_id": 6, "x": 853.3, "w": 426.7}],
    "nozzles": [{"id": i, "channel": i, "enabled": True} for i in range(1, 7)],
    "lines": [{"camera": 0, "y_ratio": 0.5, "distance_m": 0.8}, {"camera": 1, "y_ratio": 0.65, "distance_m": 0.6}],
}


@pytest.mark.launch_test
def generate_test_description():
    with open(SETTINGS, "w") as f:
        json.dump(SAVED, f)
    profile = os.path.join(get_package_share_directory("astro_sprayer"), "config", "bench_setup.yaml")
    nodes = [
        launch_ros.actions.Node(package="astro_sprayer", executable="spray_logic", name="sprayer_control",
                                parameters=[profile, {"record_dir": FOLDER}]),
        launch_ros.actions.Node(package="astro_sprayer", executable="valve_board", name="fake_valve_board"),
        launch_ros.actions.Node(package="astro_console", executable="web_console", name="web_console",
                                parameters=[profile, {"port": PORT, "settings_file": SETTINGS,
                                                      "telemetry_dir": FOLDER}], output="screen"),
    ]
    return launch.LaunchDescription(nodes + [launch_testing.actions.ReadyToTest()])


def cmd(body):
    conn = http.client.HTTPConnection("localhost", PORT, timeout=5)
    conn.request("POST", "/api/cmd", body=json.dumps(body), headers={"Content-Type": "application/json"})
    r = conn.getresponse()
    data = json.loads(r.read())
    conn.close()
    return r.status, data


def state():
    conn = http.client.HTTPConnection("localhost", PORT, timeout=5)
    conn.request("GET", "/api/state")
    data = json.loads(conn.getresponse().read())
    conn.close()
    return data


def wait_for(condition, timeout_s):
    end = time.time() + timeout_s
    while time.time() < end:
        try:
            if condition(state()):
                return True
        except (ConnectionError, OSError):
            pass
        time.sleep(0.1)
    return False


def saved_file():
    with open(SETTINGS) as f:
        return json.load(f)


class TestSettings(unittest.TestCase):

    def test_save_load_reset(self):
        # 1. starts with the saved file, and the sprayer gets the saved distance
        self.assertTrue(wait_for(lambda s: s["connected"], 15.0), "web_console or sprayer not running")
        s = state()
        self.assertEqual(s["settings"]["source"], "saved")
        self.assertEqual(s["settings"]["saved_at"], "2026-11-27 08:00")
        n2 = next(n for n in s["nozzles"] if n["id"] == 2)
        self.assertEqual((n2["x"], n2["w"]), (400.0, 480.0))
        self.assertEqual(s["lines"][0], {"camera": 0, "y_ratio": 0.5, "distance_m": 0.8})
        self.assertTrue(wait_for(lambda s: s["diag"].get("camera_to_nozzle_m") == "0.800 0.600", 5.0),
                        state()["diag"].get("camera_to_nozzle_m"))

        # 2. save new rows, a nozzle off and new lines
        rows = [dict(r) for r in SAVED["rows"]]
        rows[0]["w"], rows[1]["x"], rows[1]["w"] = 300.0, 300.0, 580.0
        nozzles = [dict(n) for n in SAVED["nozzles"]]
        nozzles[5]["enabled"] = False
        lines = [{"camera": 0, "y_ratio": 0.4, "distance_m": 0.9}, {"camera": 1, "y_ratio": 0.7, "distance_m": 0.55}]
        status, reply = cmd({"cmd": "save_setup", "rows": rows, "nozzles": nozzles, "lines": lines})
        self.assertEqual((status, reply["key"]), (200, "settings_saved"), reply)
        saved = saved_file()
        self.assertEqual(saved["lines"], lines)
        self.assertEqual({r["zone_id"]: (r["x"], r["w"]) for r in saved["rows"]}[2], (300.0, 580.0))
        self.assertFalse(next(n for n in saved["nozzles"] if n["id"] == 6)["enabled"])
        self.assertEqual(state()["settings"]["source"], "saved")
        self.assertTrue(wait_for(lambda s: s["diag"].get("camera_to_nozzle_m") == "0.900 0.550", 5.0),
                        state()["diag"].get("camera_to_nozzle_m"))

        # 3. bad values are refused and the file stays the same
        for bad in (
            {"lines": [{"camera": 0, "y_ratio": 0.99, "distance_m": 0.9}, lines[1]]},  # line below the image
            {"lines": [{"camera": 0, "y_ratio": 0.4, "distance_m": 0.02}, lines[1]]},  # too close to the nozzles
            {"rows": rows[:5]},  # one row missing
            {"rows": [dict(rows[0], w=2000.0)] + rows[1:]},  # strip leaves the image
        ):
            body = {"cmd": "save_setup", "rows": rows, "nozzles": nozzles, "lines": lines, **bad}
            self.assertEqual(cmd(body)[0], 400, bad)
        self.assertEqual(saved_file()["lines"], lines)

        # 4. factory reset: file kept as .bak, profile values back
        status, reply = cmd({"cmd": "reset_config"})
        self.assertEqual((status, reply["key"]), (200, "config_reset"), reply)
        self.assertFalse(os.path.exists(SETTINGS))
        self.assertTrue(os.path.exists(SETTINGS + ".bak"))
        s = state()
        self.assertEqual(s["settings"]["source"], "factory")
        self.assertEqual(s["lines"][0], {"camera": 0, "y_ratio": 0.65, "distance_m": 0.6})
        self.assertTrue(wait_for(lambda s: s["diag"].get("camera_to_nozzle_m") == "0.600 0.600", 5.0),
                        state()["diag"].get("camera_to_nozzle_m"))


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):

    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -15])
        shutil.rmtree(FOLDER, ignore_errors=True)
