#!/usr/bin/env python3
"""Web app for the sprayer, served to a tablet or phone over the tractor Wi-Fi (works offline).

GET  /            the page (web/)
GET  /api/events  state as server-sent events
POST /api/cmd     commands, see COMMANDS
GET  /frame.jpg   newest picture of a camera (long poll, so slow Wi-Fi does not build up delay)

The boom only moves while its button is held, spraying is switched off when no screen is left,
and the computer can only be turned off when allow_poweroff is set and spraying is off.
"""

from collections import deque
import json
import math
import os
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import rclpy
from ament_index_python.packages import get_package_share_directory
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from sprayer_msgs.msg import (
    NozzleZone,
    NozzleZoneArray,
    SolenoidChannel,
    SolenoidMap,
    SprayRecord,
    SprayTargetArray,
    TriggerLine,
    TriggerLineArray,
    ValveCommand,
)
from std_msgs.msg import Bool, String, UInt8, UInt32

from astro_console import hw_telemetry, settings_store

BOOM_NAMES = {0: "unknown", 1: "raised", 2: "lowered", 3: "moving", 4: "fault"}
BOOM_CMD = {"stop": 0, "raise": 1, "lower": 2}
MAX_CHANNELS = 24
LINE_RANGE = (0.10, 0.95)  # trigger line height, fraction of the image
DISTANCE_RANGE = (0.05, 5.0)  # trigger line to nozzles, m
STREAM_TIMEOUT_S = 3.0  # a screen that stops acknowledging data for this long is gone
COMMANDS = (
    "enable",
    "mode",
    "boom",
    "record",
    "test_nozzle",
    "reset_job",
    "poweroff",
    "set_solenoid_map",
    "set_nozzle_zones",
    "set_nozzle_config",
    "save_setup",
    "reset_config",
    "reset_telemetry",
)
WEB_TYPES = {".html": "text/html; charset=utf-8",
             ".css": "text/css; charset=utf-8",
             ".js": "text/javascript; charset=utf-8"}
WEB_PATH = re.compile(r"(/[A-Za-z0-9_-]+)+\.(html|css|js)")  # no "..", no hidden names, nothing else served
CAPTIVE_PATHS = frozenset((
    "/generate_204",
    "/gen_204",
    "/hotspot-detect.html",
    "/library/test/success.html",
    "/connecttest.txt",
    "/ncsi.txt",
    "/redirect",
    "/canonical.html",
    "/success.txt",
    "/check_network_status.txt",
))


class OperatorUi(Node):
    """Keeps the operator state and turns app commands into /sprayer/* messages."""

    def __init__(self):
        super().__init__("web_console")
        self.host = self.declare_parameter("host", "0.0.0.0").value
        self.port = int(self.declare_parameter("port", 8080).value)
        self.access_code = str(self.declare_parameter("access_code", "").value)
        self.stop_on_ui_loss = bool(self.declare_parameter("stop_on_ui_loss", True).value)
        self.ui_loss_timeout_s = float(self.declare_parameter("ui_loss_timeout_s", 5.0).value)
        self.boom_hold_s = float(self.declare_parameter("boom_hold_s", 0.6).value)
        self.tractor_name = str(self.declare_parameter("tractor_name", "tractor").value)
        self.profile_measured = bool(self.declare_parameter("profile_measured", False).value)
        self.support_contact = str(self.declare_parameter("support_contact", "").value)
        self.allow_poweroff = bool(self.declare_parameter("allow_poweroff", False).value)
        self.poweroff_command = shlex.split(str(self.declare_parameter(
            "poweroff_command", "sudo -n /usr/bin/systemctl poweroff").value))
        self.poweroff = self.poweroff_status()
        ids = list(self.declare_parameter("nozzle_ids", [0]).value)
        cams = list(self.declare_parameter("nozzle_camera", [0]).value)
        chans = list(self.declare_parameter("nozzle_channel", [0]).value)
        xs = list(self.declare_parameter("nozzle_x_start_px", [0.0]).value)
        ws = list(self.declare_parameter("nozzle_width_px", [0.0]).value)
        zones = list(self.declare_parameter("nozzle_zone", [0]).value)  # row of each nozzle
        if zones == [0]:
            zones = ids
        self.image_width_px = float(self.declare_parameter("image_width_px", 1280.0).value)
        if not (len(ids) == len(cams) == len(chans) == len(xs) == len(ws) == len(zones)) or ids == [0]:
            raise RuntimeError("web_console needs nozzle_ids, nozzle_camera, nozzle_channel, nozzle_x_start_px and "
                               "nozzle_width_px (and nozzle_zone if used) of the same length: load the tractor profile")
        self.profile_nozzles = [
            {"id": int(i), "zone_id": int(z), "camera": int(c), "channel": int(ch),
             "x": float(x), "w": float(w), "enabled": True}
            for i, z, c, ch, x, w in zip(ids, zones, cams, chans, xs, ws)
        ]
        self.nozzles = [dict(n) for n in self.profile_nozzles]
        self.app_zones = None  # latest NozzleZoneArray layout, or None (profile)
        self.app_map = None  # latest SolenoidMap channel override, or None (profile)
        self.config_rev = 0
        num_cams_param = int(self.declare_parameter("num_cameras", 0).value)
        self.num_cameras = num_cams_param if num_cams_param > 0 else max(n["camera"] for n in self.nozzles) + 1
        sides = list(self.declare_parameter("camera_side", ["left", "right"]).value)
        if len(sides) < self.num_cameras or any(v not in ("left", "right", "center") for v in sides):
            raise RuntimeError(f"camera_side needs {self.num_cameras} values, each left / right / center")
        self.cameras = [{"id": c, "side": sides[c]} for c in range(self.num_cameras)]
        err = self._validate_nozzles(self.profile_nozzles)
        if err:
            raise RuntimeError(f"tractor profile: {err}")

        # trigger line per camera: height from the vision profile, distance from the sprayer profile
        line = float(self.declare_parameter("trigger_line_ratio", 0.65).value)
        dists = list(self.declare_parameter("camera_to_nozzle_m", [0.0]).value)
        self.spray_length_m = float(self.declare_parameter("spray_length_m", 0.10).value)
        if len(dists) != self.num_cameras:
            raise RuntimeError(f"camera_to_nozzle_m needs {self.num_cameras} values")
        self.factory_lines = [{"camera": c, "y_ratio": line, "distance_m": float(dists[c])}
                              for c in range(self.num_cameras)]
        err = self._validate_lines(self.factory_lines)
        if err:
            raise RuntimeError(f"tractor profile: {err}")
        self.lines = [dict(x) for x in self.factory_lines]

        # saved settings: "factory", "saved" or "unsaved" (applied but not in the file)
        self.settings_file = os.path.expanduser(str(self.declare_parameter("settings_file", "").value))
        self.settings_source = "factory"
        self.saved_at = None
        self.settings_warning = ""
        self.telemetry_dir = os.path.expanduser(
            str(self.declare_parameter("telemetry_dir", "~/sprayer_logs/telemetry").value)
        )
        self.telemetry = hw_telemetry.TelemetryLogger(self.telemetry_dir, self.tractor_name)
        self.vision_telemetry = None
        self.vision_telemetry_time = 0.0

        self.lock = threading.Lock()
        self.changed = threading.Condition(self.lock)
        self.frame_cond = threading.Condition()
        self.jpegs = {}  # camera -> newest JPEG bytes
        self.jpeg_time = {}  # camera -> time.monotonic() of that JPEG
        self.jpeg_seq = {}  # camera -> picture counter
        self.screens = 0
        self.no_client_since = time.monotonic()
        self.switched_on_by_app = False
        self.was_switched_on = False
        self.boom_hold = None  # (direction, until monotonic)
        self.boom_stopped_presses = deque(maxlen=64)
        self.s = {  # state shown in the app; protected by self.lock
            "status": "", "spraying": False, "boom": "unknown", "recording": "idle", "open_mask": 0,
            "mode": None, "diag": {}, "diag_level": None, "diag_time": 0.0, "vision_times": [],
            "last_valve_time": None, "last_valve_mask": 0,
            "record_count": 0, "record_detections": 0, "record_last": None,
        }
        self.reset_job_locked()

        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        command = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        sensor = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.pub_enable = self.create_publisher(Bool, "/sprayer/enable", command)
        self.pub_mode = self.create_publisher(UInt8, "/sprayer/target_mode", latched)
        self.pub_boom = self.create_publisher(UInt8, "/sprayer/boom/command", command)
        self.pub_record = self.create_publisher(Bool, "/sprayer/record/enable", command)
        self.pub_test = self.create_publisher(UInt8, "/sprayer/test_nozzle", command)
        self.pub_solenoid_map = self.create_publisher(SolenoidMap, "/sprayer/config/solenoid_map", latched)
        self.pub_nozzle_zones = self.create_publisher(NozzleZoneArray, "/sprayer/config/nozzle_zones", latched)
        self.pub_lines = self.create_publisher(TriggerLineArray, "/sprayer/config/trigger_lines", latched)

        self.create_subscription(Bool, "/sprayer/enable_state", lambda m: self.set("spraying", m.data), latched)
        self.create_subscription(String, "/sprayer/status_text", lambda m: self.set("status", m.data), latched)
        self.create_subscription(UInt8, "/sprayer/boom/state", lambda m: self.set("boom", BOOM_NAMES.get(m.data, "unknown")), latched)
        self.create_subscription(String, "/sprayer/record/status", self.on_record_status, latched)
        self.create_subscription(SprayRecord, "/sprayer/record/data", self.on_record_data, command)
        self.create_subscription(UInt8, "/sprayer/target_mode", self.on_mode, latched)
        self.create_subscription(SolenoidMap, "/sprayer/config/solenoid_map", self.on_solenoid_map, latched)
        self.create_subscription(NozzleZoneArray, "/sprayer/config/nozzle_zones", self.on_nozzle_zones, latched)
        self.create_subscription(UInt32, "/sprayer/solenoid/state", lambda m: self.set("open_mask", m.data), sensor)
        self.create_subscription(DiagnosticArray, "/diagnostics", self.on_diagnostics, 10)
        self.create_subscription(SprayTargetArray, "/sprayer/targets", self.on_targets,
                                 QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(ValveCommand, "/sprayer/hw/valve_cmd", self.on_valves, command)
        # depth 10, otherwise camera 2 overwrites camera 1
        self.create_subscription(CompressedImage, "/astro/camera_view/compressed", self.on_view,
                                 QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_subscription(String, "/astro/telemetry", self.on_vision_telemetry, 10)
        self.create_timer(0.1, self.on_timer)
        self.create_timer(1.0, self.on_telemetry_timer)
        self._load_settings()

        if not self.access_code:
            self.get_logger().warning("No access_code set: anyone on the tractor Wi-Fi can send commands.")

    # ROS inputs

    def set(self, key, value):
        with self.lock:
            self.s[key] = value
            self.changed.notify_all()

    def on_mode(self, m):
        self.set("mode", "crop" if m.data == 1 else "weed")

    def on_record_status(self, m):
        with self.lock:
            prev = self.s["recording"]
            self.s["recording"] = m.data
            # new recording session: reset the summary
            if m.data not in ("idle", "") and not m.data.startswith("error") and m.data != prev:
                self.s["record_count"] = 0
                self.s["record_detections"] = 0
                self.s["record_last"] = None
            self.changed.notify_all()

    def on_record_data(self, m):
        with self.lock:
            self.s["record_count"] += 1
            self.s["record_detections"] += int(m.detection_count)
            self.s["record_last"] = {
                "target_mode": "crop" if m.target_mode == 1 else "weed",
                "spraying_enabled": bool(m.spraying_enabled),
                "boom_state": BOOM_NAMES.get(m.boom_state, "unknown"),
                "solenoid_bitmask": int(m.solenoid_bitmask),
                "speed_mps": round(float(m.speed_mps), 3),
                "detection_count": int(m.detection_count),
            }
            self.changed.notify_all()

    def on_solenoid_map(self, m):
        with self.lock:
            self.app_map = [
                {"nozzle_id": int(c.nozzle_id), "channel": int(c.channel), "enabled": bool(c.enabled)}
                for c in m.channels
            ]
            self._rebuild_layout_locked()

    def on_nozzle_zones(self, m):
        with self.lock:
            self.app_zones = [
                {
                    "id": int(z.nozzle_id),
                    "zone_id": int(z.zone_id),
                    "camera": int(z.camera_id),
                    "x": round(float(z.zone_start_x), 2),  # float32 in the message
                    "w": round(float(z.zone_width), 2),
                }
                for z in m.zones
            ]
            self._rebuild_layout_locked()

    def _rebuild_layout_locked(self):
        # app zones and channels on top of the profile, same as sprayer_control.applyLayout
        if self.app_zones is not None:
            layout = [
                {"id": z["id"], "zone_id": z["zone_id"], "camera": z["camera"],
                 "x": z["x"], "w": z["w"], "channel": 0, "enabled": True}
                for z in self.app_zones
            ]
        else:
            layout = [dict(n) for n in self.profile_nozzles]
        if self.app_map is not None:
            by_id = {c["nozzle_id"]: c for c in self.app_map}
            for n in layout:
                c = by_id.get(n["id"])
                n["channel"] = c["channel"] if c else 0
                n["enabled"] = c["enabled"] if c else False
        elif self.app_zones is not None:
            by_id = {p["id"]: p for p in self.profile_nozzles}
            for n in layout:
                if n["id"] in by_id:
                    n["channel"] = by_id[n["id"]]["channel"]
        if self._validate_nozzles(layout):
            return  # invalid, keep the old one (sprayer_control rejects it too)
        if layout != self.nozzles:
            self.nozzles = layout
            self.config_rev += 1
        self.changed.notify_all()

    def _validate_nozzles(self, layout):
        # same rules as astro_sprayer::validateNozzles, returns "" when ok
        if not layout:
            return "no nozzles configured"
        if len(layout) > MAX_CHANNELS:
            return f"more than {MAX_CHANNELS} nozzles"
        ids = set()
        channels = set()
        rows = {}
        for n in layout:
            nid = n["id"]
            who = f"nozzle {nid}: "
            if not (1 <= nid <= MAX_CHANNELS):
                return who + f"id must be 1..{MAX_CHANNELS}"
            if nid in ids:
                return who + "id used twice"
            ids.add(nid)
            if not (0 <= n["zone_id"] <= 255):
                return who + "zone_id must be 0..255"
            row = rows.setdefault(n["zone_id"], n)  # nozzles of one row spray the same strip
            if (row["camera"] != n["camera"] or abs(row["x"] - n["x"]) > 0.05
                    or abs(row["w"] - n["w"]) > 0.05):
                return who + f"row {n['zone_id']} has different strips"
            if not (0 <= n["camera"] < self.num_cameras):
                return who + f"camera_id must be 0..{self.num_cameras - 1}"
            if not (math.isfinite(n["x"]) and math.isfinite(n["w"]) and n["w"] > 0.0):
                return who + "width must be > 0"
            if n["x"] < 0.0 or n["x"] + n["w"] > self.image_width_px + 0.5:
                return who + f"strip leaves the image (0..{int(self.image_width_px)} px)"
            ch = n["channel"]
            if not (0 <= ch <= MAX_CHANNELS):
                return who + f"channel must be 1..{MAX_CHANNELS} (0 = not wired)"
            if ch > 0:
                if ch in channels:
                    return who + f"channel {ch} is used by two nozzles"
                channels.add(ch)
        return ""

    def _publish_zones_locked(self, layout):
        msg = NozzleZoneArray()
        for n in layout:
            z = NozzleZone()
            z.nozzle_id = int(n["id"])
            z.zone_id = int(n["zone_id"])
            z.camera_id = int(n["camera"])
            z.zone_start_x = float(n["x"])
            z.zone_width = float(n["w"])
            msg.zones.append(z)
        self.app_zones = [
            {"id": n["id"], "zone_id": n["zone_id"], "camera": n["camera"], "x": n["x"], "w": n["w"]}
            for n in layout
        ]
        self.pub_nozzle_zones.publish(msg)

    def _publish_map_locked(self, layout):
        msg = SolenoidMap()
        for n in layout:
            c = SolenoidChannel()
            c.nozzle_id = int(n["id"])
            c.channel = int(n["channel"])
            c.enabled = bool(n["enabled"])
            msg.channels.append(c)
        self.app_map = [
            {"nozzle_id": n["id"], "channel": n["channel"], "enabled": n["enabled"]}
            for n in layout
        ]
        self.pub_solenoid_map.publish(msg)

    def _validate_lines(self, lines):
        if sorted(x["camera"] for x in lines) != list(range(self.num_cameras)):
            return f"need one trigger line per camera ({self.num_cameras})"
        lo, hi = LINE_RANGE
        dmin, dmax = DISTANCE_RANGE
        for x in lines:
            cam = f"camera {x['camera'] + 1}: "
            if not (math.isfinite(x["y_ratio"]) and lo <= x["y_ratio"] <= hi):
                return cam + f"trigger line must be between {lo:.0%} and {hi:.0%} of the image"
            if not (math.isfinite(x["distance_m"]) and dmin <= x["distance_m"] <= dmax):
                return cam + f"distance must be {dmin} - {dmax} m"
            if x["distance_m"] <= self.spray_length_m / 2:
                return cam + f"distance must be longer than {self.spray_length_m / 2:.2f} m"
        return ""

    def _publish_lines_locked(self, lines):
        msg = TriggerLineArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.lines = [TriggerLine(camera_id=x["camera"], y_ratio=float(x["y_ratio"]),
                                 distance_to_nozzle_m=float(x["distance_m"])) for x in lines]
        self.pub_lines.publish(msg)
        if lines != self.lines:
            self.lines = [dict(x) for x in lines]
            self.config_rev += 1

    def _apply_locked(self, layout, lines):
        self._publish_zones_locked(layout)
        self._publish_map_locked(layout)
        self._publish_lines_locked(lines)
        self._rebuild_layout_locked()

    def _parse_setup(self, data):
        """Rows, nozzles and lines from a save_setup command or the settings file -> (error, layout, lines)."""
        rows, nozzles, lines = data.get("rows"), data.get("nozzles"), data.get("lines")
        if not all(isinstance(v, list) for v in (rows, nozzles, lines)):
            return "rows, nozzles and lines must be lists", None, None
        strips = {}
        for r in rows:
            zid = _strict_int(r.get("zone_id")) if isinstance(r, dict) else None
            x, w = (_strict_float(r.get("x")), _strict_float(r.get("w"))) if isinstance(r, dict) else (None, None)
            if zid is None or x is None or w is None or zid in strips:
                return "each row needs zone_id, x and w", None, None
            strips[zid] = (round(x, 2), round(w, 2))
        settings = {}
        for n in nozzles:
            nid = _strict_int(n.get("id")) if isinstance(n, dict) else None
            ch = _strict_int(n.get("channel")) if isinstance(n, dict) else None
            en = n.get("enabled") if isinstance(n, dict) else None
            if nid is None or ch is None or not isinstance(en, bool) or nid in settings:
                return "each nozzle needs id, channel and enabled", None, None
            settings[nid] = (ch, en)
        if set(strips) != {p["zone_id"] for p in self.profile_nozzles}:
            return "rows do not match the tractor profile", None, None
        if set(settings) != {p["id"] for p in self.profile_nozzles}:
            return "nozzles do not match the tractor profile", None, None
        layout = []
        for p in self.profile_nozzles:
            x, w = strips[p["zone_id"]]
            ch, en = settings[p["id"]]
            layout.append({**p, "x": x, "w": w, "channel": ch, "enabled": en})
        parsed = []
        for x in lines:
            cam = _strict_int(x.get("camera")) if isinstance(x, dict) else None
            y = _strict_float(x.get("y_ratio")) if isinstance(x, dict) else None
            d = _strict_float(x.get("distance_m")) if isinstance(x, dict) else None
            if cam is None or y is None or d is None:
                return "each line needs camera, y_ratio and distance_m", None, None
            parsed.append({"camera": cam, "y_ratio": round(y, 4), "distance_m": round(d, 3)})
        parsed.sort(key=lambda x: x["camera"])
        err = self._validate_nozzles(layout) or self._validate_lines(parsed)
        return err, layout, parsed

    def _setup_json(self):
        rows = {}
        for n in self.nozzles:
            rows.setdefault(n["zone_id"], {"zone_id": n["zone_id"], "x": n["x"], "w": n["w"]})
        return {
            "tractor": self.tractor_name,
            "saved_at": time.strftime("%Y-%m-%d %H:%M"),
            "rows": list(rows.values()),
            "nozzles": [{"id": n["id"], "channel": n["channel"], "enabled": n["enabled"]} for n in self.nozzles],
            "lines": self.lines,
        }

    def _load_settings(self):
        data, warning = settings_store.load(self.settings_file)
        layout, lines = self.profile_nozzles, self.factory_lines
        if data is not None:
            err, saved_layout, saved_lines = self._parse_setup(data)
            if err:
                warning = f"saved settings not used ({err})"
            else:
                layout, lines = saved_layout, saved_lines
                self.settings_source = "saved"
                self.saved_at = data.get("saved_at")
        if warning:
            self.settings_warning = warning
            self.get_logger().warning(f"{warning}: using the tractor profile")
        with self.lock:
            self._apply_locked([dict(n) for n in layout], [dict(x) for x in lines])
        self.get_logger().info(f"Settings: {self.settings_source}"
                               + (f" ({self.settings_file})" if self.settings_source == "saved" else ""))

    def on_diagnostics(self, m):
        for st in m.status:
            if st.name == "sprayer_control":
                with self.lock:
                    self.s["diag"] = {kv.key: kv.value for kv in st.values}
                    self.s["diag_level"] = int.from_bytes(st.level, "little") if isinstance(st.level, bytes) else int(st.level)
                    self.s["diag_time"] = time.monotonic()
                    self.s["diag_message"] = st.message

    def on_targets(self, m):
        now = time.monotonic()
        with self.lock:
            times = self.s["vision_times"]
            times.append(now)
            while times and now - times[0] > 1.0:
                times.pop(0)
            self.job["targets"] += len(m.targets)

    def on_valves(self, m):
        # open time and number of openings per nozzle
        now = time.monotonic()
        with self.lock:
            last_t, last_mask = self.s["last_valve_time"], self.s["last_valve_mask"]
            if last_t is not None and self.s["spraying"]:
                dt = min(now - last_t, 0.1)  # a gap counts at most 0.1 s
                self.job["active_s"] += dt
                self.job["open_s"] += dt * sum(
                    1 for n in self.nozzles if n["channel"] > 0 and last_mask & (1 << (n["channel"] - 1))
                )
            if self.s["spraying"]:
                rising = m.open_mask & ~last_mask
                for n in self.nozzles:
                    if n["channel"] > 0 and rising & (1 << (n["channel"] - 1)):
                        self.job["sprays"][n["id"]] = self.job["sprays"].get(n["id"], 0) + 1
            self.s["last_valve_time"], self.s["last_valve_mask"] = now, m.open_mask

    def on_view(self, m):
        # newest JPEG per camera, frame_id ends with the camera number (astro_cam1)
        digits = re.search(r"(\d+)$", m.header.frame_id)
        if not digits or int(digits.group(1)) >= self.num_cameras:
            self.get_logger().warning(f"camera view with frame_id '{m.header.frame_id}' ignored",
                                      throttle_duration_sec=10.0)
            return
        with self.frame_cond:
            cam = int(digits.group(1))
            self.jpegs[cam] = bytes(m.data)
            self.jpeg_time[cam] = time.monotonic()
            self.jpeg_seq[cam] = self.jpeg_seq.get(cam, 0) + 1
            self.frame_cond.notify_all()

    def on_vision_telemetry(self, m):
        try:
            data = json.loads(m.data)
        except (TypeError, ValueError):
            return
        if not isinstance(data, dict):
            return
        with self.lock:
            self.vision_telemetry = data
            self.vision_telemetry_time = time.monotonic()

    def on_telemetry_timer(self):
        now = time.monotonic()
        with self.lock:
            v_msg = self.vision_telemetry if (self.vision_telemetry and now - self.vision_telemetry_time <= 3.0) else None
            vision_fps = len([t for t in self.s["vision_times"] if now - t <= 1.0])
            mode = self.s["mode"] or self.s["diag"].get("target_mode", "weed")
            self.telemetry.tick(v_msg, fallback_fps=vision_fps, spraying=bool(self.s["spraying"]), mode=mode)
            self.changed.notify_all()

    def on_timer(self):
        now = time.monotonic()
        with self.lock:
            hold = self.boom_hold
            if hold and now > hold[1]:
                self.boom_hold = None
                self.pub_boom.publish(UInt8(data=BOOM_CMD["stop"]))
                self.get_logger().info("Boom button released or screen lost: STOP sent.")
            switched_on = self.s["status"] not in ("", "Off")
            if self.was_switched_on and not switched_on:
                self.switched_on_by_app = False  # switched off somewhere else
            self.was_switched_on = switched_on
            if (self.stop_on_ui_loss and self.switched_on_by_app and self.screens == 0
                    and now - self.no_client_since > self.ui_loss_timeout_s):
                self.pub_enable.publish(Bool(data=False))
                self.switched_on_by_app = False
                self.get_logger().warning(f"No operator screen for {self.ui_loss_timeout_s:.0f} s: spraying switched OFF.")
            self.changed.notify_all()  # SSE heartbeat

    # job counters

    def reset_job_locked(self):
        d = self.s.get("diag", {})
        self.job = {"start": time.time(), "targets": 0, "sprays": {}, "active_s": 0.0, "open_s": 0.0,
                    "base": {k: _int(d.get(k)) for k in ("count_late", "count_missed", "count_scheduled")}}

    # app commands

    def command(self, body):
        """Run one app command, returns (http status, key, message). The page translates the key."""
        cmd = body.get("cmd")
        if cmd not in COMMANDS:
            return HTTPStatus.BAD_REQUEST, "bad", f"unknown command {cmd!r}"
        with self.lock:
            if cmd == "enable":
                on = body.get("on")
                if not isinstance(on, bool):
                    return HTTPStatus.BAD_REQUEST, "bad", "enable needs on: true/false"
                self.pub_enable.publish(Bool(data=on))
                self.switched_on_by_app = on
                if on and self.screens == 0:
                    self.no_client_since = time.monotonic()  # grace period starts now
                self.get_logger().info(f"App: spraying {'ON' if on else 'OFF'}.")
                return HTTPStatus.OK, ("on" if on else "off"), ("switching on" if on else "switched off")
            if cmd == "mode":
                mode = body.get("mode")
                if mode not in ("weed", "crop"):
                    return HTTPStatus.BAD_REQUEST, "bad", "mode must be weed or crop"
                self.pub_mode.publish(UInt8(data=1 if mode == "crop" else 0))
                self.get_logger().info(f"App: target mode {mode}.")
                return HTTPStatus.OK, f"mode_{mode}", f"spraying {mode}s"
            if cmd == "boom":
                direction = body.get("dir")
                if direction not in BOOM_CMD:
                    return HTTPStatus.BAD_REQUEST, "bad", "dir must be raise, lower or stop"
                press = body.get("press")
                if press is not None and _strict_int(press) is None:
                    return HTTPStatus.BAD_REQUEST, "bad", "press must be an integer"
                if direction == "stop":
                    if press is not None:
                        self.boom_stopped_presses.append(press)
                    self.boom_hold = None
                    self.pub_boom.publish(UInt8(data=BOOM_CMD["stop"]))
                    return HTTPStatus.OK, "boom_stop", "boom stopped"
                if press is not None and press in self.boom_stopped_presses:
                    return HTTPStatus.OK, "boom_late", "late boom request after release: ignored"
                if not self.boom_hold or self.boom_hold[0] != direction:
                    self.pub_boom.publish(UInt8(data=BOOM_CMD[direction]))
                self.boom_hold = (direction, time.monotonic() + self.boom_hold_s)
                return HTTPStatus.OK, "boom_move", f"boom {direction}"
            if cmd == "record":
                on = body.get("on")
                if not isinstance(on, bool):
                    return HTTPStatus.BAD_REQUEST, "bad", "record needs on: true/false"
                self.pub_record.publish(Bool(data=on))
                return HTTPStatus.OK, ("record_on" if on else "record_off"), ("recording" if on else "recording stopped")
            if cmd == "test_nozzle":
                nozzle = body.get("nozzle")
                target = next((n for n in self.nozzles if n["id"] == nozzle), None)
                if target is None:
                    return HTTPStatus.BAD_REQUEST, "bad", f"no nozzle {nozzle!r}"
                if self.s["status"] not in ("", "Off"):
                    return HTTPStatus.CONFLICT, "switch_off_first", "switch spraying off before testing a nozzle"
                if not target["enabled"] or target["channel"] <= 0:
                    return HTTPStatus.CONFLICT, "nozzle_disabled", f"nozzle {nozzle} is disabled or not wired"
                self.pub_test.publish(UInt8(data=int(nozzle)))
                return HTTPStatus.OK, "test", f"testing nozzle {nozzle}"
            if cmd == "set_solenoid_map":
                if self.s["status"] not in ("", "Off"):
                    return HTTPStatus.CONFLICT, "switch_off_first", "switch spraying off before changing nozzle settings"
                items = body.get("channels")
                if not isinstance(items, list) or not items or len(items) > MAX_CHANNELS:
                    return HTTPStatus.BAD_REQUEST, "bad", f"channels must be a list of 1..{MAX_CHANNELS} entries"
                parsed_map = []
                seen_ids = set()
                for item in items:
                    if not isinstance(item, dict):
                        return HTTPStatus.BAD_REQUEST, "bad", "each channel entry must be an object"
                    nid = _strict_int(item.get("nozzle_id"))
                    ch = _strict_int(item.get("channel"))
                    en = item.get("enabled")
                    if nid is None or ch is None or not isinstance(en, bool):
                        return HTTPStatus.BAD_REQUEST, "bad", "channel entry needs integer nozzle_id, channel and boolean enabled"
                    if not (1 <= nid <= MAX_CHANNELS) or nid in seen_ids:
                        return HTTPStatus.BAD_REQUEST, "bad", f"invalid or duplicate nozzle_id {nid}"
                    seen_ids.add(nid)
                    parsed_map.append({"nozzle_id": nid, "channel": ch, "enabled": en})
                by_id = {c["nozzle_id"]: c for c in parsed_map}
                layout = [dict(n) for n in self.nozzles]
                for n in layout:
                    c = by_id.get(n["id"])
                    n["channel"] = c["channel"] if c else 0
                    n["enabled"] = c["enabled"] if c else False
                err = self._validate_nozzles(layout)
                if err:
                    return HTTPStatus.BAD_REQUEST, "bad", err
                self._publish_map_locked(layout)
                self._rebuild_layout_locked()
                self.settings_source = "unsaved"
                self.get_logger().info(f"App: solenoid map updated ({len(layout)} nozzles).")
                return HTTPStatus.OK, "config_applied", "solenoid map applied (not saved)"
            if cmd == "set_nozzle_zones":
                if self.s["status"] not in ("", "Off"):
                    return HTTPStatus.CONFLICT, "switch_off_first", "switch spraying off before changing nozzle settings"
                items = body.get("zones")
                if not isinstance(items, list) or not items or len(items) > MAX_CHANNELS:
                    return HTTPStatus.BAD_REQUEST, "bad", f"zones must be a list of 1..{MAX_CHANNELS} entries"
                cur_by_id = {n["id"]: n for n in self.nozzles}
                layout = []
                for item in items:
                    if not isinstance(item, dict):
                        return HTTPStatus.BAD_REQUEST, "bad", "each zone entry must be an object"
                    nid = _strict_int(item.get("nozzle_id"))
                    zid = _strict_int(item.get("zone_id", nid))
                    cam = _strict_int(item.get("camera_id", 0))
                    x = _strict_float(item.get("zone_start_x"))
                    w = _strict_float(item.get("zone_width"))
                    if nid is None or zid is None or cam is None or x is None or w is None:
                        return HTTPStatus.BAD_REQUEST, "bad", "zone entry needs nozzle_id, zone_id, camera_id, zone_start_x, zone_width"
                    prev = cur_by_id.get(nid)
                    layout.append({
                        "id": nid, "zone_id": zid, "camera": cam, "x": x, "w": w,
                        "channel": prev["channel"] if prev else 0,
                        "enabled": prev["enabled"] if prev else False,
                    })
                err = self._validate_nozzles(layout)
                if err:
                    return HTTPStatus.BAD_REQUEST, "bad", err
                self._publish_zones_locked(layout)
                self._rebuild_layout_locked()
                self.settings_source = "unsaved"
                self.get_logger().info(f"App: nozzle zones updated ({len(layout)} nozzles).")
                return HTTPStatus.OK, "config_applied", "nozzle zones applied (not saved)"
            if cmd == "set_nozzle_config":
                if self.s["status"] not in ("", "Off"):
                    return HTTPStatus.CONFLICT, "switch_off_first", "switch spraying off before changing nozzle settings"
                items = body.get("nozzles")
                if not isinstance(items, list) or not items or len(items) > MAX_CHANNELS:
                    return HTTPStatus.BAD_REQUEST, "bad", f"nozzles must be a list of 1..{MAX_CHANNELS} entries"
                layout = []
                for item in items:
                    if not isinstance(item, dict):
                        return HTTPStatus.BAD_REQUEST, "bad", "each nozzle entry must be an object"
                    nid = _strict_int(item.get("id", item.get("nozzle_id")))
                    zid = _strict_int(item.get("zone_id", nid))
                    cam = _strict_int(item.get("camera", item.get("camera_id", 0)))
                    ch = _strict_int(item.get("channel"))
                    en = item.get("enabled")
                    x = _strict_float(item.get("x", item.get("zone_start_x")))
                    w = _strict_float(item.get("w", item.get("zone_width")))
                    if (nid is None or zid is None or cam is None or ch is None
                            or not isinstance(en, bool) or x is None or w is None):
                        return HTTPStatus.BAD_REQUEST, "bad", "invalid nozzle entry fields"
                    layout.append({
                        "id": nid, "zone_id": zid, "camera": cam, "channel": ch,
                        "enabled": en, "x": x, "w": w,
                    })
                err = self._validate_nozzles(layout)
                if err:
                    return HTTPStatus.BAD_REQUEST, "bad", err
                self._publish_zones_locked(layout)
                self._publish_map_locked(layout)
                self._rebuild_layout_locked()
                self.settings_source = "unsaved"
                self.get_logger().info(f"App: nozzle configuration updated ({len(layout)} nozzles).")
                return HTTPStatus.OK, "config_applied", "nozzle settings applied (not saved)"
            if cmd == "save_setup":
                if self.s["status"] not in ("", "Off"):
                    return HTTPStatus.CONFLICT, "switch_off_first", "switch spraying off before changing settings"
                err, layout, lines = self._parse_setup(body)
                if err:
                    return HTTPStatus.BAD_REQUEST, "bad", err
                self._apply_locked(layout, lines)
                if not self.settings_file:
                    self.settings_source = "unsaved"
                    return HTTPStatus.OK, "applied_only", "settings applied, not saved (no settings_file)"
                data = self._setup_json()
                try:
                    settings_store.save(self.settings_file, data)
                except OSError as e:
                    self.settings_source = "unsaved"
                    self.get_logger().error(f"Saving settings failed: {e}")
                    return HTTPStatus.INTERNAL_SERVER_ERROR, "save_failed", f"settings applied but not saved: {e}"
                self.settings_source, self.saved_at, self.settings_warning = "saved", data["saved_at"], ""
                self.get_logger().info(f"App: settings saved to {self.settings_file}")
                return HTTPStatus.OK, "settings_saved", "settings saved"
            if cmd == "reset_config":
                if self.s["status"] not in ("", "Off"):
                    return HTTPStatus.CONFLICT, "switch_off_first", "switch spraying off before a factory reset"
                try:
                    settings_store.reset(self.settings_file)
                except OSError as e:
                    return HTTPStatus.INTERNAL_SERVER_ERROR, "reset_failed", f"factory reset failed: {e}"
                self._apply_locked([dict(n) for n in self.profile_nozzles], [dict(x) for x in self.factory_lines])
                self.settings_source, self.saved_at, self.settings_warning = "factory", None, ""
                self.get_logger().info("App: factory reset")
                return HTTPStatus.OK, "config_reset", "factory settings restored"
            if cmd == "reset_job":
                self.reset_job_locked()
                return HTTPStatus.OK, "new_job", "new job started"
            if cmd == "reset_telemetry":
                self.telemetry.reset()
                self.changed.notify_all()
                return HTTPStatus.OK, "telemetry_reset", "new telemetry log started"
            if cmd == "poweroff":
                if self.poweroff != "ready":
                    return (HTTPStatus.CONFLICT, f"poweroff_{self.poweroff}",
                            "turning off is not enabled on this computer" if self.poweroff == "off"
                            else "turning off is not allowed yet: run add_service.sh")
                if self.s["status"] not in ("", "Off"):
                    return HTTPStatus.CONFLICT, "spraying", "switch spraying off before shutting down"
                self.pub_enable.publish(Bool(data=False))
                self.pub_record.publish(Bool(data=False))  # closes the session files
                self.telemetry.close()
                self.get_logger().warning("App: shutting down host computer.")
                threading.Thread(target=self.run_poweroff, daemon=True).start()
                return HTTPStatus.OK, "poweroff", "turning off"
        return HTTPStatus.BAD_REQUEST, "bad", "unhandled"  # pragma: no cover

    # host shutdown

    def poweroff_status(self):
        # "ready", "off", or "no_permission" if sudo asks for a password
        if not self.allow_poweroff or not self.poweroff_command:
            return "off"
        if self.poweroff_command[:2] == ["sudo", "-n"]:
            try:
                allowed = subprocess.run(["sudo", "-n", "-l", *self.poweroff_command[2:]],
                                         capture_output=True, timeout=5).returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                allowed = False
            if not allowed:
                self.get_logger().warning(
                    f"Turning off from the tablet is enabled, but sudo does not allow "
                    f"'{' '.join(self.poweroff_command[2:])}' without a password: run add_service.sh.")
                return "no_permission"
        return "ready"

    def run_poweroff(self):
        # wait 1 s so the reply and the stop get out first
        time.sleep(1.0)
        try:
            done = subprocess.run(self.poweroff_command, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as error:
            self.get_logger().error(f"Turning off failed: {error}")
            return
        if done.returncode != 0:
            self.get_logger().error(f"Turning off failed ({' '.join(self.poweroff_command)}): "
                                    f"{done.stderr.strip() or f'exit code {done.returncode}'}")

    # UI state snapshot

    def snapshot(self):
        """State for the page, ready for json.dumps."""
        now = time.monotonic()
        with self.lock:
            s, d, job = self.s, self.s["diag"], self.job
            sprayer_alive = s["diag_time"] > 0 and now - s["diag_time"] < 3.0
            cam_live = [c["id"] in self.jpeg_time and now - self.jpeg_time[c["id"]] < 3.0 for c in self.cameras]
            no_picture = ", ".join(str(c["id"] + 1) for c, live in zip(self.cameras, cam_live) if not live)
            vision_fps = len([t for t in s["vision_times"] if now - t <= 1.0])
            blocked_by = d.get("blocked_by", "")
            open_mask = s["open_mask"]
            nozzles = [{**n, "open": bool(n["channel"] > 0 and open_mask & (1 << (n["channel"] - 1))),
                        "sprays": job["sprays"].get(n["id"], 0)} for n in self.nozzles]
            active_nozzles = sum(1 for n in self.nozzles if n["enabled"] and n["channel"] > 0)
            capacity = job["active_s"] * active_nozzles if active_nozzles > 0 else 0.0
            open_pct = 100.0 * job["open_s"] / capacity if capacity > 0 else None
            hw_ms = _int(d.get("hardware_last_status_ms"))
            recording_active = s["recording"] not in ("idle", "") and not s["recording"].startswith("error")
            checks = [
                _check("Spray control", sprayer_alive, "running" if sprayer_alive else "not running"),
                _check("Vision", vision_fps > 0, f"{vision_fps} frames/s" if vision_fps else "no frames"),
                _check("Valve board", sprayer_alive and "valve board" not in blocked_by,
                       f"last status {hw_ms} ms ago" if hw_ms is not None else "never heard"),
                _check("Emergency stop", sprayer_alive and "emergency" not in blocked_by,
                       "PRESSED" if "emergency" in blocked_by else "released"),
                _check("Boom", s["boom"] == "lowered", s["boom"]),
                _check("Speed", sprayer_alive and "speed" not in blocked_by, f"{d.get('speed_mps', '?')} m/s"),
                _check("Tractor profile", self.profile_measured, "measured" if self.profile_measured else "placeholders: measure it"),
                _check("Camera view", not no_picture, f"no picture from camera {no_picture}" if no_picture else "live"),
            ]
            return {
                "tractor": self.tractor_name,
                "connected": sprayer_alive,
                "screens": self.screens,
                "status": s["status"] if sprayer_alive else "",
                "switched_on": s["status"] not in ("", "Off"),
                "spraying": bool(s["spraying"]),
                "mode": s["mode"] or d.get("target_mode", "weed"),
                "boom": s["boom"],
                "recording": s["recording"],
                "record": {
                    "active": recording_active,
                    "count": s["record_count"],
                    "total_detections": s["record_detections"],
                    "last": s["record_last"],
                },
                "nozzles": nozzles,
                "image_width_px": self.image_width_px,
                "max_channels": MAX_CHANNELS,
                "config_rev": self.config_rev,
                "lines": self.lines,
                "spray_length_m": self.spray_length_m,
                "settings": {"source": self.settings_source, "saved_at": self.saved_at,
                             "warning": self.settings_warning, "can_save": bool(self.settings_file)},
                "job": {
                    "targets": job["targets"],
                    "sprays": sum(job["sprays"].values()),
                    "late": max(0, _int(d.get("count_late"), 0) - (job["base"]["count_late"] or 0)),
                    "missed": max(0, _int(d.get("count_missed"), 0) - (job["base"]["count_missed"] or 0)),
                    "spraying_s": round(job["active_s"]),
                    "open_pct": None if open_pct is None else round(open_pct, 1),
                    "saving_pct": None if open_pct is None else round(100.0 - open_pct, 1),
                },
                "checks": checks,
                "diag": d,
                "diag_message": s.get("diag_message", ""),
                "camera": any(cam_live),
                "cameras": [{**c, "live": live} for c, live in zip(self.cameras, cam_live)],
                "needs_code": bool(self.access_code),
                "support": self.support_contact,
                "poweroff": self.poweroff,
                "telemetry": self.telemetry.snapshot(),
            }

    def client_joined(self):
        with self.lock:
            self.screens += 1

    def client_left(self):
        with self.lock:
            self.screens -= 1
            if self.screens == 0:
                self.no_client_since = time.monotonic()


def _int(v, default=None):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def _strict_int(v):
    if isinstance(v, bool) or not isinstance(v, int):
        return None
    return v


def _strict_float(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _check(name, ok, detail):
    return {"name": name, "ok": bool(ok), "detail": detail}


def web_file(web_dir, path):
    """(file, content type) for a URL path inside web_dir, or None. Only .html, .css and .js."""
    # check the path itself, not the link target: --symlink-install links into build/
    if path == "/":
        path = "/index.html"
    if not WEB_PATH.fullmatch(path):
        return None
    root = os.path.abspath(web_dir)
    full = os.path.normpath(os.path.join(root, path.lstrip("/")))
    if not full.startswith(root + os.sep) or not os.path.isfile(full):
        return None
    return full, WEB_TYPES[os.path.splitext(full)[1]]


def make_handler(node, web_dir):
    """HTTP handler class for this node."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "SprayerApp/0.2"

        def log_message(self, fmt, *args):  # keep the ROS log clean
            pass

        def _send(self, status, body, ctype="application/json", extra=None):
            data = body if isinstance(body, bytes) else body.encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _local_ip(self):
            try:
                ip = str(self.connection.getsockname()[0])
            except OSError:
                ip = ""
            if ip.startswith("::ffff:"):
                ip = ip[7:]
            return ip if ip and ip not in ("0.0.0.0", "::") else "10.42.0.1"

        def _is_captive_probe(self, path):
            if path in CAPTIVE_PATHS:
                return True
            raw_host = self.headers.get("Host", "").strip()
            host_only = urlparse(f"http://{raw_host}").hostname or ""
            return bool(host_only) and host_only not in ("localhost", "127.0.0.1", "::1", self._local_ip())

        def _redirect_to_portal(self, head_only=False):
            url = f"http://{self._local_ip()}:{node.port}/"
            body = b"" if head_only else f'<!doctype html><a href="{url}">Open Sprayer</a>\n'.encode()
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", url)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_HEAD(self):
            path = urlparse(self.path).path
            page_file = web_file(web_dir, path)
            if page_file:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", page_file[1])
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
            elif self._is_captive_probe(path):
                self._redirect_to_portal(head_only=True)
            else:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

        def do_GET(self):
            path = urlparse(self.path).path
            page_file = web_file(web_dir, path)
            if page_file:
                full, ctype = page_file
                with open(full, "rb") as f:
                    self._send(HTTPStatus.OK, f.read(), ctype, {
                        "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'"})
            elif path == "/api/state":
                self._send(HTTPStatus.OK, json.dumps(node.snapshot()))
            elif path == "/api/telemetry.csv":
                with node.lock:
                    fname, data = node.telemetry.csv_bytes()
                self._send(HTTPStatus.OK, data, "text/csv; charset=utf-8", {
                    "Content-Disposition": f'attachment; filename="{fname}"',
                })
            elif path == "/api/events":
                self._events()
            elif path == "/frame.jpg":
                query = parse_qs(urlparse(self.path).query)
                try:
                    cam = int(query.get("cam", ["0"])[0])
                    after = int(query.get("after", ["0"])[0])
                except ValueError:
                    cam, after = -1, 0
                if not 0 <= cam < node.num_cameras:
                    return self._send(HTTPStatus.NOT_FOUND, json.dumps({"ok": False, "msg": "no such camera"}))
                self._frame(cam, after)
            elif self._is_captive_probe(path):
                self._redirect_to_portal()
            else:
                self._send(HTTPStatus.NOT_FOUND, json.dumps({"ok": False, "msg": "not found"}))

        def do_POST(self):
            if urlparse(self.path).path != "/api/cmd":
                return self._send(HTTPStatus.NOT_FOUND, json.dumps({"ok": False, "msg": "not found"}))
            if not self.headers.get("Content-Type", "").lower().startswith("application/json"):
                return self._send(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    json.dumps({"ok": False, "key": "bad", "msg": "Content-Type must be application/json"}),
                )
            origin = self.headers.get("Origin")
            if origin is not None and urlparse(origin).netloc != self.headers.get("Host", ""):
                return self._send(
                    HTTPStatus.FORBIDDEN,
                    json.dumps({"ok": False, "key": "bad", "msg": "commands only from this app's own page"}),
                )
            if node.access_code and self.headers.get("X-Access-Code", "") != node.access_code:
                return self._send(HTTPStatus.UNAUTHORIZED, json.dumps({"ok": False, "key": "access_code", "msg": "access code needed"}))
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self._send(HTTPStatus.BAD_REQUEST, json.dumps({"ok": False, "key": "bad", "msg": "bad JSON"}))
            if length < 0:
                return self._send(HTTPStatus.BAD_REQUEST, json.dumps({"ok": False, "key": "bad", "msg": "bad Content-Length"}))
            if length > 16384:
                return self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, json.dumps({"ok": False, "key": "bad", "msg": "command too large"}))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("not an object")
            except (ValueError, json.JSONDecodeError):
                return self._send(HTTPStatus.BAD_REQUEST, json.dumps({"ok": False, "key": "bad", "msg": "bad JSON"}))
            status, key, msg = node.command(body)
            self._send(status, json.dumps({"ok": status == HTTPStatus.OK, "key": key, "msg": msg}))

        def _events(self):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT, int(STREAM_TIMEOUT_S * 1000))
            except (AttributeError, OSError):
                pass  # not Linux: the send timeout below still applies
            self.connection.settimeout(STREAM_TIMEOUT_S)
            node.client_joined()
            try:
                self.wfile.write(b"retry: 1000\n\n")  # a page whose stream drops asks again after 1 s, not 3 s
                while rclpy.ok():
                    sent = time.monotonic()
                    payload = json.dumps(node.snapshot())
                    self.wfile.write(f"data: {payload}\n\n".encode())
                    self.wfile.flush()
                    with node.lock:
                        node.changed.wait(timeout=0.2)
                    time.sleep(max(0.0, 0.1 - (time.monotonic() - sent)))  # at most 10 updates per second
            except OSError:
                pass
            finally:
                node.client_left()

        def _frame(self, cam, after):
            """Newest picture of a camera once it is not picture `after` (waits up to 1 s)."""
            with node.frame_cond:
                node.frame_cond.wait_for(lambda: node.jpeg_seq.get(cam, 0) not in (0, after), timeout=1.0)
                jpeg, seq = node.jpegs.get(cam), node.jpeg_seq.get(cam, 0)
            if jpeg is None or seq == after:
                return self._send(HTTPStatus.NO_CONTENT, b"", "image/jpeg")
            self._send(HTTPStatus.OK, jpeg, "image/jpeg", {"X-Seq": str(seq)})

    return Handler


class OperatorHttpServer(ThreadingHTTPServer):
    """One thread per request. A screen that drops the connection is normal and not logged."""

    daemon_threads = True

    def __init__(self, address, handler, logger):
        super().__init__(address, handler)
        self.logger = logger

    def handle_error(self, request, client_address):
        error = sys.exc_info()[1]
        if isinstance(error, (ConnectionError, TimeoutError)):  # broken pipe, connection reset
            return
        self.logger.error(f"Web request from {client_address[0]} failed:\n{traceback.format_exc()}")


def main(args=None):
    # ROS on the main thread, HTTP server in the background
    rclpy.init(args=args)
    node = OperatorUi()
    web_dir = os.path.join(get_package_share_directory("astro_console"), "web")
    server = OperatorHttpServer((node.host, node.port), make_handler(node, web_dir), node.get_logger())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    node.get_logger().info(f"Web console for '{node.tractor_name}': http://<host-ip>:{node.port}/ "
                           f"(local: http://localhost:{node.port}/)")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        server.server_close()  # no shutdown(): it can block; the serving thread is a daemon
        node.telemetry.close()
        if node.boom_hold and rclpy.ok():
            node.pub_boom.publish(UInt8(data=BOOM_CMD["stop"]))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
