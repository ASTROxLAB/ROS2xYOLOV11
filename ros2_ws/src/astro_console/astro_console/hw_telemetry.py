"""The web console's automatic 1 Hz log: vision FPS plus this computer's Watts and °C, one CSV per session."""

import csv
from glob import glob
import os
import re
import shutil
import time

from astro_console.host_sensors import HostSensorReader, is_jetson

CSV_COLUMNS = (
    "timestamp",
    "elapsed_s",
    "backend",
    "device",
    "batch2",
    "pipeline_fps",
    "cam0_fps",
    "cam1_fps",
    "infer_ms",
    "total_ms",
    "capture_age_ms",
    "power_w",
    "power_source",
    "cpu_temp_c",
    "gpu_temp_c",
    "spraying",
    "mode",
)
MAX_SESSION_FILES = 50
NO_VISION = {"backend": "", "device": "", "batch2": None, "pipeline_fps": None, "cam0_fps": None, "cam1_fps": None,
             "infer_ms": None, "total_ms": None, "capture_age_ms": None}
NO_HARDWARE = {"power_w": None, "power_source": "", "cpu_temp_c": None, "gpu_temp_c": None}


def _fmt_num(value, digits=2):
    return "" if value is None else f"{float(value):.{digits}f}"


def _rounded(value, digits):
    return None if value is None else round(float(value), digits)


class _Average:
    def __init__(self):
        self.total, self.count = 0.0, 0

    def add(self, value):
        if value is not None:
            self.total += float(value)
            self.count += 1

    def value(self, digits):
        return round(self.total / self.count, digits) if self.count else None


class TelemetryLogger:
    """Ticks once a second inside the web console: appends a CSV row and keeps the System page summary."""

    def __init__(self, log_dir, tractor_name="tractor", sensor_reader=None, nvidia_card=None):
        self.tractor_name = re.sub(r"[^A-Za-z0-9_-]+", "_", tractor_name or "tractor").strip("_") or "tractor"
        self.log_dir = os.path.expanduser(log_dir) if log_dir else ""
        self.sensors = sensor_reader or HostSensorReader()
        if nvidia_card is None:
            self._has_nvidia_card = (
                getattr(self.sensors, "sys_root", "") == "/sys"
                and not is_jetson()
                and shutil.which("nvidia-smi") is not None
            )
        else:
            self._has_nvidia_card = bool(nvidia_card)
        self.file_path = ""
        self.file_name = ""
        self._file = None
        self._writer = None
        self.sensors.sample()  # first RAPL reading, so the first tick already has Watts
        self.reset()

    def reset(self):
        """Close the current CSV and start a new session file."""
        self.close()
        self._start_mono = time.monotonic()
        self.samples = 0
        self._fps, self._infer, self._power = _Average(), _Average(), _Average()
        self.max_power_w = None
        self.max_temp_c = None
        self.latest = {}
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.file_name = f"telemetry_{self.tractor_name}_{stamp}.csv"
        if self.log_dir:
            self._open_session_file(stamp)

    def _open_session_file(self, stamp):
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            self._prune_old_files()
            if os.path.exists(os.path.join(self.log_dir, self.file_name)):
                ms = int((time.monotonic() * 1000) % 1000)
                self.file_name = f"telemetry_{self.tractor_name}_{stamp}_{ms:03d}.csv"
            self.file_path = os.path.join(self.log_dir, self.file_name)
            self._file = open(self.file_path, "w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file)
            self._writer.writerow(CSV_COLUMNS)
            self._file.flush()
        except OSError:
            self.file_path = ""
            self._file = None
            self._writer = None

    def _prune_old_files(self):
        files = sorted(glob(os.path.join(self.log_dir, "telemetry_*.csv")), key=os.path.getmtime)
        for old in files[:-MAX_SESSION_FILES]:
            try:
                os.remove(old)
            except OSError:
                pass

    def close(self):
        if self._file is None:
            return
        try:
            self._file.flush()
            self._file.close()
        except OSError:
            pass
        self._file = None
        self._writer = None

    def tick(self, vision_msg, fallback_fps=0.0, spraying=False, mode="weed"):
        """Sample the sensors, add one CSV row for this second and return the new summary."""
        now = time.monotonic()
        hardware = dict(self.sensors.sample(now))
        vision = _vision_values(vision_msg or {}, fallback_fps)
        if self._has_nvidia_card and vision["backend"] == "TensorRT":
            nv_w, nv_temp = self.sensors.nvidia()
            if nv_w is not None:
                host_w = hardware.get("power_w")
                host_src = hardware.get("power_source") or ""
                if host_w is not None:
                    hardware["power_w"] = round(float(host_w) + float(nv_w), 2)
                    hardware["power_source"] = f"{host_src}+nvidia" if host_src else "nvidia"
                else:
                    hardware["power_w"] = round(float(nv_w), 2)
                    hardware["power_source"] = "nvidia"
            if nv_temp is not None:
                host_gpu_c = hardware.get("gpu_temp_c")
                hardware["gpu_temp_c"] = nv_temp if host_gpu_c is None else max(host_gpu_c, nv_temp)
        self._add_to_totals(vision, hardware)
        self._write_row(now, vision, hardware, spraying, mode)
        self.latest = self._summary(vision, hardware)
        return self.latest

    def _add_to_totals(self, vision, hardware):
        self.samples += 1
        self._fps.add(vision["pipeline_fps"])
        self._infer.add(vision["infer_ms"])
        power_w = hardware["power_w"]
        self._power.add(power_w)
        if power_w is not None:
            self.max_power_w = power_w if self.max_power_w is None else max(self.max_power_w, power_w)
        for temp_c in (hardware["cpu_temp_c"], hardware["gpu_temp_c"]):
            if temp_c is not None:
                self.max_temp_c = temp_c if self.max_temp_c is None else max(self.max_temp_c, temp_c)

    def _write_row(self, now, vision, hardware, spraying, mode):
        if self._writer is None:
            return
        batch2 = vision["batch2"]
        row = [
            time.strftime("%Y-%m-%d %H:%M:%S"),
            f"{round(max(0.0, now - self._start_mono), 1):.1f}",
            vision["backend"],
            vision["device"],
            "" if batch2 is None else ("1" if batch2 else "0"),
            _fmt_num(vision["pipeline_fps"], 2),
            _fmt_num(vision["cam0_fps"], 1),
            _fmt_num(vision["cam1_fps"], 1),
            _fmt_num(vision["infer_ms"], 2),
            _fmt_num(vision["total_ms"], 2),
            _fmt_num(vision["capture_age_ms"], 2),
            _fmt_num(hardware["power_w"], 2),
            hardware["power_source"],
            _fmt_num(hardware["cpu_temp_c"], 1),
            _fmt_num(hardware["gpu_temp_c"], 1),
            "1" if spraying else "0",
            mode or "weed",
        ]
        try:
            self._writer.writerow(row)
            self._file.flush()
        except OSError:
            pass

    def _summary(self, vision, hardware):
        return {
            "file": self.file_path or self.file_name,
            "file_name": self.file_name,
            "samples": self.samples,
            "backend": vision["backend"],
            "device": vision["device"],
            "batch2": None if vision["batch2"] is None else bool(vision["batch2"]),
            "pipeline_fps": _rounded(vision["pipeline_fps"], 1),
            "avg_fps": self._fps.value(1),
            "cam0_fps": _rounded(vision["cam0_fps"], 1),
            "cam1_fps": _rounded(vision["cam1_fps"], 1),
            "infer_ms": _rounded(vision["infer_ms"], 2),
            "avg_infer_ms": self._infer.value(2),
            "total_ms": _rounded(vision["total_ms"], 2),
            "power_w": hardware["power_w"],
            "avg_power_w": self._power.value(2),
            "max_power_w": self.max_power_w,
            "power_source": hardware["power_source"],
            "cpu_temp_c": hardware["cpu_temp_c"],
            "gpu_temp_c": hardware["gpu_temp_c"],
            "max_temp_c": self.max_temp_c,
        }

    def snapshot(self):
        return dict(self.latest) if self.latest else self._summary(NO_VISION, NO_HARDWARE)

    def csv_bytes(self):
        """(file name, bytes) of the current session CSV."""
        if self.file_path and os.path.isfile(self.file_path):
            try:
                if self._file is not None:
                    self._file.flush()
                with open(self.file_path, "rb") as f:
                    return self.file_name, f.read()
            except OSError:
                pass
        return self.file_name, (",".join(CSV_COLUMNS) + "\n").encode("utf-8")


def _vision_values(msg, fallback_fps):
    # /astro/telemetry from the vision node; the console's own frame rate when the node sends no step rate
    pipeline_fps = msg.get("step_rate_hz")
    if pipeline_fps is None and fallback_fps > 0:
        pipeline_fps = float(fallback_fps)
    return {
        "backend": str(msg.get("backend", "")),
        "device": str(msg.get("device", "")),
        "batch2": msg.get("batch2"),
        "pipeline_fps": pipeline_fps,
        "cam0_fps": msg.get("cam0_fps"),
        "cam1_fps": msg.get("cam1_fps"),
        "infer_ms": msg.get("inference_ms"),
        "total_ms": msg.get("total_ms"),
        "capture_age_ms": msg.get("capture_age_ms"),
    }
