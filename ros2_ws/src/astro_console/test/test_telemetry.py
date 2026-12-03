"""Unit tests for the web console's 1 Hz telemetry CSV."""

import csv
import io
import os

from astro_console.host_sensors import HostSensorReader
from astro_console.hw_telemetry import CSV_COLUMNS, TelemetryLogger


def _write(root, rel, text):
    full = os.path.join(root, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(str(text))
    return full


def test_telemetry_logger_csv_and_reset(tmp_path):
    sys_root = str(tmp_path / "sys")
    hwmon = "bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon0"
    _write(sys_root, f"{hwmon}/in1_label", "VDD_IN\n")
    _write(sys_root, f"{hwmon}/power1_input", "12500000\n")  # 12.5 W
    _write(sys_root, "class/thermal/thermal_zone0/type", "CPU-therm\n")
    _write(sys_root, "class/thermal/thermal_zone0/temp", "49000\n")

    log_dir = tmp_path / "logs"
    logger = TelemetryLogger(str(log_dir), "intel", sensor_reader=HostSensorReader(sys_root=sys_root))
    try:
        snap = logger.tick(
            {
                "backend": "OpenVINO",
                "device": "GPU",
                "batch2": True,
                "step_rate_hz": 29.8,
                "cam0_fps": 30.0,
                "cam1_fps": 29.9,
                "inference_ms": 8.45,
                "total_ms": 11.2,
                "capture_age_ms": 14.0,
            },
            spraying=True,
            mode="weed",
        )
        assert snap["samples"] == 1
        assert snap["pipeline_fps"] == 29.8
        assert snap["cam0_fps"] == 30.0
        assert snap["cam1_fps"] == 29.9
        assert snap["power_w"] == 12.5
        assert snap["cpu_temp_c"] == 49.0
        assert (snap["avg_fps"], snap["avg_power_w"], snap["max_power_w"], snap["max_temp_c"]) == (29.8, 12.5, 12.5, 49.0)

        fname, raw = logger.csv_bytes()
        assert fname.startswith("telemetry_intel_") and fname.endswith(".csv")
        rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
        assert tuple(rows[0]) == CSV_COLUMNS
        assert len(rows) == 2
        assert rows[1][2:5] == ["OpenVINO", "GPU", "1"]
        assert rows[1][5] == "29.80"
        assert rows[1][11] == "12.50"
        assert rows[1][15:] == ["1", "weed"]

        logger.reset()
        empty = logger.snapshot()
        assert empty["samples"] == 0
        assert (empty["backend"], empty["pipeline_fps"], empty["avg_fps"], empty["power_source"]) == ("", None, None, "")
        _, raw_after = logger.csv_bytes()
        rows_after = list(csv.reader(io.StringIO(raw_after.decode("utf-8"))))
        assert len(rows_after) == 1
    finally:
        logger.close()


def test_telemetry_logger_adds_nvidia_card_on_tensorrt(tmp_path):
    class FakeSensors:
        def __init__(self):
            self.host_power = 18.0
            self.host_source = "rapl"
            self.nvidia_calls = 0

        def sample(self, now_mono=None):
            return {
                "power_w": self.host_power,
                "power_source": self.host_source,
                "cpu_temp_c": 52.0,
                "gpu_temp_c": 44.0,
            }

        def nvidia(self):
            self.nvidia_calls += 1
            return 28.5, 61.0

    sensors = FakeSensors()
    logger = TelemetryLogger(str(tmp_path / "logs"), "rua", sensor_reader=sensors, nvidia_card=True)
    try:
        ov = logger.tick({"backend": "OpenVINO", "device": "GPU", "batch2": True, "step_rate_hz": 20.0})
        assert sensors.nvidia_calls == 0
        assert (ov["power_w"], ov["power_source"], ov["gpu_temp_c"]) == (18.0, "rapl", 44.0)

        trt = logger.tick({"backend": "TensorRT", "device": "CUDA", "batch2": True, "step_rate_hz": 120.0})
        assert sensors.nvidia_calls == 1
        assert (trt["power_w"], trt["power_source"], trt["gpu_temp_c"]) == (46.5, "rapl+nvidia", 61.0)
        assert trt["max_power_w"] == 46.5 and trt["max_temp_c"] == 61.0

        sensors.host_power, sensors.host_source = None, "rapl_no_perm"
        trt_only = logger.tick({"backend": "TensorRT", "device": "CUDA", "batch2": True, "step_rate_hz": 120.0})
        assert (trt_only["power_w"], trt_only["power_source"], trt_only["gpu_temp_c"]) == (28.5, "nvidia", 61.0)

        _, raw = logger.csv_bytes()
        rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
        assert len(rows) == 4
        assert rows[2][11:15] == ["46.50", "rapl+nvidia", "52.0", "61.0"]
    finally:
        logger.close()
