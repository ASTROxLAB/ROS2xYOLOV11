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
