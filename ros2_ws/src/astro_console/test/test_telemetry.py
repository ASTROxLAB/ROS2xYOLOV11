"""Unit tests for automatic Jetson / Mini-PC hardware sensor reading and 1 Hz CSV telemetry."""

import csv
import io
import os

from astro_console.hw_telemetry import CSV_COLUMNS, HostSensorReader, TelemetryLogger


def _write(root, rel, text):
    full = os.path.join(root, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(str(text))
    return full


def test_jetson_ina3221_and_thermal_zones(tmp_path):
    sys_root = str(tmp_path / "sys")
    hwmon = "bus/i2c/drivers/ina3221/1-0040/hwmon/hwmon0"
    _write(sys_root, f"{hwmon}/in1_label", "VDD_IN\n")
    _write(sys_root, f"{hwmon}/in1_input", "15000\n")   # 15.0 V
    _write(sys_root, f"{hwmon}/curr1_input", "1200\n")  # 1.2 A -> 18.0 W
    _write(sys_root, "class/thermal/thermal_zone0/type", "cpu-thermal\n")
    _write(sys_root, "class/thermal/thermal_zone0/temp", "54500\n")
    _write(sys_root, "class/thermal/thermal_zone1/type", "gpu-thermal\n")
    _write(sys_root, "class/thermal/thermal_zone1/temp", "51200\n")

    reader = HostSensorReader(sys_root=sys_root)
    s = reader.sample(100.0)
    assert s == {
        "power_w": 18.0,
        "power_source": "ina3221",
        "cpu_temp_c": 54.5,
        "gpu_temp_c": 51.2,
    }


def test_intel_rapl_delta_and_wraparound(tmp_path):
    sys_root = str(tmp_path / "sys")
    _write(sys_root, "class/powercap/intel-rapl:0/name", "package-0\n")
    _write(sys_root, "class/powercap/intel-rapl:0/max_energy_range_uj", "100000000\n")
    e_path = _write(sys_root, "class/powercap/intel-rapl:0/energy_uj", "90000000\n")
    _write(sys_root, "class/hwmon/hwmon0/name", "coretemp\n")
    _write(sys_root, "class/hwmon/hwmon0/temp1_label", "Package id 0\n")
    _write(sys_root, "class/hwmon/hwmon0/temp1_input", "62000\n")
    _write(sys_root, "class/hwmon/hwmon1/name", "xe\n")
    _write(sys_root, "class/hwmon/hwmon1/temp1_input", "57000\n")

    reader = HostSensorReader(sys_root=sys_root)
    first = reader.sample(10.0)
    assert first["power_w"] is None
    assert first["power_source"] == "rapl_warmup"
    assert first["cpu_temp_c"] == 62.0
    assert first["gpu_temp_c"] == 57.0

    # Wrap around 100_000_000 uJ: 90_000_000 -> 5_000_000 = 15_000_000 uJ over 1.0 s = 15.0 W
    with open(e_path, "w", encoding="utf-8") as f:
        f.write("5000000\n")
    second = reader.sample(11.0)
    assert second["power_w"] == 15.0
    assert second["power_source"] == "rapl"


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

        fname, raw = logger.csv_bytes()
        assert fname.startswith("telemetry_intel_") and fname.endswith(".csv")
        rows = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
        assert tuple(rows[0]) == CSV_COLUMNS
        assert len(rows) == 2
        assert rows[1][2:5] == ["OpenVINO", "GPU", "1"]
        assert rows[1][5] == "29.80"
        assert rows[1][11] == "12.50"

        logger.reset()
        assert logger.snapshot()["samples"] == 0
        _, raw_after = logger.csv_bytes()
        rows_after = list(csv.reader(io.StringIO(raw_after.decode("utf-8"))))
        assert len(rows_after) == 1
    finally:
        logger.close()
