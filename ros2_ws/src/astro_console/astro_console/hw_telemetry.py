"""Automatic 1 Hz hardware (Watts, °C) + vision FPS telemetry logger and CSV exporter.

Works with pure Python stdlib on both Intel Core Ultra Mini-PCs (RAPL + coretemp/acpitz)
and NVIDIA Jetson Xavier/Orin boards (INA3221 + thermal_zone), saving every 1-second sample
to disk automatically while the ROS 2 web console runs.
"""

import csv
from glob import glob
import os
import re
import time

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

_TOTAL_RAIL_NAMES = {"vdd_in", "vin_sys_5v0", "pom_5v_in", "vdd_mux", "sys_5v"}
_CPU_ZONE_TYPES = {"cpu-thermal", "cpu_thermal", "cpu-therm", "mcpu-therm", "bcpu-therm", "x86_pkg_temp", "tcpu"}
_FALLBACK_CPU_ZONES = {"tj-thermal", "tj_thermal", "soc0-thermal", "tboard_tegra", "acpitz"}
_GPU_ZONE_TYPES = {"gpu-thermal", "gpu_thermal", "gpu-therm"}
_CPU_HWMON_NAMES = {"coretemp", "k10temp", "zenpower", "cpu_thermal", "soc_thermal"}
_GPU_HWMON_NAMES = {"xe", "i915", "amdgpu", "nouveau", "gpu_thermal"}
_GENERIC_POWER_HWMON = {"zenergy", "amd_energy", "acpi_power", "amdgpu"}
_MAX_SESSION_FILES = 50


def _read_text(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def _parse_temp_c(raw):
    if raw is None:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    c = val / 1000.0 if abs(val) >= 200.0 else val
    return round(c, 1) if 0.0 < c < 150.0 else None


def _fmt_num(val, digits=2):
    if val is None:
        return ""
    return f"{float(val):.{digits}f}"


class HostSensorReader:
    """Reads board/SoC power (Watts) and CPU/GPU temperatures (°C) from Linux sysfs."""

    def __init__(self, sys_root="/sys"):
        self.sys_root = sys_root
        self._rapl_last = {}  # path -> (energy_uj, monotonic_time)

    def sample(self, now_mono=None):
        """Return {'power_w', 'power_source', 'cpu_temp_c', 'gpu_temp_c'}."""
        if now_mono is None:
            now_mono = time.monotonic()
        power_w, power_source = self._read_power(now_mono)
        cpu_temp_c, gpu_temp_c = self._read_temps()
        return {
            "power_w": power_w,
            "power_source": power_source,
            "cpu_temp_c": cpu_temp_c,
            "gpu_temp_c": gpu_temp_c,
        }

    def _read_power(self, now_mono):
        # 1. NVIDIA Jetson INA3221 hwmon (JetPack 5 / 6)
        w = self._read_ina3221_hwmon()
        if w is not None:
            return w, "ina3221"

        # 2. NVIDIA Jetson legacy INA3221x IIO (JetPack 4 / early 5)
        w = self._read_ina3221_iio()
        if w is not None:
            return w, "ina3221x"

        # 3. Intel / AMD RAPL SoC package energy counter (CPU + iGPU + NPU on Core Ultra)
        rapl_w, rapl_status = self._read_rapl(now_mono)
        if rapl_w is not None:
            return rapl_w, "rapl"

        # 4. Generic hwmon power sensor (zenergy / amd_energy / acpi_power)
        gen_w, gen_src = self._read_generic_hwmon_power()
        if gen_w is not None:
            return gen_w, gen_src

        return None, rapl_status

    def _read_ina3221_hwmon(self):
        dirs = sorted(set(
            glob(os.path.join(self.sys_root, "bus/i2c/drivers/ina3221/*/hwmon/hwmon*"))
            + glob(os.path.join(self.sys_root, "bus/i2c/drivers/ina3221/*/*/hwmon/hwmon*"))
            + [d for d in glob(os.path.join(self.sys_root, "class/hwmon/hwmon*"))
               if (_read_text(os.path.join(d, "name")) or "").lower().startswith("ina3221")]
        ))
        fallback_ch1 = None
        for d in dirs:
            for ch in range(1, 5):
                label = (
                    _read_text(os.path.join(d, f"in{ch}_label"))
                    or _read_text(os.path.join(d, f"power{ch}_label"))
                    or _read_text(os.path.join(d, f"curr{ch}_label"))
                    or ""
                ).strip().lower()
                watts = None
                p_uw = _read_text(os.path.join(d, f"power{ch}_input")) or _read_text(os.path.join(d, f"power{ch}_average"))
                if p_uw is not None:
                    try:
                        watts = float(p_uw) / 1e6
                    except ValueError:
                        watts = None
                if watts is None:
                    mv = _read_text(os.path.join(d, f"in{ch}_input"))
                    ma = _read_text(os.path.join(d, f"curr{ch}_input"))
                    if mv is not None and ma is not None:
                        try:
                            watts = (float(mv) * float(ma)) / 1e6
                        except ValueError:
                            watts = None
                if watts is not None and 0.1 <= watts <= 500.0:
                    if label in _TOTAL_RAIL_NAMES:
                        return round(watts, 2)
                    if ch == 1 and fallback_ch1 is None:
                        fallback_ch1 = round(watts, 2)
        return fallback_ch1

    def _read_ina3221_iio(self):
        dirs = sorted(set(
            glob(os.path.join(self.sys_root, "bus/i2c/drivers/ina3221x/*/iio:device*"))
            + glob(os.path.join(self.sys_root, "bus/i2c/drivers/ina3221x/*/*/iio:device*"))
        ))
        fallback = None
        for d in dirs:
            for ch in range(0, 4):
                label = (_read_text(os.path.join(d, f"rail_name_{ch}")) or "").strip().lower()
                p_mw = _read_text(os.path.join(d, f"in_power{ch}_input"))
                if p_mw is None:
                    continue
                try:
                    watts = float(p_mw) / 1000.0
                except ValueError:
                    continue
                if 0.1 <= watts <= 500.0:
                    if label in _TOTAL_RAIL_NAMES:
                        return round(watts, 2)
                    if ch == 0 and fallback is None:
                        fallback = round(watts, 2)
        return fallback

    def _read_rapl(self, now_mono):
        domains = sorted(glob(os.path.join(self.sys_root, "class/powercap/intel-rapl:*")))
        pkg_domains = [d for d in domains if os.path.basename(d).count(":") == 1]
        if not pkg_domains:
            return None, ""
        perm_denied = False
        total_w = 0.0
        got_delta = False
        for d in pkg_domains:
            name = (_read_text(os.path.join(d, "name")) or "").lower()
            if name and not (name.startswith("package") or name.startswith("psys")):
                continue
            # Prefer package-* over psys if both exist; skip psys when package-0 exists
            if name.startswith("psys") and any(
                (_read_text(os.path.join(x, "name")) or "").lower().startswith("package") for x in pkg_domains
            ):
                continue
            energy_path = os.path.join(d, "energy_uj")
            if not os.path.exists(energy_path):
                continue
            try:
                with open(energy_path, "r", encoding="utf-8") as f:
                    energy_uj = int(f.read().strip())
            except PermissionError:
                perm_denied = True
                continue
            except (OSError, ValueError):
                continue

            prev = self._rapl_last.get(energy_path)
            self._rapl_last[energy_path] = (energy_uj, now_mono)
            if prev is None:
                continue
            prev_uj, prev_t = prev
            dt = now_mono - prev_t
            if dt <= 0.05:
                continue
            delta_uj = energy_uj - prev_uj
            if delta_uj < 0:
                max_raw = _read_text(os.path.join(d, "max_energy_range_uj"))
                try:
                    max_uj = int(max_raw) if max_raw else 0
                except ValueError:
                    max_uj = 0
                if max_uj > prev_uj:
                    delta_uj = (max_uj - prev_uj) + energy_uj
                else:
                    continue
            w = delta_uj / (dt * 1e6)
            if 0.0 <= w <= 500.0:
                total_w += w
                got_delta = True

        if got_delta:
            return round(total_w, 2), "rapl"
        if perm_denied:
            return None, "rapl_no_perm"
        return None, "rapl_warmup"

    def _read_generic_hwmon_power(self):
        for d in sorted(glob(os.path.join(self.sys_root, "class/hwmon/hwmon*"))):
            name = (_read_text(os.path.join(d, "name")) or "").strip().lower()
            if name not in _GENERIC_POWER_HWMON:
                continue
            raw = _read_text(os.path.join(d, "power1_average")) or _read_text(os.path.join(d, "power1_input"))
            if raw is None:
                continue
            try:
                w = float(raw) / 1e6
            except ValueError:
                continue
            if 0.1 <= w <= 500.0:
                return round(w, 2), name
        return None, ""

    def _read_temps(self):
        cpu_primary = []
        cpu_fallback = []
        gpu_temps = []

        for z in sorted(glob(os.path.join(self.sys_root, "class/thermal/thermal_zone*"))):
            ztype = (_read_text(os.path.join(z, "type")) or "").strip().lower()
            temp_c = _parse_temp_c(_read_text(os.path.join(z, "temp")))
            if temp_c is None:
                continue
            if ztype in _CPU_ZONE_TYPES:
                cpu_primary.append(temp_c)
            elif ztype in _FALLBACK_CPU_ZONES:
                cpu_fallback.append(temp_c)
            elif ztype in _GPU_ZONE_TYPES:
                gpu_temps.append(temp_c)

        for d in sorted(glob(os.path.join(self.sys_root, "class/hwmon/hwmon*"))):
            name = (_read_text(os.path.join(d, "name")) or "").strip().lower()
            if name in _CPU_HWMON_NAMES:
                pkg = []
                cores = []
                for inp in sorted(glob(os.path.join(d, "temp*_input"))):
                    c = _parse_temp_c(_read_text(inp))
                    if c is None:
                        continue
                    lbl = (_read_text(inp[:-6] + "_label") or "").strip().lower()
                    if "package" in lbl or lbl in ("tctl", "tdie"):
                        pkg.append(c)
                    else:
                        cores.append(c)
                if pkg:
                    cpu_primary.append(max(pkg))
                elif cores:
                    cpu_primary.append(max(cores))
            elif name in _GPU_HWMON_NAMES:
                for inp in sorted(glob(os.path.join(d, "temp*_input"))):
                    c = _parse_temp_c(_read_text(inp))
                    if c is not None:
                        gpu_temps.append(c)
            elif name == "acpitz":
                c = _parse_temp_c(_read_text(os.path.join(d, "temp1_input")))
                if c is not None:
                    cpu_fallback.append(c)

        cpu_c = max(cpu_primary) if cpu_primary else (max(cpu_fallback) if cpu_fallback else None)
        gpu_c = max(gpu_temps) if gpu_temps else None
        return cpu_c, gpu_c


class TelemetryLogger:
    """Auto-runs at 1 Hz inside web_console, writing CSV to disk and serving snapshots + downloads."""

    def __init__(self, log_dir, tractor_name="tractor", sensor_reader=None):
        safe_tractor = re.sub(r"[^A-Za-z0-9_-]+", "_", tractor_name or "tractor").strip("_") or "tractor"
        self.tractor_name = safe_tractor
        self.log_dir = os.path.expanduser(log_dir) if log_dir else ""
        self.sensors = sensor_reader or HostSensorReader()
        self._lock_file = None
        self.file_path = ""
        self.file_name = ""
        self._file = None
        self._writer = None
        self._start_mono = time.monotonic()
        self.samples = 0
        self._sum_fps = 0.0
        self._cnt_fps = 0
        self._sum_infer = 0.0
        self._cnt_infer = 0
        self._sum_power = 0.0
        self._cnt_power = 0
        self.max_power_w = None
        self.max_temp_c = None
        self.latest = {}
        # Prime RAPL counter on init so the first 1 Hz tick already has a valid delta
        self.sensors.sample()
        self.reset()

    def _prune_old_files(self):
        if not self.log_dir or not os.path.isdir(self.log_dir):
            return
        files = sorted(glob(os.path.join(self.log_dir, "telemetry_*.csv")), key=os.path.getmtime)
        for old in files[:-_MAX_SESSION_FILES]:
            try:
                os.remove(old)
            except OSError:
                pass

    def reset(self):
        """Close current CSV (if open) and start a fresh timestamped session CSV."""
        self.close()
        self._start_mono = time.monotonic()
        self.samples = 0
        self._sum_fps = 0.0
        self._cnt_fps = 0
        self._sum_infer = 0.0
        self._cnt_infer = 0
        self._sum_power = 0.0
        self._cnt_power = 0
        self.max_power_w = None
        self.max_temp_c = None
        self.latest = {}
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.file_name = f"telemetry_{self.tractor_name}_{stamp}.csv"
        if self.log_dir:
            try:
                os.makedirs(self.log_dir, exist_ok=True)
                self._prune_old_files()
                candidate = os.path.join(self.log_dir, self.file_name)
                if os.path.exists(candidate):
                    self.file_name = f"telemetry_{self.tractor_name}_{stamp}_{int((time.monotonic() * 1000) % 1000):03d}.csv"
                    candidate = os.path.join(self.log_dir, self.file_name)
                self.file_path = candidate
                self._file = open(self.file_path, "w", newline="", encoding="utf-8")
                self._writer = csv.writer(self._file)
                self._writer.writerow(CSV_COLUMNS)
                self._file.flush()
            except OSError:
                self.file_path = ""
                self._file = None
                self._writer = None

    def close(self):
        if self._file is not None:
            try:
                self._file.flush()
                self._file.close()
            except OSError:
                pass
            self._file = None
            self._writer = None

    def tick(self, vision_msg, fallback_fps=0.0, spraying=False, mode="weed"):
        """Sample host sensors + vision telemetry once per second and append a CSV row."""
        now_mono = time.monotonic()
        hw = self.sensors.sample(now_mono)
        v = vision_msg or {}

        backend = str(v.get("backend", ""))
        device = str(v.get("device", ""))
        batch2 = v.get("batch2")
        pipeline_fps = v.get("step_rate_hz")
        if pipeline_fps is None and fallback_fps > 0:
            pipeline_fps = float(fallback_fps)
        cam0_fps = v.get("cam0_fps")
        cam1_fps = v.get("cam1_fps")
        infer_ms = v.get("inference_ms")
        total_ms = v.get("total_ms")
        age_ms = v.get("capture_age_ms")

        power_w = hw["power_w"]
        power_source = hw["power_source"]
        cpu_c = hw["cpu_temp_c"]
        gpu_c = hw["gpu_temp_c"]

        elapsed_s = round(max(0.0, now_mono - self._start_mono), 1)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")

        if pipeline_fps is not None:
            self._sum_fps += float(pipeline_fps)
            self._cnt_fps += 1
        if infer_ms is not None:
            self._sum_infer += float(infer_ms)
            self._cnt_infer += 1
        if power_w is not None:
            self._sum_power += float(power_w)
            self._cnt_power += 1
            self.max_power_w = power_w if self.max_power_w is None else max(self.max_power_w, power_w)
        for tc in (cpu_c, gpu_c):
            if tc is not None:
                self.max_temp_c = tc if self.max_temp_c is None else max(self.max_temp_c, tc)

        self.samples += 1
        row = [
            ts,
            f"{elapsed_s:.1f}",
            backend,
            device,
            "" if batch2 is None else ("1" if batch2 else "0"),
            _fmt_num(pipeline_fps, 2),
            _fmt_num(cam0_fps, 1),
            _fmt_num(cam1_fps, 1),
            _fmt_num(infer_ms, 2),
            _fmt_num(total_ms, 2),
            _fmt_num(age_ms, 2),
            _fmt_num(power_w, 2),
            power_source,
            _fmt_num(cpu_c, 1),
            _fmt_num(gpu_c, 1),
            "1" if spraying else "0",
            mode or "weed",
        ]
        if self._writer is not None and self._file is not None:
            try:
                self._writer.writerow(row)
                self._file.flush()
            except OSError:
                pass

        self.latest = {
            "file": self.file_path or self.file_name,
            "file_name": self.file_name,
            "samples": self.samples,
            "backend": backend,
            "device": device,
            "batch2": None if batch2 is None else bool(batch2),
            "pipeline_fps": None if pipeline_fps is None else round(float(pipeline_fps), 1),
            "avg_fps": round(self._sum_fps / self._cnt_fps, 1) if self._cnt_fps else None,
            "cam0_fps": None if cam0_fps is None else round(float(cam0_fps), 1),
            "cam1_fps": None if cam1_fps is None else round(float(cam1_fps), 1),
            "infer_ms": None if infer_ms is None else round(float(infer_ms), 2),
            "avg_infer_ms": round(self._sum_infer / self._cnt_infer, 2) if self._cnt_infer else None,
            "total_ms": None if total_ms is None else round(float(total_ms), 2),
            "power_w": power_w,
            "avg_power_w": round(self._sum_power / self._cnt_power, 2) if self._cnt_power else None,
            "max_power_w": self.max_power_w,
            "power_source": power_source,
            "cpu_temp_c": cpu_c,
            "gpu_temp_c": gpu_c,
            "max_temp_c": self.max_temp_c,
        }
        return self.latest

    def snapshot(self):
        if self.latest:
            return dict(self.latest)
        return {
            "file": self.file_path or self.file_name,
            "file_name": self.file_name,
            "samples": self.samples,
            "backend": "",
            "device": "",
            "batch2": None,
            "pipeline_fps": None,
            "avg_fps": None,
            "cam0_fps": None,
            "cam1_fps": None,
            "infer_ms": None,
            "avg_infer_ms": None,
            "total_ms": None,
            "power_w": None,
            "avg_power_w": None,
            "max_power_w": None,
            "power_source": "",
            "cpu_temp_c": None,
            "gpu_temp_c": None,
            "max_temp_c": None,
        }

    def csv_bytes(self):
        """Return (filename, bytes) of the active CSV log."""
        if self.file_path and os.path.isfile(self.file_path):
            try:
                if self._file is not None:
                    self._file.flush()
                with open(self.file_path, "rb") as f:
                    return self.file_name, f.read()
            except OSError:
                pass
        header = ",".join(CSV_COLUMNS) + "\n"
        return self.file_name, header.encode("utf-8")
