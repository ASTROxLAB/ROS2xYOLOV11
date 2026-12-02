"""Facts about this computer: power (W), CPU/GPU temperature (°C), board name and power mode.

Reads Linux sysfs on Jetson (INA3221), Intel / AMD PCs (RAPL, hwmon) and asks nvidia-smi on PCs with an
NVIDIA card. Pure standard library, so it also runs outside ROS 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from glob import glob
import os
import re
import shutil
import socket
import subprocess
import time

MIN_W, MAX_W = 0.1, 500.0  # anything outside is a bad reading
JETSON_TOTAL_RAILS = {"vdd_in", "vin_sys_5v0", "pom_5v_in", "vdd_mux", "sys_5v"}
THERMAL_ZONE_KIND = {
    **dict.fromkeys(("cpu-thermal", "cpu_thermal", "cpu-therm", "mcpu-therm", "bcpu-therm", "x86_pkg_temp", "tcpu"),
                    "cpu"),
    **dict.fromkeys(("tj-thermal", "tj_thermal", "soc0-thermal", "tboard_tegra", "acpitz"), "cpu_fallback"),
    **dict.fromkeys(("gpu-thermal", "gpu_thermal", "gpu-therm", "gpuss-thermal"), "gpu"),
}
CPU_HWMON = {"coretemp", "k10temp", "zenpower", "cpu_thermal", "soc_thermal"}
GPU_HWMON = {"xe", "i915", "amdgpu", "nouveau", "gpu_thermal"}
POWER_HWMON = {"zenergy", "amd_energy", "acpi_power", "amdgpu"}
RAPL_ENERGY = "/sys/class/powercap/intel-rapl:0/energy_uj"
GPU_MAKERS = {"0x1002": "amd", "0x8086": "intel", "0x10de": "nvidia"}  # PCI vendor ids
NPU_DRIVERS = {"amdxdna": "amd", "intel_vpu": "intel"}


def _read_bytes(path: str) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read() or b""  # sysfs EAGAIN (e.g. power-gated Jetson thermal_zone) makes FileIO return None
    except OSError:
        return b""


def _read_text(path: str) -> str:
    return _read_bytes(path).replace(b"\x00", b"").decode("utf-8", errors="replace").strip()


def _to_float(text: str, divide_by: float = 1.0) -> float | None:
    try:
        return float(text) / divide_by
    except ValueError:
        return None


def _parse_temp_c(text: str) -> float | None:
    value = _to_float(text)
    if value is None:
        return None
    celsius = value / 1000.0 if abs(value) >= 200.0 else value  # sysfs gives milli-degrees
    return round(celsius, 1) if 0.0 < celsius < 150.0 else None


class HostSensorReader:
    """Power and temperatures, one sample() per second."""

    def __init__(self, sys_root: str = "/sys") -> None:
        self.sys_root = sys_root
        self._rapl_last: dict[str, tuple[int, float]] = {}  # energy_uj path -> (uJ, time)

    def sample(self, now_mono: float | None = None) -> dict:
        now = time.monotonic() if now_mono is None else now_mono
        power_w, power_source = self._read_power(now)
        cpu_temp_c, gpu_temp_c = self._read_temps()
        return {"power_w": power_w, "power_source": power_source, "cpu_temp_c": cpu_temp_c, "gpu_temp_c": gpu_temp_c}

    @staticmethod
    def nvidia() -> tuple[float | None, float | None]:
        """Watts and °C of the NVIDIA card(s), or (None, None)."""
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,temperature.gpu",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
        except (OSError, subprocess.SubprocessError):
            return None, None
        return parse_nvidia_smi(out.stdout) if out.returncode == 0 else (None, None)

    @staticmethod
    def nvidia_compute_pids() -> set[int]:
        """PIDs currently running compute jobs on NVIDIA card(s)."""
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=3)
        except (OSError, subprocess.SubprocessError):
            return set()
        if out.returncode != 0:
            return set()
        return {int(p) for line in out.stdout.splitlines() if (p := line.strip()).isdigit()}

    def jetson_gpu_busy(self) -> bool:
        """True when the integrated Jetson GPU load sensor reports active work (> 1%)."""
        paths = (glob(f"{self.sys_root}/devices/platform/gpu.0/load")
                 + glob(f"{self.sys_root}/devices/platform/*gpu*/load")
                 + glob(f"{self.sys_root}/devices/platform/bus@*/*gpu*/load"))
        return any((_to_float(_read_text(p)) or 0.0) > 10.0 for p in paths)

    # power: the first source that answers wins

    def _read_power(self, now: float) -> tuple[float | None, str]:
        watts = self._jetson_hwmon_watts()
        if watts is not None:
            return watts, "ina3221"
        watts = self._jetson_iio_watts()
        if watts is not None:
            return watts, "ina3221x"
        watts, rapl_status = self._rapl_watts(now)
        arc_w, arc_src = self._intel_dgpu_watts(now)
        if watts is not None:
            if arc_w is not None:
                return round(watts + arc_w, 2), f"rapl+{arc_src}"
            return watts, "rapl"
        if arc_w is not None:
            return arc_w, arc_src
        watts, hwmon_name = self._hwmon_watts()
        if watts is not None:
            return watts, hwmon_name
        return None, rapl_status or arc_src

    def _jetson_hwmon_watts(self) -> float | None:
        # INA3221 on JetPack 5 / 6: the total input rail, else channel 1
        first_channel = None
        for folder in self._ina3221_folders():
            for ch in range(1, 5):
                watts = _ina3221_channel_watts(folder, ch)
                if watts is None:
                    continue
                if _ina3221_channel_label(folder, ch) in JETSON_TOTAL_RAILS:
                    return watts
                if ch == 1 and first_channel is None:
                    first_channel = watts
        return first_channel

    def _ina3221_folders(self) -> list[str]:
        root = self.sys_root
        named = [d for d in glob(f"{root}/class/hwmon/hwmon*") if _read_text(f"{d}/name").lower().startswith("ina3221")]
        found = (glob(f"{root}/bus/i2c/drivers/ina3221/*/hwmon/hwmon*")
                 + glob(f"{root}/bus/i2c/drivers/ina3221/*/*/hwmon/hwmon*") + named)
        return sorted(set(found))

    def _jetson_iio_watts(self) -> float | None:
        # older JetPack 4 driver, values in mW
        root, first_channel = self.sys_root, None
        folders = sorted(set(glob(f"{root}/bus/i2c/drivers/ina3221x/*/iio:device*")
                             + glob(f"{root}/bus/i2c/drivers/ina3221x/*/*/iio:device*")))
        for folder in folders:
            for ch in range(4):
                watts = _to_float(_read_text(f"{folder}/in_power{ch}_input"), 1000.0)
                if watts is None or not MIN_W <= watts <= MAX_W:
                    continue
                if _read_text(f"{folder}/rail_name_{ch}").lower() in JETSON_TOTAL_RAILS:
                    return round(watts, 2)
                if ch == 0 and first_channel is None:
                    first_channel = round(watts, 2)
        return first_channel

    def _rapl_watts(self, now: float) -> tuple[float | None, str]:
        # CPU package energy counter (Intel, AMD): Watts = energy used / time since the last sample
        domains = [d for d in sorted(glob(f"{self.sys_root}/class/powercap/intel-rapl:*"))
                   if os.path.basename(d).count(":") == 1]
        if not domains:
            return None, ""
        total_w, measured, denied = 0.0, False, False
        for folder in _rapl_packages(domains):
            path = f"{folder}/energy_uj"
            try:
                with open(path, "rb") as f:
                    energy_uj = int(f.read() or b"")
            except PermissionError:
                denied = True
                continue
            except (OSError, ValueError):
                continue
            watts = self._energy_delta_watts(folder, path, energy_uj, now)
            if watts is not None:
                total_w += watts
                measured = True
        if measured:
            return round(total_w, 2), "rapl"
        return None, "rapl_no_perm" if denied else "rapl_warmup"

    def _intel_dgpu_watts(self, now: float) -> tuple[float | None, str]:
        # Discrete Intel Arc GPUs expose power1_* (uW) or energy1_input (uJ) under xe / i915 hwmon; iGPUs do not.
        total_w, measured, src, status = 0.0, False, "", ""
        for folder in sorted(glob(f"{self.sys_root}/class/hwmon/hwmon*")):
            name = _read_text(f"{folder}/name").lower()
            if name not in ("xe", "i915"):
                continue
            watts = _to_float(_read_text(f"{folder}/power1_average") or _read_text(f"{folder}/power1_input"), 1e6)
            if watts is not None and MIN_W <= watts <= MAX_W:
                total_w += watts
                measured = True
                src = src or name
                continue
            path = f"{folder}/energy1_input"
            raw_uj = _read_text(path)
            if not raw_uj:
                continue
            try:
                energy_uj = int(raw_uj)
            except ValueError:
                continue
            watts = self._energy_delta_watts(folder, path, energy_uj, now)
            if watts is not None:
                total_w += watts
                measured = True
                src = src or name
            elif not status:
                status = f"{name}_warmup"
        if measured:
            return round(total_w, 2), src
        return None, status

    def _energy_delta_watts(self, folder: str, path: str, energy_uj: int, now: float) -> float | None:
        previous = self._rapl_last.get(path)
        self._rapl_last[path] = (energy_uj, now)
        if previous is None:
            return None
        prev_uj, prev_time = previous
        seconds = now - prev_time
        if seconds <= 0.05:
            return None
        delta_uj = energy_uj - prev_uj
        if delta_uj < 0:  # the counter wrapped around
            max_uj = int(_to_float(_read_text(f"{folder}/max_energy_range_uj")) or 0)
            if max_uj <= prev_uj:
                return None
            delta_uj += max_uj
        watts = delta_uj / (seconds * 1e6)
        return watts if 0.0 <= watts <= MAX_W else None

    def _hwmon_watts(self) -> tuple[float | None, str]:
        for folder in sorted(glob(f"{self.sys_root}/class/hwmon/hwmon*")):
            name = _read_text(f"{folder}/name").lower()
            if name not in POWER_HWMON:
                continue
            watts = _to_float(_read_text(f"{folder}/power1_average") or _read_text(f"{folder}/power1_input"), 1e6)
            if watts is not None and MIN_W <= watts <= MAX_W:
                return round(watts, 2), name
        return None, ""

    # temperatures: the hottest CPU and GPU sensor

    def _read_temps(self) -> tuple[float | None, float | None]:
        readings = self._thermal_zone_temps() + self._hwmon_temps()  # [(kind, °C)]
        cpu = [c for kind, c in readings if kind == "cpu"]
        cpu_fallback = [c for kind, c in readings if kind == "cpu_fallback"]
        gpu = [c for kind, c in readings if kind == "gpu"]
        return max(cpu or cpu_fallback, default=None), max(gpu, default=None)

    def _thermal_zone_temps(self) -> list[tuple[str, float]]:
        readings = []
        for zone in sorted(glob(f"{self.sys_root}/class/thermal/thermal_zone*")):
            kind = THERMAL_ZONE_KIND.get(_read_text(f"{zone}/type").lower())
            if not kind:
                continue
            celsius = _parse_temp_c(_read_text(f"{zone}/temp"))
            if celsius is not None:
                readings.append((kind, celsius))
        return readings

    def _hwmon_temps(self) -> list[tuple[str, float]]:
        readings = []
        for folder in sorted(glob(f"{self.sys_root}/class/hwmon/hwmon*")):
            name = _read_text(f"{folder}/name").lower()
            if name in CPU_HWMON:
                celsius = _cpu_package_temp(folder)
                if celsius is not None:
                    readings.append(("cpu", celsius))
            elif name in GPU_HWMON:
                readings += [("gpu", c) for c in _all_temps(folder)]
            elif name == "acpitz":
                celsius = _parse_temp_c(_read_text(f"{folder}/temp1_input"))
                if celsius is not None:
                    readings.append(("cpu_fallback", celsius))
        return readings


def _ina3221_channel_label(folder: str, ch: int) -> str:
    return (_read_text(f"{folder}/in{ch}_label") or _read_text(f"{folder}/power{ch}_label")
            or _read_text(f"{folder}/curr{ch}_label")).lower()


def _ina3221_channel_watts(folder: str, ch: int) -> float | None:
    watts = _to_float(_read_text(f"{folder}/power{ch}_input") or _read_text(f"{folder}/power{ch}_average"), 1e6)
    if watts is None:  # older kernels: volts (mV) x amps (mA)
        mv, ma = _to_float(_read_text(f"{folder}/in{ch}_input")), _to_float(_read_text(f"{folder}/curr{ch}_input"))
        watts = mv * ma / 1e6 if mv is not None and ma is not None else None
    return round(watts, 2) if watts is not None and MIN_W <= watts <= MAX_W else None


def _rapl_packages(domains: list[str]) -> list[str]:
    names = {d: _read_text(f"{d}/name").lower() for d in domains}
    has_package = any(n.startswith("package") for n in names.values())
    keep = []
    for folder, name in names.items():
        if name and not name.startswith(("package", "psys")):
            continue
        if name.startswith("psys") and has_package:
            continue  # psys is the whole platform; use the package counters when both exist
        keep.append(folder)
    return keep


def _cpu_package_temp(folder: str) -> float | None:
    # the package sensor (Intel "Package id 0", AMD Tctl / Tdie), else the hottest core
    package, cores = [], []
    for path in sorted(glob(f"{folder}/temp*_input")):
        celsius = _parse_temp_c(_read_text(path))
        if celsius is None:
            continue
        label = _read_text(path[:-len("_input")] + "_label").lower()
        (package if "package" in label or label in ("tctl", "tdie") else cores).append(celsius)
    return max(package or cores, default=None)


def _all_temps(folder: str) -> list[float]:
    temps = (_parse_temp_c(_read_text(path)) for path in sorted(glob(f"{folder}/temp*_input")))
    return [c for c in temps if c is not None]


def parse_nvidia_smi(text: str) -> tuple[float | None, float | None]:
    watts, temps = [], []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        for values, raw in zip((watts, temps), parts):
            value = _to_float(raw)  # "[N/A]" gives None
            if value is not None:
                values.append(value)
    return (round(sum(watts), 2) if watts else None), max(temps, default=None)


@dataclass
class HostInfo:
    board: str          # e.g. "NVIDIA Jetson Orin NX ..." or "ASUS NUC14RVH (Intel Core Ultra 7 155H)"
    power_mode: str     # Jetson nvpmodel name or the PC's ACPI profile, "" if unknown
    jetson: bool
    nvidia_card: bool   # a PC NVIDIA card nvidia-smi can read
    rapl_locked: bool   # CPU Watts need: sudo chmod a+r /sys/class/powercap/intel-rapl*/energy_uj
    gpus: tuple[str, ...] = ()  # graphics makers: "amd", "intel", "nvidia"
    npu: str = ""               # NPU maker: "amd", "intel" or ""


def host_info(root: str = "/") -> HostInfo:
    jetson = is_jetson(root)
    rapl = os.path.join(root, RAPL_ENERGY.lstrip("/"))
    return HostInfo(board=board_name(root), power_mode=power_mode(root), jetson=jetson,
                    nvidia_card=not jetson and shutil.which("nvidia-smi") is not None,
                    rapl_locked=os.path.exists(rapl) and not os.access(rapl, os.R_OK),
                    gpus=gpu_makers(root), npu=npu_maker(root))



def gpu_makers(root: str = "/") -> tuple[str, ...]:
    vendors = {_read_text(p) for p in glob(os.path.join(root, "sys/class/drm/renderD*/device/vendor"))}
    return tuple(sorted(GPU_MAKERS[v] for v in vendors if v in GPU_MAKERS))


def npu_maker(root: str = "/") -> str:
    for driver in sorted(glob(os.path.join(root, "sys/class/accel/accel*/device/driver"))):
        maker = NPU_DRIVERS.get(os.path.basename(os.path.realpath(driver)))
        if maker:
            return maker
    return ""


def is_jetson(root: str = "/") -> bool:
    return (os.path.exists(os.path.join(root, "etc/nv_tegra_release"))
            or "jetson" in _read_text(os.path.join(root, "proc/device-tree/model")).lower())


def board_name(root: str = "/") -> str:
    model = _read_text(os.path.join(root, "proc/device-tree/model"))  # Jetson, Raspberry Pi
    if model:
        return model
    pc = " ".join(filter(None, (_read_text(os.path.join(root, "sys/class/dmi/id/sys_vendor")),
                                _read_text(os.path.join(root, "sys/class/dmi/id/product_name")))))
    cpu = next((line.split(":", 1)[1].strip() for line in _read_text(os.path.join(root, "proc/cpuinfo")).splitlines()
                if line.startswith("model name")), "")
    if pc and cpu:
        return f"{pc} ({cpu})"
    return pc or cpu or socket.gethostname()


def power_mode(root: str = "/") -> str:
    status = re.search(r"pmode:(\d+)", _read_text(os.path.join(root, "var/lib/nvpmodel/status")))
    if not status:
        return _read_text(os.path.join(root, "sys/firmware/acpi/platform_profile"))  # performance / balanced / ...
    mode = int(status.group(1))
    conf = _read_text(os.path.join(root, "etc/nvpmodel.conf"))
    names = {int(i): name for i, name in re.findall(r"POWER_MODEL\s+ID=(\d+)\s+NAME=([^\s>]+)", conf)}
    return names.get(mode, f"nvpmodel {mode}")


def default_openvino_device(root: str = "/") -> str:
    # same rule as deploy.sh: OpenVINO GPU on Intel graphics, otherwise CPU
    return "GPU" if "intel" in gpu_makers(root) else "CPU"


DISPLAY_PROCS = {"Xorg", "Xwayland", "gnome-shell", "kwin_wayland", "kwin_x11", "sway", "weston", "mutter"}


def process_tree_pids(root_pid: int, proc_root: str = "/proc") -> set[int]:
    """`root_pid` and all its current child / descendant PIDs in `proc_root`."""
    children: dict[int, list[int]] = {}
    alive = False
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return set()
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == root_pid:
            alive = True
        stat = _read_text(os.path.join(proc_root, entry, "stat"))
        rparen = stat.rfind(")")
        if rparen < 0:
            continue
        fields = stat[rparen + 2:].split()
        if len(fields) >= 2 and fields[1].isdigit():
            children.setdefault(int(fields[1]), []).append(pid)
    if not alive:
        return set()
    found, stack = {root_pid}, [root_pid]
    while stack:
        for child in children.get(stack.pop(), ()):
            if child not in found:
                found.add(child)
                stack.append(child)
    return found


def find_pid(target: str, proc_root: str = "/proc", ignore_pids: set[int] | None = None) -> tuple[int, str]:
    """Resolve a PID number or command substring to `(pid, command_text)`, or raise ValueError."""
    skip = (ignore_pids or set()) | {os.getpid()}
    target = target.strip()
    if target.isdigit():
        pid = int(target)
        cmd = _proc_command(pid, proc_root)
        if not cmd:
            raise ValueError(f"Process {pid} is not running.")
        return pid, cmd
    matches: list[tuple[int, str]] = []
    needle = target.lower()
    try:
        entries = os.listdir(proc_root)
    except OSError as e:
        raise ValueError(f"Cannot read {proc_root}: {e}") from e
    for entry in sorted(entries, key=lambda s: int(s) if s.isdigit() else 0):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid in skip:
            continue
        cmd = _proc_command(pid, proc_root)
        if cmd and needle in cmd.lower():
            matches.append((pid, cmd))
    if not matches:
        raise ValueError(f"No running process matching '{target}'.")
    return matches[-1]


def _proc_command(pid: int, proc_root: str = "/proc") -> str:
    raw = _read_bytes(os.path.join(proc_root, str(pid), "cmdline")).replace(b"\x00", b" ")
    return raw.decode("utf-8", errors="replace").strip() or _read_text(os.path.join(proc_root, str(pid), "comm"))


def process_accelerators(pids: set[int] | None = None, proc_root: str = "/proc") -> tuple[set[str], bool]:
    """Accelerators (`{'nvidia', 'gpu', 'npu'}`) opened by `pids` (or non-display processes if None), and fd_access."""
    accels: set[str] = set()
    readable = False
    if pids is None:
        try:
            scan = [int(e) for e in os.listdir(proc_root) if e.isdigit()]
        except OSError:
            return accels, False
    else:
        scan = sorted(pids)
    for pid in scan:
        if pids is None and _read_text(os.path.join(proc_root, str(pid), "comm")) in DISPLAY_PROCS:
            continue
        fd_dir = os.path.join(proc_root, str(pid), "fd")
        try:
            fds = os.listdir(fd_dir)
            readable = True
        except OSError:
            continue
        for fd in fds:
            try:
                link = os.readlink(os.path.join(fd_dir, fd))
            except OSError:
                continue
            if link.startswith(("/dev/nvidia", "/dev/nvidiactl", "/dev/nvhost", "/dev/nvmap")):
                accels.update(("nvidia", "gpu"))
            elif link.startswith(("/dev/dri/renderD", "/dev/kfd")):
                accels.add("gpu")
            elif link.startswith("/dev/accel/accel"):
                accels.add("npu")
    return accels, readable
