"""Unit tests for reading Watts, °C and the board name from a fake sysfs."""

import builtins
import os

from astro_console import host_sensors
from astro_console.host_sensors import HostSensorReader, parse_nvidia_smi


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
    assert reader.sample(100.0) == {
        "power_w": 18.0,
        "power_source": "ina3221",
        "cpu_temp_c": 54.5,
        "gpu_temp_c": 51.2,
    }


def test_jetson_power_gated_thermal_zone_eagain(tmp_path, monkeypatch):
    sys_root = str(tmp_path / "sys")
    _write(sys_root, "class/thermal/thermal_zone0/type", "cpu-thermal\n")
    _write(sys_root, "class/thermal/thermal_zone0/temp", "58200\n")
    _write(sys_root, "class/thermal/thermal_zone1/type", "gpu-thermal\n")
    gpu_temp = _write(sys_root, "class/thermal/thermal_zone1/temp", "")
    _write(sys_root, "class/thermal/thermal_zone2/type", "cv0-thermal\n")
    untracked_temp = _write(sys_root, "class/thermal/thermal_zone2/temp", "60000\n")

    real_open = builtins.open
    r_fd, w_fd = os.pipe2(os.O_NONBLOCK)  # reading r_fd triggers kernel EAGAIN -> CPython FileIO returns None

    def fake_open(file, *args, **kwargs):
        if file == untracked_temp:
            raise AssertionError("untracked thermal_zone temp should not be polled")
        if file == gpu_temp:
            return real_open(r_fd, *args, closefd=False, **kwargs)
        return real_open(file, *args, **kwargs)

    try:
        monkeypatch.setattr(builtins, "open", fake_open)
        sample = HostSensorReader(sys_root=sys_root).sample(1.0)
        assert sample["cpu_temp_c"] == 58.2
        assert sample["gpu_temp_c"] is None
    finally:
        os.close(r_fd)
        os.close(w_fd)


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


def test_amd_socket_power_when_rapl_is_missing(tmp_path):
    sys_root = str(tmp_path / "sys")
    _write(sys_root, "class/hwmon/hwmon0/name", "amdgpu\n")
    _write(sys_root, "class/hwmon/hwmon0/power1_input", "14520000\n")  # µW
    _write(sys_root, "class/hwmon/hwmon1/name", "k10temp\n")
    _write(sys_root, "class/hwmon/hwmon1/temp1_label", "Tctl\n")
    _write(sys_root, "class/hwmon/hwmon1/temp1_input", "46400\n")

    s = HostSensorReader(sys_root=sys_root).sample(1.0)
    assert (s["power_w"], s["power_source"], s["cpu_temp_c"]) == (14.52, "amdgpu", 46.4)


def test_intel_arc_dgpu_energy_with_and_without_rapl(tmp_path):
    # Discrete Intel Arc (xe) exposes energy1_input alongside CPU RAPL
    sys_root = str(tmp_path / "sys")
    _write(sys_root, "class/powercap/intel-rapl:0/name", "package-0\n")
    _write(sys_root, "class/powercap/intel-rapl:0/max_energy_range_uj", "100000000\n")
    rapl_e = _write(sys_root, "class/powercap/intel-rapl:0/energy_uj", "10000000\n")
    _write(sys_root, "class/hwmon/hwmon0/name", "xe\n")
    arc_e = _write(sys_root, "class/hwmon/hwmon0/energy1_input", "20000000\n")
    _write(sys_root, "class/hwmon/hwmon0/temp1_input", "59000\n")

    reader = HostSensorReader(sys_root=sys_root)
    assert reader.sample(10.0)["power_w"] is None  # warmup
    with open(rapl_e, "w", encoding="utf-8") as f:
        f.write("25000000\n")  # +15 J -> 15 W
    with open(arc_e, "w", encoding="utf-8") as f:
        f.write("45000000\n")  # +25 J -> 25 W
    s = reader.sample(11.0)
    assert (s["power_w"], s["power_source"], s["gpu_temp_c"]) == (40.0, "rapl+xe", 59.0)

    # Without RAPL (e.g. locked or missing), discrete Intel Arc energy still reports xe Watts
    sys_no_rapl = str(tmp_path / "sys2")
    _write(sys_no_rapl, "class/hwmon/hwmon0/name", "xe\n")
    arc2_e = _write(sys_no_rapl, "class/hwmon/hwmon0/energy1_input", "1000000\n")
    r2 = HostSensorReader(sys_root=sys_no_rapl)
    assert r2.sample(1.0)["power_w"] is None
    with open(arc2_e, "w", encoding="utf-8") as f:
        f.write("23000000\n")  # +22 J -> 22 W
    s2 = r2.sample(2.0)
    assert (s2["power_w"], s2["power_source"]) == (22.0, "xe")


def test_jetson_board_and_power_mode(tmp_path):
    root = str(tmp_path)
    _write(root, "proc/device-tree/model", "NVIDIA Jetson Orin NX Engineering Reference Developer Kit\x00")
    _write(root, "var/lib/nvpmodel/status", "pmode:0000 fmode:quiet\n")
    _write(root, "etc/nvpmodel.conf", "< POWER_MODEL ID=0 NAME=MAXN >\nCPU_ONLINE CORE_0 1\n"
                                      "< POWER_MODEL ID=1 NAME=10W >\n")
    info = host_sensors.host_info(root)
    assert info.jetson
    assert info.board == "NVIDIA Jetson Orin NX Engineering Reference Developer Kit"
    assert info.power_mode == "MAXN"
    assert not info.nvidia_card  # the Jetson GPU is counted in the module Watts
    assert host_sensors.default_openvino_device(root) == "CPU"


def test_orin_nano_power_mode_is_named_not_numbered(tmp_path):
    # Orin Nano Super: mode 0 is 15 W, the fastest (MAXN_SUPER) is mode 2; on an Orin NX it is mode 0
    root = str(tmp_path)
    _write(root, "proc/device-tree/model", "NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super\x00")
    _write(root, "etc/nv_tegra_release", "# R36 (release), REVISION: 4.7\n")
    _write(root, "etc/nvpmodel.conf", "# < POWER_MODEL ID=id_num NAME=mode_name >\n< POWER_MODEL ID=0 NAME=15W >\n"
                                      "< POWER_MODEL ID=1 NAME=25W >\n< POWER_MODEL ID=2 NAME=MAXN_SUPER >\n"
                                      "< POWER_MODEL ID=3 NAME=7W >\n")
    _write(root, "var/lib/nvpmodel/status", "pmode:0002")
    info = host_sensors.host_info(root)
    assert (info.jetson, info.board, info.power_mode) == (
        True, "NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super", "MAXN_SUPER")
    _write(root, "var/lib/nvpmodel/status", "pmode:0000")
    assert host_sensors.power_mode(root) == "15W"


def test_mini_pc_board_power_mode_and_device(tmp_path):
    root = str(tmp_path)
    _write(root, "sys/class/dmi/id/sys_vendor", "ASUSTeK COMPUTER INC.\n")
    _write(root, "sys/class/dmi/id/product_name", "NUC14RVH\n")
    _write(root, "proc/cpuinfo", "processor\t: 0\nmodel name\t: Intel(R) Core(TM) Ultra 7 155H\n")
    _write(root, "sys/firmware/acpi/platform_profile", "balanced\n")
    _write(root, "sys/class/drm/renderD128/device/vendor", "0x8086\n")
    info = host_sensors.host_info(root)
    assert not info.jetson
    assert info.board == "ASUSTeK COMPUTER INC. NUC14RVH (Intel(R) Core(TM) Ultra 7 155H)"
    assert info.power_mode == "balanced"
    assert host_sensors.default_openvino_device(root) == "GPU"


def test_gpu_and_npu_makers(tmp_path):
    root = str(tmp_path)
    _write(root, "sys/class/drm/renderD128/device/vendor", "0x1002\n")  # AMD Radeon
    _write(root, "sys/class/drm/renderD129/device/vendor", "0x10de\n")  # NVIDIA
    os.makedirs(os.path.join(root, "sys/bus/pci/drivers/amdxdna"))
    os.makedirs(os.path.join(root, "sys/class/accel/accel0/device"))
    os.symlink(os.path.join(root, "sys/bus/pci/drivers/amdxdna"), os.path.join(root, "sys/class/accel/accel0/device/driver"))

    assert host_sensors.gpu_makers(root) == ("amd", "nvidia")
    assert host_sensors.npu_maker(root) == "amd"
    assert host_sensors.npu_maker(str(tmp_path / "none")) == ""
    assert host_sensors.default_openvino_device(root) == "CPU"  # OpenVINO only drives Intel GPUs


def test_nvidia_smi_lines():
    assert parse_nvidia_smi("35.20, 61\n") == (35.2, 61.0)
    assert parse_nvidia_smi("[N/A], 40\n12.5, 45\n") == (12.5, 45.0)
    assert parse_nvidia_smi("") == (None, None)


def test_process_tree_find_pid_and_accelerators(tmp_path):
    proc = str(tmp_path / "proc")
    _write(proc, "100/stat", "100 (python3) S 1 100 100 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 1 0 0\n")
    _write(proc, "100/cmdline", "python3\0my_tracker.py\0")
    _write(proc, "101/stat", "101 (trt worker) R 100 100 100 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 2 0 0\n")
    _write(proc, "101/comm", "trt_worker\n")
    os.makedirs(os.path.join(proc, "101/fd"), exist_ok=True)
    os.symlink("/dev/nvidiactl", os.path.join(proc, "101/fd/3"))

    _write(proc, "200/stat", "200 (Xorg) S 1 200 200 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 3 0 0\n")
    _write(proc, "200/comm", "Xorg\n")
    os.makedirs(os.path.join(proc, "200/fd"), exist_ok=True)
    os.symlink("/dev/nvidia0", os.path.join(proc, "200/fd/4"))

    assert host_sensors.process_tree_pids(100, proc) == {100, 101}
    assert host_sensors.find_pid("my_tracker", proc) == (100, "python3 my_tracker.py")
    assert host_sensors.process_accelerators({100, 101}, proc) == ({"nvidia", "gpu"}, True)
    assert host_sensors.process_accelerators({200}, proc) == ({"nvidia", "gpu"}, True)
    # System-wide scan ignores display server (Xorg) so idle desktop doesn't look like a GPU compute job
    assert host_sensors.process_accelerators(None, proc) == ({"nvidia", "gpu"}, True)
    os.unlink(os.path.join(proc, "101/fd/3"))
    assert host_sensors.process_accelerators(None, proc) == (set(), True)
