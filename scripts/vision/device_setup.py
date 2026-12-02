"""Gets this computer ready for the ROS-free benchmark: the Python packages the test needs, and CPU Watts access.

Missing packages go into ~/.cache/astro_bench/venv, made with the system's packages visible (so JetPack's TensorRT
and OpenCV still count), and then the benchmark starts again in that Python. Internet is needed once.
"""

from __future__ import annotations

from glob import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys

from bench_runner import SetupError

PIP_PACKAGE = {"cv2": "opencv-python-headless", "numpy": "numpy", "openvino": "openvino", "tensorrt": "tensorrt",
               "cuda.bindings.runtime": "cuda-python"}
VENV = os.path.expanduser(os.environ.get("BENCH_VENV", "~/.cache/astro_bench/venv"))
RESTARTED = "ASTRO_BENCH_RESTARTED"  # set when we already restarted once, so a failed install cannot loop


def _module_available(module: str) -> bool:
    if module == "cuda.bindings.runtime":
        return has_cudart()
    return _importable(module)


def ensure_modules(modules: list[str]) -> None:
    """Return when this Python can import `modules`; otherwise install them in the venv and restart there."""
    missing = [m for m in modules if not _module_available(m)]
    if not missing:
        return
    if os.environ.get(RESTARTED):
        raise SetupError(f"Still missing {', '.join(missing)} after installing them in {VENV}.")
    python = os.path.join(VENV, "bin", "python")
    if not os.path.exists(python):
        print(f"Making a Python environment for the benchmark in {VENV} (first run only)...")
        if subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", VENV]).returncode != 0:
            raise SetupError("Cannot make a Python environment: sudo apt install python3-venv")
    packages = [_pip_package(m) for m in missing if not _importable_in(python, m)]
    if packages:
        print(f"Installing {' '.join(packages)} (first run only, needs internet)...")
        if subprocess.run([python, "-m", "pip", "install", "--quiet", *packages]).returncode != 0:
            raise SetupError(f"pip could not install {' '.join(packages)} for Python {sys.version.split()[0]}. "
                             f"Run this with a Python that has them: /path/to/python {sys.argv[0]} ...")
    os.execve(python, [python, sys.argv[0], *sys.argv[1:]], {**os.environ, RESTARTED: "1"})


def allow_cpu_watts(rapl_locked: bool) -> bool:
    """Ask once for sudo to read the CPU energy counter, which only root can read after each boot."""
    if not rapl_locked or not sys.stdin.isatty():
        return False
    print("For CPU Watts, allow reading the CPU energy counter until the next reboot:")
    counters = glob("/sys/class/powercap/intel-rapl*/energy_uj")
    return subprocess.run(["sudo", "chmod", "a+r", *counters]).returncode == 0


def _pip_package(module: str) -> str:
    return cuda_python_requirement(cuda_major()) if module == "cuda.bindings.runtime" else PIP_PACKAGE[module]


def cuda_python_requirement(major: int) -> str:
    """The cuda-python that fits this CUDA: the newest one needs CUDA 13, JetPack 6 has CUDA 12."""
    if major == 12:
        return "cuda-python>=12.6,<13"  # 12.6 is the first with cuda.bindings
    return f"cuda-python>={major},<{major + 1}" if major else "cuda-python"


def cuda_major() -> int:
    """CUDA major version of the driver (nvidia-smi) or, on a Jetson, of JetPack's toolkit; 0 when unknown."""
    if shutil.which("nvidia-smi"):
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10).stdout
        found = re.search(r"CUDA Version: (\d+)", out)
        if found:
            return int(found.group(1))
    try:
        with open("/usr/local/cuda/version.json", encoding="utf-8") as f:
            return int(json.load(f)["cuda"]["version"].split(".")[0])
    except (OSError, ValueError, KeyError):
        return 0


def _has_libcudart_so() -> bool:
    import ctypes
    import ctypes.util
    for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0",
                 "/usr/local/cuda/lib64/libcudart.so", ctypes.util.find_library("cudart") or ""):
        if not name:
            continue
        try:
            ctypes.CDLL(name)
            return True
        except OSError:
            continue
    return False


def has_cudart() -> bool:
    return _importable("cuda.bindings.runtime") or _importable("cuda.cudart") or _has_libcudart_so()


def _importable(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):  # a dotted name whose parent package is missing
        return False


def _importable_in(python: str, module: str) -> bool:
    return subprocess.run([python, "-c", f"import {module}"], capture_output=True).returncode == 0
