"""The OpenVINO engine for the ROS-free benchmark: CPUs, Intel GPUs and Intel NPUs.

Same settings as the tractor's vision node: LATENCY hint and FP16 on GPU.
"""

from __future__ import annotations

import openvino as ov


def _clean_gpu_name(name: str) -> str:
    return " ".join(name.replace("(R)", "").replace("(TM)", "").split())


def available_devices() -> list[str]:
    return ov.Core().available_devices  # e.g. ["CPU", "GPU.0", "NPU"]


def gpu_devices() -> list[tuple[str, str, bool]]:
    """Intel OpenVINO GPU devices as (id, full_name, is_discrete)."""
    core = ov.Core()
    found = []
    for dev in core.available_devices:
        if not dev.startswith("GPU"):
            continue
        full, discrete = dev, False
        try:
            full = _clean_gpu_name(str(core.get_property(dev, "FULL_DEVICE_NAME"))) or dev
        except Exception:
            pass
        try:
            discrete = "DISCRETE" in str(core.get_property(dev, "DEVICE_TYPE")).upper()
        except Exception:
            pass
        found.append((dev, full, discrete))
    return found


def best_gpu_device() -> str:
    for dev, _, discrete in gpu_devices():
        if discrete:
            return dev
    return "GPU"


def has_device(device: str) -> bool:
    if device.split(":")[0] in ("AUTO", "MULTI", "HETERO"):
        return True
    avail = available_devices()
    if "." in device:
        return device in avail
    return any(found.split(".")[0] == device.split(".")[0] for found in avail)


def device_hint(device: str) -> str:
    if device.startswith("GPU"):
        return ("Intel GPU: sudo apt install intel-opencl-icd ocl-icd-libopencl1 libze-intel-gpu1, "
                "then sudo usermod -aG render,video $USER and log in again.")
    if device.startswith("NPU"):
        return "Intel NPU: install the NPU driver (github.com/intel/linux-npu-driver) and check /dev/accel/accel0."
    return ""


class OpenVinoEngine:
    backend = "OpenVINO"

    def __init__(self, model_path: str, device: str, cache_dir: str) -> None:
        core = ov.Core()
        core.set_property({"CACHE_DIR": cache_dir})
        if device == "GPU":
            device = best_gpu_device()
        model = core.read_model(model_path)
        self.batch, _, self.height, self.width = (int(d) for d in model.input(0).shape)
        config = {"PERFORMANCE_HINT": "LATENCY"}
        if device.startswith("GPU"):
            config["INFERENCE_PRECISION_HINT"] = "f16"
        compiled = core.compile_model(model, device, config)
        self._request = compiled.create_infer_request()
        labels = []
        for dev in compiled.get_property("EXECUTION_DEVICES"):
            if dev.startswith(("GPU", "NPU")):
                try:
                    full = _clean_gpu_name(str(core.get_property(dev, "FULL_DEVICE_NAME")))
                    if full:
                        labels.append(f"{dev} ({full})")
                        continue
                except Exception:
                    pass
            labels.append(dev)
        self.device = ",".join(labels)

    def infer(self, blob):
        return self._request.infer({0: blob})[0]

    def close(self) -> None:
        pass
