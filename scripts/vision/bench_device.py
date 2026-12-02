#!/usr/bin/env python3
"""FPS, power (W) and temperature (°C) of this computer, no ROS 2 needed.

Model test (default): the ASTROx model on the two field videos, both cameras in one batch-2 pass like the tractor.
CPUs, Intel GPUs and Intel NPUs run it with OpenVINO, NVIDIA GPUs with TensorRT. Program test (--run): runs your
own program and records Watts, °C and the FPS it prints (a number next to "fps" in its output).

  python3 bench_device.pyz                                # Intel GPU if there is one, else the CPU; 5 min
  python3 bench_device.pyz --device all --seconds 60      # every CPU / GPU / NPU here, then one comparison table
  python3 bench_device.pyz --device GPU                   # NVIDIA GPU (TensorRT), else Intel GPU (OpenVINO)
  python3 bench_device.pyz --device NPU                   # Intel NPU
  python3 bench_device.pyz --single                       # one camera, batch-1 model
  python3 bench_device.pyz --run "python3 my_app.py"      # your own program

Missing Python packages are installed once into ~/.cache/astro_bench/venv. First 10 s idle power, then model
loading and 10 s warm-up, then the measured time. Results in ~/sprayer_logs/bench/: one row per second, one line
per run in bench_summary.csv. (Inside the repo: python3 scripts/vision/bench_device.py, same options.)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
import os
import shutil
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = HERE if os.path.isfile(HERE) else ""  # running from the single file bench_device.pyz
if ARCHIVE:
    HERE = os.path.dirname(ARCHIVE)
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
# shared code: inside bench_device.pyz, next to this file in a copied kit, or in ros2_ws inside the repo
sys.path.insert(1, os.path.join(REPO, "ros2_ws", "src", "astro_console", "astro_console"))

import bench_runner  # noqa: E402
import device_setup  # noqa: E402
import host_sensors  # noqa: E402
from bench_runner import Plan, SetupError  # noqa: E402

OPENVINO_MODELS = {2: ("ASTROx_b2.fp16.xml", "ASTROx_b2.onnx"), 1: ("ASTROx.fp16.xml", "ASTROx.onnx")}
TENSORRT_MODELS = {2: ("ASTROx_b2.onnx",), 1: ("ASTROx.onnx",)}  # engines are built from the ONNX
ENGINE_MODULES = {"openvino": ["openvino"], "tensorrt": ["tensorrt", "cuda.bindings.runtime"]}
CACHE_DIR = os.path.expanduser(os.environ.get("BENCH_CACHE", "~/.cache/astro_bench"))
COOL_DOWN_S = 30
AMD_NPU = "needs AMD's Ryzen AI Software (onnxruntime + VitisAI), not installed here"
AMD_GPU = "AMD Radeon graphics have no OpenVINO or CUDA support"


@dataclass
class Target:
    """One device to measure and the engine that drives it."""

    label: str    # e.g. "NVIDIA GPU"
    engine: str   # "openvino" or "tensorrt"
    device: str   # OpenVINO device name: CPU, GPU, NPU or AUTO


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(line_buffering=True)  # progress shows up at once, also through tee
    host, sensors = host_sensors.host_info(), host_sensors.HostSensorReader()
    try:
        targets, skipped = ([], []) if args.run else choose_targets(args.device, host)
        if targets:
            device_setup.ensure_modules(needed_modules(targets))  # may install and restart this program
        if device_setup.allow_cpu_watts(host.rapl_locked):
            host = host_sensors.host_info()
        if args.run:
            test, plan = program_benchmark(args)
            return bench_runner.run_benchmark(test, plan, host, sensors).code
        if args.device.lower() == "all":
            return run_all(targets, skipped, args, host, sensors)
        test, plan = model_benchmark(targets[0], args)
    except SetupError as e:
        print(e)
        return 1
    return bench_runner.run_benchmark(test, plan, host, sensors).code


def needed_modules(targets: list[Target]) -> list[str]:
    engines = sorted({module for target in targets for module in ENGINE_MODULES[target.engine]})
    return ["cv2", "numpy", *engines]


def run_all(targets: list[Target], skipped: list[tuple[str, str]], args: argparse.Namespace, host, sensors) -> int:
    results = []
    for target in _expand_intel_gpus(targets):
        if results and not _cool_down():
            break
        try:
            test, plan = model_benchmark(target, args)
        except SetupError as e:
            print(e)
            skipped.append((target.label, str(e).splitlines()[0]))
            continue
        results.append(bench_runner.run_benchmark(test, plan, host, sensors))
        if results[-1].interrupted:
            break
    bench_runner.print_comparison(results, skipped)
    return 0 if any(r.code == 0 for r in results) else 1


def _expand_intel_gpus(targets: list[Target]) -> list[Target]:
    expanded = []
    for target in targets:
        if target.engine == "openvino" and target.device == "GPU":
            try:
                import openvino_run
                gpus = openvino_run.gpu_devices()
            except Exception:
                gpus = []
            if len(gpus) > 1:
                for dev_id, full_name, _ in gpus:
                    expanded.append(Target(f"Intel {dev_id} ({full_name})", "openvino", dev_id))
                continue
        expanded.append(target)
    return expanded


def _cool_down() -> bool:
    print(f"\nCooling down {COOL_DOWN_S} s before the next device (Ctrl+C stops)...")
    try:
        time.sleep(COOL_DOWN_S)
        return True
    except KeyboardInterrupt:
        return False


def choose_targets(wanted: str, host) -> tuple[list[Target], list[tuple[str, str]]]:
    """The devices to measure for --device, and the ones skipped with the reason."""
    wanted = wanted.upper()
    gpus = _gpu_targets(host)
    if not wanted:  # Jetson -> TensorRT, Intel GPU -> OpenVINO GPU, PC NVIDIA -> TensorRT, else CPU
        if host.jetson:
            return [Target("NVIDIA GPU", "tensorrt", "GPU")], []
        if "intel" in host.gpus:
            return [Target("Intel GPU", "openvino", "GPU")], []
        if "nvidia" in host.gpus:
            return [Target("NVIDIA GPU", "tensorrt", "GPU")], []
        return [Target("CPU", "openvino", "CPU")], []
    if wanted in ("CPU", "AUTO"):
        return [Target(wanted, "openvino", wanted)], []
    if wanted.startswith("GPU."):
        return [Target(f"Intel {wanted}", "openvino", wanted)], []
    if wanted.startswith("NPU."):
        if host.npu != "intel":
            raise SetupError("No Intel NPU found here.")
        return [Target(f"Intel {wanted}", "openvino", wanted)], []
    if wanted == "GPU":
        if not gpus:
            why = f"{AMD_GPU}. Use the CPU, or an NVIDIA / Intel GPU" if "amd" in host.gpus else "none found"
            raise SetupError(f"No GPU this benchmark can use here: {why}.")
        return gpus[:1], []
    if wanted == "NPU":
        if host.npu != "intel":
            amd = f"the AMD Ryzen AI NPU {AMD_NPU}. OpenVINO only runs Intel NPUs"
            why = amd if host.npu == "amd" else "none found"
            raise SetupError(f"No NPU this benchmark can use here: {why}.")
        return [Target("Intel NPU", "openvino", "NPU")], []
    if wanted == "ALL":
        return _all_targets(host, gpus)
    raise SetupError(f"Unknown --device {wanted}: use CPU, GPU, GPU.0, GPU.1, NPU, AUTO or all.")


def _gpu_targets(host) -> list[Target]:
    gpus = []
    if "nvidia" in host.gpus or host.jetson:
        gpus.append(Target("NVIDIA GPU", "tensorrt", "GPU"))
    if "intel" in host.gpus:
        gpus.append(Target("Intel GPU", "openvino", "GPU"))
    return gpus


def _all_targets(host, gpus: list[Target]) -> tuple[list[Target], list[tuple[str, str]]]:
    if host.jetson:
        targets = [*gpus]
        if device_setup._importable("openvino"):
            targets.append(Target("CPU", "openvino", "CPU"))
        return targets, []
    targets = [Target("CPU", "openvino", "CPU"), *gpus]
    skipped = []
    if host.npu == "intel":
        targets.append(Target("Intel NPU", "openvino", "NPU"))
    elif host.npu == "amd":
        skipped.append(("AMD NPU", AMD_NPU))
    if "amd" in host.gpus:
        skipped.append(("AMD GPU", AMD_GPU))
    return targets, skipped


def program_benchmark(args: argparse.Namespace):
    from your_program import ProgramTest

    csv_path = bench_runner.new_csv_path(args.out)
    test = ProgramTest(args.run, csv_path[:-len(".csv")] + "_program.log")
    return test, Plan(csv_path, args.seconds, f"your program: {args.run}", start_text="your program starts",
                      input_label="program")


def model_benchmark(target: Target, args: argparse.Namespace):
    model_runner, engine = _load_modules(target.engine)
    sources = find_sources(args)
    views = len(sources)
    if target.engine == "tensorrt":
        model = find_model(args, TENSORRT_MODELS[views], (".onnx", ".engine", ".plan"), "TensorRT")
        load = partial(engine.TensorRtEngine, model, os.path.join(CACHE_DIR, "trt"))
        backend, hint = "TensorRT", "Check the NVIDIA driver (nvidia-smi) and the tensorrt and cuda-python packages."
    else:
        target = _usable_openvino(target, engine, chosen_by_user=bool(args.device))
        model = find_model(args, OPENVINO_MODELS[views], (".xml", ".onnx"), "OpenVINO")
        load = partial(engine.OpenVinoEngine, model, target.device, os.path.join(CACHE_DIR, "ov_cache"))
        backend, hint = "OpenVINO", engine.device_hint(target.device)
    kind = "camera" if any(model_runner.is_camera(s) for s in sources) else "video"
    what = f"{os.path.basename(model)} on the {target.label}, {views} {kind}{'s' if views > 1 else ''}"
    if kind == "video":
        what += ", as fast as it can"
    test = model_runner.ModelTest(f"{os.path.basename(model)} on the {target.label}", load, sources, backend, hint)
    return test, Plan(bench_runner.new_csv_path(args.out), args.seconds, what, start_text="model loading",
                      input_label=f"{views}_{kind}s_py")


def _load_modules(engine: str):
    # imported only for a model test: they need opencv and openvino or tensorrt, --run needs none of them
    try:
        import model_runner
        if engine == "tensorrt":
            import tensorrt_run as engine_module
        else:
            import openvino_run as engine_module
    except ImportError as e:
        packages = "tensorrt cuda-python" if engine == "tensorrt" else "openvino opencv-python-headless numpy"
        raise SetupError(f"Missing Python package {e.name}: pip install {packages}") from e
    return model_runner, engine_module


def _usable_openvino(target: Target, openvino_run, chosen_by_user: bool) -> Target:
    if openvino_run.has_device(target.device):
        return target
    message = (f"OpenVINO cannot use the {target.label} here (it sees {', '.join(openvino_run.available_devices())}). "
               f"{openvino_run.device_hint(target.device)}")
    if chosen_by_user:
        raise SetupError(message)
    print(f"{message}\n  using the CPU instead")
    return Target("CPU", "openvino", "CPU")


def find_model(args: argparse.Namespace, names: tuple[str, ...], readable: tuple[str, ...], engine: str) -> str:
    if args.model:
        model = os.path.abspath(os.path.expanduser(args.model))
        if not os.path.isfile(model):
            raise SetupError(f"Model not found: {model}")
        if not model.endswith(readable):
            raise SetupError(f"{engine} cannot read {os.path.basename(model)}, it needs {' or '.join(readable)}.")
        return model
    model = _first_file(names, _model_dirs())
    if not model:
        bin_note = " and its .bin" if names[0].endswith(".xml") else ""
        raise SetupError(f"Model not found. Put {names[0]}{bin_note} next to this script, or pass --model.")
    return model


def find_sources(args: argparse.Namespace) -> list[str]:
    sources = [args.video or _first_file(("field_left.mp4",), _video_dirs()),
               args.video2 or _first_file(("field_right.mp4",), _video_dirs())]
    sources = sources[:1] if args.single else sources
    if not all(s and (s.isdigit() or os.path.exists(s)) for s in sources):
        raise SetupError("Videos not found. Put field_left.mp4 and field_right.mp4 next to this script, "
                         "or pass --video / --video2 (a number = camera).")
    return sources


def _model_dirs() -> tuple[str, ...]:
    return (*_bundled_data(), HERE, os.path.join(REPO, "ros2_ws", "weights"), os.path.join(REPO, "weights"))


def _video_dirs() -> tuple[str, ...]:
    return (*_bundled_data(), HERE, os.path.join(REPO, "ros2_ws", "videos"))


def _bundled_data() -> tuple[str, ...]:
    """The models and videos packed into bench_device.pyz, unpacked once into the cache folder."""
    if not ARCHIVE:
        return ()
    folder = os.path.join(CACHE_DIR, "data")
    with zipfile.ZipFile(ARCHIVE) as pyz:
        packed = [i for i in pyz.infolist() if i.filename.startswith("data/") and not i.is_dir()]
        todo = [i for i in packed if _size(os.path.join(folder, os.path.basename(i.filename))) != i.file_size]
        if todo:
            print(f"Unpacking the models and videos into {folder} (first run only)...")
            os.makedirs(folder, exist_ok=True)
        for info in todo:
            with pyz.open(info) as source, open(os.path.join(folder, os.path.basename(info.filename)), "wb") as target:
                shutil.copyfileobj(source, target)
    return (folder,) if packed else ()


def _size(path: str) -> int:
    return os.path.getsize(path) if os.path.isfile(path) else -1


def _first_file(names: tuple[str, ...], folders: tuple[str, ...]) -> str:
    for folder in folders:
        for name in names:
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                return path
    return ""


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog=os.path.basename(sys.argv[0]), description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=int, default=300, help="measured time after the warm-up (default 300)")
    p.add_argument("--device", default="", help="CPU, GPU, GPU.0, GPU.1, NPU, AUTO or all (default: Jetson/NVIDIA/Intel GPU, else CPU)")
    p.add_argument("--model", default="", help="model .xml / .onnx (OpenVINO) or .onnx / .engine (TensorRT); "
                                               "default: the ASTROx model for the camera count")
    p.add_argument("--single", action="store_true", help="one camera instead of two")
    p.add_argument("--video", default="", help="left video, or a camera number (default: field_left.mp4)")
    p.add_argument("--video2", default="", help="right video, or a camera number (default: field_right.mp4)")
    p.add_argument("--run", default="", metavar="COMMAND", help="measure your own program instead of the model")
    p.add_argument("--out", default="~/sprayer_logs/bench", help="output folder (default ~/sprayer_logs/bench)")
    args = p.parse_args(argv)
    if args.seconds < 1:
        p.error("--seconds must be at least 1")
    return args


if __name__ == "__main__":
    sys.exit(main())
