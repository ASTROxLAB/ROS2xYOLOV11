#!/usr/bin/env python3
"""Benchmark this computer with the ROS 2 vision node: FPS, power (W) and temperature (°C), no web console.

Runs only the vision node on videos/field_left.mp4 + field_right.mp4 (or the cameras):
10 s idle power, model loading, 10 s warm-up, then the measured time. Writes one CSV row
per second and adds one line per run to bench_summary.csv.

  ros2 run astro_console hw_benchmark                                   # Intel NUC / UDOO, 5 min
  ros2 run astro_console hw_benchmark --device NPU                      # OpenVINO on the NPU
  ros2 run astro_console hw_benchmark --model ~/ASTROx_b2.fp16.engine   # Jetson (TensorRT)
  ros2 run astro_console hw_benchmark --cameras --seconds 900           # live cameras, heat test

Watts: Jetson = whole module (INA3221 VDD_IN), PC = CPU package (RAPL) + NVIDIA card with TensorRT.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

import rclpy
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from std_msgs.msg import String

from astro_console import bench_runner, host_sensors
from astro_console.bench_runner import SetupError

LOAD_TIMEOUT_S = 300
ATTACH_TIMEOUT_S = 15
TELEMETRY_FRESH_S = 3.0
TELEMETRY_LOST_S = 15.0
VISION_FAILED = "Vision pipeline failed to start"  # the vision node's own log line


class VisionNodeTest:
    """The ROS 2 vision node as a BenchTest: launched here (or already running), read from /astro/telemetry."""

    def __init__(self, launch_args: list[str], log_path: str, model: str = "") -> None:
        self.launch_args = launch_args  # empty: measure a node that is already running
        self.log_path = log_path
        self.model = model
        self.name, self.backend, self.device = "the vision node", "", ""
        self.batch2: bool | None = None
        self.views: int | None = None
        self._process: subprocess.Popen | None = None
        self._log = None
        self._start_error = ""
        self._started_at = 0.0
        self._telemetry: dict = {}
        self._telemetry_at = -1e9
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # keep Ctrl+C a normal KeyboardInterrupt
        self._node = Node("hw_benchmark")
        self._node.create_subscription(String, "/astro/telemetry", self._on_telemetry, 10)
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        threading.Thread(target=self._executor.spin, daemon=True).start()

    @property
    def attached(self) -> bool:
        return not self.launch_args

    def start(self) -> None:
        self._started_at = time.monotonic()
        if self.attached:
            return
        self._log = open(self.log_path, "w", encoding="utf-8")
        try:
            self._process = subprocess.Popen(["ros2", "launch", "astro_vision", "vision_node.launch.py",
                                              *self.launch_args], stdout=self._log, stderr=subprocess.STDOUT,
                                             env=dict(os.environ, PYTHONUNBUFFERED="1"))
        except OSError as e:
            self._start_error = f"cannot run ros2 launch ({e}), source install/setup.bash first"

    def ready(self) -> bool:
        return self._fresh()

    def problem(self, phase: str) -> str:
        if self._start_error:
            return self._start_error
        if self._process is not None and self._process.poll() is not None:
            return "the vision node exited"
        if phase == "load":
            return self._loading_problem(time.monotonic() - self._started_at)
        if time.monotonic() - self._telemetry_at > TELEMETRY_LOST_S:
            return "the vision node stopped sending telemetry"
        return ""

    def _loading_problem(self, waited_s: float) -> str:
        if self.attached:
            return "no /astro/telemetry from a running vision node" if waited_s > ATTACH_TIMEOUT_S else ""
        if VISION_FAILED in _read_log(self.log_path):
            return "the vision node could not start"
        if waited_s > LOAD_TIMEOUT_S:
            return f"no frames after {LOAD_TIMEOUT_S} s"
        return ""

    def finished(self) -> bool:
        return False

    def numbers(self, now: float) -> dict:
        if not self._fresh():
            return {}
        t = self._telemetry
        return {"pipeline_fps": t.get("step_rate_hz"), "cam0_fps": t.get("cam0_fps"), "cam1_fps": t.get("cam1_fps"),
                "infer_ms": t.get("inference_ms"), "total_ms": t.get("total_ms")}

    def counts_nvidia_card(self) -> bool:
        return self.model.endswith(".engine") or self.backend == "TensorRT"

    def failure_details(self) -> list[str]:
        if self.attached:
            return ["Start the vision node first, with the same ROS_DOMAIN_ID as this terminal."]
        if self._process is None:
            return []
        lines = [line for line in _read_log(self.log_path).splitlines() if "[spray]" not in line]
        first_error = next((i for i, line in enumerate(lines) if "error" in line.lower()), max(0, len(lines) - 15))
        return lines[first_error:first_error + 15] + [
            f"Vision log: {self.log_path}",
            "Check --model (.engine on Jetson, .xml on Intel) and --device (GPU, NPU or CPU)."]

    def close(self) -> None:
        _stop(self._process)
        if self._log:
            self._log.close()
        self._executor.shutdown()
        self._node.destroy_node()
        rclpy.shutdown()

    def _on_telemetry(self, msg: String) -> None:
        try:
            telemetry = json.loads(msg.data)
        except ValueError:
            return
        self._telemetry, self._telemetry_at = telemetry, time.monotonic()
        self.backend = str(telemetry.get("backend", ""))
        self.device = str(telemetry.get("device", ""))
        self.batch2 = telemetry.get("batch2")
        self.views = telemetry.get("views")
        self.name = bench_runner.describe(self.backend, self.device, self.views, self.batch2)

    def _fresh(self) -> bool:
        return time.monotonic() - self._telemetry_at < TELEMETRY_FRESH_S


def _stop(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)  # like Ctrl+C, so ros2 launch closes the cameras and the engine itself
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _read_log(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def workspace_dir() -> str:
    # install/astro_console/share/astro_console -> the ros2_ws folder
    return os.path.abspath(os.path.join(get_package_share_directory("astro_console"), "..", "..", "..", ".."))


def vision_running(proc_root: str = "/proc") -> bool:
    for pid in os.listdir(proc_root):
        if not pid.isdigit():
            continue
        try:
            with open(os.path.join(proc_root, pid, "cmdline"), "rb") as f:
                argv = (f.read() or b"").decode(errors="replace").split("\0")
        except OSError:
            continue
        if argv[0].endswith("astro_vision/vision_node") or (
                argv[0].endswith("component_container_mt") and any("astro_vision_container" in a for a in argv)):
            return True
    return False


def launch_args(ws: str, profile: str, device: str, model: str = "", cameras: bool = False,
                realtime: bool = False, overrides: tuple[str, ...] | list[str] = ()) -> list[str]:
    # backend auto: picked from the model file (.engine TensorRT, .xml OpenVINO, .onnx OpenVINO or OpenCV)
    args = {"params": profile, "backend": "auto", "ov_device": device}
    if model:
        args["model_path"] = model
    if not cameras:
        args.update(camera_mode="dual", source=os.path.join(ws, "videos", "field_left.mp4"),
                    source2=os.path.join(ws, "videos", "field_right.mp4"), video_loop="true",
                    video_realtime="true" if realtime else "false")  # false: every frame, as fast as it can
    for override in overrides:
        name, value = override.split(":=", 1)
        args[name] = value
    return [f"{name}:={value}" for name, value in args.items()]


def _launch_settings(args: argparse.Namespace) -> tuple[list[str], str]:
    """The vision launch arguments and model path, or a SetupError that says what to fix."""
    if vision_running():
        raise SetupError("A vision node is already running here (astro-field service or another test).\n"
                         "Stop it first (sudo systemctl stop astro-field), or measure it as it is with --attach.")
    try:
        profile = os.path.join(get_package_share_directory("astro_bringup"), "config", args.tractor,
                               "vision_node.yaml")
    except PackageNotFoundError:
        profile = ""
    if not os.path.isfile(profile):
        raise SetupError(f"No vision settings for tractor '{args.tractor}' in astro_bringup/config "
                         "(build the workspace first).")
    model = os.path.abspath(os.path.expanduser(args.model)) if args.model else ""
    if model and not os.path.isfile(model):
        raise SetupError(f"Model not found: {model}")
    ws = workspace_dir()
    video = os.path.join(ws, "videos", "field_left.mp4")
    if not args.cameras and not os.path.isfile(video):
        raise SetupError(f"Missing {video}: copy the two field videos into {ws}/videos or use --cameras.")
    return launch_args(ws, profile, args.device, model, args.cameras, args.realtime, args.overrides), model


def _only_local_discovery() -> None:
    # see only our own vision node, not other computers on the same network
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    if os.environ.get("ROS_DISTRO") in ("foxy", "galactic", "humble"):
        os.environ["ROS_LOCALHOST_ONLY"] = "1"


def _plan(args: argparse.Namespace, csv_path: str) -> bench_runner.Plan:
    if args.attach:
        return bench_runner.Plan(csv_path, args.seconds, "the vision node that is already running", start_text="",
                                 input_label="attached", idle_s=0, warmup_s=0)
    source = ("cameras" if args.cameras else "field videos at recorded speed" if args.realtime
              else "field videos, as fast as possible")
    model = args.model or f"model from the {args.tractor} profile"
    label = "cameras" if args.cameras else "videos_realtime" if args.realtime else "videos"
    return bench_runner.Plan(csv_path, args.seconds, f"{model}, {source}", start_text="vision start",
                             input_label=label)


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="hw_benchmark", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=int, default=300, help="measured time after the warm-up (default 300)")
    p.add_argument("--model", default="", help="model file .xml, .onnx or .engine (default: the profile's model)")
    p.add_argument("--device", default=os.environ.get("DEVICE") or host_sensors.default_openvino_device(),
                   help="OpenVINO device GPU, NPU, CPU or AUTO (default: GPU on Intel graphics, else CPU)")
    p.add_argument("--tractor", default=os.environ.get("TRACTOR") or ("rua" if host_sensors.is_jetson() else "intel"),
                   help="settings folder in astro_bringup/config (default: rua on Jetson, else intel)")
    p.add_argument("--cameras", action="store_true", help="use the profile's cameras instead of the field videos")
    p.add_argument("--realtime", action="store_true",
                   help="play the videos at their recorded speed, like cameras (default: as fast as possible)")
    p.add_argument("--attach", action="store_true", help="measure a vision node that is already running")
    p.add_argument("--out", default="~/sprayer_logs/bench", help="output folder (default ~/sprayer_logs/bench)")
    p.add_argument("overrides", nargs="*", metavar="name:=value", help="more vision parameters, e.g. batch_size:=1")
    args = p.parse_intermixed_args(argv)
    if args.seconds < 1:
        p.error("--seconds must be at least 1")
    bad = [o for o in args.overrides if ":=" not in o]
    if bad:
        p.error(f"expected name:=value, got: {' '.join(bad)}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(remove_ros_args(sys.argv)[1:] if argv is None else argv)
    sys.stdout.reconfigure(line_buffering=True)  # progress shows up at once, also through tee
    try:
        launch, model = ([], "") if args.attach else _launch_settings(args)
    except SetupError as e:
        print(e)
        return 1
    if not args.attach:
        _only_local_discovery()
    csv_path = bench_runner.new_csv_path(args.out)
    test = VisionNodeTest(launch, csv_path[:-len(".csv")] + "_vision.log", model)
    result = bench_runner.run_benchmark(test, _plan(args, csv_path), host_sensors.host_info(),
                                        host_sensors.HostSensorReader())
    return result.code


if __name__ == "__main__":
    sys.exit(main())
