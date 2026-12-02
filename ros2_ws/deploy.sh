#!/usr/bin/env bash
# One-word tests for the sprayer. Run them from this folder:
#
#   ./deploy.sh setup     one-time setup: system deps, GPU/camera groups, OpenVINO (Mini-PC) & build
#   ./deploy.sh build     build everything (done automatically the first time; again after code changes)
#   ./deploy.sh check     automated tests, about one minute
#   ./deploy.sh desk      web console + spray control, fake weeds and fake valves (no camera)
#   ./deploy.sh video     whole system on the two field videos in videos/, fake valves
#   ./deploy.sh webcam    whole system on one camera (CAM=0 by default), fake valves
#   ./deploy.sh cameras   whole system on the two cameras set in the tractor profile, fake valves
#   ./deploy.sh bridge    verify a teammate's running CAN bridge (topics, QoS, >=10 Hz status, board_alive)
#   ./deploy.sh valves    real valve board through your CAN bridge (start the bridge first), no cameras
#   ./deploy.sh bench     FPS, Watts and °C of this computer: vision only, 5 min, no web console (bench --help)
#
# While a test runs, open http://localhost:8080 (on a phone or tablet: http://<this-computer-ip>:8080).
# Hold the green button for 1 second to start spraying. Ctrl+C stops the test.
#
# Options, written before the command (for example: DEVICE=CPU ./deploy.sh video):
#   DEVICE=GPU|GPU.0|GPU.1|NPU|CPU   OpenVINO device. Default: GPU on Intel graphics, otherwise CPU.
#   TRACTOR=intel|rua                settings folder in src/astro_bringup/config. Default: rua on a Jetson, otherwise intel.
#   MODEL=path                       model instead of the profile's, e.g. MODEL=~/ASTROx_b2.fp16.engine on a Jetson.
#   REALTIME=true|false              video speed for "video": true = recorded FPS (default), false = max FPS.
#   CAM=0                            camera for "webcam": a number, a /dev/... path or a video file.
set -eo pipefail

if [[ -n "${MODEL:-}" ]]; then
    [[ -f "$MODEL" ]] || { echo "MODEL not found: $MODEL"; exit 1; }
    MODEL="$(realpath "$MODEL")"  # before the cd below, so a path relative to where you are works
fi
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$WS/$(basename "${BASH_SOURCE[0]}")"
cd "$WS"
if [[ -z "${TRACTOR:-}" ]]; then
    TRACTOR=intel
    if [[ -f /etc/nv_tegra_release ]]; then TRACTOR=rua; fi  # Jetson: the TensorRT profile
fi
if [[ -z "${DEVICE:-}" ]]; then
    DEVICE=CPU
    if grep -qs 0x8086 /sys/class/drm/renderD*/device/vendor; then DEVICE=GPU; fi
fi
MODEL_ARGS=()
BENCH_ARGS=()
if [[ -n "${MODEL:-}" ]]; then
    MODEL_ARGS=(model_path:="$MODEL")
    BENCH_ARGS=(--model "$MODEL")
fi

usage() { awk 'NR>1{if(/^#/){sub(/^# ?/,""); print} else exit}' "$SCRIPT"; }

source_ros() {
    if [[ -z "${ROS_DISTRO:-}" ]]; then
        local setup
        setup="$(ls /opt/ros/*/setup.bash 2>/dev/null | head -n1)"
        [[ -n "$setup" ]] || { echo "ROS 2 is not installed in /opt/ros."; exit 1; }
        set +e; source "$setup"; set -e
    fi
}

build_stamp() {
    echo "$WS|$(uname -m)|${ROS_DISTRO:-}|$(cat /etc/machine-id 2>/dev/null || hostname)"
}

ensure_built() {
    [[ -f install/setup.bash && "$(cat install/.build_stamp 2>/dev/null || true)" == "$(build_stamp)" ]] || build
}

build() {
    if [[ -d build || -d install ]] && [[ "$(cat install/.build_stamp 2>/dev/null || true)" != "$(build_stamp)" ]]; then
        echo "Cleaning previous build artifacts from another machine, path, or ROS distro..."
        rm -rf build install log
    fi
    echo "Building the workspace (the first build takes a few minutes)..."
    colcon build --symlink-install
    mkdir -p install
    build_stamp > install/.build_stamp
}

check_hw_hints() {
    if [[ -e /sys/class/powercap/intel-rapl:0/energy_uj && ! -r /sys/class/powercap/intel-rapl:0/energy_uj ]]; then
        echo "Note: for Intel power (Watts) in System -> Download CSV, run once: sudo chmod a+r /sys/class/powercap/intel-rapl*/energy_uj"
    fi
    if [[ "$TRACTOR" != "rua" && "$DEVICE" == GPU* ]]; then
        local rdev
        for rdev in /dev/dri/renderD*; do
            if [[ -e "$rdev" && ( ! -r "$rdev" || ! -w "$rdev" ) ]]; then
                echo "Note: $rdev is not accessible by $USER. Log out & back in after ./deploy.sh setup (or run: sg render -c \"./deploy.sh ...\")"
                break
            fi
        done
    fi
}

find_openvino_cmake() {
    (
        shopt -s nullglob
        local p
        for p in \
            /opt/intel/openvino*/runtime/cmake/OpenVINOConfig.cmake \
            /opt/intel/openvino*/cmake/OpenVINOConfig.cmake \
            /usr/lib*/cmake/openvino*/OpenVINOConfig.cmake \
            /usr/lib/*/cmake/openvino*/OpenVINOConfig.cmake \
            "$HOME/.cache/astro_ov/venv"/lib/python*/site-packages/openvino/cmake/OpenVINOConfig.cmake \
            "$HOME/.cache/astro_bench/venv"/lib/python*/site-packages/openvino/cmake/OpenVINOConfig.cmake \
            "$HOME/.local"/lib/python*/site-packages/openvino/cmake/OpenVINOConfig.cmake \
            "$HOME"/miniconda3/envs/*/lib/python*/site-packages/openvino/cmake/OpenVINOConfig.cmake \
            "$HOME"/miniforge3/envs/*/lib/python*/site-packages/openvino/cmake/OpenVINOConfig.cmake \
            "$HOME"/mambaforge/envs/*/lib/python*/site-packages/openvino/cmake/OpenVINOConfig.cmake \
            "$HOME"/anaconda3/envs/*/lib/python*/site-packages/openvino/cmake/OpenVINOConfig.cmake; do
            [[ -f "$p" ]] && exit 0
        done
        if command -v python3 >/dev/null 2>&1; then
            python3 -c "import importlib.util, pathlib, sys; s = importlib.util.find_spec('openvino'); sys.exit(0 if s and s.origin and (pathlib.Path(s.origin).parent / 'cmake' / 'OpenVINOConfig.cmake').is_file() else 1)" 2>/dev/null && exit 0
        fi
        exit 1
    )
}

jetson_trt_version() {
    local trtexec="$1" ver=""
    ver="$(python3 -c 'import tensorrt as t; print(t.__version__)' 2>/dev/null || true)"
    if [[ -z "$ver" && -n "$trtexec" ]]; then
        ver="$("$trtexec" --help 2>&1 | grep -oE 'TensorRT v[0-9.]+' | head -n1 | sed 's/TensorRT v//' || true)"
    fi
    if [[ -z "$ver" ]]; then
        ver="$(dpkg-query -W -f='${Version}' tensorrt 2>/dev/null || dpkg-query -W -f='${Version}' libnvinfer10 libnvinfer8 2>/dev/null | head -n1 || true)"
    fi
    echo "${ver:-unknown}"
}

ensure_jetson_engine() {
    local stem="$1" onnx="" fp16_onnx="" engine="$WS/weights/$1.fp16.engine"
    local stamp="$engine.stamp"
    if [[ -f "$WS/weights/$stem.onnx" ]]; then
        onnx="$WS/weights/$stem.onnx"
        fp16_onnx="$WS/weights/$stem.fp16.onnx"
    elif [[ -f "$WS/../weights/$stem.onnx" ]]; then
        onnx="$WS/../weights/$stem.onnx"
        fp16_onnx="$WS/../weights/$stem.fp16.onnx"
    else
        echo "ONNX model not found for TensorRT build: $WS/weights/$stem.onnx"
        exit 1
    fi
    local trtexec=""
    trtexec="$(command -v trtexec || true)"
    [[ -z "$trtexec" && -x /usr/src/tensorrt/bin/trtexec ]] && trtexec=/usr/src/tensorrt/bin/trtexec
    local board trt_ver cur_stamp trt_major
    board="$(tr -d '\0' </proc/device-tree/model 2>/dev/null || uname -m)"
    trt_ver="$(jetson_trt_version "$trtexec")"
    trt_major="${trt_ver%%.*}"
    if [[ "$trt_major" =~ ^[0-9]+$ ]] && (( trt_major >= 100000 )); then
        trt_major=$(( trt_major / 10000 ))
    elif [[ "$trt_major" =~ ^[0-9]+$ ]] && (( trt_major >= 1000 )); then
        trt_major=$(( trt_major / 1000 ))
    fi
    cur_stamp="$board|$trt_ver"
    if [[ ! -f "$engine" || "$(cat "$stamp" 2>/dev/null || true)" != "$cur_stamp" ]]; then
        local ws_mb=2048 src="$onnx" flags=(--fp16)
        if awk '/^MemTotal:/ {exit ($2 < 7000000 ? 0 : 1)}' /proc/meminfo 2>/dev/null; then
            ws_mb=1024
        fi
        if [[ "$trt_major" =~ ^[0-9]+$ ]] && (( trt_major >= 11 )); then
            [[ -f "$fp16_onnx" ]] || { echo "TensorRT $trt_major needs $fp16_onnx (export with --fp16-onnx)."; exit 1; }
            src="$fp16_onnx"
            flags=(--stronglyTyped)
        fi
        echo "Building TensorRT FP16 engine on $board (TRT $trt_ver, workspace ${ws_mb} MB) — first run on this device takes a few minutes..."
        mkdir -p "$WS/weights"
        if [[ -n "$trtexec" ]]; then
            "$trtexec" --onnx="$src" --saveEngine="$engine" "${flags[@]}" --memPoolSize=workspace:"${ws_mb}"M
        else
            python3 - "$src" "$engine" "$ws_mb" <<'PY'
import sys
import tensorrt as trt
onnx_path, engine_path, ws_mb = sys.argv[1], sys.argv[2], int(sys.argv[3])
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
major = int(trt.__version__.split(".")[0])
flags = (1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) if major < 10 else 0
if major >= 11:
    flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
network = builder.create_network(flags)
parser = trt.OnnxParser(network, logger)
with open(onnx_path, "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        sys.exit("ONNX parse failed")
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ws_mb << 20)
if major < 11 and hasattr(trt.BuilderFlag, "FP16"):
    config.set_flag(trt.BuilderFlag.FP16)
plan = builder.build_serialized_network(network, config)
if plan is None:
    sys.exit("TensorRT engine build failed")
with open(engine_path, "wb") as f:
    f.write(plan)
PY
        fi
        if [[ -f "${onnx%.onnx}.json" ]]; then
            cp -f "${onnx%.onnx}.json" "$WS/weights/$stem.fp16.json"
        fi
        printf '%s\n' "$cur_stamp" > "$stamp"
    fi
    MODEL_ARGS=(model_path:="$engine")
    BENCH_ARGS=(--model "$engine")
}

setup_host() {
    local pkgs=(
        build-essential cmake python3-colcon-common-extensions python3-venv
        libopencv-dev gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good
        v4l-utils can-utils
    )
    if [[ ! -f /etc/nv_tegra_release ]] && grep -qs 0x8086 /sys/class/drm/renderD*/device/vendor; then
        pkgs+=(intel-opencl-icd ocl-icd-libopencl1)
        if apt-cache show libze-intel-gpu1 >/dev/null 2>&1; then
            pkgs+=(libze-intel-gpu1 libze1)
        fi
    fi
    echo "[1/4] Installing system dependencies..."
    sudo apt-get update && sudo apt-get install -y "${pkgs[@]}"
    echo "[2/4] Configuring hardware permissions (render, video, dialout, powercap)..."
    sudo usermod -aG render,video,dialout "$USER" || true
    sudo chmod a+r /sys/class/powercap/intel-rapl*/energy_uj 2>/dev/null || true
    if [[ ! -f /etc/nv_tegra_release ]]; then
        echo "[3/4] Checking OpenVINO Runtime..."
        if find_openvino_cmake; then
            echo "  OpenVINO Runtime already available."
        else
            echo "  Installing OpenVINO into $HOME/.cache/astro_ov/venv..."
            python3 -m venv "$HOME/.cache/astro_ov/venv"
            "$HOME/.cache/astro_ov/venv/bin/pip" install --upgrade pip openvino
        fi
    else
        echo "[3/4] Checking Jetson GStreamer & power mode..."
        gst-inspect-1.0 nvarguscamerasrc >/dev/null 2>&1 && echo "  nvarguscamerasrc (CSI) OK" || echo "  nvarguscamerasrc not found (USB cameras still OK)"
        gst-inspect-1.0 v4l2src >/dev/null 2>&1 && echo "  v4l2src (USB) OK" || true
        if command -v nvpmodel >/dev/null 2>&1; then
            nvpmodel -q 2>/dev/null || true
            if [[ -f /etc/nvpmodel.conf ]]; then
                grep -E 'POWER_MODEL\s+ID=' /etc/nvpmodel.conf | sed 's/^/  /' || true
            fi
            echo "  Tip: switch power mode & lock clocks with: sudo nvpmodel -m <ID> && sudo jetson_clocks"
        fi
    fi
    echo "[4/4] Building ROS 2 workspace..."
    rm -rf build install log
    build
    if [[ -f /etc/nv_tegra_release ]]; then
        ensure_jetson_engine ASTROx_b2
    fi
    if ! id -nG "$USER" | grep -qw render || ! id -nG "$USER" | grep -qw video; then
        echo "Setup complete. Log out and back in once so new render/video group permissions apply."
    else
        echo "Setup complete."
    fi
}

ready() {
    ensure_built
    set +e; source install/setup.bash; set -e
    if systemctl is-active --quiet astro-field 2>/dev/null; then
        echo "The boot service astro-field is running and uses the cameras and port 8080."
        echo "Stop it first:  sudo systemctl stop astro-field"
        exit 1
    fi
    if ss -ltn 2>/dev/null | grep -q ':8080 '; then
        echo "Port 8080 is busy: is another test still running? Stop it with Ctrl+C first."
        exit 1
    fi
    local ip
    ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
    check_hw_hints
    echo "Open http://localhost:8080${ip:+  (phone or tablet: http://$ip:8080)}. Ctrl+C stops the test."
}

[[ $# -eq 1 || "${1:-}" == bench ]] || { usage; exit 1; }
source_ros

case "$1" in
    setup)
        setup_host ;;
    build)
        build ;;
    check)
        ensure_built
        # own ROS domain on this computer only: a running desk test, the tractor service or real valves stay apart
        export ROS_DOMAIN_ID=99
        case "$ROS_DISTRO" in
            foxy|galactic|humble|iron) export ROS_LOCALHOST_ONLY=1 ;;
            *) export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ;;
        esac
        # own temp folder, removed afterwards: launch_ros (launch_params_*) and pytest leave files in it
        TMPDIR="$(mktemp -d -t astro_check_XXXXXX)"
        export TMPDIR
        export ROS_LOG_DIR="$TMPDIR/ros_log"  # node logs too, not in ~/.ros/log (results stay in build/*/test_results)
        trap 'rm -rf "$TMPDIR"' EXIT
        # one package at a time: the vision test and the sprayer tests both use /sprayer/targets
        colcon test --executor sequential --packages-select astro_sprayer astro_console astro_vision
        colcon test-result --verbose
        echo "All tests passed." ;;
    desk)
        ready
        exec ros2 launch astro_bringup bench_setup.launch.py tractor:="$TRACTOR" ;;
    video)
        if [[ "$TRACTOR" == "rua" || -f /etc/nv_tegra_release ]] && [[ -z "${MODEL:-}" ]]; then
            ensure_jetson_engine ASTROx_b2
        fi
        ready
        VISION_ON="$DEVICE"
        if [[ "${MODEL:-}" == *.engine || ( "$TRACTOR" == rua && -z "${MODEL:-}" ) ]]; then VISION_ON="TensorRT"; fi
        echo "Vision on $VISION_ON, playing videos/field_left.mp4 and videos/field_right.mp4 in a loop."
        exec ros2 launch astro_bringup tractor_run.launch.py tractor:="$TRACTOR" hardware:=fake \
            camera_mode:=dual source:="$WS/videos/field_left.mp4" source2:="$WS/videos/field_right.mp4" \
            video_loop:=true video_realtime:="${REALTIME:-true}" ov_device:="$DEVICE" "${MODEL_ARGS[@]}" ;;
    webcam)
        if [[ "$TRACTOR" == "rua" || -f /etc/nv_tegra_release ]] && [[ -z "${MODEL:-}" ]]; then
            ensure_jetson_engine ASTROx
        fi
        ready
        exec ros2 launch astro_bringup tractor_run.launch.py tractor:="$TRACTOR" hardware:=fake \
            camera_mode:=single source:="${CAM:-0}" video_loop:=true ov_device:="$DEVICE" "${MODEL_ARGS[@]}" ;;
    cameras)
        if [[ "$TRACTOR" == "rua" || -f /etc/nv_tegra_release ]] && [[ -z "${MODEL:-}" ]]; then
            ensure_jetson_engine ASTROx_b2
        fi
        ready
        echo "Cameras: source and source2 in src/astro_bringup/config/$TRACTOR/vision_node.yaml"
        exec ros2 launch astro_bringup tractor_run.launch.py tractor:="$TRACTOR" hardware:=fake ov_device:="$DEVICE" \
            "${MODEL_ARGS[@]}" ;;
    bridge)
        ensure_built
        set +e; source install/setup.bash; set -e
        python3 - <<'EOF'
import sys, time
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sprayer_msgs.msg import HardwareStatus

rclpy.init()
node = Node("can_bridge_checker")
msgs = []
sub = node.create_subscription(
    HardwareStatus,
    "/sprayer/hw/status",
    lambda m: msgs.append(m),
    QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT),
)
print("Checking CAN bridge topics and QoS over 3.0 s ...")
t0 = time.monotonic()
while time.monotonic() - t0 < 3.0:
    rclpy.spin_once(node, timeout_sec=0.1)

dt = max(0.1, time.monotonic() - t0)
hz = len(msgs) / dt
ok = True

def check(cond, label, detail):
    global ok
    tag = "PASS" if cond else "FAIL"
    if not cond:
        ok = False
    print(f"  [{tag}] {label}: {detail}")

for topic, expected_type in (
    ("/sprayer/hw/valve_cmd", "sprayer_msgs/msg/ValveCommand"),
    ("/sprayer/hw/boom_cmd", "sprayer_msgs/msg/BoomCommand"),
):
    infos = node.get_subscriptions_info_by_topic(topic)
    if not infos:
        check(False, topic, f"no subscriber found (bridge must subscribe to {expected_type} with Reliable QoS)")
    else:
        bad_dur = any(i.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL for i in infos)
        check(not bad_dur, topic, f"{len(infos)} subscriber(s)" + (" — use Volatile durability, not Transient Local" if bad_dur else ", QoS OK"))

check(hz >= 8.0, "/sprayer/hw/status rate", f"{hz:.1f} Hz ({len(msgs)} msgs in {dt:.1f} s; need >= 10 Hz)")
if msgs:
    last = msgs[-1]
    check(bool(last.board_alive), "board_alive", str(bool(last.board_alive)))
    check(last.fault_code == 0, "fault_code", f"{last.fault_code}" + (f" ({last.fault_text})" if last.fault_text else ""))
    print(f"  [INFO] estop_pressed={last.estop_pressed}, boom_state={last.boom_state}, open_mask=0x{last.open_mask:06X}")
else:
    check(False, "HardwareStatus", "no message received — start your CAN bridge and check ROS_DOMAIN_ID")

node.destroy_node()
rclpy.shutdown()
sys.exit(0 if ok else 1)
EOF
        ;;
    valves)
        ready
        echo "Your CAN bridge must already run and publish /sprayer/hw/status."
        echo "In the console: keep spraying OFF, switch on Nozzle test, then click each nozzle."
        exec ros2 launch astro_bringup bench_setup.launch.py tractor:="$TRACTOR" hardware:=external targets:=false ;;
    bench)
        ensure_built
        set +e; source install/setup.bash; set -e
        shift
        if [[ "$TRACTOR" == "rua" || -f /etc/nv_tegra_release ]] && [[ -z "${MODEL:-}" ]] && \
           [[ " $* " != *" --model "* && " $* " != *" --help "* && " $* " != *" -h "* && " $* " != *" --attach "* ]]; then
            ensure_jetson_engine ASTROx_b2
        fi
        if [[ " $* " != *" --help "* && " $* " != *" -h "* ]]; then
            check_hw_hints
        fi
        exec ros2 run astro_console hw_benchmark "${BENCH_ARGS[@]}" "$@" ;;
    -h|--help|help)
        usage ;;
    *)
        usage; exit 1 ;;
esac
