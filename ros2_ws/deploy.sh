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
#   DEVICE=CUDA|GPU|GPU.0|GPU.1|NPU|CPU   Inference device. Default: TensorRT on Jetson / NVIDIA GPU with TensorRT, GPU on Intel graphics, else CPU.
#   TRACTOR=intel|rua                settings folder in src/astro_bringup/config. Default: rua on TensorRT, otherwise intel.
#   MODEL=path                       model instead of the profile's, e.g. MODEL=~/ASTROx_b2.fp16.engine.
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
USER_TRACTOR="${TRACTOR:-}"
USER_DEVICE="${DEVICE:-}"
TRACTOR="${USER_TRACTOR:-intel}"
DEVICE="${USER_DEVICE:-CPU}"
USE_TRT=0
TRT_LAUNCH_ARGS=()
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
    if (( ! USE_TRT )) && [[ "$DEVICE" == GPU* ]]; then
        local rdev
        for rdev in /dev/dri/renderD*; do
            if [[ -e "$rdev" && ( ! -r "$rdev" || ! -w "$rdev" ) ]]; then
                echo "Note: $rdev is not accessible by $USER. Log out & back in after ./deploy.sh setup (or run: sg render -c \"./deploy.sh ...\")"
                break
            fi
        done
    fi
}

has_nvidia_gpu() {
    [[ -f /etc/nv_tegra_release ]] && return 0
    grep -qs 0x10de /sys/class/drm/renderD*/device/vendor 2>/dev/null && return 0
    command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1
}

has_intel_gpu() {
    grep -qs 0x8086 /sys/class/drm/renderD*/device/vendor 2>/dev/null
}

find_trtexec() {
    local p
    p="$(command -v trtexec 2>/dev/null || true)"
    [[ -n "$p" && -x "$p" ]] && { echo "$p"; return 0; }
    for p in /usr/src/tensorrt/bin/trtexec /usr/local/tensorrt/bin/trtexec "$HOME/.local/bin/trtexec"; do
        [[ -x "$p" ]] && { echo "$p"; return 0; }
    done
    return 1
}

find_trt_python() {
    (
        shopt -s nullglob
        local cand
        local -a cands=()
        [[ -n "${PYTHON:-}" ]] && cands+=("$PYTHON")
        [[ -n "${VIRTUAL_ENV:-}" ]] && cands+=("$VIRTUAL_ENV/bin/python")
        [[ -n "${CONDA_PREFIX:-}" ]] && cands+=("$CONDA_PREFIX/bin/python")
        cands+=(
            python3
            "$HOME/.cache/astro_trt/venv/bin/python"
            "$HOME/.cache/astro_bench/venv/bin/python"
            "$HOME"/.venvs/*/bin/python
            "$HOME"/miniconda3/envs/*/bin/python
            "$HOME"/miniforge3/envs/*/bin/python
            "$HOME"/mambaforge/envs/*/bin/python
            "$HOME"/anaconda3/envs/*/bin/python
            "$HOME"/miniconda3/bin/python
            "$HOME"/miniforge3/bin/python
        )
        for cand in "${cands[@]}"; do
            [[ -n "$cand" ]] || continue
            if [[ "$cand" == */* ]]; then
                [[ -x "$cand" ]] || continue
            else
                command -v "$cand" >/dev/null 2>&1 || continue
                cand="$(command -v "$cand")"
            fi
            if "$cand" -c "import tensorrt" >/dev/null 2>&1; then
                echo "$cand"
                exit 0
            fi
        done
        exit 1
    )
}

add_trt_ld_paths() {
    local trt_py dirs="" d
    trt_py="$(find_trt_python || true)"
    if [[ -n "$trt_py" ]]; then
        dirs="$("$trt_py" -c "
import importlib.util, pathlib
s = importlib.util.find_spec('tensorrt_libs')
if s and s.origin:
    d = pathlib.Path(s.origin).parent
    print(d)
    nv = d.parent / 'nvidia'
    if nv.is_dir():
        for sub in sorted(nv.glob('*/lib')):
            if sub.is_dir():
                print(sub)
" 2>/dev/null || true)"
    fi
    if [[ -z "$dirs" && -f "$WS/install/astro_vision/lib/libastro_vision_component.so" ]]; then
        local nvinfer_path
        nvinfer_path="$(ldd "$WS/install/astro_vision/lib/libastro_vision_component.so" 2>/dev/null | awk '/libnvinfer\.so/{print $3; exit}')"
        if [[ -n "$nvinfer_path" && -e "$nvinfer_path" ]]; then
            d="$(dirname "$nvinfer_path")"
            dirs="$d"
            local nv
            nv="$(dirname "$d")/nvidia"
            if [[ -d "$nv" ]]; then
                local sub
                for sub in "$nv"/*/lib; do
                    [[ -d "$sub" ]] && dirs+=$'\n'"$sub"
                done
            fi
        fi
    fi
    if [[ -n "$dirs" ]]; then
        while IFS= read -r d; do
            [[ -n "$d" && -d "$d" && ":${LD_LIBRARY_PATH:-}:" != *":$d:"* ]] && LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$d"
        done <<< "$dirs"
        export LD_LIBRARY_PATH
    fi
}

astro_vision_has_trt() {
    local so="$WS/install/astro_vision/lib/libastro_vision_component.so"
    [[ -f "$so" ]] || return 1
    if command -v readelf >/dev/null 2>&1; then
        readelf -d "$so" 2>/dev/null | grep -q 'libnvinfer' && return 0
    fi
    ldd "$so" 2>/dev/null | grep -q 'libnvinfer'
}

resolve_backend() {
    local dev_upper model_lower
    dev_upper="$(echo "$USER_DEVICE" | tr '[:lower:]' '[:upper:]')"
    model_lower="$(echo "${MODEL:-}" | tr '[:upper:]' '[:lower:]')"
    USE_TRT=0
    TRT_LAUNCH_ARGS=()

    if [[ "$model_lower" == *.engine || "$model_lower" == *.plan ]]; then
        USE_TRT=1
    elif [[ -z "${MODEL:-}" ]]; then
        if [[ "$dev_upper" == "CUDA" || "$dev_upper" == "TRT" || "$dev_upper" == "TENSORRT" ]]; then
            USE_TRT=1
        elif [[ "$USER_TRACTOR" == "rua" ]]; then
            USE_TRT=1
        elif [[ -f /etc/nv_tegra_release && "$USER_TRACTOR" != "intel" && ( -z "$dev_upper" || "$dev_upper" == "GPU" ) ]]; then
            USE_TRT=1
        elif [[ -z "$USER_TRACTOR" ]] && has_nvidia_gpu && astro_vision_has_trt && \
             [[ -n "$(find_trtexec || true)" || -n "$(find_trt_python || true)" ]] && \
             { [[ -z "$dev_upper" ]] || { [[ "$dev_upper" == "GPU" ]] && ! has_intel_gpu; }; }; then
            USE_TRT=1
        fi
    fi

    if (( USE_TRT )); then
        if ! astro_vision_has_trt; then
            echo "TensorRT requested, but astro_vision was built without TensorRT."
            echo "Install TensorRT headers/libs (NvInfer.h, libnvinfer) and CUDA runtime, then run ./deploy.sh build."
            exit 1
        fi
        TRACTOR="${USER_TRACTOR:-rua}"
        if [[ -z "$dev_upper" || "$dev_upper" == "CUDA" || "$dev_upper" == "TRT" || "$dev_upper" == "TENSORRT" ]]; then
            DEVICE=GPU
        else
            DEVICE="$USER_DEVICE"
        fi
        TRT_LAUNCH_ARGS=(use_gpu_preprocess:=true)
        add_trt_ld_paths
    else
        TRACTOR="${USER_TRACTOR:-intel}"
        if [[ -z "$USER_DEVICE" ]]; then
            DEVICE=CPU
            if has_intel_gpu; then DEVICE=GPU; fi
        else
            DEVICE="$USER_DEVICE"
        fi
    fi
    export TRACTOR DEVICE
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

trt_version() {
    local trtexec="$1" trt_py="$2" ver=""
    if [[ -n "$trt_py" ]]; then
        ver="$("$trt_py" -c 'import tensorrt as t; print(t.__version__)' 2>/dev/null || true)"
    fi
    if [[ -z "$ver" && -n "$trtexec" ]]; then
        ver="$("$trtexec" --help 2>&1 | grep -oE 'TensorRT v[0-9.]+' | head -n1 | sed 's/TensorRT v//' || true)"
    fi
    if [[ -z "$ver" ]]; then
        ver="$(dpkg-query -W -f='${Version}' tensorrt 2>/dev/null || dpkg-query -W -f='${Version}' libnvinfer11 libnvinfer10 libnvinfer8 2>/dev/null | head -n1 || true)"
    fi
    echo "${ver:-unknown}"
}

ensure_trt_engine() {
    local stem="$1" onnx="" fp16_onnx="" engine="$WS/weights/$1.fp16.engine"
    local stamp="$engine.stamp" d
    for d in "$WS/weights" "$WS/../weights"; do
        [[ -z "$onnx" && -f "$d/$stem.onnx" ]] && onnx="$d/$stem.onnx"
        [[ -z "$fp16_onnx" && -f "$d/$stem.fp16.onnx" ]] && fp16_onnx="$d/$stem.fp16.onnx"
    done
    if [[ -z "$onnx" && -z "$fp16_onnx" ]]; then
        echo "ONNX model not found for TensorRT build: $WS/weights/$stem.onnx"
        exit 1
    fi
    local trtexec trt_py
    trtexec="$(find_trtexec || true)"
    trt_py="$(find_trt_python || true)"
    add_trt_ld_paths
    if [[ -z "$trtexec" && -z "$trt_py" ]]; then
        echo "Cannot build TensorRT engine: neither 'trtexec' nor Python 'tensorrt' was found."
        exit 1
    fi
    local board="" trt_ver cur_stamp trt_major
    if [[ -r /proc/device-tree/model ]]; then
        board="$(tr -d '\0' </proc/device-tree/model 2>/dev/null || true)"
    fi
    if [[ -z "$board" ]] && command -v nvidia-smi >/dev/null 2>&1; then
        board="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 | xargs || true)"
    fi
    board="${board:-$(uname -m)}"
    trt_ver="$(trt_version "$trtexec" "$trt_py")"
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
            if [[ -z "$fp16_onnx" && -n "$onnx" && -n "$trt_py" ]] && \
               "$trt_py" -c "import onnx, modelopt" >/dev/null 2>&1; then
                mkdir -p "$WS/weights"
                fp16_onnx="$WS/weights/$stem.fp16.onnx"
                echo "Generating $fp16_onnx for strongly-typed TensorRT $trt_major (FP32 decode tail)..."
                PYTHONDONTWRITEBYTECODE=1 "$trt_py" - "$onnx" "$fp16_onnx" <<'PY'
import sys
import onnx
from modelopt.onnx.autocast import convert_to_f16
from modelopt.onnx.autocast.precisionconverter import PrecisionConverter

src_path, dst_path = sys.argv[1], sys.argv[2]
m = onnx.load(src_path)
graph = m.graph
producer = {o: n for n in graph.node for o in n.output}
weights = {i.name for i in graph.initializer}
keep, seen, stack = set(), set(), [graph.output[0].name]
while stack:
    node = producer.get(stack.pop())
    if node is None or node.name in seen:
        continue
    seen.add(node.name)
    if node.op_type == "Conv" and "dfl" not in node.name.lower():
        continue
    keep.add(node.name)
    stack.extend(i for i in node.input if i not in weights)

orig = PrecisionConverter.convert
def convert(self, high_precision_nodes, low_precision_nodes):
    return orig(self, list(high_precision_nodes) + [n for n in low_precision_nodes if n in keep],
                [n for n in low_precision_nodes if n not in keep])
PrecisionConverter.convert = convert
try:
    onnx.save(convert_to_f16(m, keep_io_types=True), dst_path)
finally:
    PrecisionConverter.convert = orig
PY
            fi
            if [[ -n "$fp16_onnx" && -f "$fp16_onnx" ]]; then
                src="$fp16_onnx"
            else
                echo "Note: $stem.fp16.onnx not found for TensorRT $trt_major; building strongly-typed engine from FP32 ONNX ($onnx)."
                src="$onnx"
            fi
            flags=(--stronglyTyped)
        fi
        [[ -n "$src" && -f "$src" ]] || { echo "ONNX model not found for TensorRT build."; exit 1; }
        echo "Building TensorRT FP16 engine on $board (TRT $trt_ver, workspace ${ws_mb} MB) — first run on this device takes a few minutes..."
        mkdir -p "$WS/weights"
        if [[ -n "$trtexec" ]]; then
            "$trtexec" --onnx="$src" --saveEngine="$engine" "${flags[@]}" --memPoolSize=workspace:"${ws_mb}"M
        else
            "$trt_py" - "$src" "$engine" "$ws_mb" <<'PY'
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
        local ref_json=""
        if [[ -n "$onnx" && -f "${onnx%.onnx}.json" ]]; then
            ref_json="${onnx%.onnx}.json"
        elif [[ -n "$fp16_onnx" && -f "${fp16_onnx%.fp16.onnx}.json" ]]; then
            ref_json="${fp16_onnx%.fp16.onnx}.json"
        fi
        if [[ -n "$ref_json" ]]; then
            local dst_json="$WS/weights/$stem.fp16.json"
            if [[ ! -f "$dst_json" ]] || ! cmp -s "$ref_json" "$dst_json"; then
                cp -f "$ref_json" "$dst_json"
            fi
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
    resolve_backend
    if (( USE_TRT )); then
        ensure_trt_engine ASTROx_b2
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
        ensure_built
        resolve_backend
        ready
        exec ros2 launch astro_bringup bench_setup.launch.py tractor:="$TRACTOR" ;;
    video)
        ensure_built
        resolve_backend
        if (( USE_TRT )) && [[ -z "${MODEL:-}" ]]; then
            ensure_trt_engine ASTROx_b2
        fi
        ready
        VISION_ON="$DEVICE"
        if (( USE_TRT )); then VISION_ON="TensorRT"; fi
        echo "Vision on $VISION_ON, playing videos/field_left.mp4 and videos/field_right.mp4 in a loop."
        exec ros2 launch astro_bringup tractor_run.launch.py tractor:="$TRACTOR" hardware:=fake \
            camera_mode:=dual source:="$WS/videos/field_left.mp4" source2:="$WS/videos/field_right.mp4" \
            video_loop:=true video_realtime:="${REALTIME:-true}" ov_device:="$DEVICE" \
            "${TRT_LAUNCH_ARGS[@]}" "${MODEL_ARGS[@]}" ;;
    webcam)
        ensure_built
        resolve_backend
        if (( USE_TRT )) && [[ -z "${MODEL:-}" ]]; then
            ensure_trt_engine ASTROx
        fi
        ready
        exec ros2 launch astro_bringup tractor_run.launch.py tractor:="$TRACTOR" hardware:=fake \
            camera_mode:=single source:="${CAM:-0}" video_loop:=true ov_device:="$DEVICE" \
            "${TRT_LAUNCH_ARGS[@]}" "${MODEL_ARGS[@]}" ;;
    cameras)
        ensure_built
        resolve_backend
        if (( USE_TRT )) && [[ -z "${MODEL:-}" ]]; then
            ensure_trt_engine ASTROx_b2
        fi
        ready
        echo "Cameras: source and source2 in src/astro_bringup/config/$TRACTOR/vision_node.yaml"
        exec ros2 launch astro_bringup tractor_run.launch.py tractor:="$TRACTOR" hardware:=fake ov_device:="$DEVICE" \
            "${TRT_LAUNCH_ARGS[@]}" "${MODEL_ARGS[@]}" ;;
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
        ensure_built
        resolve_backend
        ready
        echo "Your CAN bridge must already run and publish /sprayer/hw/status."
        echo "In the console: keep spraying OFF, switch on Nozzle test, then click each nozzle."
        exec ros2 launch astro_bringup bench_setup.launch.py tractor:="$TRACTOR" hardware:=external targets:=false ;;
    bench)
        ensure_built
        set +e; source install/setup.bash; set -e
        shift
        BENCH_CLI_ARGS=()
        BENCH_HAS_MODEL=0
        BENCH_SKIP_TRT=0
        while [[ $# -gt 0 ]]; do
            case "$1" in
                --help|-h|--attach)
                    BENCH_SKIP_TRT=1
                    BENCH_CLI_ARGS+=("$1")
                    shift ;;
                --model)
                    if [[ $# -lt 2 ]]; then BENCH_CLI_ARGS+=("$1"); shift; continue; fi
                    BENCH_HAS_MODEL=1
                    BENCH_ARGS=()
                    MODEL="$2"
                    BENCH_CLI_ARGS+=("$1" "$2")
                    shift 2 ;;
                --model=*)
                    BENCH_HAS_MODEL=1
                    BENCH_ARGS=()
                    MODEL="${1#--model=}"
                    BENCH_CLI_ARGS+=("$1")
                    shift ;;
                --tractor)
                    if [[ $# -lt 2 ]]; then BENCH_CLI_ARGS+=("$1"); shift; continue; fi
                    USER_TRACTOR="$2"
                    BENCH_CLI_ARGS+=("$1" "$2")
                    shift 2 ;;
                --tractor=*)
                    USER_TRACTOR="${1#--tractor=}"
                    BENCH_CLI_ARGS+=("$1")
                    shift ;;
                --device)
                    if [[ $# -lt 2 ]]; then BENCH_CLI_ARGS+=("$1"); shift; continue; fi
                    _up="$(echo "$2" | tr '[:lower:]' '[:upper:]')"
                    if [[ "$_up" == "CUDA" || "$_up" == "TRT" || "$_up" == "TENSORRT" ]]; then
                        USER_DEVICE=CUDA
                    else
                        USER_DEVICE="$2"
                        BENCH_CLI_ARGS+=("$1" "$2")
                    fi
                    shift 2 ;;
                --device=*)
                    _val="${1#--device=}"
                    _up="$(echo "$_val" | tr '[:lower:]' '[:upper:]')"
                    if [[ "$_up" == "CUDA" || "$_up" == "TRT" || "$_up" == "TENSORRT" ]]; then
                        USER_DEVICE=CUDA
                    else
                        USER_DEVICE="$_val"
                        BENCH_CLI_ARGS+=("$1")
                    fi
                    shift ;;
                *)
                    BENCH_CLI_ARGS+=("$1")
                    shift ;;
            esac
        done
        [[ -n "${MODEL:-}" ]] && BENCH_HAS_MODEL=1
        if (( ! BENCH_SKIP_TRT )); then
            resolve_backend
            if (( USE_TRT && ! BENCH_HAS_MODEL )); then
                ensure_trt_engine ASTROx_b2
            fi
            check_hw_hints
        fi
        exec ros2 run astro_console hw_benchmark "${BENCH_ARGS[@]}" "${BENCH_CLI_ARGS[@]}" ;;
    -h|--help|help)
        usage ;;
    *)
        usage; exit 1 ;;
esac
