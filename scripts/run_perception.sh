#!/usr/bin/env bash
# ==============================================================================
# ASTROx Perception Runner Script
# ==============================================================================
# Launch options:
#   ./scripts/run_perception.sh --mode dual_csi --batch 2              (Real Jetson Dual CSI @ 50+ FPS)
#   ./scripts/run_perception.sh --mode dual_usb --batch 2              (Real Dual USB Webcams)
#   ./scripts/run_perception.sh --mode stacked  --batch 2 --source <path> (Field Video Benchmark)
#   ./scripts/run_perception.sh --mode single   --batch 1              (Single Camera)
# ==============================================================================
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS_DIR="$ROOT/ros2_ws"

# Source ROS 2 base and local workspace
if [[ -z "${ROS_DISTRO:-}" ]]; then
    ROS_SETUP="$(find /opt/ros/ -maxdepth 2 -name "setup.bash" | head -n1)"
    [[ -n "$ROS_SETUP" ]] && source "$ROS_SETUP"
fi

if [[ -f "$WS_DIR/install/setup.bash" ]]; then
    source "$WS_DIR/install/setup.bash"
else
    echo "[ERROR] Workspace not built yet. Run ./scripts/build_ros2.sh first."
    exit 1
fi

MODE="stacked"
BATCH="2"
SOURCE=""
SOURCE2="1"
MODEL="$ROOT/weights/best.engine"
FPS="60.0"
PUBLISH_IMAGE="true"
WIDTH="1280"
HEIGHT="720"

while [[ $# -gt 0 ]]; do
    case $1 in
        --mode)
            MODE="$2"; shift 2;;
        --batch)
            BATCH="$2"; shift 2;;
        --source)
            SOURCE="$2"; shift 2;;
        --source2)
            SOURCE2="$2"; shift 2;;
        --model)
            MODEL="$2"; shift 2;;
        --fps)
            FPS="$2"; shift 2;;
        --width)
            WIDTH="$2"; shift 2;;
        --height)
            HEIGHT="$2"; shift 2;;
        --no-image)
            PUBLISH_IMAGE="false"; shift;;
        *=*)
            EXTRA_ARGS+=("$1"); shift;;
        *)
            echo "Unknown argument: $1"; exit 1;;
    esac
done

# Defaults depending on mode
if [[ -z "$SOURCE" ]]; then
    if [[ "$MODE" == "dual_csi" ]]; then
        SOURCE="0"
        SOURCE2="1"
    elif [[ "$MODE" == "dual_usb" ]]; then
        SOURCE="/dev/video0"
        if [[ -e /dev/video2 ]]; then
            SOURCE2="/dev/video2"
        else
            SOURCE2="/dev/video1"
        fi
    elif [[ "$MODE" == "single" ]]; then
        SOURCE="0"
    fi
fi

echo "========================================================================"
echo "  🚜 Launching ASTROx Real-Time Dual-Camera Perception"
echo "========================================================================"
echo "  Camera Mode : $MODE"
echo "  Batch Size  : $BATCH"
echo "  Source 1    : $SOURCE"
[[ -n "$SOURCE2" && "$MODE" != "single" && "$MODE" != "video" ]] && echo "  Source 2    : $SOURCE2"
echo "  Engine      : $MODEL"
echo "  Target Rate : $FPS Hz"
echo "========================================================================"

EXTRA_ARGS=()
[[ -n "$SOURCE" ]] && EXTRA_ARGS+=("source:=$SOURCE")
[[ -n "$SOURCE2" ]] && EXTRA_ARGS+=("source2:=$SOURCE2")

ros2 launch astro_perception astro_perception_container.launch.py \
    camera_mode:="$MODE" \
    batch_size:="$BATCH" \
    model_path:="$MODEL" \
    target_fps:="$FPS" \
    camera_fps:="$FPS" \
    camera_width:="$WIDTH" \
    camera_height:="$HEIGHT" \
    publish_annotated_image:="$PUBLISH_IMAGE" \
    "${EXTRA_ARGS[@]}"
