#!/usr/bin/env bash
# Launch astro_vision with config/vision_node.yaml defaults and CLI overrides.
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WS_DIR="$ROOT/ros2_ws"

if [[ -z "${ROS_DISTRO:-}" ]]; then
    ROS_SETUP="$(find /opt/ros/ -maxdepth 2 -name "setup.bash" | head -n1)"
    [[ -n "$ROS_SETUP" ]] && source "$ROS_SETUP"
fi
[[ -f "$WS_DIR/install/setup.bash" ]] || { echo "[error] Build first: ./scripts/system/build_ros_ws.sh"; exit 1; }
source "$WS_DIR/install/setup.bash"

ARGS=()
PARAMS=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --params)    PARAMS="$2"; shift 2;;
        --mode)      ARGS+=("camera_mode:=$2"); shift 2;;
        --source)    ARGS+=("source:=$2"); shift 2;;
        --source2)   ARGS+=("source2:=$2"); shift 2;;
        --model)     ARGS+=("model_path:=$2"); shift 2;;
        --backend)   ARGS+=("backend:=$2"); shift 2;;
        --ov-device) ARGS+=("ov_device:=$2"); shift 2;;
        --ov-cache)  ARGS+=("ov_cache_dir:=$2"); shift 2;;
        --batch)     ARGS+=("batch_size:=$2"); shift 2;;
        --fps)       ARGS+=("camera_fps:=$2"); shift 2;;
        --width)     ARGS+=("camera_width:=$2"); shift 2;;
        --height)    ARGS+=("camera_height:=$2"); shift 2;;
        --targets)   ARGS+=("target_classes:=$2"); shift 2;;
        --masks)     ARGS+=("enable_masks:=true"); shift;;
        --no-viz)    ARGS+=("viz_rate_hz:=0.0"); shift;;
        --record)    ARGS+=("record_dir:=$2" "timing_csv:=$2/timing.csv"); shift 2;;
        --timing)    ARGS+=("timing_csv:=$2"); shift 2;;
        *:=*)        ARGS+=("$1"); shift;;
        *)           echo "Unknown argument: $1"; exit 1;;
    esac
done
[[ -n "$PARAMS" ]] && ARGS=("params:=$PARAMS" "${ARGS[@]}")

exec ros2 launch astro_vision vision_node.launch.py "${ARGS[@]}"
