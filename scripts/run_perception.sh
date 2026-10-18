#!/usr/bin/env bash
# ==============================================================================
# ASTROx perception runner — config/perception.yaml (or --params FILE) + overrides
# ==============================================================================
#   ./scripts/run_perception.sh                                   # field config (dual USB, batch-2 engine)
#   ./scripts/run_perception.sh --params ~/field_day1.yaml        # your edited copy of the YAML
#   ./scripts/run_perception.sh --mode stacked --source MEDIAxLAB/videos/ITC_TRACTOR/TRACTOR_ITC.mp4
#   ./scripts/run_perception.sh --model WEIGHTSxLAB/MODELxLAB/<model>_640_b2.fp16.engine --targets weed
#   ./scripts/run_perception.sh --record RUNSxLAB/ros2/field_day1   # also save raw camera video + timings
# Model / data paths are relative to $ASTRO_WORKSPACE (default: ../NVIDIAxLAB next to this repository).
# Ctrl+C stops cleanly (timings CSV and recordings are flushed).
# ==============================================================================
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS_DIR="$ROOT/ros2_ws"
export ASTRO_WORKSPACE="${ASTRO_WORKSPACE:-$(cd "$ROOT/../NVIDIAxLAB" 2>/dev/null && pwd)}"

if [[ -z "${ROS_DISTRO:-}" ]]; then
    ROS_SETUP="$(find /opt/ros/ -maxdepth 2 -name "setup.bash" | head -n1)"
    [[ -n "$ROS_SETUP" ]] && source "$ROS_SETUP"
fi
[[ -f "$WS_DIR/install/setup.bash" ]] || { echo "[ERROR] Build first: ./scripts/build_ros2.sh"; exit 1; }
source "$WS_DIR/install/setup.bash"

ARGS=()
PARAMS=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --params)  PARAMS="$2"; shift 2;;
        --mode)    ARGS+=("camera_mode:=$2"); shift 2;;
        --source)  ARGS+=("source:=$2"); shift 2;;
        --source2) ARGS+=("source2:=$2"); shift 2;;
        --model)   ARGS+=("model_path:=$2"); shift 2;;
        --batch)   ARGS+=("batch_size:=$2"); shift 2;;
        --fps)     ARGS+=("camera_fps:=$2"); shift 2;;
        --width)   ARGS+=("camera_width:=$2"); shift 2;;
        --height)  ARGS+=("camera_height:=$2"); shift 2;;
        --targets) ARGS+=("target_classes:=$2"); shift 2;;        # comma separated, e.g. weed  or  crop
        --masks)   ARGS+=("enable_masks:=true"); shift;;
        --no-viz)  ARGS+=("viz_rate_hz:=0.0"); shift;;
        --record)  ARGS+=("record_dir:=$2" "timing_csv:=$2/timing.csv"); shift 2;;
        --timing)  ARGS+=("timing_csv:=$2"); shift 2;;
        *:=*)      ARGS+=("$1"); shift;;
        *)         echo "Unknown argument: $1"; exit 1;;
    esac
done
[[ -n "$PARAMS" ]] && ARGS=("params:=$PARAMS" "${ARGS[@]}")

echo "========================================================================"
echo "  🚜 ASTROx perception  |  workspace: ${ASTRO_WORKSPACE:-<unset>}"
echo "  ${ARGS[*]:-(config/perception.yaml defaults)}"
echo "========================================================================"
exec ros2 launch astro_perception astro_perception_container.launch.py "${ARGS[@]}"
