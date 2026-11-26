#!/usr/bin/env bash
# One-word tests for the sprayer. Run them from this folder:
#
#   ./test.sh build     build everything (done automatically the first time; again after code changes)
#   ./test.sh check     automated tests, about one minute
#   ./test.sh desk      web console + spray control, fake weeds and fake valves (no camera)
#   ./test.sh video     whole system on the two field videos in videos/, fake valves
#   ./test.sh webcam    whole system on one camera (CAM=0 by default), fake valves
#   ./test.sh cameras   whole system on the two cameras set in the tractor profile, fake valves
#   ./test.sh valves    real valve board through your CAN bridge (start the bridge first), no cameras
#
# While a test runs, open http://localhost:8080 (on a phone or tablet: http://<this-computer-ip>:8080).
# Hold the green button for 1 second to start spraying. Ctrl+C stops the test.
#
# Options, written before the command (for example: DEVICE=CPU ./test.sh video):
#   DEVICE=GPU|NPU|CPU   OpenVINO device. Default: GPU on Intel graphics, otherwise CPU.
#   TRACTOR=intel|rua    settings folder in src/astro_bringup/config. Default: intel.
#   CAM=0                camera for "webcam": a number, a /dev/... path or a video file.
set -eo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WS"
TRACTOR="${TRACTOR:-intel}"
if [[ -z "${DEVICE:-}" ]]; then
    DEVICE=CPU
    if grep -qs 0x8086 /sys/class/drm/renderD*/device/vendor; then DEVICE=GPU; fi
fi

usage() { sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; }

source_ros() {
    if [[ -z "${ROS_DISTRO:-}" ]]; then
        local setup
        setup="$(ls /opt/ros/*/setup.bash 2>/dev/null | head -n1)"
        [[ -n "$setup" ]] || { echo "ROS 2 is not installed in /opt/ros."; exit 1; }
        set +e; source "$setup"; set -e
    fi
}

build() {
    echo "Building the workspace (the first build takes a few minutes)..."
    colcon build --symlink-install
}

ready() {
    [[ -f install/setup.bash ]] || build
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
    echo "Open http://localhost:8080${ip:+  (phone or tablet: http://$ip:8080)}. Ctrl+C stops the test."
}

[[ $# -eq 1 ]] || { usage; exit 1; }
source_ros

case "$1" in
    build)
        build ;;
    check)
        [[ -f install/setup.bash ]] || build
        colcon test --packages-select astro_sprayer astro_console
        colcon test-result --verbose
        echo "All tests passed." ;;
    desk)
        ready
        exec ros2 launch astro_bringup bench_setup.launch.py tractor:="$TRACTOR" ;;
    video)
        ready
        echo "Vision on $DEVICE, playing videos/field_left.mp4 and videos/field_right.mp4 in a loop."
        exec ros2 launch astro_bringup tractor_run.launch.py tractor:="$TRACTOR" hardware:=fake \
            camera_mode:=dual source:="$WS/videos/field_left.mp4" source2:="$WS/videos/field_right.mp4" \
            video_loop:=true video_realtime:=true ov_device:="$DEVICE" ;;
    webcam)
        ready
        exec ros2 launch astro_bringup tractor_run.launch.py tractor:="$TRACTOR" hardware:=fake \
            camera_mode:=single source:="${CAM:-0}" video_loop:=true ov_device:="$DEVICE" ;;
    cameras)
        ready
        echo "Cameras: source and source2 in src/astro_bringup/config/$TRACTOR/vision_node.yaml"
        exec ros2 launch astro_bringup tractor_run.launch.py tractor:="$TRACTOR" hardware:=fake ov_device:="$DEVICE" ;;
    valves)
        ready
        echo "Your CAN bridge must already run and publish /sprayer/hw/status."
        echo "In the console: keep spraying OFF, switch on Nozzle test, then click each nozzle."
        exec ros2 launch astro_bringup bench_setup.launch.py tractor:="$TRACTOR" hardware:=external targets:=false ;;
    -h|--help|help)
        usage ;;
    *)
        usage; exit 1 ;;
esac
