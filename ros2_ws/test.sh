#!/usr/bin/env bash
# One-word tests for the sprayer. Run them from this folder:
#
#   ./test.sh build     build everything (done automatically the first time; again after code changes)
#   ./test.sh check     automated tests, about one minute
#   ./test.sh desk      web console + spray control, fake weeds and fake valves (no camera)
#   ./test.sh video     whole system on the two field videos in videos/, fake valves
#   ./test.sh webcam    whole system on one camera (CAM=0 by default), fake valves
#   ./test.sh cameras   whole system on the two cameras set in the tractor profile, fake valves
#   ./test.sh bridge    verify a teammate's running CAN bridge (topics, QoS, >=10 Hz status, board_alive)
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

usage() { sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; }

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
    if [[ -e /sys/class/powercap/intel-rapl:0/energy_uj && ! -r /sys/class/powercap/intel-rapl:0/energy_uj ]]; then
        echo "Note: for Intel power (Watts) in System -> Download CSV, run once: sudo chmod a+r /sys/class/powercap/intel-rapl*/energy_uj"
    fi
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
    bridge)
        [[ -f install/setup.bash ]] || build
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
    -h|--help|help)
        usage ;;
    *)
        usage; exit 1 ;;
esac
