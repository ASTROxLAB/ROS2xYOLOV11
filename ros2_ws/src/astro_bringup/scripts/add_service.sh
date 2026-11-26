#!/usr/bin/env bash
# Install (or remove) the sprayer stack + optional teammate node & CAN interface as a boot service.
#
# Safe preview on your laptop (changes nothing):
#   ros2 run astro_bringup add_service.sh --tractor intel --dry-run
# Full tractor setup with teammate's CAN node + auto can0 at 250 kbps:
#   ros2 run astro_bringup add_service.sh --tractor intel --can can0 \
#     --extra 'hardware:=external bridge_cmd:="ros2 run my_can_pkg can_node"'
# Remove the boot service anytime:
#   ros2 run astro_bringup add_service.sh --remove
set -euo pipefail

TRACTOR="intel"
DOMAIN="30"
EXTRA=""
TEAM_WS=""
CAN_IF=""
CAN_BITRATE="250000"
REMOVE=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case $1 in
        --tractor)  TRACTOR="$2"; shift 2;;
        --domain)   DOMAIN="$2"; shift 2;;
        --extra)    EXTRA="$2"; shift 2;;
        --team-ws)  TEAM_WS="$2"; shift 2;;
        --can)      CAN_IF="$2"; shift 2;;
        --bitrate)  CAN_BITRATE="$2"; shift 2;;
        --remove)   REMOVE=1; shift;;
        --dry-run)  DRY_RUN=1; shift;;
        -h|--help)
            sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
            exit 0;;
        *) echo "[error] unknown option $1"; exit 1;;
    esac
done

UNIT=/etc/systemd/system/astro-field.service
SUDOERS=/etc/sudoers.d/astro-field-poweroff
CAN_RULE=/etc/udev/rules.d/80-astro-can.rules

if (( REMOVE )); then
    if (( DRY_RUN )); then
        echo "[dry-run] sudo systemctl disable --now astro-field.service && sudo rm -f $UNIT $SUDOERS $CAN_RULE"
        exit 0
    fi
    sudo systemctl disable --now astro-field.service 2>/dev/null || true
    sudo rm -f "$UNIT" "$SUDOERS" "$CAN_RULE"
    sudo systemctl daemon-reload
    echo "Removed astro-field.service."
    exit 0
fi

[[ -n "${ROS_DISTRO:-}" ]] || { echo "[error] source /opt/ros/<distro>/setup.bash first"; exit 1; }
SHARE="$(ros2 pkg prefix astro_bringup)/share/astro_bringup"
ROS_WS="$(cd "$(ros2 pkg prefix astro_bringup)/../.." && pwd)"
[[ -f "$SHARE/config/$TRACTOR/spray_logic.yaml" ]] || { echo "[error] missing profile $SHARE/config/$TRACTOR"; exit 1; }

if [[ -n "${ASTRO_WORKSPACE:-}" ]]; then
    WORKSPACE="$ASTRO_WORKSPACE"
elif [[ "$TRACTOR" == "intel" && -d "$ROS_WS/weights" ]]; then
    WORKSPACE="$ROS_WS"
elif [[ -d "$ROS_WS/../../NVIDIAxLAB" ]]; then
    WORKSPACE="$(cd "$ROS_WS/../../NVIDIAxLAB" && pwd)"
elif [[ -d "$ROS_WS/weights" ]]; then
    WORKSPACE="$ROS_WS"
else
    WORKSPACE="$(cd "$ROS_WS/.." && pwd)"
fi
[[ -d "$WORKSPACE" ]] || { echo "[error] export ASTRO_WORKSPACE=<folder containing weights/> first"; exit 1; }

TEAM_SOURCE=""
if [[ -n "$TEAM_WS" ]]; then
    TEAM_SETUP="$(cd "$TEAM_WS" && pwd)/install/setup.bash"
    [[ -f "$TEAM_SETUP" ]] || { echo "[error] teammate setup.bash not found: $TEAM_SETUP"; exit 1; }
    TEAM_SOURCE="&& source $TEAM_SETUP"
fi

RENDERED="$(sed -e "s|@TRACTOR@|$TRACTOR|g" -e "s|@USER@|$USER|g" -e "s|@DOMAIN@|$DOMAIN|g" \
    -e "s|@WORKSPACE@|$WORKSPACE|g" -e "s|@DISTRO@|$ROS_DISTRO|g" -e "s|@ROS_WS@|$ROS_WS|g" \
    -e "s|@TEAM_SOURCE@|$TEAM_SOURCE|g" -e "s|@EXTRA@|$EXTRA|g" \
    "$SHARE/systemd/astro-field.service.in")"

if (( DRY_RUN )); then
    echo "=== [dry-run] $UNIT ==="
    echo "$RENDERED"
    [[ -n "$CAN_IF" ]] && echo "=== [dry-run] $CAN_RULE === SUBSYSTEM==\"net\", KERNEL==\"$CAN_IF\" -> bitrate $CAN_BITRATE"
    exit 0
fi

# Remove legacy astro-tractor.service if present so two services never fight over cameras/port 8080
if [[ -f /etc/systemd/system/astro-tractor.service ]]; then
    echo "Removing the old astro-tractor.service"
    sudo systemctl disable --now astro-tractor.service || true
    sudo rm -f /etc/systemd/system/astro-tractor.service
fi
sudo rm -f /etc/sudoers.d/astro-tractor-poweroff

printf '%s\n' "$RENDERED" | sudo tee "$UNIT" > /dev/null
sudo systemctl daemon-reload
sudo systemctl enable astro-field.service

# Let the app's power-off button run "systemctl poweroff" without a password
echo "$USER ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff" | sudo tee "$SUDOERS.new" > /dev/null
sudo chmod 0440 "$SUDOERS.new"
if sudo visudo -cf "$SUDOERS.new" > /dev/null; then
    sudo mv "$SUDOERS.new" "$SUDOERS"
else
    sudo rm -f "$SUDOERS.new"
    echo "[error] sudoers check failed; aborting."
    exit 1
fi

# Let astro_console read Intel RAPL package energy (Watts) without root on Mini-PCs
RAPL_RULE=/etc/udev/rules.d/99-astro-rapl.rules
echo 'SUBSYSTEM=="powercap", KERNEL=="intel-rapl*", RUN+="/bin/chmod a+r /sys/class/powercap/%k/energy_uj"' | sudo tee "$RAPL_RULE" > /dev/null
sudo chmod a+r /sys/class/powercap/intel-rapl*/energy_uj 2>/dev/null || true

# Optional: bring CAN interface up automatically at boot & USB hotplug
if [[ -n "$CAN_IF" ]]; then
    echo "ACTION==\"add\", SUBSYSTEM==\"net\", KERNEL==\"$CAN_IF\", RUN+=\"/sbin/ip link set $CAN_IF up type can bitrate $CAN_BITRATE restart-ms 100\"" | sudo tee "$CAN_RULE" > /dev/null
    sudo udevadm control --reload-rules || true
    sudo ip link set "$CAN_IF" up type can bitrate "$CAN_BITRATE" restart-ms 100 2>/dev/null || true
fi

echo "Installed $UNIT (tractor=$TRACTOR, ROS_DOMAIN_ID=$DOMAIN, workspace=$WORKSPACE)"
echo "Start now: sudo systemctl start astro-field   |   logs: journalctl -u astro-field -f"
