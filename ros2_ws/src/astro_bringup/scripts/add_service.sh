#!/usr/bin/env bash
# Install the sprayer stack as a systemd boot service (astro-field.service).
set -euo pipefail

TRACTOR="intel"
DOMAIN="30"
EXTRA=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --tractor) TRACTOR="$2"; shift 2;;
        --domain)  DOMAIN="$2"; shift 2;;
        --extra)   EXTRA="$2"; shift 2;;
        *) echo "[error] unknown option $1"; exit 1;;
    esac
done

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

# Older installs named the service astro-tractor. Remove it, or both services start at boot and
# fight over the cameras, the CAN bridge and port 8080.
if [[ -f /etc/systemd/system/astro-tractor.service ]]; then
    echo "Removing the old astro-tractor.service"
    sudo systemctl disable --now astro-tractor.service || true
    sudo rm -f /etc/systemd/system/astro-tractor.service
fi
sudo rm -f /etc/sudoers.d/astro-tractor-poweroff

UNIT=/etc/systemd/system/astro-field.service
sed -e "s|@TRACTOR@|$TRACTOR|g" -e "s|@USER@|$USER|g" -e "s|@DOMAIN@|$DOMAIN|g" \
    -e "s|@WORKSPACE@|$WORKSPACE|g" -e "s|@DISTRO@|$ROS_DISTRO|g" -e "s|@ROS_WS@|$ROS_WS|g" -e "s|@EXTRA@|$EXTRA|g" \
    "$SHARE/systemd/astro-field.service.in" | sudo tee "$UNIT" > /dev/null
sudo systemctl daemon-reload
sudo systemctl enable astro-field.service

# let the app's power-off button run "systemctl poweroff" without a password
SUDOERS=/etc/sudoers.d/astro-field-poweroff
echo "$USER ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff" | sudo tee "$SUDOERS.new" > /dev/null
sudo chmod 0440 "$SUDOERS.new"
if sudo visudo -cf "$SUDOERS.new" > /dev/null; then
    sudo mv "$SUDOERS.new" "$SUDOERS"
else
    sudo rm -f "$SUDOERS.new"
    echo "[error] sudoers check failed; aborting."
    exit 1
fi

# let astro_console read Intel RAPL package energy (Watts) without root on Mini-PCs
RAPL_RULE=/etc/udev/rules.d/99-astro-rapl.rules
echo 'SUBSYSTEM=="powercap", KERNEL=="intel-rapl*", RUN+="/bin/chmod a+r /sys/class/powercap/%k/energy_uj"' | sudo tee "$RAPL_RULE" > /dev/null
sudo chmod a+r /sys/class/powercap/intel-rapl*/energy_uj 2>/dev/null || true

echo "Installed $UNIT (tractor=$TRACTOR, ROS_DOMAIN_ID=$DOMAIN, workspace=$WORKSPACE)"
echo "Start with: sudo systemctl start astro-field   |   logs: journalctl -u astro-field -f"
