#!/usr/bin/env bash
# Jetson setup (Orin Nano / Orin NX): groups, GStreamer, v4l-utils, can-utils, colcon, and power modes.
set -e

echo "[1/5] render, video, dialout groups for $USER"
sudo usermod -aG render,video,dialout "$USER"

echo "[2/5] GStreamer plugins"
if command -v gst-inspect-1.0 &> /dev/null; then
    if gst-inspect-1.0 nvarguscamerasrc &> /dev/null; then
        echo "  nvarguscamerasrc found, CSI cameras ok"
    else
        echo "  warning: nvarguscamerasrc not found, CSI cameras need the JetPack multimedia packages"
    fi
    if gst-inspect-1.0 v4l2src &> /dev/null; then
        echo "  v4l2src found, USB cameras ok"
    fi
else
    echo "  gst-inspect-1.0 not found, installing gstreamer1.0-tools and plugins"
    sudo apt-get update && sudo apt-get install -y gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good
fi

echo "[3/5] video & CAN utilities"
MISSING_PKGS=()
command -v v4l2-ctl &> /dev/null || MISSING_PKGS+=(v4l-utils)
command -v candump &> /dev/null || MISSING_PKGS+=(can-utils)
if [[ ${#MISSING_PKGS[@]} -gt 0 ]]; then
    sudo apt-get update && sudo apt-get install -y "${MISSING_PKGS[@]}"
fi
v4l2-ctl --list-devices 2>/dev/null || true

echo "[4/5] colcon"
if ! command -v colcon &> /dev/null; then
    sudo apt-get update && sudo apt-get install -y python3-colcon-common-extensions
fi

echo "[5/5] Jetson power mode (Orin Nano / Orin NX)"
if command -v nvpmodel &> /dev/null; then
    nvpmodel -q 2>/dev/null || true
    if [[ -f /etc/nvpmodel.conf ]]; then
        echo "  Available modes in /etc/nvpmodel.conf:"
        grep -E 'POWER_MODEL\s+ID=' /etc/nvpmodel.conf | sed 's/^/    /' || true
    fi
    echo "  Tip: pick max/desired mode with: sudo nvpmodel -m <ID> && sudo jetson_clocks"
fi

echo "Done. Log out and in again so group changes apply."
