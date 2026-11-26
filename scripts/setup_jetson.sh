#!/usr/bin/env bash
# Jetson setup: camera access, GStreamer plugins, v4l-utils and colcon.
set -e

echo "[1/4] video group for $USER"
sudo usermod -aG video "$USER"

echo "[2/4] GStreamer plugins"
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
    echo "  gst-inspect-1.0 not found, installing gstreamer1.0-tools"
    sudo apt-get update && sudo apt-get install -y gstreamer1.0-tools
fi

echo "[3/4] video devices"
if ! command -v v4l2-ctl &> /dev/null; then
    sudo apt-get install -y v4l-utils
fi
v4l2-ctl --list-devices || true

echo "[4/4] colcon"
if ! command -v colcon &> /dev/null; then
    sudo apt-get update && sudo apt-get install -y python3-colcon-common-extensions
fi

echo "Done. Log out and in again so the video group applies."
