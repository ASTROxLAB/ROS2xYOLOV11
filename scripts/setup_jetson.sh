#!/usr/bin/env bash
# ==============================================================================
# ASTROx Jetson & Hardware Environment Setup Script
# ==============================================================================
# Configures camera permissions, verifies hardware GStreamer pipeline plugins,
# and ensures build dependencies are satisfied.
# ==============================================================================
set -e

echo "========================================================================"
echo "  🚜 Configuring NVIDIA Jetson & ROS 2 Environment"
echo "========================================================================"

# 1. Grant current user camera access
echo "[1/4] Ensuring video group permissions..."
sudo usermod -aG video "$USER"

# 2. Check GStreamer hardware acceleration
echo "[2/4] Verifying GStreamer plugins..."
if command -v gst-inspect-1.0 &> /dev/null; then
    if gst-inspect-1.0 nvarguscamerasrc &> /dev/null; then
        echo "  ✓ Hardware CSI: 'nvarguscamerasrc' plugin found (Jetson CSI ready)"
    else
        echo "  ⚠️ Warning: 'nvarguscamerasrc' not found (CSI cameras need JetPack multimedia packages)"
    fi
    if gst-inspect-1.0 v4l2src &> /dev/null; then
        echo "  ✓ USB Cameras : 'v4l2src' plugin found (USB cameras ready)"
    fi
else
    echo "  ⚠️ GStreamer CLI tools not found. Installing gstreamer1.0-tools..."
    sudo apt-get update && sudo apt-get install -y gstreamer1.0-tools
fi

# 3. Check Video4Linux USB Devices
echo "[3/4] Scanning connected video devices..."
if command -v v4l2-ctl &> /dev/null; then
    v4l2-ctl --list-devices || true
else
    sudo apt-get install -y v4l-utils
    v4l2-ctl --list-devices || true
fi

# 4. Check Colcon & ROS 2 build tools
echo "[4/4] Verifying colcon build tools..."
if ! command -v colcon &> /dev/null; then
    sudo apt-get update && sudo apt-get install -y python3-colcon-common-extensions
fi

echo "========================================================================"
echo "  ✓ Environment setup complete!"
echo "========================================================================"
