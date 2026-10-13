#!/usr/bin/env bash
# ==============================================================================
# ASTROx ROS 2 Build Script (colcon)
# ==============================================================================
# Builds the astro_perception package inside ros2_ws with symlink-install.
# Auto-detects ROS 2 distribution (Humble, Iron, Jazzy, Lyrical, etc.)
# ==============================================================================
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS_DIR="$ROOT/ros2_ws"

echo "========================================================================"
echo "  🔨 Building ASTROx ROS 2 Perception Stack"
echo "========================================================================"

# Auto-detect ROS 2 under /opt/ros/
if [[ -z "${ROS_DISTRO:-}" ]]; then
    ROS_SETUP="$(find /opt/ros/ -maxdepth 2 -name "setup.bash" | head -n1)"
    if [[ -n "$ROS_SETUP" ]]; then
        echo "Found ROS 2 installation: $ROS_SETUP"
        source "$ROS_SETUP"
    else
        echo "[ERROR] No ROS 2 installation found under /opt/ros/. Source your ROS 2 environment first."
        exit 1
    fi
else
    echo "Using active ROS 2 distro: $ROS_DISTRO"
fi

cd "$WS_DIR"
colcon build --symlink-install --packages-select astro_perception "$@"

echo "========================================================================"
echo "  ✓ Build Succeeded!"
echo "  To use the package, run:"
echo "    source $WS_DIR/install/setup.bash"
echo "========================================================================"
