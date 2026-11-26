#!/usr/bin/env bash
# Build all packages in ros2_ws with symlink-install.
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WS_DIR="$ROOT/ros2_ws"

if [[ -z "${ROS_DISTRO:-}" ]]; then
    ROS_SETUP="$(find /opt/ros/ -maxdepth 2 -name "setup.bash" | head -n1)"
    if [[ -n "$ROS_SETUP" ]]; then
        source "$ROS_SETUP"
    else
        echo "[error] No ROS 2 installation found under /opt/ros/."
        exit 1
    fi
fi

cd "$WS_DIR"
colcon build --symlink-install --packages-up-to astro_bringup "$@"
echo "Build complete. Run: source $WS_DIR/install/setup.bash"
