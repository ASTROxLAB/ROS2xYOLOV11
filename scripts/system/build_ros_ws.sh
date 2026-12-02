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

build_stamp() {
    echo "$WS_DIR|$(uname -m)|${ROS_DISTRO:-}|$(cat /etc/machine-id 2>/dev/null || hostname)"
}

cd "$WS_DIR"
if [[ -d build || -d install ]] && [[ "$(cat install/.build_stamp 2>/dev/null || true)" != "$(build_stamp)" ]]; then
    echo "Cleaning previous build artifacts from another machine, path, or ROS distro..."
    rm -rf build install log
fi
colcon build --symlink-install --packages-up-to astro_bringup "$@"
mkdir -p install
build_stamp > install/.build_stamp
echo "Build complete. Run: source $WS_DIR/install/setup.bash"
