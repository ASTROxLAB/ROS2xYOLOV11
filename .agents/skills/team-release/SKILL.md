---
name: team-release
description: >-
  Use this skill when packaging ros2_ws for teammates, verifying cross-distro ROS 2 builds (Humble through Lyrical/Rolling), checking CAN bridge integration, or auditing topic and QoS contracts.
---

# Team Workspace Packaging & Integration Verification

Teammates receive **only `ros2_ws/`** (`ros2_ws_team` / `ros2_ws_team.tar.gz`). Everything inside `ros2_ws/` must run standalone without parent repo scripts or Node.js.

## 1. Pre-Release Checklist

1. **Compile web console TypeScript** (if `ros2_ws/src/astro_console/web/src/*.ts` changed):
   ```bash
   (cd ros2_ws/src/astro_console && npm run build)
   ```
2. **Build & run full test suite**:
   ```bash
   (cd ros2_ws && ./deploy.sh build && ./deploy.sh check)
   ```
   Confirm `0 errors, 0 failures` across `astro_sprayer` and `astro_console`.
3. **Verify cross-distro CMake guard**:
   Ensure any edited `CMakeLists.txt` branches on `if(DEFINED sprayer_msgs_TARGETS)` so both ROS 2 Humble (`ament_target_dependencies`) and ROS 2 Iron/Jazzy/Kilted/Lyrical (`${..._TARGETS}`) build cleanly.
4. **Verify CAN bridge checker**:
   ```bash
   (cd ros2_ws && source /opt/ros/*/setup.bash && source install/setup.bash && \
    ros2 run astro_sprayer valve_board >/dev/null 2>&1 & BPID=$!; trap "kill $BPID 2>/dev/null || true" EXIT; \
    sleep 0.5 && ./deploy.sh bridge)
   ```

## 2. Export Clean Team Bundle

```bash
ARCHIVE=1 ./scripts/system/pack_team_ws.sh [output_dir]
```

- Automatically generates missing OpenVINO `.fp16.xml` models in `ros2_ws/weights/`.
- Copies `src/` (excluding `node_modules/`, `build/`, `__pycache__/`, `*.pyc`), `weights/`, `videos/`, `README.md`, and `deploy.sh`.

## 3. Teammate Topic & QoS Contract Summary

- **CAN Bridge (`./deploy.sh bridge` / `./deploy.sh valves`)**:
  - Subscribe `/sprayer/hw/valve_cmd` (`sprayer_msgs/ValveCommand`) — **Reliable, Volatile** (close CAN valves if silent > 100 ms).
  - Subscribe `/sprayer/hw/boom_cmd` (`sprayer_msgs/BoomCommand`) — **Reliable, Volatile** (`0` stop, `1` raise, `2` lower).
  - Publish `/sprayer/hw/status` (`sprayer_msgs/HardwareStatus`) — **>= 10 Hz**, Reliable or Best Effort (`board_alive`, `estop_pressed`, `open_mask`, `boom_state`, `fault_code`).
- **Config Topics**: `/sprayer/target_mode`, `/sprayer/config/nozzle_zones`, `/sprayer/config/solenoid_map`, and `/sprayer/config/trigger_lines` require **Reliable + Transient Local** QoS.
