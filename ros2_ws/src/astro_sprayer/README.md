# astro_sprayer

Converts `/sprayer/targets` from `astro_vision` into timed valve commands for the tractor's solenoid board. It handles nozzle lane matching, travel-delay scheduling, safety cutoffs, and session CSV logging.

```text
camera -> astro_vision --(/sprayer/targets)--> spray_logic --(/sprayer/hw/valve_cmd)--> CAN bridge -> valve board
                                                  ^   |      <--(/sprayer/hw/status)---
                              astro_console ------+---+
```

## Desk Test (No Hardware)

```bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash
ros2 launch astro_sprayer spray_stack.launch.py bench_targets:=true
```

In a second terminal:

```bash
ros2 topic pub --once /sprayer/enable std_msgs/msg/Bool "{data: true}"
ros2 topic echo /sprayer/status_text
ros2 topic echo /sprayer/hw/valve_cmd
```

## Hardware Bridge Topics (`sprayer_msgs`)

| Topic | Type | Direction | Notes |
| :--- | :--- | :--- | :--- |
| `/sprayer/hw/valve_cmd` | `sprayer_msgs/ValveCommand` | `spray_logic` -> bridge | Reliable, 50 Hz + on change (`open_mask` bit k = channel k+1) |
| `/sprayer/hw/boom_cmd` | `sprayer_msgs/BoomCommand` | `spray_logic` -> bridge | Reliable (`0` STOP, `1` RAISE, `2` LOWER) |
| `/sprayer/hw/status` | `sprayer_msgs/HardwareStatus` | bridge -> `spray_logic` | >= 10 Hz (`board_alive`, `estop_pressed`, `open_mask`, `boom_state`, `fault_code`) |

## Tests

```bash
colcon test --packages-select astro_sprayer --event-handlers console_direct+
```
