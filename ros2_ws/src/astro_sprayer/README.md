# astro_sprayer

Spray control, the `sprayer_control` node. It turns `/sprayer/targets` from the vision node into valve commands:
it picks the nozzles of the row, times the valves from the distance and the speed, and closes everything when
something is wrong (no vision, no board, emergency stop, boom up, no speed). It also writes CSV logs while recording.

Also here: `valve_board`, a fake board for tests, and `sim_targets`, fake weeds.

```bash
ros2 launch astro_sprayer spray_stack.launch.py bench_targets:=true
ros2 topic pub --once /sprayer/enable std_msgs/msg/Bool "{data: true}"
ros2 topic echo /sprayer/hw/valve_cmd
```

The distance from the orange line to the nozzles is `camera_to_nozzle_m` in the tractor settings until the app sends
`/sprayer/config/trigger_lines`.

The CAN bridge topics are in [ros2_ws/README.md](../../README.md#can-bridge-topics).

Tests: `colcon test --packages-select astro_sprayer`
