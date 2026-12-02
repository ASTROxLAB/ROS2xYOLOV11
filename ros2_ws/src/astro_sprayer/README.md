# astro_sprayer

Real-time spray controller (`sprayer_control`) plus hardware-free test nodes (`valve_board` and `sim_targets`).

- Maps `/sprayer/targets` onto crop-row nozzle strips and schedules valve opening/closing from `(distance_to_nozzle_m / speed_mps) - valve_latency_s`.
- Enforces safety interlocks: closes all valves immediately on E-stop, board timeout, vision timeout, raised boom, or missing speed.
- Logs session spray records to `~/sprayer_logs/` when recording is active.

```bash
ros2 launch astro_sprayer spray_stack.launch.py bench_targets:=true
ros2 topic pub --once /sprayer/enable std_msgs/msg/Bool "{data: true}"
ros2 topic echo /sprayer/hw/valve_cmd
```

See **[ros2_ws/README.md](../../README.md)** for the CAN bridge contract (`./deploy.sh bridge`) and full tractor bringup.
Tests: `colcon test --packages-select astro_sprayer`
