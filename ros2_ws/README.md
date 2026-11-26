# ros2_ws

Everything for the sprayer on the Intel Core Ultra mini PC (Ubuntu): vision, spray control, the tablet app and the
OpenVINO models in `weights/`.

## Quick tests

Run these in this folder. `test.sh` sources ROS 2 itself and builds the first time.

| Command | Tests | Needs |
| --- | --- | --- |
| `./test.sh build` | build everything (again after code changes) | |
| `./test.sh check` | automated tests, about a minute | |
| `./test.sh desk` | app and spray timing with fake weeds and fake valves | |
| `./test.sh video` | whole system on the field videos in `videos/` | |
| `./test.sh webcam` | whole system on one camera | 1 camera |
| `./test.sh cameras` | whole system on the two cameras | 2 cameras |
| `./test.sh valves` | the real valve board through your CAN bridge | CAN adapter, valve board |

Open http://localhost:8080 (tablet: http://<mini-pc-ip>:8080) and hold the green button for 1 second. Ctrl+C stops.
Options go first: `DEVICE=CPU ./test.sh video` (OpenVINO device GPU, NPU or CPU), `CAM=2 ./test.sh webcam`,
`TRACTOR=rua ./test.sh desk`.

## Setup once

```bash
sudo apt install -y build-essential cmake python3-colcon-common-extensions libopencv-dev \
  gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good v4l-utils can-utils intel-opencl-icd
sudo usermod -aG render,video,dialout $USER      # log out and in after this
pip3 install --user openvino
./test.sh build
./test.sh check
```

If OpenVINO is in a virtualenv and the build cannot find it, build once with
`colcon build --symlink-install --cmake-args -DOpenVINO_DIR=$(python3 -c "import openvino,pathlib; print(pathlib.Path(openvino.__file__).parent/'cmake')")`.

## Step by step to the tractor

1. Desk: `./test.sh desk`, then `./test.sh video`.
2. Valve board: `sudo ip link set can0 up type can bitrate 250000`, start your CAN bridge, then `./test.sh valves`.
   Keep spraying off, switch on Nozzle test and tap each nozzle. Press the emergency stop: the app must show
   EMERGENCY STOP.
3. Cameras: `./test.sh webcam`. Then put the two `/dev/v4l/by-path/...-video-index0` names in
   `src/astro_bringup/config/intel/vision_node.yaml` (`source` = left, `source2` = right) and run `./test.sh cameras`.
4. Measure the tractor: `valve_latency_s` and `speed_mps` (or a speed sensor on `/sprayer/speed`) in
   `src/astro_bringup/config/<tractor>/spray_logic.yaml`, then set `profile_measured: true`. The rows, the orange line
   and its distance to the nozzles are set on the tablet (Setup, then Save).
5. Field run and boot service:
   ```bash
   ros2 launch astro_bringup tractor_run.launch.py tractor:=intel hardware:=external \
     bridge_launch:=/path/to/can_bridge.launch.py
   ros2 run astro_bringup add_service.sh --tractor intel --domain 30 \
     --extra "hardware:=external bridge_launch:=/path/to/can_bridge.launch.py"
   sudo systemctl start astro-field
   journalctl -u astro-field -f
   ```

Saved Setup settings are in `~/.config/astro_sprayer/<tractor>.json`.

## CAN bridge topics

| Topic | Type | Direction | Notes |
| --- | --- | --- | --- |
| `/sprayer/hw/valve_cmd` | `sprayer_msgs/ValveCommand` | sprayer -> bridge | 50 Hz and on change, bit k = channel k+1. Stop sending to CAN when nothing comes for 0.1 s. |
| `/sprayer/hw/boom_cmd` | `sprayer_msgs/BoomCommand` | sprayer -> bridge | 0 stop, 1 raise, 2 lower |
| `/sprayer/hw/status` | `sprayer_msgs/HardwareStatus` | bridge -> sprayer | at least 10 Hz: `board_alive`, `estop_pressed`, `open_mask`, `boom_state` (1 raised, 2 lowered, 3 moving, 4 fault), `fault_code` |

## When the app says

| App | Check |
| --- | --- |
| Blocked: valve board not answering | `ip link show can0`, `candump can0`, and that the bridge publishes `/sprayer/hw/status` |
| Blocked: boom is not lowered | lower the boom, or `require_boom_lowered: false` for bench tests |
| Blocked: vision program not running | the camera paths in `vision_node.yaml` and the terminal output |
| Blocked: no speed signal | the speed sensor, or `speed_source: "fixed"` |
| OpenVINO has no GPU / NPU | `groups` shows render and video, `intel-opencl-icd` or the NPU driver is installed, or use `ov_device: "CPU"` |
