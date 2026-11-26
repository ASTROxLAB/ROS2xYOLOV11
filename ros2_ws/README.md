# ASTROx ROS 2 Workspace: Team Testing and Hardware Guide

This workspace contains the complete dual-camera perception, nozzle timing, and web operator console stack for the Intel Core Ultra Mini-PC (Ubuntu x86_64), along with pre-exported OpenVINO FP16 model weights under `weights/`.

## Workspace Layout

```text
ros2_ws/
├── src/
│   ├── sprayer_msgs/    # ROS 2 message definitions (targets, valve/boom commands, board status)
│   ├── astro_commons/   # Shared C++ library (OpenVINO / TensorRT / OpenCV engine, NMS, ByteTrack)
│   ├── astro_vision/    # Single and dual-camera ROS 2 vision component (vision_node)
│   ├── astro_sprayer/   # Valve timing scheduler, safety interlocks, and simulated valve board
│   ├── astro_console/   # Offline browser UI for tablet/phone over Wi-Fi (port 8080, EN / Khmer)
│   └── astro_bringup/   # System launch files, tractor configs (intel / rua), systemd service
├── weights/
│   ├── ASTROx_b2.fp16.xml   # Dual-camera static batch-2 FP16 OpenVINO IR (+ .bin, .json)
│   └── ASTROx.fp16.xml      # Single-camera static batch-1 FP16 OpenVINO IR (+ .bin, .json)
├── videos/
│   ├── field_left.mp4       # 30 s from the RUA field recording (7 Nov), left camera
│   └── field_right.mp4      # the same 30 s, right camera (tests without cameras)
├── test.sh                  # one-word tests (below)
└── README.md
```

## Quick Test

Run these from the `ros2_ws` folder. `test.sh` sources ROS 2 itself and builds the workspace the first time.

| Command | What it tests | Hardware needed |
| :--- | :--- | :--- |
| `./test.sh build` | Builds everything (run it again after changing code) | none |
| `./test.sh check` | Automated tests, about one minute | none |
| `./test.sh desk` | Web console + spray timing with fake weeds and fake valves | none |
| `./test.sh video` | Whole system on the two field videos in `videos/`, fake valves | none |
| `./test.sh webcam` | Whole system on one camera, fake valves | 1 camera |
| `./test.sh cameras` | Whole system on the two cameras of the tractor profile, fake valves | 2 cameras |
| `./test.sh valves` | Real valve board through your CAN bridge (start the bridge first) | CAN adapter + valve board |

While a test runs, open `http://localhost:8080` (on a phone or tablet: `http://<mini-pc-ip>:8080`), hold the green
button for 1 second to start spraying, and watch the nozzles. Ctrl+C stops the test. Run one test at a time.

Options go before the command: `DEVICE=CPU ./test.sh video` picks the OpenVINO device (default: `GPU` on Intel
graphics, otherwise `CPU`; `NPU` also works on Core Ultra), `CAM=2 ./test.sh webcam` picks the camera, and
`TRACTOR=rua` picks another settings folder.

## 1. One-Time Setup on Intel Core Ultra Mini-PC

### 1.1 System Dependencies and Device Permissions
Requires Ubuntu 24.04+ (kernel >= 6.8) with ROS 2 installed under `/opt/ros/<distro>`.

```bash
sudo apt update
sudo apt install -y \
  build-essential cmake pkg-config python3-pip python3-colcon-common-extensions \
  libopencv-dev gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  v4l-utils can-utils intel-opencl-icd

# Allow access to Intel iGPU/NPU (/dev/dri/renderD*, /dev/accel/*), USB cameras, and serial ports
sudo usermod -aG render,video,dialout $USER
# Log out and log back in (or reboot) once so group changes apply.
```

### 1.2 OpenVINO Runtime
Install OpenVINO via `pip` (includes C++ headers, CMake config, and runtime plugins), Intel APT (`libopenvino-dev`), or `/opt/intel/openvino*`:

```bash
pip3 install --user openvino
python3 -c "import openvino as ov; print('Available devices:', ov.Core().available_devices)"
```
On Core Ultra, expect `['CPU', 'GPU']` (and `'NPU'` if the Intel NPU Linux driver is installed).

### 1.3 Build and Run Automated Tests

```bash
cd ros2_ws
./test.sh build
./test.sh check        # ends with "All tests passed."
```
*(If `openvino` is installed inside a custom virtualenv rather than system Python/apt and the build does not find it, build by hand once: `colcon build --symlink-install --cmake-args -DOpenVINO_DIR=$(python3 -c "import openvino,pathlib; print(pathlib.Path(openvino.__file__).parent/'cmake')")`.)*

## 2. Staged Testing and Hardware Integration

`./test.sh` sources everything itself. For the plain `ros2` commands in Stage 4, source ROS 2 and the workspace in
each new terminal first:
```bash
source /opt/ros/*/setup.bash
source ~/ros2_ws/install/setup.bash
```

### Stage 1: Software Desk Test (No Cameras, No CAN Hardware)
Verify spray scheduling and the web console on the Mini-PC alone:

```bash
./test.sh desk     # web console + spray control, fake weeds and fake valves
./test.sh video    # adds vision: the field videos in videos/ stand in for the two cameras
```
1. Open `http://localhost:8080/` (or `http://<mini-pc-ip>:8080/` on a phone/tablet on the same Wi-Fi).
2. Hold **START** for 1 second. With `desk`, simulated targets open channels 1 through 6 in order; with `video`,
   nozzles open when a weed in the video crosses the spray line.

### Stage 2: Valve Board and USB-to-CAN Bridge (No Cameras)

1. Bring up SocketCAN (`can0`):
   ```bash
   sudo ip link set can0 up type can bitrate 250000
   candump can0
   ```

2. Hardware bridge ROS 2 interface (`sprayer_msgs` — unchanged):

   | Topic | Type | Direction | Notes |
   | :--- | :--- | :--- | :--- |
   | `/sprayer/hw/valve_cmd` | `sprayer_msgs/msg/ValveCommand` | `astro_sprayer` -> Bridge | Reliable, 50 Hz + on change. `open_mask` bit `k` = channel `k+1` (`1`=ch1, `2`=ch2, `4`=ch3, ...). Stop CAN tx if silent > 0.1 s. |
   | `/sprayer/hw/boom_cmd` | `sprayer_msgs/msg/BoomCommand` | `astro_sprayer` -> Bridge | Reliable. `command`: `0` STOP, `1` RAISE, `2` LOWER. |
   | `/sprayer/hw/status` | `sprayer_msgs/msg/HardwareStatus` | Bridge -> `astro_sprayer` | >= 10 Hz. Set `board_alive`, `estop_pressed`, `open_mask`, `boom_state` (`1` RAISED, `2` LOWERED, `3` MOVING, `4` FAULT), `fault_code`. |

3. Start your CAN bridge node, then launch bench mode against real valve hardware:
   ```bash
   ./test.sh valves
   ```
   - Open `http://<mini-pc-ip>:8080/`, leave spraying **OFF**, enable **Nozzle Test**, and click **Nozzle 1..6** to pulse each physical solenoid for 0.5 s.
   - Press the physical emergency stop and confirm the web console immediately shows **EMERGENCY STOP**.

### Stage 3: USB Cameras and OpenVINO Inference (`GPU` / `NPU` / `CPU`)

1. Test OpenVINO on the field videos, then on one camera:
   ```bash
   ./test.sh video                 # GPU on Core Ultra; try NPU with: DEVICE=NPU ./test.sh video
   ./test.sh webcam                # one camera, /dev/video0 (CAM=2 ./test.sh webcam for another one)

   # Check backend, device, FPS, and latency in a second terminal (after sourcing, see above):
   ros2 topic echo /astro/telemetry --once
   ```
   *(First GPU/NPU startup compiles and caches kernels under `~/.cache/astro_ov`; subsequent launches load in <0.3 s.)*

2. Lock Left and Right USB camera ports so indices do not swap across reboots:
   ```bash
   v4l2-ctl --list-devices
   ls -l /dev/v4l/by-path/*-video-index0
   ```
   Copy the two `...-video-index0` paths into `src/astro_bringup/config/intel/vision_node.yaml` (`source` = left camera, `source2` = right camera).

3. Run dual-camera vision + web console with simulated valves:
   ```bash
   ./test.sh cameras
   ```

### Stage 4: Full Tractor Run and Boot Service

1. Update physical tractor measurements in `src/astro_bringup/config/intel/spray_logic.yaml`:
   - `camera_to_nozzle_m`, `valve_latency_s`, `speed_source` (`"fixed"` or `"topic"` on `/sprayer/speed`), and `nozzle_channel` / strip widths (also editable live in the web console **Setup** tab).
   - Set `profile_measured: true` once verified on the tractor.

2. Launch full stack with external CAN hardware:
   ```bash
   ros2 launch astro_bringup tractor_run.launch.py tractor:=intel hardware:=external \
     bridge_launch:=/abs/path/to/can_bridge.launch.py
   ```
   *(Omit `bridge_launch:=...` if your CAN bridge is started separately.)*

3. Optional systemd auto-start service:
   ```bash
   ros2 run astro_bringup add_service.sh --tractor intel --domain 30 \
     --extra "hardware:=external bridge_launch:=/abs/path/to/can_bridge.launch.py"
   sudo systemctl start astro-field
   journalctl -u astro-field -f
   ```

## 3. Troubleshooting

| Web Console Status | Cause | Resolution |
| :--- | :--- | :--- |
| `Blocked: valve board not answering` | No `/sprayer/hw/status` within 0.5 s or `board_alive=false` | Check `ip link show can0`, `candump can0`, and confirm bridge publishes `/sprayer/hw/status` >= 10 Hz. |
| `Blocked: boom is not lowered` | `boom_state != 2` while `require_boom_lowered: true` | Lower boom, report `boom_state: 2` from bridge, or set `require_boom_lowered: false` in `spray_logic.yaml` during bench tests. |
| `Blocked: vision program not running` | `vision_node` not running or camera failed to open | Check terminal output and `source` / `source2` paths in `src/astro_bringup/config/intel/vision_node.yaml`. |
| `Blocked: no speed signal` | `speed_source: "topic"` without `/sprayer/speed` messages | Check speed publisher or switch `speed_source: "fixed"` for stationary tests. |
| OpenVINO `GPU` / `NPU` missing | Missing `render` group membership or driver | Verify `groups` includes `render` and `video`; install `intel-opencl-icd` / Intel NPU driver, or use `ov_device: "CPU"`. |
