# e2WT Smart Sprayer — ROS 2 Workspace (`ros2_ws`)

Self-contained ROS 2 stack for the tractor smart sprayer: dual-camera weed/crop perception, precision valve scheduling, safety interlocks, offline Khmer/English tablet console, and **custom ROS 2 `.msg` interfaces**.

- **ROS 2 Compatibility**: Builds unmodified on **Humble, Iron, Jazzy, Kilted, Lyrical, and Rolling** (auto-cleans & rebuilds when copied to another computer or ROS distro).
- **Target Hardware**: **Jetson Orin Nano (4GB / 8GB)**, **Jetson Orin NX (8GB / 16GB)**, **NVIDIA Desktop / Laptop GPU**, **Mini-PC with Intel iGPU**, **Mini-PC with Intel Arc GPU**, and **AMD iGPU / UDOO**.

---

## 1. Packages & Custom ROS 2 Messages Overview

| Package | Role | Custom `.msg` Files |
| --- | --- | --- |
| `sprayer_msgs` | Shared custom message interfaces (`rosidl_generate_interfaces`, v0.3) | **12 messages** (`ValveCommand`, `BoomCommand`, `HardwareStatus`, `SprayTarget`, `SprayTargetArray`, `NozzleZone`, `NozzleZoneArray`, `SolenoidChannel`, `SolenoidMap`, `TriggerLine`, `TriggerLineArray`, `SprayRecord`) |
| `astro_vision` | Dual/single camera capture, TensorRT / OpenVINO / OpenCV inference, ByteTrack, stem-root trigger & vision messages | **4 messages** (`StemRootPoint`, `PlantDetection`, `PlantDetectionArray`, `ActuationEvent`) |
| `astro_commons` | Shared C++ inference engines (`OpenVINO`, `TensorRT`, `OpenCV_ONNX`), YOLO decoder, CUDA preprocess, ByteTrack | — |
| `astro_sprayer` | Spray valve scheduler, safety interlocks, and fake bench nodes (`valve_board`, `sim_targets`) | — |
| `astro_console` | Offline Khmer/English web UI (`:8080`), 1 Hz hardware Watts/°C/FPS CSV logger, and `./deploy.sh bench` | — |
| `astro_bringup` | Hardware profiles (`intel/`, `rua/`), launch files, hotspot & systemd boot service | — |

> [!IMPORTANT]
> Because this workspace defines custom ROS 2 message packages (`sprayer_msgs` and `astro_vision`), `./deploy.sh` sources `install/setup.bash` automatically, **but in any other terminal** where you run `ros2 topic echo`, `ros2 interface show`, or build your own package, you **must** source the built workspace first:
> ```bash
> source /opt/ros/<distro>/setup.bash
> source ~/ros2_ws/install/setup.bash
> ros2 interface package sprayer_msgs
> ros2 interface package astro_vision
> ```

---

## 2. Step-by-Step Team Hardware Testing (By Board)

**Prerequisite**: Ubuntu 22.04 / 24.04+ or JetPack 5 / 6 with ROS 2 installed under `/opt/ros/<distro>` (`humble`, `jazzy`, `kilted`, `lyrical`, or `rolling`).

### 2.1 NVIDIA Jetson Orin Nano / NX & NVIDIA Desktop / Laptop GPUs

Backend: **TensorRT FP16 + CUDA preprocessing** (`rua` profile selected automatically on Jetson and NVIDIA GPU PCs with TensorRT; use `DEVICE=CPU` on PC to compare against OpenVINO CPU).

```bash
cd ros2_ws

# 1) One-time setup: apt deps, render/video/dialout groups, build ROS 2 + custom msgs, build TensorRT engine
#    (uses 1 GB workspace on 4 GB Orin Nano, 2 GB on 8/16 GB boards & PCs)
./deploy.sh setup

# 2) Jetson only: select target/max power mode and lock clocks
sudo nvpmodel -q                                  # e.g. Orin NX: 0=MAXN; Orin Nano Super: 0=15W, 2=MAXN_SUPER
sudo nvpmodel -m <ID> && sudo jetson_clocks

# 3) Run verification, 5-min vision benchmark, and full-stack video test
./deploy.sh check                                 # automated unit + launch tests
./deploy.sh bench                                 # 5-min FPS, Watts (INA3221 / RAPL+nvidia-smi), °C -> ~/sprayer_logs/bench/
./deploy.sh video                                 # full stack + web UI at http://<host-ip>:8080
```

### 2.2 Mini-PC with Intel iGPU (UHD / Iris Xe / Core Ultra) or Intel Arc GPU

Backend: **OpenVINO FP16** (`GPU` auto-picks discrete **Intel Arc GPU** `GPU.1` over integrated `GPU.0` when both exist).

```bash
cd ros2_ws

# 1) One-time setup: apt deps + intel-opencl-icd + libze-intel-gpu1, groups, RAPL Watts, OpenVINO venv & build
./deploy.sh setup
```
*(If `render` / `video` groups were just added, **log out and back in once**, or run immediately with `sg render -c "./deploy.sh check"`.)*

```bash
# 2) Run verification, benchmarks, and full-stack video test
./deploy.sh check                                 # automated unit + launch tests
./deploy.sh bench                                 # auto-picks discrete Intel Arc (if present), else Intel iGPU
./deploy.sh video                                 # full stack + web UI at http://<mini-pc-ip>:8080

# Dual-GPU / NPU Mini-PCs: benchmark each processor explicitly for comparison
DEVICE=GPU.0 ./deploy.sh bench                    # integrated Intel GPU
DEVICE=GPU.1 ./deploy.sh bench                    # discrete Intel Arc GPU (if present)
DEVICE=NPU   ./deploy.sh bench                    # Intel NPU (Core Ultra)
DEVICE=CPU   ./deploy.sh bench                    # CPU
```
*(CPU package Watts via RAPL requires once per reboot unless boot service is installed: `sudo chmod a+r /sys/class/powercap/intel-rapl*/energy_uj 2>/dev/null || true`.)*

### 2.3 Mini-PC with AMD Radeon iGPU / CPU-Only (Ryzen Mini-PC, UDOO)

Backend: **OpenVINO `CPU`** (AVX2 / AVX-512) automatically selected (or `OpenCV_ONNX` fallback if built without OpenVINO).

```bash
cd ros2_ws
./deploy.sh setup
./deploy.sh check
./deploy.sh bench
./deploy.sh video
```

### 2.4 Results to Send Back

Collect these files after running `./deploy.sh bench` and `./deploy.sh video`:
1. `~/sprayer_logs/bench/bench_summary.csv` and `~/sprayer_logs/bench/bench_<host>_*.csv`
2. Session `telemetry_*.csv` — in **`http://<board-ip>:8080` -> System -> Performance & hardware**, tap **Download CSV**.

---

## 3. `./deploy.sh` Command & Override Reference

Run from `ros2_ws/` (`deploy.sh` sources `/opt/ros/<distro>/setup.bash` automatically):

| Command | What it runs | Hardware needed |
| --- | --- | --- |
| `./deploy.sh setup` | One-time system deps, groups, OpenVINO venv (PC), build (+ TRT engine on Jetson / NVIDIA GPU) | None |
| `./deploy.sh build` | Compile all 6 packages (`--symlink-install`, auto-cleans if moved/copied) | None |
| `./deploy.sh check` | Automated C++ & Python integration tests | None |
| `./deploy.sh desk` | Web console + spray control with fake weeds & fake valves | None |
| `./deploy.sh video` | Full system on dual field videos in `videos/` | None |
| `./deploy.sh webcam` | Full system on 1 USB camera (`CAM=0` default) | 1 camera |
| `./deploy.sh cameras` | Full system on the 2 tractor cameras (`src/astro_bringup/config/<tractor>/vision_node.yaml`) | 2 cameras |
| `./deploy.sh bridge` | **3-second check of your CAN bridge** (topics, QoS, >= 10 Hz status, `board_alive`) | CAN bridge running |
| `./deploy.sh valves` | Web console + spray control with your **real CAN bridge & valves** | CAN adapter + board |
| `./deploy.sh bench` | **Vision only, no web console**: FPS, Watts & °C for 5 min (`bench --help` for options) | None |

- **Overrides** (before command): `DEVICE=CUDA|GPU|GPU.0|GPU.1|NPU|CPU`, `TRACTOR=intel|rua`, `MODEL=/path/to/model`, `REALTIME=true|false`, `CAM=2`.
- **Web console**: Open **`http://localhost:8080`** (tablet on Wi-Fi: **`http://<board-ip>:8080`**). Hold the green button for 1 s to spray; `Ctrl+C` stops.
- **Benchmark files (`~/sprayer_logs/bench/`)**: `bench_<host>_<time>.csv` (1 Hz rows), `bench_summary.csv` (1 row per run), `bench_<host>_<time>_vision.log` (vision log on error).
- **Power sensors**: Jetson = whole module (`ina3221` `VDD_IN`); Intel/AMD Mini-PC = CPU package (`rapl`) + discrete Intel Arc (`xe`/`i915` `energy1_input`) or NVIDIA card (`nvidia-smi`).

---

## 4. Custom ROS 2 Messages & Topic Interface (v0.3)

### 4.1 Complete Topic & QoS Contract

#### Table A — Hardware CAN Bridge & Wheel Speed

| Topic | Message Type | Direction | QoS & Timing Rules |
| --- | --- | --- | --- |
| `/sprayer/hw/valve_cmd` | `sprayer_msgs/msg/ValveCommand` | `sprayer_control` -> Bridge | **Reliable, Volatile** (depth 10). Sent at **50 Hz** + on change (`open_mask` bit `k` = channel `k+1`, channels `1..24`). **Close all CAN valves if silent > 100 ms** (board self-closes at 200 ms). |
| `/sprayer/hw/boom_cmd` | `sprayer_msgs/msg/BoomCommand` | `sprayer_control` -> Bridge | **Reliable, Volatile** (depth 10). `command`: `0` STOP, `1` RAISE, `2` LOWER. |
| `/sprayer/hw/status` | `sprayer_msgs/msg/HardwareStatus` | Bridge -> `sprayer_control` | **>= 10 Hz** (Reliable or Best Effort; subscriber is Best Effort depth 5). Valves lock closed if silent > `hardware_timeout_s` (0.5 s), `!board_alive`, `estop_pressed`, or `fault_code != 0`. |
| `/sprayer/speed` | `std_msgs/msg/Float32` | Speed sensor -> `sprayer_control` | Best Effort (used when `speed_source: "topic"`), ground speed in m/s. |

#### Table B — Spray Control & Web Console

| Topic | Message Type | Direction | QoS | Notes |
| --- | --- | --- | --- | --- |
| `/sprayer/targets` | `sprayer_msgs/msg/SprayTargetArray` | `astro_vision` -> `sprayer_control` & Console | Reliable, Volatile (depth 50) | Sent once per processed step (empty if none triggered); doubles as vision heartbeat. |
| `/sprayer/enable` | `std_msgs/msg/Bool` | Console -> `sprayer_control` | Reliable, Volatile (depth 10) | `true` = enable spraying, `false` = disable. |
| `/sprayer/enable_state` | `std_msgs/msg/Bool` | `sprayer_control` -> Console | **Reliable, Transient Local** | Effective spraying state after safety interlocks. |
| `/sprayer/status_text` | `std_msgs/msg/String` | `sprayer_control` -> Console | **Reliable, Transient Local** | Active block reason or ready message. |
| `/sprayer/boom/command` | `std_msgs/msg/UInt8` | Console -> `sprayer_control` | Reliable, Volatile (depth 10) | `0` STOP, `1` RAISE, `2` LOWER (momentary). |
| `/sprayer/boom/state` | `std_msgs/msg/UInt8` | `sprayer_control` -> Console | **Reliable, Transient Local** | `0` UNKNOWN, `1` RAISED, `2` LOWERED, `3` MOVING, `4` FAULT. |
| `/sprayer/target_mode` | `std_msgs/msg/UInt8` | Console -> `sprayer_control` & `astro_vision` | **Reliable, Transient Local** | `0` weed, `1` crop. |
| `/sprayer/config/nozzle_zones` | `sprayer_msgs/msg/NozzleZoneArray` | Console -> `sprayer_control` | **Reliable, Transient Local** | Up to 24 nozzle image strips (`zone_start_x`, `zone_width`). |
| `/sprayer/config/solenoid_map` | `sprayer_msgs/msg/SolenoidMap` | Console -> `sprayer_control` | **Reliable, Transient Local** | Up to 24 nozzle -> solenoid channel (`1..24`) mappings. |
| `/sprayer/config/trigger_lines` | `sprayer_msgs/msg/TriggerLineArray` | Console -> `astro_vision` & `sprayer_control` | **Reliable, Transient Local** | Per-camera `y_ratio` (`0.10–0.95`) and `distance_to_nozzle_m`. |
| `/sprayer/test_nozzle` | `std_msgs/msg/UInt8` | Console -> `sprayer_control` | Reliable, Volatile (depth 10) | Pulse single solenoid channel `1..24` (`0` = stop). |
| `/sprayer/solenoid/state` | `std_msgs/msg/UInt32` | `sprayer_control` -> Console | Best Effort (depth 5) | Bitmask of currently open channels (`bit k` = channel `k+1`). |
| `/sprayer/record/enable` | `std_msgs/msg/Bool` | Console -> `sprayer_control` | Reliable, Volatile (depth 10) | `true` start / `false` stop CSV recording. |
| `/sprayer/record/data` | `sprayer_msgs/msg/SprayRecord` | `sprayer_control` -> Console | Reliable, Volatile (depth 10) | Emitted at `record_rate_hz` while recording. |
| `/sprayer/record/status` | `std_msgs/msg/String` | `sprayer_control` -> Console | **Reliable, Transient Local** | Current log folder path or `"idle"`. |
| `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | `sprayer_control` -> Console | Reliable, Volatile (depth 10) | 1 Hz system diagnostics. |

#### Table C — Vision Perception Topics (`astro_vision`)

| Topic | Message Type | QoS | Notes |
| --- | --- | --- | --- |
| `/astro/detections` | `astro_vision/msg/PlantDetectionArray` | Reliable, Volatile (depth 10) | All tracked plants + per-stage ms timings each step. |
| `/astro/actuation` | `astro_vision/msg/ActuationEvent` | Reliable, Volatile (depth 50) | Published once per target root crossing the trigger band. |
| `/astro/camera_view/compressed` | `sensor_msgs/msg/CompressedImage` | Best Effort (`SensorDataQoS`) | Annotated JPEG preview per camera for the web console. |
| `/astro/annotated_image` | `sensor_msgs/msg/Image` | Best Effort (`SensorDataQoS`) | Stacked BGR8 debug image (encoded only when subscribed). |
| `/astro/telemetry` | `std_msgs/msg/String` | Reliable, Volatile (depth 10) | 1 Hz JSON (`backend`, `device`, `batch2`, `step_rate_hz`, `cam0_fps`, `cam1_fps`, `inference_ms`, `total_ms`). |

---

### 4.2 Custom Message Definitions — Package `sprayer_msgs` (12 `.msg` files)

**Hardware Bridge (`sprayer_control` <-> CAN Bridge)**
```text
# sprayer_msgs/msg/ValveCommand.msg
std_msgs/Header header
uint32 seq              # +1 per message; jump detects dropped packets
uint32 open_mask        # bit k = solenoid channel k+1 open (channels 1..24; bits 24..31 = 0)

# sprayer_msgs/msg/BoomCommand.msg
uint8 STOP=0
uint8 RAISE=1
uint8 LOWER=2
std_msgs/Header header
uint8 command           # STOP, RAISE, or LOWER

# sprayer_msgs/msg/HardwareStatus.msg
uint8 BOOM_UNKNOWN=0
uint8 BOOM_RAISED=1
uint8 BOOM_LOWERED=2
uint8 BOOM_MOVING=3
uint8 BOOM_FAULT=4
std_msgs/Header header
bool board_alive        # bridge receives CAN heartbeat from valve board
bool estop_pressed      # emergency stop active
uint32 open_mask        # valves reported open (same bits as ValveCommand.open_mask)
uint8 boom_state        # BOOM_* above
uint16 fault_code       # 0 = OK; non-zero = board firmware fault
string fault_text       # operator screen text; empty when fault_code == 0
```

**Vision -> Spray Control**
```text
# sprayer_msgs/msg/SprayTarget.msg
builtin_interfaces/Time capture_stamp   # capture time (spray timing starts here)
uint8 camera_id                         # camera index (0, 1, ...)
int32 track_id
string class_name                       # e.g. "weed" or "crop"
float32 score                           # 0..1
float32 x_px                            # stem point x in camera image (selects nozzle)
float32 y_px                            # stem point y in camera image

# sprayer_msgs/msg/SprayTargetArray.msg
std_msgs/Header header                  # stamp = newest capture time in step
SprayTarget[] targets
```

**App <-> Spray Control & Vision Configuration / Logging**
```text
# sprayer_msgs/msg/NozzleZone.msg             # sprayer_msgs/msg/NozzleZoneArray.msg
uint8 nozzle_id        # 1..24                  NozzleZone[] zones   # up to 24 entries
uint8 zone_id          # crop-row group id
float32 zone_width     # width in image px
float32 zone_start_x   # start x in image px
uint8 camera_id        # 0, 1, ...

# sprayer_msgs/msg/SolenoidChannel.msg        # sprayer_msgs/msg/SolenoidMap.msg
uint8 nozzle_id        # 1..24                  SolenoidChannel[] channels   # up to 24 entries
uint8 channel          # 1..24
bool enabled

# sprayer_msgs/msg/TriggerLine.msg            # sprayer_msgs/msg/TriggerLineArray.msg
uint8 camera_id                                 std_msgs/Header header
float32 y_ratio               # 0.10..0.95      TriggerLine[] lines
float32 distance_to_nozzle_m  # ground m

# sprayer_msgs/msg/SprayRecord.msg
uint8 TARGET_WEED=0
uint8 TARGET_CROP=1
std_msgs/Header header
uint8 target_mode            # TARGET_WEED or TARGET_CROP
bool spraying_enabled        # true when valves may open
uint8 boom_state             # HardwareStatus.BOOM_*
uint32 solenoid_bitmask      # bit 0 = ch 1 ... bit 23 = ch 24
float32 speed_mps
uint16 detection_count
```

### 4.3 Custom Message Definitions — Package `astro_vision` (4 `.msg` files)

```text
# astro_vision/msg/StemRootPoint.msg
float32 x
float32 y
float32 confidence
bool valid

# astro_vision/msg/PlantDetection.msg
builtin_interfaces/Time capture_stamp
int32 camera_id
int32 track_id
int32 class_id
string class_name
float32 score
bool is_target
sensor_msgs/RegionOfInterest bbox
StemRootPoint root
float32 vx_px                           # track velocity (px / frame)
float32 vy_px
bool ground_valid                       # true when camN_homography is calibrated
float32 ground_x_mm
float32 ground_y_mm
uint8[] mask_contour                    # little-endian uint16 (x, y) pairs if publish_contours
bool spray_triggered
bool lockout_blocked

# astro_vision/msg/PlantDetectionArray.msg
std_msgs/Header header
uint64 frame_seq
PlantDetection[] detections
float32 capture_age_ms
float32 preprocess_ms
float32 inference_ms
float32 postprocess_ms
float32 total_pipeline_ms
int32 active_tracks
int32 unique_sprayed
int32 duplicates_blocked

# astro_vision/msg/ActuationEvent.msg
std_msgs/Header header
int32 camera_id
int32 track_id
string class_name
float32 score
float32 root_x_px
float32 root_y_px
bool ground_valid
float32 ground_x_mm
float32 ground_y_mm
float32 vx_px
float32 vy_px
```

---

### 4.4 Using Custom Messages in Teammate Nodes (Python & C++)

> [!IMPORTANT]
> Keep all ROS 2 nodes on the **same `ROS_DOMAIN_ID`** (tractor boot service uses `30`) and **same ROS 2 distro**. Either drop your package into `ros2_ws/src/` and run `./deploy.sh build`, or `source ~/ros2_ws/install/setup.bash` before building an external workspace.

**`package.xml`:**
```xml
<depend>sprayer_msgs</depend>
<!-- Optional if subscribing to /astro/detections or /astro/actuation: -->
<depend>astro_vision</depend>
```

**Python (`rclpy`):**
```python
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sprayer_msgs.msg import BoomCommand, HardwareStatus, ValveCommand

cmd_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
# Subscribe to /sprayer/hw/valve_cmd and /sprayer/hw/boom_cmd with cmd_qos; publish HardwareStatus >= 10 Hz
```

**C++ (`CMakeLists.txt` — Humble through Rolling compatible):**
```cmake
find_package(sprayer_msgs REQUIRED)
if(DEFINED sprayer_msgs_TARGETS)
  target_link_libraries(my_can_node PUBLIC ${sprayer_msgs_TARGETS} rclcpp::rclcpp)  # Iron -> Rolling
else()
  ament_target_dependencies(my_can_node PUBLIC rclcpp sprayer_msgs)                 # Humble / Foxy
endif()
```
```cpp
#include "sprayer_msgs/msg/valve_command.hpp"
#include "sprayer_msgs/msg/boom_command.hpp"
#include "sprayer_msgs/msg/hardware_status.hpp"
```

**Verify your CAN bridge in 3 commands:**
```bash
sudo ip link set can0 up type can bitrate 250000
# 1) Start your CAN bridge in another terminal, then run:
./deploy.sh bridge      # checks subscribers, Volatile QoS, >= 10 Hz status, board_alive, fault_code
# 2) Test each physical solenoid from the web console (Nozzle test ON) & verify E-stop:
./deploy.sh valves
```

---

## 5. Tractor Bringup & Boot Service

1. **Camera paths**: Put stable `/dev/v4l/by-path/...-video-index0` paths into `src/astro_bringup/config/intel/vision_node.yaml` (or `rua/vision_node.yaml` on Jetson) and verify with `./deploy.sh cameras`.
2. **Speed & valve latency**: Measure `valve_latency_s` and `speed_mps` (or `/sprayer/speed`) in `src/astro_bringup/config/<tractor>/spray_logic.yaml`, then set `profile_measured: true`.
3. **Rows & orange line**: In the tablet **Setup** tab, drag the white row borders and orange trigger line, enter ground distance from the orange line to the nozzles, and tap **Save** (`~/.config/astro_sprayer/<tractor>.json`).
4. **Auto-Hotspot + Boot Service (Tractor Only — Never Needed on Dev Laptop)**:
   ```bash
   # 1) Auto-boot 2.4 GHz Wi-Fi Hotspot -> farmer always opens http://10.42.0.1:8080
   ros2 run astro_bringup add_hotspot.sh --ssid ASTRO-SPRAYER --password sprayer123

   # 2) Auto-boot ROS 2 stack + teammate CAN node + can0 (250 kbps)
   #    Add --team-ws /path/to/team_ws if teammate built outside ros2_ws
   ros2 run astro_bringup add_service.sh --tractor intel --domain 30 --can can0 \
     --extra 'hardware:=external bridge_cmd:="ros2 run can_pkg can_node"'
   sudo systemctl start astro-field
   journalctl -u astro-field -f
   ```
   *(Preview safely with `--dry-run`; remove anytime with `--remove`.)*

---

## 6. Troubleshooting

| Symptom / Message | Fix |
| --- | --- |
| `The message type 'sprayer_msgs/...' is invalid` | Run `source /opt/ros/<distro>/setup.bash && source ~/ros2_ws/install/setup.bash` in that terminal |
| `Blocked: valve board not answering` | Check `ip link show can0`, `candump can0`, `ROS_DOMAIN_ID`, and run `./deploy.sh bridge` |
| `Blocked: boom is not lowered` | Hold **Lower** in the UI, or set `require_boom_lowered: false` for bench testing |
| `Blocked: vision program not running` | Check **System -> Camera view** for a disconnected camera, or check `source`/`source2` in `vision_node.yaml` |
| `Blocked: no speed signal` | Check `/sprayer/speed` publisher, or set `speed_source: "fixed"` |
| OpenVINO has no `GPU` / `NPU` | Run `./deploy.sh setup`, log out & back in for `render` group (or `sg render`), or use `DEVICE=CPU ./deploy.sh video` |
