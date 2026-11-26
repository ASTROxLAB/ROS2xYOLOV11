# e2WT Smart Sprayer — ROS 2 Workspace (`ros2_ws`)

Self-contained ROS 2 stack for the tractor smart sprayer: dual-camera weed/crop detection, precision valve scheduling, safety interlocks, and offline Khmer/English tablet web console.

- **ROS 2 Compatibility**: Works unmodified on **Humble, Iron, Jazzy, Kilted, Lyrical, and Rolling**.
- **Lab & Field Hardware**: **Intel NUC**, **UDOO**, and **NVIDIA Jetson Orin NX**.

| Board at Lab | Backend & Device | Run Command (`ros2_ws/`) |
| --- | --- | --- |
| **Intel NUC** | **OpenVINO** (`GPU`, `NPU`, or `CPU`) | `DEVICE=GPU ./test.sh video` *(or `cameras`)* |
| **UDOO** *(x86 / Vision / Bolt)* | **OpenVINO** (`CPU`, or `GPU` on Intel iGPU) / **OpenCV_ONNX** | `DEVICE=CPU ./test.sh video` *(Intel iGPU: `DEVICE=GPU`)* |
| **Jetson Orin NX** | **TensorRT** (`CUDA` FP16 `.engine`) | `TRACTOR=rua ./test.sh video` *(or `cameras`)* |

---

## 1. One-Time Setup (Ubuntu 22.04 / 24.04+)

```bash
sudo apt update && sudo apt install -y build-essential cmake python3-colcon-common-extensions \
  libopencv-dev gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  v4l-utils can-utils intel-opencl-icd
sudo usermod -aG render,video,dialout "$USER"                           # log out & back in once
sudo chmod a+r /sys/class/powercap/intel-rapl*/energy_uj 2>/dev/null || true   # Intel Watts sensor
pip3 install --user openvino                                            # Intel Mini-PC only

./test.sh build
./test.sh check     # runs 29 automated unit + integration tests (~30 s)
```

> [!TIP]
> If OpenVINO lives inside a virtualenv/conda env and CMake does not find it automatically:
> `colcon build --symlink-install --cmake-args -DOpenVINO_DIR=$(python3 -c "import openvino,pathlib; print(pathlib.Path(openvino.__file__).parent/'cmake')")`

---

## 2. One-Command Tests (`./test.sh`)

Run from this `ros2_ws/` folder (`test.sh` sources `/opt/ros/<distro>/setup.bash` automatically):

| Command | What it runs | Hardware needed |
| --- | --- | --- |
| `./test.sh build` | Compile all packages (`--symlink-install`) | None |
| `./test.sh check` | Automated C++ & Python integration tests | None |
| `./test.sh desk` | Web console + spray control with fake weeds & fake valves | None |
| `./test.sh video` | Full system on the dual field videos in `videos/` | None |
| `./test.sh webcam` | Full system on 1 USB camera (`CAM=0` default) | 1 camera |
| `./test.sh cameras` | Full system on the 2 tractor cameras | 2 cameras |
| `./test.sh bridge` | **3-second check of your CAN bridge** (topics, QoS, Hz, status) | CAN bridge running |
| `./test.sh valves` | Web console + spray control with your **real CAN bridge & valves** | CAN adapter + board |

- Open **`http://localhost:8080`** (tablet on tractor Wi-Fi: **`http://<mini-pc-ip>:8080`**). Hold the green button for 1 s to start; `Ctrl+C` stops.
- Overrides go before the command: `DEVICE=NPU ./test.sh video`, `DEVICE=CPU ./test.sh video`, `TRACTOR=rua ./test.sh desk`, `CAM=2 ./test.sh webcam`.

---

## 3. Teammate Integration Guide (CAN Bridge & External Nodes)

> [!IMPORTANT]
> Keep all ROS 2 nodes on the **same `ROS_DOMAIN_ID`** (tractor service uses `30`) and the **same ROS 2 distro** when communicating over DDS. Drop your `can_bridge` package directly into `ros2_ws/src/` (or `source ros2_ws/install/setup.bash`) to build against `sprayer_msgs`.

### CAN Bridge Contract (Only 3 Topics)

| Topic | Type | Direction | Required QoS & Rules |
| --- | --- | --- | --- |
| `/sprayer/hw/valve_cmd` | `sprayer_msgs/ValveCommand` | `sprayer_control` -> Bridge | **Reliable, Volatile** (depth 10). Sent at 50 Hz + on change (`open_mask` bit `k` = channel `k+1`). **Close all CAN valves if silent > 100 ms.** |
| `/sprayer/hw/boom_cmd` | `sprayer_msgs/BoomCommand` | `sprayer_control` -> Bridge | **Reliable, Volatile** (depth 10). `command`: `0` STOP, `1` RAISE, `2` LOWER. |
| `/sprayer/hw/status` | `sprayer_msgs/HardwareStatus` | Bridge -> `sprayer_control` | **>= 10 Hz** (Reliable or Best Effort). Fill `board_alive`, `estop_pressed`, `open_mask`, `boom_state` (`1` raised, `2` lowered, `3` moving, `4` fault), `fault_code`. |

**Verify your CAN bridge in 3 steps:**
```bash
sudo ip link set can0 up type can bitrate 250000
# 1) Start your CAN bridge in another terminal, then run:
./test.sh bridge      # checks subscribers, QoS, >=10 Hz status, board_alive, fault_code
# 2) Test each physical solenoid from the web app (Nozzle test ON) & verify E-stop:
./test.sh valves
```

### App & Vision Topics (Reference)

| Topic | Type | QoS | Notes |
| --- | --- | --- | --- |
| `/sprayer/targets` | `sprayer_msgs/SprayTargetArray` | Reliable, Volatile | Vision -> Spray control (also vision heartbeat) |
| `/sprayer/enable` / `enable_state` | `std_msgs/Bool` | Reliable (`enable_state` Transient Local) | Spraying ON / OFF |
| `/sprayer/target_mode` | `std_msgs/UInt8` | **Reliable, Transient Local** | `0` weed, `1` crop |
| `/sprayer/config/nozzle_zones` | `sprayer_msgs/NozzleZoneArray` | **Reliable, Transient Local** | Crop-row strips (`x`, `width`) |
| `/sprayer/config/solenoid_map` | `sprayer_msgs/SolenoidMap` | **Reliable, Transient Local** | Nozzle -> solenoid channel (`1..24`) |
| `/sprayer/config/trigger_lines` | `sprayer_msgs/TriggerLineArray` | **Reliable, Transient Local** | Orange line `y_ratio` & `distance_to_nozzle_m` |

---

## 4. Automatic FPS, Power & Temperature CSV Download

Whenever the app runs, `astro_console` automatically logs **1 Hz dual-camera FPS, Cam 1 & Cam 2 FPS, inference/step latency (ms), power usage (Watts), and CPU/GPU temperature (°C)** to `~/sprayer_logs/telemetry/`.

- Open **`http://<ip>:8080` -> System -> Performance & hardware**.
- Tap **Download CSV** to save the session `.csv` onto your phone, tablet, or laptop (tap **New log** before a new test to start a clean file).

---

## 5. Tractor Bringup & Boot Service

1. **Camera paths**: Put stable `/dev/v4l/by-path/...-video-index0` paths into `src/astro_bringup/config/intel/vision_node.yaml` (`source` = left, `source2` = right) and verify with `./test.sh cameras`.
2. **Speed & valve latency**: Measure `valve_latency_s` and `speed_mps` (or `/sprayer/speed`) in `src/astro_bringup/config/intel/spray_logic.yaml`, then set `profile_measured: true`.
3. **Rows & orange line**: In the tablet **Setup** tab, drag the white row borders and orange trigger line, enter the ground distance from the orange line to the nozzles, and tap **Save** (stored in `~/.config/astro_sprayer/<tractor>.json`).
4. **Auto-Hotspot + Boot Service (Tractor Only — Never Needed on Dev Laptop)**:
   - **Testing on your laptop**: Do **not** run `add_hotspot.sh` — connect your phone and laptop to the same home/lab Wi-Fi and open the `http://<laptop-ip>:8080` address printed by `./test.sh`. Preview either script safely with `--dry-run`.
   - **On the tractor Mini-PC / Jetson** (one-time setup so turning the tractor key ON starts Wi-Fi + CAN + teammate node + UI automatically):
   ```bash
   # 1) Auto-boot 2.4 GHz Wi-Fi Hotspot -> farmer always opens http://10.42.0.1:8080
   ros2 run astro_bringup add_hotspot.sh --ssid ASTRO-SPRAYER --password sprayer123

   # 2) Auto-boot ROS 2 stack + teammate CAN node + can0 (250 kbps)
   #    Pass bridge_launch:=/path/to/can.launch.py OR bridge_cmd:="ros2 run can_pkg can_node"
   #    (add --team-ws /path/to/team_ws if teammate built outside ros2_ws)
   ros2 run astro_bringup add_service.sh --tractor intel --domain 30 --can can0 \
     --extra 'hardware:=external bridge_cmd:="ros2 run can_pkg can_node"'
   sudo systemctl start astro-field
   journalctl -u astro-field -f
   ```
   *(Restore normal Wi-Fi or remove the boot service anytime with `--remove`.)*

---

## Troubleshooting

| Screen message | Fix |
| --- | --- |
| `Blocked: valve board not answering` | Check `ip link show can0`, `candump can0`, and run `./test.sh bridge` |
| `Blocked: boom is not lowered` | Hold **Lower**, or set `require_boom_lowered: false` for bench testing |
| `Blocked: vision program not running` | Check camera paths in `vision_node.yaml` and terminal logs |
| `Blocked: no speed signal` | Check `/sprayer/speed` publisher, or set `speed_source: "fixed"` |
| OpenVINO has no `GPU` / `NPU` | Ensure `groups` includes `render` & `video`, or run `DEVICE=CPU ./test.sh video` |
