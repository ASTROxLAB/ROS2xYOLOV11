# ASTROxPERCEPTION_ROS2

Real-time dual-camera perception, precision valve timing, offline Khmer/English tablet console, and custom ROS 2 interfaces for the **e2WT smart sprayer**.

- **Target Hardware**: **Jetson Orin Nano (4GB / 8GB)**, **Jetson Orin NX (8GB / 16GB)**, **NVIDIA Desktop / Laptop GPU**, **Mini-PC with Intel iGPU**, **Mini-PC with Intel Arc GPU**, and **AMD iGPU / UDOO**.
- **ROS 2 Support**: **Humble, Iron, Jazzy, Kilted, Lyrical, and Rolling** (Ubuntu 22.04 / 24.04+ & JetPack 5 / 6).

| Board | Inference Backend | Model & Device | Quick Run (`cd ros2_ws`) |
| --- | --- | --- | --- |
| **Jetson Orin / NVIDIA GPU PC** | **TensorRT** (`CUDA` FP16 + GPU prep) | `weights/ASTROx_b2.fp16.engine` *(auto-built once)* | `./deploy.sh setup && ./deploy.sh video` *(or `DEVICE=CUDA`, `bench`)* |
| **Mini-PC with Intel iGPU** *(UHD / Iris Xe / Core Ultra)* | **OpenVINO** (`GPU` / `NPU` / `CPU`) | `weights/ASTROx_b2.fp16.xml` | `./deploy.sh setup && DEVICE=GPU ./deploy.sh video` *(or `NPU`)* |
| **Mini-PC with Intel Arc GPU** *(Core Ultra Arc / discrete Arc)* | **OpenVINO** (`GPU` auto-picks discrete Arc over iGPU) | `weights/ASTROx_b2.fp16.xml` | `./deploy.sh setup && ./deploy.sh video` *(or `DEVICE=GPU.0` / `GPU.1`)* |
| **Mini-PC with AMD Radeon iGPU / UDOO** | **OpenVINO** (`CPU`) or **OpenCV_ONNX** | `weights/ASTROx_b2.fp16.xml` | `./deploy.sh setup && DEVICE=CPU ./deploy.sh video` |

---

## Packages & Custom ROS 2 Messages

All ROS 2 code lives inside self-contained **[ros2_ws/](ros2_ws/README.md)**:

| Package | Role | Custom Messages |
| --- | --- | --- |
| `sprayer_msgs` | Interface package (`rosidl_generate_interfaces`, v0.3) | **12 custom `.msg` types**: `ValveCommand`, `BoomCommand`, `HardwareStatus`, `SprayTarget`, `SprayTargetArray`, `NozzleZone`, `NozzleZoneArray`, `SolenoidChannel`, `SolenoidMap`, `TriggerLine`, `TriggerLineArray`, `SprayRecord` |
| `astro_vision` | Camera capture, YOLO inference, ByteTrack, stem-root trigger | **4 custom `.msg` types**: `StemRootPoint`, `PlantDetection`, `PlantDetectionArray`, `ActuationEvent` |
| `astro_commons` | Shared C++ inference engines (`OpenVINO`, `TensorRT`, `OpenCV_ONNX`) | — |
| `astro_sprayer` | Valve scheduling, safety interlocks, fake bench hardware | — |
| `astro_console` | Offline Khmer/English web UI (`:8080`), 1 Hz telemetry CSV, `hw_benchmark` | — |
| `astro_bringup` | Hardware profiles (`intel/`, `rua/`), launch files, hotspot & systemd service | — |

> [!IMPORTANT]
> `./deploy.sh` sources `ros2_ws/install/setup.bash` automatically. In **any separate terminal** running `ros2 topic echo`, `ros2 interface show`, or building external CAN/tool nodes against these custom messages, source it first:
> ```bash
> source /opt/ros/<distro>/setup.bash && source ros2_ws/install/setup.bash
> ```
> Full field definitions, QoS rules, and C++/Python snippets live in **[ros2_ws/README.md](ros2_ws/README.md#4-custom-ros-2-messages--topic-interface-v03)**.

---

## How to Copy & Send to Your Team

| Option | Command on Your Laptop | What Teammates Receive & Run |
| --- | --- | --- |
| **A. Standalone ROS 2 bundle** *(recommended)* | `ARCHIVE=1 ./scripts/system/pack_team_ws.sh` | Sends `../ros2_ws_team.tar.gz` (includes OpenVINO IR, `.onnx` for Jetson TensorRT, field videos, and full custom `.msg` packages). Teammate extracts and runs `./deploy.sh setup` inside `ros2_ws_team/` ([ros2_ws/README.md](ros2_ws/README.md)). |
| **B. Full repo copy** (`rsync` / USB) | `rsync -a --exclude '*.engine' --exclude '*.stamp' --exclude ros2_ws/build --exclude ros2_ws/install --exclude ros2_ws/log ./ <dest>` | Full repo including `export/` and `scripts/` (`./deploy.sh` also auto-cleans foreign build artifacts if copied as-is). |
| **C. One-file benchmark** *(no ROS 2 needed)* | `./scripts/system/pack_onefile.sh` | Sends `../bench_device.pyz` (`python3 bench_device.pyz --device all --seconds 60`). |

---

## Quick Start (ROS 2 Workspace)

```bash
cd ros2_ws
./deploy.sh setup     # one-time: apt deps, render/video/dialout groups, OpenVINO (PC), build (+ TRT engine)
./deploy.sh check     # automated unit + launch integration tests
./deploy.sh desk      # web console + spray control with simulated weeds & valves
./deploy.sh bench     # 5-min vision-only FPS, Watts & °C benchmark -> ~/sprayer_logs/bench/
./deploy.sh video     # full stack on dual field videos -> http://localhost:8080
./deploy.sh cameras   # full stack on live dual cameras
```

- **Jetson & NVIDIA GPU PC** ([JETSON_DEPLOY.md](JETSON_DEPLOY.md)): auto-builds `.fp16.engine` and uses CUDA preprocessing (`DEVICE=CUDA` or default; `DEVICE=CPU` for OpenVINO CPU). On Jetson, also lock clocks (`sudo nvpmodel -m <ID> && sudo jetson_clocks`).
- **Intel Mini-PC (iGPU / Arc / NPU)**: log out & back in once after `./deploy.sh setup` for `render` group; test processors individually with `DEVICE=GPU.0`, `DEVICE=GPU.1`, `DEVICE=NPU`, `DEVICE=CPU`.
- **Web Console & CSV Download**: open **`http://<device-ip>:8080`**, hold the green button 1 s to spray, and download 1 Hz telemetry from **System -> Performance & hardware -> Download CSV**.

---

## Benchmark Without ROS 2 (One File)

`bench_device.pyz` packs the benchmark code, ASTROx models, and field videos into one file (Python 3 only; installs missing Python deps into `~/.cache/astro_bench/venv` and saves to `~/sprayer_logs/bench/bench_summary.csv`):

| Device | Engine | Note |
| --- | --- | --- |
| CPU (any) | OpenVINO | |
| Intel iGPU / Intel Arc GPU / NPU | OpenVINO | `GPU` auto-picks discrete Arc if paired with iGPU (`--device GPU.0` / `GPU.1` selects one); needs `intel-opencl-icd` + `libze-intel-gpu1` + `render` group |
| Jetson Orin Nano / Orin NX / NVIDIA PC | TensorRT | builds & caches `.engine` from `.onnx` on first run (works offline on Jetson via `libcudart.so`); or use `./deploy.sh bench` ([JETSON_DEPLOY.md](JETSON_DEPLOY.md)) |
| AMD NPU (Ryzen AI) / AMD Radeon | — | skipped with reason (needs Ryzen AI Software / no OpenVINO or CUDA support) |

```bash
./scripts/system/pack_onefile.sh                      # -> ../bench_device.pyz (~202 MB)
python3 bench_device.pyz                              # Jetson -> TensorRT; Intel -> OpenVINO GPU; else CPU
python3 bench_device.pyz --device all --seconds 60    # test CPU / iGPU / Arc / NPU -> comparison table
python3 bench_device.pyz --device GPU.1               # explicit Intel GPU index (e.g. discrete Arc)
python3 bench_device.pyz --single                     # 1 camera (batch-1 model)
python3 bench_device.pyz --run "python3 my_app.py"    # benchmark any external app
```

---

## Vision-Only, Calibration & Model Export

```bash
# Vision node standalone & lightweight MJPEG preview (:8080)
./scripts/vision/start_vision.sh --mode dual --model "$PWD/ros2_ws/weights/ASTROx_b2.fp16.xml" --ov-device GPU
python3 scripts/vision/browser_view.py

# Camera pairing & ground homography (pixels -> mm)
python3 scripts/calib/find_cameras.py
python3 scripts/calib/calib_ground.py --source 0 --camera 0 --cols 9 --rows 6 --square-mm 40

# Export .pt -> .onnx -> OpenVINO IR / TensorRT engine
python export/convert_onnx.py --weights MODEL.pt --imgsz 640 --batch 2 --name ASTROx_b2 --output weights
./export/build_ov_xml.sh weights/ASTROx_b2.onnx ros2_ws/weights/ASTROx_b2.fp16.xml
PRECISION=fp16 ./export/build_engine.sh weights/ASTROx_b2.onnx ros2_ws/weights/ASTROx_b2.fp16.engine
```
