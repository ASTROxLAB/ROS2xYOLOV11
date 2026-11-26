# ASTROxPERCEPTION_ROS2

Real-time dual-camera perception, precision valve timing, and offline Khmer/English tablet console for the **e2WT smart sprayer**.

- **Target Lab & Tractor Hardware**: **Intel NUC**, **UDOO**, and **NVIDIA Jetson Orin NX**.
- **ROS 2 Support**: Builds out of the box on **Humble, Iron, Jazzy, Kilted, Lyrical, and Rolling** (Ubuntu 22.04 / 24.04+ & JetPack 5 / 6).

| Lab / Field Board | Inference Backend | Model & Device | Quick Run (`cd ros2_ws`) |
| --- | --- | --- | --- |
| **Intel NUC** | **OpenVINO** (`GPU` / `NPU` / `CPU`) | `weights/ASTROx_b2.fp16.xml` | `DEVICE=GPU ./test.sh cameras` *(or `NPU`)* |
| **UDOO** *(x86 / Vision / Bolt)* | **OpenVINO** (`CPU` / Intel `GPU`) or **OpenCV_ONNX** | `weights/ASTROx_b2.fp16.xml` | `DEVICE=CPU ./test.sh cameras` *(Intel iGPU: `DEVICE=GPU`)* |
| **Jetson Orin NX** | **TensorRT** (`CUDA` FP16 + GPU prep) | `ASTROx_b2.fp16.engine` ([JETSON_DEPLOY.md](JETSON_DEPLOY.md)) | `TRACTOR=rua ./test.sh cameras` |

---

## Repository Layout

| Path | Purpose |
| --- | --- |
| `ros2_ws/` | Self-contained ROS 2 workspace (`astro_vision`, `astro_commons`, `sprayer_msgs`, `astro_sprayer`, `astro_console`, `astro_bringup`) |
| `export/` | Model conversion (`convert_onnx.py`, `build_engine.sh`, `build_ov_xml.sh`, `sync_exports.sh`, `bench_batch2.py`, `configs/`, `models/`) |
| `scripts/` | Dev helpers: `system/` (`build_ros_ws.sh`, `setup_jetson.sh`, `pack_team_ws.sh`), `vision/` (`start_vision.sh`, `browser_view.py`), `calib/` (`find_cameras.py`, `calib_ground.py`) |
| `weights/` | Portable `.onnx` models and sidecar `.json` metadata (`ros2_ws/weights/` holds ready-to-run OpenVINO FP16 IR models) |

---

## Quick Start

```bash
cd ros2_ws
./test.sh build       # compile all 6 packages
./test.sh check       # run all unit + launch integration tests
./test.sh desk        # web console + spray control with simulated weeds & valves
./test.sh video       # full stack on dual field videos in ros2_ws/videos/
./test.sh cameras     # full stack on live dual cameras
```

Open **`http://localhost:8080`** (or **`http://<device-ip>:8080`** on a tablet over Wi-Fi) and hold the green button for 1 s to start spraying.
Full operator, CAN bridge, and tractor setup instructions live in **[ros2_ws/README.md](ros2_ws/README.md)**.

---

## Automatic Telemetry & CSV Download

Whenever the web console runs, it automatically logs **1 Hz dual-camera FPS, per-camera FPS, inference/step latency (ms), power usage (Watts), and CPU/GPU temperature (°C)** to `~/sprayer_logs/telemetry/`.
Open **`http://<device-ip>:8080` -> System -> Download CSV** to save the `.csv` directly onto your laptop, tablet, or phone.

---

## Vision-Only & Calibration

```bash
# Run only the perception node (e.g. to benchmark or record raw field video)
./scripts/vision/start_vision.sh --mode dual --model "$PWD/ros2_ws/weights/ASTROx_b2.fp16.xml" --ov-device GPU
./scripts/vision/start_vision.sh --record "$PWD/runs/day1" --model "$PWD/weights/ASTROx_b2.fp16.engine"
python3 scripts/vision/browser_view.py     # lightweight MJPEG preview on :8080

# Camera pairing & ground homography (pixels -> mm)
python3 scripts/calib/find_cameras.py
python3 scripts/calib/calib_ground.py --source 0 --camera 0 --cols 9 --rows 6 --square-mm 40
```

---

## Models & Team Handoff

```bash
# 1. Export checkpoint -> ONNX (desktop)
python export/convert_onnx.py --weights MODEL.pt --imgsz 640 --batch 2 --name ASTROx_b2 --output weights

# 2. Convert ONNX -> Intel OpenVINO FP16 IR (.xml + .bin)
./export/build_ov_xml.sh weights/ASTROx_b2.onnx ros2_ws/weights/ASTROx_b2.fp16.xml

# 3. Build TensorRT FP16 engine on target Jetson (see JETSON_DEPLOY.md)
PRECISION=fp16 ./export/build_engine.sh weights/ASTROx_b2.onnx weights/ASTROx_b2.fp16.engine

# 4. Export clean standalone ros2_ws bundle for teammates
ARCHIVE=1 ./scripts/system/pack_team_ws.sh
```
