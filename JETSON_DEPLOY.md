# Jetson Orin Nano & Orin NX Deployment Guide (JetPack 5 / 6)

Back to [README.md](README.md) · Team workspace guide: [ros2_ws/README.md](ros2_ws/README.md)

Runs on **NVIDIA Jetson Orin Nano (4GB / 8GB)** and **Jetson Orin NX (8GB / 16GB)** (and Xavier / Orin series) on JetPack 5 / 6 (**ROS 2 Humble** or newer) with TensorRT FP16 batch-2 inference and CUDA preprocessing.

> [!IMPORTANT]
> TensorRT `.engine` files are locked to the exact Jetson module and TensorRT version that built them. `./deploy.sh setup` and `./deploy.sh video` / `bench` / `cameras` automatically build and stamp `weights/ASTROx_b2.fp16.engine` on the target Jetson from `.onnx` (using 1 GB workspace on 4 GB Orin Nano and 2 GB on 8/16 GB boards).

---

## 1. Copy the Workspace to the Jetson

Either send the standalone **`ros2_ws_team.tar.gz`** (`ARCHIVE=1 ./scripts/system/pack_team_ws.sh`, which includes `.onnx`, `.xml`, and field videos) or copy the full repo folder:

```bash
# Option A: Standalone ros2_ws_team (recommended for teammates)
scp ../ros2_ws_team.tar.gz <user>@<jetson-ip>:~/
# On Jetson: tar -xzf ros2_ws_team.tar.gz && mv ros2_ws_team ros2_ws

# Option B: Full repository folder (run inside the repo folder on your laptop)
rsync -a --mkpath --info=progress2 --exclude '*.engine' --exclude '*.stamp' \
    --exclude ros2_ws/build --exclude ros2_ws/install --exclude ros2_ws/log \
    ./ <user>@<jetson-ip>:~/YOLOxLAB/ASTROxPERCEPTION_ROS2/
```

Laptop and Jetson on one Ethernet cable with the laptop's connection set to *Shared to other computers*: the Jetson is the `10.42.0.x` address that `ip neigh` lists for the Ethernet adapter.

---

## 2. One-Time Setup & Power Mode on Jetson

```bash
cd ~/ros2_ws   # or ~/YOLOxLAB/ASTROxPERCEPTION_ROS2/ros2_ws
./deploy.sh setup                                   # groups, GStreamer, colcon, build + ASTROx_b2.fp16.engine
sudo nvpmodel -q                                  # check mode IDs (Orin Nano: MAXN_SUPER/25W/15W; Orin NX: MAXN/25W/15W)
sudo nvpmodel -m <ID> && sudo jetson_clocks       # select max/target power mode & lock clocks
```

*(Optional manual build from repo root: `./scripts/system/setup_jetson.sh`, `PRECISION=fp16 ./export/build_engine.sh weights/ASTROx_b2.onnx ros2_ws/weights/ASTROx_b2.fp16.engine`, and `./scripts/system/build_ros_ws.sh`.)*

---

## 3. Test Without Cameras (Field Videos)

The two field videos stand in for the cameras. On a Jetson, `deploy.sh` picks the `rua` profile and builds `weights/ASTROx_b2.fp16.engine` automatically if missing or copied from another board:

```bash
cd ~/ros2_ws   # or ~/YOLOxLAB/ASTROxPERCEPTION_ROS2/ros2_ws
./deploy.sh bench --seconds 120   # vision only, as fast as it can: FPS, W, °C
./deploy.sh video                 # whole system, fake valves: http://<jetson-ip>:8080
```

| Run | What to check |
| --- | --- |
| `bench` | The result block: FPS per camera, INA3221 Watts, °C, `nvpmodel` mode (also in `~/sprayer_logs/bench/bench_summary.csv`) |
| `video` | Both camera pictures with boxes in the web app; **System -> Performance & hardware** shows TensorRT, FPS (videos play at their recorded 20 FPS), W and °C |

---

## 4. Run Full Sprayer Stack With Cameras

Set the camera paths (`source`, `source2`) in `ros2_ws/src/astro_bringup/config/rua/vision_node.yaml`, then:

```bash
cd ~/ros2_ws   # or ~/YOLOxLAB/ASTROxPERCEPTION_ROS2/ros2_ws
./deploy.sh cameras    # opens web console on http://<jetson-ip>:8080
```

Open **System -> Performance & hardware -> Download CSV** in the browser to download 1 Hz **dual-camera FPS, TensorRT latency, INA3221 power (W), and CPU/GPU °C**.

---

## 5. Run Vision Node Standalone

```bash
cd ~/YOLOxLAB/ASTROxPERCEPTION_ROS2
# (If batch-1 ASTROx.fp16.engine was not built yet by `./deploy.sh webcam`: PRECISION=fp16 ./export/build_engine.sh weights/ASTROx.onnx ros2_ws/weights/ASTROx.fp16.engine)
./scripts/vision/start_vision.sh --model "$PWD/ros2_ws/weights/ASTROx_b2.fp16.engine"                           # dual camera
./scripts/vision/start_vision.sh --mode single --model "$PWD/ros2_ws/weights/ASTROx.fp16.engine"                # single camera
./scripts/vision/start_vision.sh --record "$PWD/runs/day1" --model "$PWD/ros2_ws/weights/ASTROx_b2.fp16.engine" # record + timing CSV
python3 scripts/vision/browser_view.py                                                                          # browser stream (:8080)
```

---

## 6. Camera Pairing & Ground Calibration

```bash
python3 scripts/calib/find_cameras.py
python3 scripts/calib/calib_ground.py --source 0 --camera 0 --cols 9 --rows 6 --square-mm 40
```
Paste the printed `camN_homography` array into `vision_node.yaml`.
