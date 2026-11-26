# Jetson Orin NX Deployment Guide (JetPack 5 / 6)

Back to [README.md](README.md) · Team workspace guide: [ros2_ws/README.md](ros2_ws/README.md)

Runs on **NVIDIA Jetson Orin NX** (and Xavier / Orin series) on JetPack 5 / 6 (**ROS 2 Humble** or newer) with TensorRT FP16 batch-2 inference and CUDA preprocessing.

> [!IMPORTANT]
> TensorRT `.engine` files are locked to the exact GPU architecture and TensorRT version that built them. Always build `.engine` files **on the target Jetson** from the portable `.onnx`.

---

## 1. Build Engines & Workspace on Jetson (Once)

```bash
cd ~/YOLOxLAB/ASTROxPERCEPTION_ROS2
./scripts/system/setup_jetson.sh                                                              # video group, GStreamer, v4l-utils, colcon
PRECISION=fp16 ./export/build_engine.sh weights/ASTROx.onnx    weights/ASTROx.fp16.engine     # batch-1 (single cam)
PRECISION=fp16 ./export/build_engine.sh weights/ASTROx_b2.onnx weights/ASTROx_b2.fp16.engine  # batch-2 (dual cam)
./scripts/system/build_ros_ws.sh                                                              # colcon build
sudo nvpmodel -m 0 && sudo jetson_clocks                                                      # lock max clocks
```

*(Optional on desktop: export new `.pt` checkpoints with `python export/convert_onnx.py --weights MODEL.pt --imgsz 640 --batch 2 --name ASTROx_b2 --output weights`; refresh exporter modules with `./export/sync_exports.sh`.)*

---

## 2. Run Full Sprayer Stack (Console + Auto Power/Temp CSV)

Put your `.engine` path in `ros2_ws/src/astro_bringup/config/rua/vision_node.yaml`, then:

```bash
cd ~/YOLOxLAB/ASTROxPERCEPTION_ROS2/ros2_ws
TRACTOR=rua ./test.sh cameras     # opens web console on http://<jetson-ip>:8080
```

Open **System -> Performance & hardware -> Download CSV** in the browser to download 1 Hz **dual-camera FPS, TensorRT latency, INA3221 power (W), and CPU/GPU °C**.

---

## 3. Run Vision Node Standalone

```bash
cd ~/YOLOxLAB/ASTROxPERCEPTION_ROS2
./scripts/vision/start_vision.sh --model "$PWD/weights/ASTROx_b2.fp16.engine"                           # dual camera
./scripts/vision/start_vision.sh --mode single --model "$PWD/weights/ASTROx.fp16.engine"                # single camera
./scripts/vision/start_vision.sh --record "$PWD/runs/day1" --model "$PWD/weights/ASTROx_b2.fp16.engine" # record + timing CSV
python3 scripts/vision/browser_view.py                                                                  # browser stream (:8080)
```

---

## 4. Camera Pairing & Ground Calibration

```bash
python3 scripts/calib/find_cameras.py
python3 scripts/calib/calib_ground.py --source 0 --camera 0 --cols 9 --rows 6 --square-mm 40
```
Paste the printed `camN_homography` array into `vision_node.yaml`.
