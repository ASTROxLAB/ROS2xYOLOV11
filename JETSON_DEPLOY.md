# ASTROx — Jetson Deployment Guide (ROS 2)

Run the ASTROx weed/crop perception node on an NVIDIA Jetson (Xavier / Orin) in ROS 2.

> ⚠️ **Golden rule:** TensorRT `.engine` files are tied to the exact GPU and TensorRT version. **Always build `.engine` files on the target Jetson** from the portable `.onnx`.

---

## 1 · One-Time Setup & Build on Jetson

```bash
./scripts/setup_jetson.sh      # camera permissions, GStreamer/v4l2, colcon
PRECISION=fp16 ./export/export_engine.sh weights/ASTROx_b2.onnx weights/ASTROx_b2.fp16.engine   # dual-camera
PRECISION=fp16 ./export/export_engine.sh weights/ASTROx.onnx    weights/ASTROx.fp16.engine      # single-camera
./scripts/build_ros2.sh        # colcon build
```

## 2 · Run

```bash
# Dual camera (production)
./scripts/run_perception.sh --model "$PWD/weights/ASTROx_b2.fp16.engine"

# Single camera or video file
./scripts/run_perception.sh --mode single --model "$PWD/weights/ASTROx.fp16.engine"
./scripts/run_perception.sh --mode single --source /path/to/field.mp4 --model "$PWD/weights/ASTROx.fp16.engine"

# Optional browser view of /astro/annotated_image
python3 scripts/view_web.py
```

**Published topics:** `/astro/detections`, `/astro/actuation`, `/astro/telemetry`, `/astro/annotated_image`.

## 3 · Ground Calibration (Pixels → Millimetres)

```bash
python3 scripts/calibrate_ground.py --source 0 --camera 0 --cols 9 --rows 6 --square-mm 40
```
Paste the printed `camN_homography` line into `ros2_ws/src/astro_perception/config/perception.yaml`.

## 4 · Re-Exporting ONNX (on Desktop)

```bash
python export/export_onnx.py --weights <checkpoint.pt> --imgsz 640           --output weights   # batch 1
python export/export_onnx.py --weights <checkpoint.pt> --imgsz 640 --batch 2 --output weights   # batch 2
python export/export_onnx.py --weights <checkpoint.pt> --imgsz 640 --fp16-onnx --output weights
```
