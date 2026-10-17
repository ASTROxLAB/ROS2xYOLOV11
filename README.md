# ASTROxPERCEPTION_ROS2 — Real-Time Crop / Weed Perception for ROS 2 (single or dual camera)

ROS 2 component that runs the **YOLO11-Seg-Root** model (crop / weed instance segmentation + stem-root point)
on NVIDIA Jetson (AGX Xavier, Orin Nano, Orin NX) or a desktop GPU, tracks every plant per camera and publishes
**generic plant messages** plus **actuation events** for any end-effector (weed or crop spraying, mechanical or
laser tools). It uses the same C++ core (`../NVIDIAxLAB/ASTROxCORE`) that is validated against the Python
evaluation (`ASTROxVAL.py` ↔ `astro_val_node`: identical root-point metrics).

> Performance figures are **measured per device** with `NVIDIAxLAB/ASTROxDEPLOYMENT/scripts/jetson_benchmark.sh`
> and reported with `ASTROxPYTHON/ASTROxJETSON_REPORT.py`; this README makes no speed or chemical-saving claims.

## Pipeline

```
 camera thread(s)   newest frame + capture timestamp per camera (Jetson: NVJPG hardware MJPEG decode)
        │           live cameras never block processing; video files are delivered frame by frame
        ▼
 processing thread  both views → CUDA letterbox into the TensorRT batch slots → ONE batch-2 pass (engine
        │           exported with --batch 2) → decode + class-aware NMS → ByteTrack per camera → task stage
        ▼           (target classes, trigger band, spatial lockout that follows ego-motion) → publish
 drawing thread     annotated image at viz_rate_hz (never in the critical path)
 recorder threads   optional raw MJPG video + capture timestamps per camera (dataset collection)
```

Why two cameras no longer halve the rate: capture/decoding run in their own threads, both views share one
GPU pass, masks are neither downloaded nor decoded unless requested, and drawing/publishing images happens
at a low rate in a separate thread. The per-step timing CSV (`timing_csv`) shows where the time goes.

## Topics

| Topic | Type | Rate | Content |
| :--- | :--- | :--- | :--- |
| `/astro/detections` | `astro_perception/PlantDetectionArray` | every step | all tracked plants of all cameras + stage timings |
| `/astro/actuation` | `astro_perception/ActuationEvent` | event | one per target plant when its root crosses the trigger band (after lockout) |
| `/astro/annotated_image` | `sensor_msgs/Image` | `viz_rate_hz` | boxes, roots, track ids, trigger band (scaled by `viz_scale`) |
| `/astro/telemetry` | `std_msgs/String` (JSON) | 1 Hz | step rate, timings, camera FPS, ego-motion, recorder drops |

`PlantDetection`: `capture_stamp`, `camera_id`, `track_id`, `class_id`, **`class_name`**, `score`, **`is_target`**,
`bbox`, **`root`** (pixels), `vx_px`/`vy_px` (image velocity), **`ground_x_mm`/`ground_y_mm`** (when the camera has a
ground homography), optional `mask_contour`, task flags `spray_triggered` / `lockout_blocked`.
`ActuationEvent` carries the capture stamp, camera, track, class, root (px and mm) and velocity — an effector
node converts it into a timed command (delay = distance camera-view → tool / speed − tool latency).

## Build

```bash
# Layout: YOLOxLAB/{NVIDIAxLAB, ASTROxPERCEPTION_ROS2}  (the package builds the canonical NVIDIAxLAB/ASTROxCORE)
./scripts/setup_jetson.sh          # Jetson: camera permissions, GStreamer / v4l2 tools, colcon
./scripts/build_ros2.sh            # colcon build (ROS 2 Humble on Jetson; also builds with newer distros)
```

`ros2_ws/src/astro_core` is only a vendored copy for standalone bundles (`scripts/sync_core.sh` refreshes it;
`SYNCED_FROM` records the source revision). Normal builds always use `../NVIDIAxLAB/ASTROxCORE`.

## Model

```bash
# desktop: one ONNX per input size; --batch 2 = both cameras in one TensorRT pass; --int8 = calibrated Q/DQ
python ASTROxPYTHON/ASTROxEXPORT_ONNX.py --weights <model.pt> --imgsz 640 --batch 2 --int8
# on the Jetson (engines are tied to the device + TensorRT version)
PRECISION=fp16 ASTROxDEPLOYMENT/scripts/build_engine.sh WEIGHTSxLAB/MODELxLAB/<model>_640_b2.onnx
```

The node reads input size, batch and class names from the engine; `target_classes` decides what is a target.

## Run

```bash
./scripts/run_perception.sh                                        # config/perception.yaml (dual USB)
./scripts/run_perception.sh --params ~/field_day1.yaml             # your copy of the YAML
./scripts/run_perception.sh --mode stacked --source MEDIAxLAB/videos/TRACTOR_ITC/TRACTOR_ITC.mp4   # replay
./scripts/run_perception.sh --targets crop                         # same node, crop treatment task
./scripts/run_perception.sh --record RUNSxLAB/ros2/field_day1      # + raw video, capture stamps, timings
python3 scripts/view_web.py                                        # browser view of /astro/annotated_image
```

All parameters, with the evaluated defaults (conf 0.25, NMS IoU 0.60, no CLAHE), are documented in
[`config/perception.yaml`](ros2_ws/src/astro_perception/config/perception.yaml). Main switches:

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `camera_mode` | `dual` | `single`, `dual` (two sources), `stacked` (one frame holding two views) |
| `source`, `source2` | `0`, `1` | camera index, `/dev/videoN`, `csi:N`, video file or `gst:<pipeline>` |
| `camera_width/height/fps` | 1280×720 @ 30 | capture mode; a 640–960 model gains nothing from 1080p |
| `hw_decode` | `auto` | Jetson NVJPG MJPEG decoding, falls back to `jpegdec`, then plain V4L2 |
| `batch_size` | `0` (auto) | batch-2 pass when the engine has batch ≥ 2 |
| `enable_masks` / `publish_contours` | false / false | masks cost GPU download + CPU decoding |
| `target_classes` | `["weed"]` | which model classes are targets (`["crop"]`, …) |
| `trigger_line_ratio`, `trigger_band_px`, `lockout_radius_px`, `lockout_frames` | 0.65, 45, 75, 90 | task stage |
| `cam0_homography`, `cam1_homography` | unset | image px → ground mm (from `scripts/calibrate_ground.py`) |
| `viz_rate_hz`, `viz_scale` | 5.0, 0.5 | annotated image (0 = off) |
| `timing_csv`, `record_dir` | off | per-step timings; raw video + timestamps |

## Ground calibration (pixels → millimetres)

Put a printed checkerboard flat on the ground under each camera at working height and run
`python3 scripts/calibrate_ground.py --source 0 --camera 0 --cols 9 --rows 6 --square-mm 40 [--offset-mm X Y]`.
It prints the `camN_homography` line for the YAML, the reprojection error in mm and the mm-per-pixel at the board,
and saves a check image. Re-calibrate after changing camera height, tilt or resolution (flat-ground model).

## Field measurement

From `NVIDIAxLAB`: `ASTROxDEPLOYMENT/scripts/jetson_benchmark.sh --ros2` measures, per engine, accuracy on the
evaluation sets, pure TensorRT latency, the sequential C++ pipeline (1 and 2 views) and this node (batch-2),
with board power and temperature from `tegrastats` — see `NVIDIAxLAB/ASTROxDEPLOYMENT/README.md` (section 9).

## Repository

```
ASTROxPERCEPTION_ROS2/
├── ros2_ws/src/astro_perception/
│   ├── msg/                     PlantDetection, PlantDetectionArray, StemRootPoint, ActuationEvent
│   ├── src/                     astro_perception_component.cpp (threads, batching, task), node main
│   ├── config/perception.yaml   field configuration
│   └── launch/                  component container launch (YAML + overrides)
├── ros2_ws/src/astro_core/      vendored copy of NVIDIAxLAB/ASTROxCORE (bundles only)
└── scripts/                     build_ros2.sh, run_perception.sh, setup_jetson.sh, calibrate_ground.py,
                                 calibrate_cameras.py (USB port → left/right), sync_core.sh, view_web.py
```
