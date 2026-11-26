<div align="center">

# ASTROxPERCEPTION_ROS2

**ROS 2 crop / weed perception for one or two cameras on NVIDIA Jetson**

Runs the YOLO11-Seg-Root model in TensorRT, tracks every plant, and tells your sprayer, stamp or laser **when and where** to act.

![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Lyrical-22314E?logo=ros&logoColor=white)
![C++](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-8.5%20%7C%2010%20%7C%2011-76B900?logo=nvidia&logoColor=white)
![Jetson](https://img.shields.io/badge/Jetson-Orin%20%7C%20Xavier-76B900?logo=nvidia&logoColor=white)

[Quick start](#quick-start) · [Topics](#topics) · [Parameters](#parameters) · [Calibration](#ground-calibration) · [How it works](#how-it-works)

</div>

## Highlights

- **Two cameras, one GPU pass:** both views go through a single batch-2 TensorRT inference.
- **Never waits for I/O:** capture, inference, drawing and recording run in separate threads, and the Jetson decodes MJPEG in hardware.
- **Works with any tool:** you get generic plant messages, plus an `ActuationEvent` when a target's stem crosses the trigger band. `target_classes` chooses weed or crop.
- **Millimetres, not pixels:** a checkerboard calibration turns stem points into ground coordinates.
- **Same core as the evaluation:** `astro_commons` is the C++ library from [NVIDIAxLAB/ASTROxCORE](https://github.com/ASTROxLAB/ASTROxVISION/tree/main/YOLOxLAB/NVIDIAxLAB/ASTROxCORE), which is checked against the Python metrics.

## Quick start

This repository must sit next to `NVIDIAxLAB` (models and test videos), which comes from [ASTROxVISION](https://github.com/ASTROxLAB/ASTROxVISION):

```bash
git clone https://github.com/ASTROxLAB/ASTROxVISION.git ~/ASTROxVISION
git clone https://github.com/ASTROxLAB/ASTROxPERCEPTION_ROS2.git ~/ASTROxVISION/YOLOxLAB/ASTROxPERCEPTION_ROS2
```

```text
YOLOxLAB/
├── NVIDIAxLAB/
└── ASTROxPERCEPTION_ROS2/      ← this repository
```

On a Jetson, `NVIDIAxLAB/ASTROxDEPLOYMENT/scripts/make_jetson_bundle.sh` builds this same layout in `~/YOLOxLAB/`. The commands below use that path.

```bash
cd ~/YOLOxLAB/ASTROxPERCEPTION_ROS2
./scripts/setup_jetson.sh                                                      # once: camera access, GStreamer, colcon
./scripts/build_ros2.sh                                                        # colcon build (finds ROS 2 under /opt/ros)
PRECISION=fp16 ./export/export_engine.sh weights/ASTROx.onnx weights/ASTROx.fp16.engine   # engine for THIS device
./scripts/run_perception.sh --model "$PWD/weights/ASTROx.fp16.engine"          # dual USB cameras (config/vision_node.yaml)
```

```bash
cd ~/YOLOxLAB/ASTROxPERCEPTION_ROS2
./scripts/run_perception.sh --mode single --source 0 --model "$PWD/weights/ASTROx.fp16.engine"                # one camera
./scripts/run_perception.sh --mode single --source "$PWD/field.mp4" --model "$PWD/weights/ASTROx.fp16.engine" # replay a video
./scripts/run_perception.sh --targets crop --model "$PWD/weights/ASTROx.fp16.engine"                           # treat crops instead
./scripts/run_perception.sh --record "$PWD/runs/day1" --model "$PWD/weights/ASTROx.fp16.engine"                # + raw video and timings
python3 scripts/view_web.py                                                                                     # live view in a browser
```

- Use **absolute** paths. Relative paths are resolved from `ros2_ws/` (pass `workspace_root:=<dir>` to change that).
- For dual cameras in **one** pass, export a batch-2 model on the desktop (see [JETSON_DEPLOY.md](JETSON_DEPLOY.md)).
- Step-by-step Jetson checklist: [JETSON_DEPLOY.md](JETSON_DEPLOY.md).

## Topics

| Topic | Type | Rate | Content |
| :--- | :--- | :--- | :--- |
| `/astro/detections` | `astro_vision/PlantDetectionArray` | every step | all tracked plants of all cameras + stage timings |
| `/astro/actuation` | `astro_vision/ActuationEvent` | event | one per target plant when its root crosses the trigger band (after lockout) |
| `/astro/annotated_image` | `sensor_msgs/Image` | `viz_rate_hz` | boxes, roots, track IDs, trigger band |
| `/astro/telemetry` | `std_msgs/String` (JSON) | 1 Hz | step rate, timings, camera FPS, ego-motion, recorder drops |
| `/astro/camera_view/compressed` | `sensor_msgs/CompressedImage` | `viz_rate_hz` | one small JPEG per camera (`frame_id` = `astro_cam<N>`) for screens; the raw `/astro/annotated_image` is built only while someone subscribes |
| `/sprayer/targets` | `sprayer_msgs/SprayTargetArray` | every step | targets at the trigger band (usually empty) for the sprayer; also its vision heartbeat |

The node also follows `/sprayer/target_mode` (0 weed, 1 crop) from the Spraying App (`follow_app_target_mode`).

**`PlantDetection`** has these fields:
- `capture_stamp`, `camera_id`, `track_id`, `class_id`, `class_name`, `score`, `is_target`
- `bbox` and `root` (pixels), `vx_px` / `vy_px` (image velocity), `ground_x_mm` / `ground_y_mm` (when the camera is calibrated)
- an optional `mask_contour`, and the flags `spray_triggered` / `lockout_blocked`

**`ActuationEvent`** carries the capture stamp, camera, track, class, root (px and mm) and velocity. Your effector node turns it into a timed command:
delay = (distance from camera view to tool ÷ speed) − tool latency.

## Parameters

All parameters, with the evaluated defaults (confidence 0.25, NMS IoU 0.60), are in
[`config/vision_node.yaml`](ros2_ws/src/astro_vision/config/vision_node.yaml). Copy it, edit it, then run it with `--params my.yaml`.

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `camera_mode` | `dual` | `single`, `dual` (two sources), `stacked` (one frame holding two views) |
| `source`, `source2` | `0`, `1` | camera index, `/dev/videoN`, `csi:N`, video file or `gst:<pipeline>` |
| `camera_width/height/fps` | 1280×720 @ 30 | capture mode (a 640–960 model gains nothing from 1080p) |
| `hw_decode` | `auto` | Jetson NVJPG MJPEG decoding → `jpegdec` → plain V4L2 |
| `batch_size` | `0` (auto) | one batch-2 pass when the engine has batch ≥ 2 |
| `enable_masks` / `publish_contours` | false / false | masks cost a GPU download and CPU decoding |
| `target_classes` | `["weed"]` | which classes are targets (`["crop"]`, …) |
| `trigger_line_ratio`, `trigger_band_px`, `lockout_radius_px`, `lockout_frames` | 0.65, 45, 75, 90 | when to fire, and how long to block a re-spray |
| `cam0_homography`, `cam1_homography` | unset | image px → ground mm (from `scripts/calibrate_ground.py`) |
| `viz_rate_hz`, `viz_scale` | 5.0, 0.5 | annotated image (0 = off) |
| `timing_csv`, `record_dir` | off | per-step timings · raw video + timestamps |

Each `run_perception.sh` flag overrides one parameter: `--mode`, `--source`, `--source2`, `--model`, `--batch`, `--width`, `--height`, `--fps`, `--targets`, `--masks`, `--no-viz`, `--record`, `--timing`.
You can also pass any `name:=value`.

## Ground calibration

Lay a printed checkerboard flat on the ground under each camera, at working height:

```bash
cd ~/YOLOxLAB/ASTROxPERCEPTION_ROS2
python3 scripts/calibrate_ground.py --source 0 --camera 0 --cols 9 --rows 6 --square-mm 40
```

It prints the `camN_homography` line to paste into the YAML, the reprojection error in mm, and the mm-per-pixel at the board.
Calibrate again after you change the camera height, tilt or resolution. It assumes flat ground.
To find which USB port is the left or right camera, use `python3 scripts/calibrate_cameras.py`.

## How it works

```text
 camera thread(s)    newest frame + capture timestamp per camera (Jetson: NVJPG hardware MJPEG decode)
        │            live cameras never block processing; video files are delivered frame by frame
        ▼
 processing thread   both views → CUDA letterbox into the TensorRT batch slots → ONE batch-2 pass
        │            → decode + class-aware NMS → ByteTrack per camera → task stage
        ▼            (target classes, trigger band, spatial lockout that follows ego-motion) → publish
 drawing thread      annotated image at viz_rate_hz (never in the critical path)
 recorder threads    optional raw MJPG video + capture timestamps per camera (dataset collection)
```

A second camera does not halve the rate, for four reasons:
- capture and decoding run in their own threads
- both views share one GPU pass
- masks are not downloaded or decoded unless you ask for them
- drawing and publishing images happen at a low rate in a separate thread

`timing_csv` shows where the time goes.
Speed is measured per device with `NVIDIAxLAB/ASTROxDEPLOYMENT/scripts/jetson_benchmark.sh --ros2`. This README makes no speed claims.

## Sprayer (tractor)

The sprayer packages turn `/sprayer/targets` into valve commands for a tractor: nozzle choice, valve timing, safety
checks, recording, and the Spraying App interface. The valve board is reached through a hardware bridge
(USB-to-CAN) that only sees `/sprayer/hw/*`. Topics, safety rules, profile and tests:
[astro_sprayer/README.md](ros2_ws/src/astro_sprayer/README.md). The driver's screen is a web app served by the Jetson
(tablet / phone over Wi-Fi, offline): [astro_console/README.md](ros2_ws/src/astro_console/README.md).

```bash
cd ~/YOLOxLAB/ASTROxPERCEPTION_ROS2
./scripts/build_ros2.sh && source ros2_ws/install/setup.bash
ros2 launch astro_bringup bench_setup.launch.py                                    # desk demo + operator app: http://localhost:8080/
ros2 launch astro_sprayer spray_stack.launch.py bench_targets:=true                # desk test without the app
ros2 launch astro_bringup tractor_run.launch.py tractor:=rua hardware:=fake        # whole tractor (RUA settings), fake board
ros2 launch astro_bringup tractor_run.launch.py tractor:=rua bridge_launch:=<bridge.launch.py>   # whole tractor, real hardware
ros2 run astro_bringup add_service.sh --tractor rua                                # start at boot (systemd)
```

Quick tests without typing all that: `cd ros2_ws && ./test.sh desk`, `./test.sh video` (whole system on the field
videos in `ros2_ws/videos/`), `./test.sh check`. The full list is in [ros2_ws/README.md](ros2_ws/README.md#quick-test).

## Repository

```text
ASTROxPERCEPTION_ROS2/
├── ros2_ws/src/astro_vision/    ROS 2 component: msg/, src/, config/vision_node.yaml, launch/
├── ros2_ws/src/astro_commons/   C++ library built into astro_vision: inference, decoding, tracking, spray gating
├── ros2_ws/src/sprayer_msgs/    sprayer messages (Spraying App, vision targets, hardware boundary), interface v0.2
├── ros2_ws/src/astro_sprayer/   spray_logic, valve_board, sim_targets; config/bench_setup.yaml; tests
├── ros2_ws/src/astro_console/   operator app: web page + gateway node (web_console), tests
├── ros2_ws/src/astro_bringup/   tractor_run.launch.py, bench_setup.launch.py, config/<tractor>/, systemd
├── ros2_ws/weights/             OpenVINO FP16 models for the Intel mini-PC
├── export/                      ONNX export (synced from NVIDIAxLAB), export_engine.sh, export_openvino.sh
├── weights/                     ASTROx.onnx (batch 1) + sidecar JSON
└── scripts/                     setup_jetson, build_ros2, run_perception, calibrate_ground,
                                 calibrate_cameras, view_web, make_team_bundle
```

`ros2_ws` builds on its own: `astro_commons` started as a copy of `NVIDIAxLAB/ASTROxCORE` and is now kept here,
so the build no longer looks for `../NVIDIAxLAB`.
