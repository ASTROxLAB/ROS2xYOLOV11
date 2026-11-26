# Jetson deployment checklist (ROS 2)

Back to the [README](README.md)

Run the ASTROx crop / weed perception node on an NVIDIA Jetson (Xavier or Orin).

> [!IMPORTANT]
> A TensorRT `.engine` only works on the GPU and TensorRT version that built it.
> Always build engines **on the target Jetson** from the portable `.onnx`.

## 0. Desktop (optional): export new ONNX files

`weights/ASTROx.onnx` (batch 1) is already in the repository. To export your own checkpoint, or a batch-2 model for one-pass dual cameras:

```bash
cd ~/YOLOxLAB/ASTROxPERCEPTION_ROS2
python export/export_onnx.py --weights MODEL.pt --imgsz 640 --name ASTROx --output weights             # batch 1
python export/export_onnx.py --weights MODEL.pt --imgsz 640 --batch 2 --name ASTROx_b2 --output weights   # batch 2
```

This needs PyTorch, Ultralytics and onnxruntime. `./export/sync_export.sh` refreshes the exporter from `NVIDIAxLAB`.

## 1. Jetson: set up and build (once)

```bash
cd ~/YOLOxLAB/ASTROxPERCEPTION_ROS2
./scripts/setup_jetson.sh                                                                    # camera access, GStreamer / v4l2, colcon
PRECISION=fp16 ./export/export_engine.sh weights/ASTROx.onnx    weights/ASTROx.fp16.engine     # single camera
PRECISION=fp16 ./export/export_engine.sh weights/ASTROx_b2.onnx weights/ASTROx_b2.fp16.engine  # dual camera (if exported)
./scripts/build_ros2.sh                                                                      # colcon build
sudo nvpmodel -m 0 && sudo jetson_clocks                                                     # max performance (0 = MAXN on Orin NX / AGX Xavier; check `nvpmodel -q` on other boards)
```

## 2. Run

```bash
cd ~/YOLOxLAB/ASTROxPERCEPTION_ROS2
./scripts/run_perception.sh --model "$PWD/weights/ASTROx_b2.fp16.engine"                              # dual camera (field)
./scripts/run_perception.sh --mode single --model "$PWD/weights/ASTROx.fp16.engine"                   # single camera
./scripts/run_perception.sh --mode single --source "$PWD/field.mp4" --model "$PWD/weights/ASTROx.fp16.engine"   # video
python3 scripts/view_web.py                                                                            # browser view
```

Published topics: `/astro/detections`, `/astro/actuation`, `/astro/telemetry`, `/astro/annotated_image`.

## 3. Ground calibration (pixels to millimetres)

```bash
cd ~/YOLOxLAB/ASTROxPERCEPTION_ROS2
python3 scripts/calibrate_ground.py --source 0 --camera 0 --cols 9 --rows 6 --square-mm 40
```

Paste the printed `camN_homography` line into `ros2_ws/src/astro_vision/config/vision_node.yaml`.
