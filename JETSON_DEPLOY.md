# ASTROx — Jetson Deployment Guide (team)

Run the ASTROx weed/crop perception on an NVIDIA Jetson (Xavier / Orin), end to end.
Everything you need is in **this repository** — no other repo required for deployment.

**Model:** `ASTROx` — binary **crop / weed**, YOLO11s-Seg-Root (P2 variant), input **640×640**.
It outputs a box, class, a **stem-root point** (used for spraying), and an instance mask per plant.

> ⚠️ **Golden rule:** a TensorRT `.engine` is tied to the exact GPU **and** TensorRT version.
> **Build the engine on each Jetson** — never copy an `.engine` between machines. The `.onnx` is portable.

---

## What's in `weights/`
| File | Use |
|------|-----|
| `ASTROx.onnx`    | single camera (batch 1) |
| `ASTROx_b2.onnx` | dual camera (batch 2, one pass — production) |
| `ASTROx*.json`   | metadata (imgsz, class names); for reference |
| `best.*`         | old 4-class model — **ignore** |

---

## Step 1 — One-time Jetson setup
```bash
./scripts/setup_jetson.sh      # camera permissions, GStreamer/v4l2, colcon
```

## Step 2 — Build the TensorRT engine (ON the Jetson, ~a few minutes)
Batch is baked into the ONNX (`ASTROx.onnx` = 1, `ASTROx_b2.onnx` = 2). `PRECISION` selects the precision
(default **fp16**).

```bash
# Dual camera, FP16 (production)
PRECISION=fp16 ./export/export_engine.sh weights/ASTROx_b2.onnx weights/ASTROx_b2.fp16.engine

# Single camera, FP16
PRECISION=fp16 ./export/export_engine.sh weights/ASTROx.onnx    weights/ASTROx.fp16.engine

# FP32 baseline (accuracy reference)
PRECISION=fp32 ./export/export_engine.sh weights/ASTROx.onnx    weights/ASTROx.fp32.engine

# INT8 (fastest; needs an INT8 ONNX — make ASTROx.int8.onnx first, see "Re-export" below)
PRECISION=int8 ./export/export_engine.sh weights/ASTROx.onnx    weights/ASTROx.int8.engine
```

**Which precision:** deploy with **FP16** (~2× faster on Orin, ½ memory, accuracy ≈ identical).
Use **FP32** as the accuracy reference. **INT8** is the fastest but must be validated (it needs an
INT8-calibrated ONNX, not just the base ONNX). All build on a Jetson (JetPack 5/6) from the matching ONNX.

## Step 3 — Build the ROS 2 workspace
```bash
./scripts/build_ros2.sh
```

## Step 4 — Run
Use an **absolute** `--model` path so it finds the engine in this repo's `weights/`:
```bash
# Dual camera (production)
./scripts/run_perception.sh --model "$PWD/weights/ASTROx_b2.fp16.engine"

# Single camera
./scripts/run_perception.sh --mode single --model "$PWD/weights/ASTROx.fp16.engine"

# Replay a recorded video instead of a live camera
./scripts/run_perception.sh --mode single --source /path/to/field.mp4 \
    --model "$PWD/weights/ASTROx.fp16.engine"

# Choose the treatment target (default weed)
./scripts/run_perception.sh --model "$PWD/weights/ASTROx_b2.fp16.engine" --targets weed
```

**Published topics:** `/astro/detections`, `/astro/actuation`, `/astro/telemetry`, `/astro/annotated_image`.
Browser view of the annotated image:
```bash
python3 scripts/view_web.py
```

## Step 5 — (Optional) real-world mm coordinates
Without calibration, each plant's root is in **pixels** only (`ground_x_mm = 0`). To publish millimetres:
```bash
python3 scripts/calibrate_ground.py --source 0 --camera 0 --cols 9 --rows 6 --square-mm 40
```
Paste the printed `camN_homography` line into
`ros2_ws/src/astro_perception/config/perception.yaml`, then re-run.

---

## Tuning (`ros2_ws/src/astro_perception/config/perception.yaml`)
| Key | Meaning |
|-----|---------|
| `camera_mode` | `single` \| `dual` \| `stacked` |
| `source`, `source2` | `0`, `/dev/video0`, `csi:0`, a video file, or a GStreamer pipeline |
| `target_classes` | `["weed"]` (spray weeds) or `["crop"]` |
| `enable_masks` | `false` by default — roots + boxes drive spraying; `true` adds instance masks (GPU-decoded) |
| `batch_size` | `0` auto (batch-2 when the engine allows) |
| `conf_thresh`, `iou_thresh` | detection operating point |

Most of these can also be overridden on the `run_perception.sh` command line (see `--help` style flags in the script header).

## Advanced — re-export the ONNX (INT8 / FP16-ONNX / other size, on a desktop)
`export/export_onnx.py` is **self-contained and architecture-aware** — it reads the real model (binary / P2)
from the checkpoint and exports the correct graph (`output0 [1, 40, 34000]`). Run it on a **desktop** with
PyTorch + Ultralytics + onnxruntime, then copy the new `ASTROx*.onnx` into `weights/`:
```bash
# FP32 ONNX — single + dual camera
python export/export_onnx.py --weights <ASTROx.pt> --imgsz 640           --output weights   # batch 1
python export/export_onnx.py --weights <ASTROx.pt> --imgsz 640 --batch 2 --output weights   # batch 2

# add an INT8 ONNX (calibrated on train images) — needed for PRECISION=int8 engines
python export/export_onnx.py --weights <ASTROx.pt> --imgsz 640 --int8 --calib <calib.txt> --output weights

# add an FP16 ONNX (only for TensorRT 11+ desktops; Jetsons build fp16 from the base ONNX)
python export/export_onnx.py --weights <ASTROx.pt> --imgsz 640 --fp16-onnx --output weights
```
Checkpoint: `NVIDIAxLAB/ASTROxMODEL/YOLO_SEG/runs/ASTROxSMALL/ASTROx.pt`. INT8 calibration needs a text file
listing train images (e.g. `NVIDIAxLAB/DATAxLAB/astro_binary_v4/extra/int8_calib.txt`).

> To refresh this exporter from the training repo later: `./export/sync_export.sh` (like `scripts/sync_core.sh` for the C++ core).

---

### Quick reference (dual-camera Jetson, from scratch)
```bash
./scripts/setup_jetson.sh
PRECISION=fp16 ./export/export_engine.sh weights/ASTROx_b2.onnx weights/ASTROx_b2.fp16.engine
./scripts/build_ros2.sh
./scripts/run_perception.sh --model "$PWD/weights/ASTROx_b2.fp16.engine"
```
