---
name: model-export
description: >-
  Use this skill when syncing YOLO11-Seg-Root model code from NVIDIAxLAB, exporting PyTorch .pt checkpoints to ONNX, converting ONNX models to Intel OpenVINO IR (.xml/.bin) or NVIDIA TensorRT (.engine), or benchmarking batch-1 vs batch-2 throughput.
---

# Model Export & Backend Conversion Workflow

All export scripts live in `export/` with 12-char `snake_case` stems, architectures in `export/configs/`, and PyTorch/ONNX internals in `export/models/`.

## 1. Sync Architecture & Exporter From `NVIDIAxLAB`

When model blocks or architectures change in the training repo:

```bash
./export/sync_exports.sh [path/to/NVIDIAxLAB]
```

- Automatically maps upstream `ASTROx*.py` and `YOLO_SEG*.yaml` into `export/models/` (`yolo_builder.py`, `yolo_configs.py`, `yolo_modules.py`, `onnx_builder.py`) and `export/configs/` (`arch_*.yaml`), recording the commit in `export/models/sync_version.txt`.
- **Pickle invariant**: Checkpoints pickle custom layers as `ASTROxMODULES.<cls>` or `modules.<cls>`. `yolo_builder.py` must always register `sys.modules["ASTROxMODULES"] = yolo_modules` and `sys.modules["modules"] = yolo_modules` before `torch.load`.

## 2. Export `.pt` Checkpoint -> `.onnx` (+ `.json` Sidecar)

```bash
# Single camera (batch 1)
python export/convert_onnx.py --weights MODEL.pt --imgsz 640 --name ASTROx --output weights

# Dual camera (static batch 2 — processes both views in one pass)
python export/convert_onnx.py --weights MODEL.pt --imgsz 640 --batch 2 --name ASTROx_b2 --output weights

# Add --fp16-onnx when targeting strongly-typed TensorRT 11+
```

- I/O tensors stay `float32` (`images` `[B,3,H,W]`, `output0` `[B,4+nc+32+2,A]`, `output1` `[B,32,H/4,W/4]`), keeping the decode tail in FP32 so box/stem coordinates do not lose precision.

## 3. Convert `.onnx` -> Intel OpenVINO IR (`.xml` + `.bin`)

```bash
./export/build_ov_xml.sh weights/ASTROx_b2.onnx ros2_ws/weights/ASTROx_b2.fp16.xml
./export/build_ov_xml.sh weights/ASTROx.onnx    ros2_ws/weights/ASTROx.fp16.xml
```

- Static input shape (`[B,3,H,W]`) is enforced automatically because Intel NPU requires static shapes.
- Copies `<model>.json` sidecar beside the `.xml`.

## 4. Build TensorRT `.engine` (Run on Target GPU / Jetson Only)

```bash
PRECISION=fp16 ./export/build_engine.sh weights/ASTROx_b2.onnx weights/ASTROx_b2.fp16.engine
```

- `.engine` files are tied to the exact GPU compute capability and TensorRT version.

## 5. Validation

Verify checkpoint unpickling and architecture mapping after any change to `export/`:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -c '
import sys; sys.path.insert(0, "export/models")
from yolo_builder import ModelBuilder
m = ModelBuilder.build("weights/best.pt", device="cpu")
print("OK:", m.astro_arch)
'
find export -name "__pycache__" -type d -exec rm -rf {} +
```
