#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  ASTROx ONNX EXPORT — self-contained launcher
# ─────────────────────────────────────────────────────────────────────────────
#  Thin wrapper around export/models/onnx_builder.py, kept in sync with the
#  training repo by ./export/sync_exports.sh. It reads the real architecture
#  (binary / P2 / SPD) directly from the checkpoint.
#
#  Run on a desktop with torch + ultralytics + onnxruntime:
#    python export/convert_onnx.py --weights <ASTROx.pt> --imgsz 640 --output weights
#    python export/convert_onnx.py --weights <ASTROx.pt> --imgsz 640 --batch 2 --output weights   # dual camera
#    python export/convert_onnx.py --weights <ASTROx.pt> --imgsz 640 --fp16-onnx --output weights  # for TensorRT 11+
#
#  Produces <name>.onnx (FP32 graph) always; --fp16-onnx adds <name>.fp16.onnx.
#  Build engines with ./export/build_engine.sh or OpenVINO IR with ./export/build_ov_xml.sh.
#  To refresh this stack from NVIDIAxLAB:  ./export/sync_exports.sh
# ─────────────────────────────────────────────────────────────────────────────
import runpy
import sys
from pathlib import Path

_THIS = Path(__file__).resolve().parent
_MODELS = _THIS / "models"
if str(_MODELS) not in sys.path:
    sys.path.insert(0, str(_MODELS))

_exp = _MODELS / "onnx_builder.py"
if not _exp.exists():
    sys.exit("[ERROR] export/models/onnx_builder.py is missing — run ./export/sync_exports.sh first.")

runpy.run_path(str(_exp), run_name="__main__")
