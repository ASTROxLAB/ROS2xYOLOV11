#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  ASTROx ONNX EXPORT — self-contained launcher
# ─────────────────────────────────────────────────────────────────────────────
#  Thin wrapper around the training-repo exporter ASTROxEXPORT_ONNX.py, kept in
#  this folder by ./export/sync_export.sh. That exporter reads the REAL architecture
#  (binary / P2) from the checkpoint, so it exports the current ASTROx model
#  correctly (output0 [1, 40, 34000]), unlike the old vendored tool.
#
#  Run on a desktop with torch + ultralytics + onnxruntime:
#    python export/export_onnx.py --weights <ASTROx.pt> --imgsz 640 --output weights
#    python export/export_onnx.py --weights <ASTROx.pt> --imgsz 640 --batch 2 --output weights   # dual camera
#    python export/export_onnx.py --weights <ASTROx.pt> --imgsz 640 --int8 --calib <calib.txt> --output weights
#    python export/export_onnx.py --weights <ASTROx.pt> --imgsz 640 --fp16-onnx --output weights  # for TensorRT 11+
#
#  Produces <name>.onnx (FP32 graph) always; --int8 adds <name>.int8.onnx (Q/DQ),
#  --fp16-onnx adds <name>.fp16.onnx. Build the engine with ./export/export_engine.sh.
#  To refresh this stack from the main workspace:  ./export/sync_export.sh
# ─────────────────────────────────────────────────────────────────────────────
import runpy
import sys
from pathlib import Path

_THIS = Path(__file__).resolve().parent
if str(_THIS) not in sys.path:
    sys.path.insert(0, str(_THIS))  # so ASTROxEXPORT_ONNX finds ASTROxUTILS / ASTROxCONFIG / ASTROxMODULES here

_exp = _THIS / "ASTROxEXPORT_ONNX.py"
if not _exp.exists():
    sys.exit("[ERROR] export/ASTROxEXPORT_ONNX.py is missing — run ./export/sync_export.sh first.")

runpy.run_path(str(_exp), run_name="__main__")
