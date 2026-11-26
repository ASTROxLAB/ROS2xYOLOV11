#!/usr/bin/env bash
# ==============================================================================
# ASTROx OpenVINO IR Converter — Static Batch FP16 / FP32 (.xml + .bin)
# ==============================================================================
# Converts an ASTROx YOLO11-Seg-Root .onnx model (from export/export_onnx.py) into
# OpenVINO Intermediate Representation (.xml + .bin) for Intel Core Ultra mini-PCs
# (Intel Arc iGPU "GPU", Intel "NPU", or "CPU").
#
# Static shapes (e.g. [2,3,640,640]) are baked in so the same IR loads with zero
# dynamic-shape overhead on GPU/CPU and meets Intel NPU's static-shape requirement.
# Input and output ports remain FP32 at the C++ boundary while internal weights are
# compressed to FP16 (--compress_to_fp16) when PRECISION=fp16 (default).
#
# Usage:
#   [PRECISION=fp16|fp32] [BATCH=2] [IMGSZ=640x640] ./export/export_openvino.sh <model>.onnx [<out>.xml]
#
# Examples:
#   # Convert an existing batch-2 ONNX (shape read automatically from the ONNX):
#   ./export/export_openvino.sh weights/ASTROx_b2.onnx weights/ASTROx_b2.fp16.xml
#
#   # Force static batch-2 shape [2,3,640,640] (when converting a dynamic-batch ONNX):
#   BATCH=2 ./export/export_openvino.sh weights/ASTROx_dyn.onnx weights/ASTROx_b2.fp16.xml
#
#   # Direct one-liner with OpenVINO's ovc CLI:
#   ovc weights/ASTROx_b2.onnx --input "[2,3,640,640]" --compress_to_fp16 --output_model weights/ASTROx_b2.fp16.xml
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ONNX="${1:-$ROOT/weights/ASTROx_b2.onnx}"
PRECISION="$(echo "${PRECISION:-fp16}" | tr '[:upper:]' '[:lower:]')"
BATCH="${BATCH:-}"
IMGSZ="${IMGSZ:-}"

case "$PRECISION" in
    fp16|fp32) ;;
    *) echo "[openvino] PRECISION must be fp16 or fp32 (got '$PRECISION')"; exit 1 ;;
esac

[[ -f "$ONNX" ]] || { echo "[openvino] ONNX model not found: $ONNX"; exit 1; }

BASE="${ONNX%.onnx}"
BASE="${BASE%.fp16}"
OUT_XML="${2:-$BASE.$PRECISION.xml}"
[[ "$OUT_XML" == *.xml ]] || OUT_XML="$OUT_XML.xml"
mkdir -p "$(dirname "$OUT_XML")"

# Locate ovc or Python with openvino installed
OVC="$(command -v ovc || true)"
PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
    if [[ -x "/home/astrox/miniconda3/envs/venv/bin/python" ]] && \
       /home/astrox/miniconda3/envs/venv/bin/python -c "import openvino" 2>/dev/null; then
        PYTHON="/home/astrox/miniconda3/envs/venv/bin/python"
        [[ -z "$OVC" && -x "/home/astrox/miniconda3/envs/venv/bin/ovc" ]] && OVC="/home/astrox/miniconda3/envs/venv/bin/ovc"
    else
        PYTHON="$(command -v python3 || true)"
    fi
fi

# Inspect ONNX input shape when BATCH or IMGSZ override is requested (or to verify static shape)
SHAPE_SPEC="$("$PYTHON" - "$ONNX" "$BATCH" "$IMGSZ" <<'EOF'
import sys
onnx_path, batch_arg, imgsz_arg = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    import openvino as ov
except ImportError:
    sys.exit("[openvino] Python 'openvino' package not found. Install with: pip install openvino")

core = ov.Core()
model = core.read_model(onnx_path)
ps = model.input(0).get_partial_shape()
b = int(batch_arg) if batch_arg else (ps[0].get_length() if ps[0].is_static else 2)
if imgsz_arg:
    if "x" in imgsz_arg.lower():
        w_s, h_s = imgsz_arg.lower().split("x", 1)
        h, w = int(h_s), int(w_s)
    else:
        h = w = int(imgsz_arg)
else:
    h = ps[2].get_length() if ps[2].is_static else 640
    w = ps[3].get_length() if ps[3].is_static else 640
if ps[0].is_static and batch_arg and ps[0].get_length() != int(batch_arg):
    sys.stderr.write(
        f"[openvino] ERROR: '{onnx_path}' was exported with static batch={ps[0].get_length()}; "
        f"cannot reshape to BATCH={batch_arg}. Export ONNX with --batch {batch_arg} first.\n"
    )
    sys.exit(2)
print(f"[{b},3,{h},{w}]")
EOF
)"

FLAGS=(--input "$SHAPE_SPEC" --output_model "$OUT_XML")
[[ "$PRECISION" == "fp16" ]] && FLAGS+=(--compress_to_fp16)

echo "========================================================================"
echo "  🧠 ASTROx OpenVINO IR Conversion"
echo "    Source ONNX   : $ONNX"
echo "    Output IR     : $OUT_XML (+ ${OUT_XML%.xml}.bin)"
echo "    Static Input  : $SHAPE_SPEC"
echo "    Precision     : $PRECISION"
echo "========================================================================"

if [[ -n "$OVC" ]]; then
    "$OVC" "$ONNX" "${FLAGS[@]}"
else
    "$PYTHON" -m openvino.tools.ovc "$ONNX" "${FLAGS[@]}"
fi

# Copy sidecar JSON if present so metadata travels with the IR
if [[ -f "$BASE.json" && "$BASE.json" != "${OUT_XML%.xml}.json" ]]; then
    cp -f "$BASE.json" "${OUT_XML%.xml}.json"
fi

echo "========================================================================"
echo "  ✓ OpenVINO IR ready: $OUT_XML"
echo "========================================================================"
