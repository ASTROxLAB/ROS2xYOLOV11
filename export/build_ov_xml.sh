#!/usr/bin/env bash
# Convert an ASTROx .onnx model to OpenVINO IR (.xml + .bin) for the Intel mini-PC (GPU, NPU or CPU).
# The input shape is fixed, the NPU needs that. PRECISION=fp16 (default) stores the weights in FP16,
# inputs and outputs stay FP32.
#
# Usage: [PRECISION=fp16|fp32] [BATCH=2] [IMGSZ=640x640] ./export/build_ov_xml.sh <model>.onnx [<out>.xml]
#   ./export/build_ov_xml.sh weights/ASTROx_b2.onnx weights/ASTROx_b2.fp16.xml
#   BATCH=2 ./export/build_ov_xml.sh weights/ASTROx_dyn.onnx weights/ASTROx_b2.fp16.xml   (dynamic batch ONNX)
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
    if command -v python3 >/dev/null 2>&1 && python3 -c "import openvino" 2>/dev/null; then
        PYTHON="$(command -v python3)"
    else
        for cand in \
            "${VIRTUAL_ENV:-}" \
            "${CONDA_PREFIX:-}" \
            "$HOME/.cache/astro_ov/venv" \
            "$HOME/.cache/astro_bench/venv" \
            "$HOME"/miniconda3/envs/* \
            "$HOME"/miniforge3/envs/* \
            "$HOME"/mambaforge/envs/* \
            "$HOME"/anaconda3/envs/*; do
            [[ -n "$cand" && -x "$cand/bin/python" ]] || continue
            if "$cand/bin/python" -c "import openvino" 2>/dev/null; then
                PYTHON="$cand/bin/python"
                [[ -z "$OVC" && -x "$cand/bin/ovc" ]] && OVC="$cand/bin/ovc"
                break
            fi
        done
        [[ -n "$PYTHON" ]] || PYTHON="$(command -v python3 || true)"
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

echo "OpenVINO: $ONNX -> $OUT_XML, input $SHAPE_SPEC, $PRECISION"

if [[ -n "$OVC" ]]; then
    "$OVC" "$ONNX" "${FLAGS[@]}"
else
    "$PYTHON" -m openvino.tools.ovc "$ONNX" "${FLAGS[@]}"
fi

# keep the sidecar JSON next to the IR
if [[ -f "$BASE.json" && "$BASE.json" != "${OUT_XML%.xml}.json" ]]; then
    cp -f "$BASE.json" "${OUT_XML%.xml}.json"
fi

echo "IR ready: $OUT_XML"
