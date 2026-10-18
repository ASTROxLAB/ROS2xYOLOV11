#!/usr/bin/env bash
# ==============================================================================
# ASTROx TensorRT Engine Compiler — FP32 / FP16 / INT8
# ==============================================================================
# Builds a TensorRT .engine ON this machine's GPU silicon from the ONNX produced by
# export/export_onnx.py. The batch size is baked into the ONNX (ASTROx.onnx = 1,
# ASTROx_b2.onnx = 2), so pick the ONNX for the batch you want.
#
# Usage:
#   [PRECISION=fp16|fp32|int8] [WORKSPACE_MB=2048] ./export/export_engine.sh <model>.onnx [<out>.engine]
#
# Precision → which ONNX it uses:
#   fp32 : <model>.onnx
#   fp16 : <model>.onnx + --fp16         (TensorRT 8.5 Xavier / 10 Orin — JetPack)
#          <model>.fp16.onnx, strongly typed (TensorRT 11+ desktop — export with --fp16-onnx)
#   int8 : <model>.int8.onnx (Q/DQ)      (export with --int8; TensorRT 8.5/10 add --int8 --fp16)
#
# Examples (Jetson, JetPack 5/6):
#   PRECISION=fp16 ./export/export_engine.sh weights/ASTROx_b2.onnx weights/ASTROx_b2.fp16.engine
#   PRECISION=fp32 ./export/export_engine.sh weights/ASTROx.onnx    weights/ASTROx.fp32.engine
#   PRECISION=int8 ./export/export_engine.sh weights/ASTROx.onnx    weights/ASTROx.int8.engine   # needs ASTROx.int8.onnx
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ONNX="${1:-$ROOT/weights/ASTROx.onnx}"
PRECISION="$(echo "${PRECISION:-fp16}" | tr '[:upper:]' '[:lower:]')"
WORKSPACE_MB="${WORKSPACE_MB:-2048}"
PYTHON="${PYTHON:-python3}"
case "$PRECISION" in fp32|fp16|int8) ;; *) echo "[engine] PRECISION must be fp32, fp16 or int8 (got '$PRECISION')"; exit 1 ;; esac

# Base name without a precision suffix: ASTROx_b2.int8.onnx -> ASTROx_b2
BASE="${ONNX%.onnx}"; BASE="${BASE%.int8}"; BASE="${BASE%.fp16}"
ENGINE="${2:-$BASE.$PRECISION.engine}"

TRTEXEC="$(command -v trtexec || true)"
[[ -z "$TRTEXEC" && -x /usr/src/tensorrt/bin/trtexec ]] && TRTEXEC=/usr/src/tensorrt/bin/trtexec  # JetPack location

# TensorRT major version decides FP16-flag (<=10) vs strongly-typed (>=11) builds
TRT_MAJOR="$("$PYTHON" -c 'import tensorrt as t; print(t.__version__.split(".")[0])' 2>/dev/null || true)"
if [[ -z "$TRT_MAJOR" && -n "$TRTEXEC" ]]; then
    V="$("$TRTEXEC" --help 2>&1 | grep -o 'TensorRT v[0-9]*' | head -n1 | tr -dc '0-9' || true)"
    [[ -n "$V" ]] && TRT_MAJOR=$(( V >= 100000 ? V / 10000 : V / 1000 ))
fi
[[ -z "$TRT_MAJOR" ]] && { echo "[engine] Cannot find TensorRT (no 'import tensorrt' and no trtexec)."; exit 1; }
STRONGLY_TYPED=$(( TRT_MAJOR >= 11 ? 1 : 0 ))

# Pick the ONNX variant this precision needs on this TensorRT, and the build flags
SRC="$BASE.onnx"
FLAGS=()
case "$PRECISION" in
    fp32) ;;
    fp16) if (( STRONGLY_TYPED )); then SRC="$BASE.fp16.onnx"; else FLAGS=(--fp16); fi ;;
    int8) SRC="$BASE.int8.onnx"; (( STRONGLY_TYPED )) || FLAGS=(--int8 --fp16) ;;
esac

if [[ ! -f "$SRC" ]]; then
    echo "[engine] ONNX not found: $SRC"
    case "$PRECISION" in
        int8) echo "         Export it: python export/export_onnx.py --weights <ckpt> --imgsz <N> --int8 --output weights" ;;
        fp16) (( STRONGLY_TYPED )) && echo "         TensorRT $TRT_MAJOR needs an FP16 ONNX: ... --fp16-onnx" ;;
        *)    echo "         Export it: python export/export_onnx.py --weights <ckpt> --imgsz <N> --output weights" ;;
    esac
    exit 1
fi
(( STRONGLY_TYPED )) && FLAGS+=(--stronglyTyped)

mkdir -p "$(dirname "$ENGINE")"
echo "========================================================================"
echo "  🚀 ASTROx TensorRT Engine Build"
echo "    TensorRT major : $TRT_MAJOR  (strongly-typed: $STRONGLY_TYPED)"
echo "    Precision      : $PRECISION"
echo "    Source ONNX    : $SRC"
echo "    Target Engine  : $ENGINE"
echo "    Flags          : ${FLAGS[*]:-none}   | Workspace: ${WORKSPACE_MB} MB"
if [[ -f /etc/nv_tegra_release ]]; then
    echo "    Target System  : NVIDIA Jetson ($(head -n1 /etc/nv_tegra_release | cut -d',' -f1))"
fi
echo "    (This takes a few minutes; the engine is tied to THIS GPU + TensorRT version.)"
echo "========================================================================"

if [[ -n "$TRTEXEC" ]]; then
    "$TRTEXEC" --onnx="$SRC" --saveEngine="$ENGINE" ${FLAGS[@]+"${FLAGS[@]}"} --memPoolSize=workspace:"${WORKSPACE_MB}"M
else
    echo "[engine] trtexec not found; building via the TensorRT Python API ($PYTHON)"
    "$PYTHON" - "$SRC" "$ENGINE" "$WORKSPACE_MB" "$PRECISION" <<'EOF'
import sys
import tensorrt as trt
onnx_path, engine_path, workspace_mb, precision = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
major = int(trt.__version__.split(".")[0])
flags = (1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) if major < 10 else 0
strongly = major >= 11
if strongly:  # TensorRT 11+: precision follows the ONNX tensor types (FP32 / FP16 ONNX, INT8 Q/DQ)
    flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
network = builder.create_network(flags)
parser = trt.OnnxParser(network, logger)
with open(onnx_path, "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        sys.exit("[engine] ONNX parse failed")
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
if not strongly:
    if precision in ("fp16", "int8"):
        config.set_flag(trt.BuilderFlag.FP16)
    if precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)   # explicit Q/DQ scales come from the ONNX
plan = builder.build_serialized_network(network, config)
if plan is None:
    sys.exit("[engine] TensorRT engine build failed")
with open(engine_path, "wb") as f:
    f.write(plan)
inp = network.get_input(0)
print(f"[engine] Saved {engine_path} (TensorRT {trt.__version__}, {precision}, input {tuple(inp.shape)})")
EOF
fi

echo ""
echo "========================================================================"
echo "  ✓ TensorRT ${PRECISION^^} engine compiled: $ENGINE"
echo "========================================================================"
