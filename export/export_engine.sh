#!/usr/bin/env bash
# ==============================================================================
# ASTROx TensorRT Engine Compiler (NVIDIA Jetson Xavier / Orin / RTX Desktop)
# ==============================================================================
# Builds an optimized FP16 TensorRT engine tailored to THIS machine's GPU silicon.
# Supports both Batch Size 1 (sequential) and Batch Size 2 (batched parallel).
#
# Usage:
#   ./export/export_engine.sh [model.onnx] [output.engine] [batch_size]
#
# Examples:
#   ./export/export_engine.sh weights/best.onnx weights/best.engine 2    # Batch 2 (Recommended)
#   ./export/export_engine.sh weights/best.onnx weights/best.engine 1    # Batch 1
# ==============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ONNX="${1:-$ROOT/weights/best.onnx}"
ENGINE="${2:-$ROOT/weights/best.engine}"
BATCH="${3:-2}"
WORKSPACE_MB="${WORKSPACE_MB:-2048}"

if [[ ! -f "$ONNX" ]]; then
    echo "[ERROR] ONNX model not found at: $ONNX"
    echo "        Run python export/export_onnx.py first to generate it."
    exit 1
fi

mkdir -p "$(dirname "$ENGINE")"

TRTEXEC="$(command -v trtexec || true)"
[[ -z "$TRTEXEC" && -x /usr/src/tensorrt/bin/trtexec ]] && TRTEXEC=/usr/src/tensorrt/bin/trtexec

echo "========================================================================"
echo "  🚀 ASTROx TensorRT Engine Build (Target Device Silicon Optimization)"
echo "========================================================================"
echo "  Source ONNX   : $ONNX"
echo "  Target Engine : $ENGINE"
echo "  Batch Size    : $BATCH"
echo "  Memory Pool   : ${WORKSPACE_MB} MB"
if [[ -f /etc/nv_tegra_release ]]; then
    echo "  Target System : NVIDIA Jetson ($(head -n1 /etc/nv_tegra_release | cut -d',' -f1))"
else
    echo "  Target System : Desktop Workstation ($(uname -m))"
fi
echo "========================================================================"

if [[ -n "$TRTEXEC" ]]; then
    echo "[TRT] Compiling via trtexec ($TRTEXEC)..."
    if [[ "$BATCH" -eq 2 ]]; then
        "$TRTEXEC" \
            --onnx="$ONNX" \
            --saveEngine="$ENGINE" \
            --fp16 \
            --minShapes=images:1x3x640x640 \
            --optShapes=images:2x3x640x640 \
            --maxShapes=images:2x3x640x640 \
            --memPoolSize=workspace:"${WORKSPACE_MB}"M
    else
        "$TRTEXEC" \
            --onnx="$ONNX" \
            --saveEngine="$ENGINE" \
            --fp16 \
            --minShapes=images:1x3x640x640 \
            --optShapes=images:1x3x640x640 \
            --maxShapes=images:1x3x640x640 \
            --memPoolSize=workspace:"${WORKSPACE_MB}"M
    fi
else
    echo "[TRT] trtexec not found; building via TensorRT Python API..."
    PYTHON_CMD="python3"
    if ! "$PYTHON_CMD" -c "import tensorrt" &>/dev/null; then
        if [[ -x "/home/astrox/miniconda3/envs/venv/bin/python" ]]; then
            PYTHON_CMD="/home/astrox/miniconda3/envs/venv/bin/python"
        fi
    fi
    "$PYTHON_CMD" - "$ONNX" "$ENGINE" "$WORKSPACE_MB" "$BATCH" <<'EOF'
import sys
import tensorrt as trt

onnx_path, engine_path, workspace_mb, batch_size = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
major = int(trt.__version__.split(".")[0])
flags = (1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)) if major < 10 else 0
network = builder.create_network(flags)
parser = trt.OnnxParser(network, logger)

with open(onnx_path, "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        sys.exit("[ERROR] ONNX parsing failed.")

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)

fp16_flag = getattr(trt.BuilderFlag, "FP16", None)
if fp16_flag is not None:
    config.set_flag(fp16_flag)

# Optimization profile for dynamic batching
profile = builder.create_optimization_profile()
profile.set_shape("images", (1, 3, 640, 640), (batch_size, 3, 640, 640), (batch_size, 3, 640, 640))
config.add_optimization_profile(profile)

plan = builder.build_serialized_network(network, config)
if plan is None:
    sys.exit("[ERROR] TensorRT engine build failed.")

with open(engine_path, "wb") as f:
    f.write(plan)
print(f"✓ Saved TensorRT engine to: {engine_path}")
EOF
fi

echo ""
echo "========================================================================"
echo "  ✓ TensorRT FP16 Engine compiled successfully!"
echo "  File: $ENGINE"
echo "========================================================================"
