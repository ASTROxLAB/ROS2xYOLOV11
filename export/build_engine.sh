#!/usr/bin/env bash
# Build a TensorRT engine on this machine from an ONNX made by export/convert_onnx.py.
# The batch size is in the ONNX: ASTROx.onnx = 1, ASTROx_b2.onnx = 2.
#
# Usage: [PRECISION=fp16|fp32] [WORKSPACE_MB=2048] ./export/build_engine.sh <model>.onnx [<out>.engine]
#   fp32: <model>.onnx
#   fp16: <model>.onnx with --fp16 (TensorRT 8.5 / 10 on JetPack),
#         or <model>.fp16.onnx, strongly typed (TensorRT 11+, export with --fp16-onnx)
#
#   PRECISION=fp16 ./export/build_engine.sh weights/ASTROx_b2.onnx weights/ASTROx_b2.fp16.engine
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ONNX="${1:-$ROOT/weights/ASTROx.onnx}"
PRECISION="$(echo "${PRECISION:-fp16}" | tr '[:upper:]' '[:lower:]')"
if [[ -z "${WORKSPACE_MB:-}" ]]; then
    WORKSPACE_MB=2048
    if [[ -f /etc/nv_tegra_release ]] && awk '/^MemTotal:/ {exit ($2 < 7000000 ? 0 : 1)}' /proc/meminfo 2>/dev/null; then
        WORKSPACE_MB=1024
    fi
fi
find_trt_python() {
    (
        shopt -s nullglob
        local cand
        local -a cands=(
            "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}"
            "${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}"
            python3
            "$HOME/.cache/astro_trt/venv/bin/python"
            "$HOME/.cache/astro_bench/venv/bin/python"
            "$HOME"/.venvs/*/bin/python
            "$HOME"/miniconda3/envs/*/bin/python
            "$HOME"/miniforge3/envs/*/bin/python
            "$HOME"/mambaforge/envs/*/bin/python
            "$HOME"/anaconda3/envs/*/bin/python
            "$HOME"/miniconda3/bin/python
            "$HOME"/miniforge3/bin/python
        )
        for cand in "${cands[@]}"; do
            [[ -n "$cand" ]] || continue
            if [[ "$cand" == */* ]]; then
                [[ -x "$cand" ]] || continue
            else
                command -v "$cand" >/dev/null 2>&1 || continue
                cand="$(command -v "$cand")"
            fi
            if "$cand" -c "import tensorrt" >/dev/null 2>&1; then
                echo "$cand"
                exit 0
            fi
        done
        exit 1
    )
}

if [[ -z "${PYTHON:-}" ]]; then
    PYTHON="$(find_trt_python || true)"
    PYTHON="${PYTHON:-python3}"
fi
if _trt_dirs="$("$PYTHON" -c "
import importlib.util, pathlib
s = importlib.util.find_spec('tensorrt_libs')
if s and s.origin:
    d = pathlib.Path(s.origin).parent
    print(d)
    nv = d.parent / 'nvidia'
    if nv.is_dir():
        for sub in sorted(nv.glob('*/lib')):
            if sub.is_dir():
                print(sub)
" 2>/dev/null || true)" && [[ -n "$_trt_dirs" ]]; then
    while IFS= read -r _d; do
        [[ -n "$_d" && -d "$_d" && ":${LD_LIBRARY_PATH:-}:" != *":$_d:"* ]] && LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$_d"
    done <<< "$_trt_dirs"
    export LD_LIBRARY_PATH
fi
case "$PRECISION" in fp32|fp16) ;; *) echo "[engine] PRECISION must be fp32 or fp16 (got '$PRECISION')"; exit 1 ;; esac

# Base name without a precision suffix: ASTROx_b2.fp16.onnx -> ASTROx_b2
BASE="${ONNX%.onnx}"; BASE="${BASE%.fp16}"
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
esac

if [[ ! -f "$SRC" ]]; then
    if [[ "$PRECISION" == "fp16" ]] && (( STRONGLY_TYPED )) && [[ -f "$BASE.onnx" ]]; then
        if "$PYTHON" -c "import onnx, modelopt" >/dev/null 2>&1; then
            echo "[engine] Generating $SRC for strongly-typed TensorRT $TRT_MAJOR (FP32 decode tail)..."
            PYTHONDONTWRITEBYTECODE=1 "$PYTHON" - "$BASE.onnx" "$SRC" "$ROOT/export/models" <<'EOF'
import sys
import onnx
sys.path.insert(0, sys.argv[3])
from onnx_builder import convert_fp16, fp32_decode_nodes
m = onnx.load(sys.argv[1])
onnx.save(convert_fp16(m, fp32_decode_nodes(m)), sys.argv[2])
EOF
        else
            echo "[engine] Warning: $SRC not found and modelopt unavailable; building strongly-typed engine from FP32 ONNX ($BASE.onnx)."
            SRC="$BASE.onnx"
        fi
    else
        echo "[engine] ONNX not found: $SRC"
        case "$PRECISION" in
            fp16) (( STRONGLY_TYPED )) && echo "         TensorRT $TRT_MAJOR needs an FP16 ONNX: ... --fp16-onnx" ;;
            *)    echo "         Export it: python export/convert_onnx.py --weights <ckpt> --imgsz <N> --output weights" ;;
        esac
        exit 1
    fi
fi
(( STRONGLY_TYPED )) && FLAGS+=(--stronglyTyped)

mkdir -p "$(dirname "$ENGINE")"
echo "TensorRT $TRT_MAJOR, $PRECISION (strongly typed: $STRONGLY_TYPED)"
echo "  $SRC -> $ENGINE"
echo "  flags: ${FLAGS[*]:-none}, workspace ${WORKSPACE_MB} MB"
if [[ -f /etc/nv_tegra_release ]]; then
    echo "  Jetson: $(head -n1 /etc/nv_tegra_release | cut -d',' -f1)"
fi
echo "This takes a few minutes. The engine only works on this GPU and TensorRT version."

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
if strongly:  # TensorRT 11+: precision follows the ONNX tensor types (FP32 / FP16 ONNX)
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
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
plan = builder.build_serialized_network(network, config)
if plan is None:
    sys.exit("[engine] TensorRT engine build failed")
with open(engine_path, "wb") as f:
    f.write(plan)
inp = network.get_input(0)
print(f"[engine] Saved {engine_path} (TensorRT {trt.__version__}, {precision}, input {tuple(inp.shape)})")
EOF
fi

if [[ -f "$BASE.json" && "$BASE.json" != "${ENGINE%.*}.json" ]]; then
    cp -f "$BASE.json" "${ENGINE%.*}.json"
fi

echo "Engine ready: $ENGINE"
