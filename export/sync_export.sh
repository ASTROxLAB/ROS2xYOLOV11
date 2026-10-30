#!/usr/bin/env bash
# ==============================================================================
# sync_export.sh — refresh the ONNX-export stack in export/ from the main training
# workspace (NVIDIAxLAB), the same idea as scripts/sync_core.sh for the C++ core.
# Copies the CORRECT, architecture-aware exporter + its deps so export/export_onnx.py
# natively handles the current ASTROx model (binary / P2), not just the legacy 4-class.
#
# Usage:  ./export/sync_export.sh [path/to/NVIDIAxLAB]
# ==============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${1:-$ROOT/../NVIDIAxLAB}"
DST="$ROOT/export"
MODEL="$SRC/ASTROxMODEL/YOLO_SEG"
PY="$SRC/ASTROxPYTHON"

[[ -f "$PY/ASTROxEXPORT_ONNX.py" ]] || { echo "[sync-export] not found: $PY/ASTROxEXPORT_ONNX.py (pass NVIDIAxLAB path)"; exit 1; }

for f in "$PY/ASTROxEXPORT_ONNX.py" "$MODEL/ASTROxBUILDER.py" "$MODEL/ASTROxCONFIG.py" "$MODEL/ASTROxMODULES.py"; do
    [[ -f "$f" ]] || { echo "[sync-export] missing: $f"; exit 1; }
    cp -f "$f" "$DST/"
done
cp -f "$MODEL"/YOLO_SEG*.yaml "$DST/"
rm -f "$DST/ASTROxUTILS.py"   # replaced by ASTROxBUILDER.py (2026-10-29)
rm -f "$DST/YOLO_SEG_BINARY_P2_TGHWD.yaml"   # TG-HWD removed (2026-10-30)

REV="$(git -C "$SRC" rev-parse --short HEAD 2>/dev/null || echo unknown)"
DIRTY="$(git -C "$SRC" status --porcelain -- ASTROxPYTHON ASTROxMODEL 2>/dev/null | head -c1)"
echo "$REV${DIRTY:+ (+uncommitted changes)}  synced $(date -Iseconds)" > "$DST/EXPORT_SYNCED_FROM"
echo "[sync-export] $SRC -> $DST/"
echo "[sync-export]   ASTROxEXPORT_ONNX.py + ASTROxBUILDER.py + ASTROxCONFIG.py + ASTROxMODULES.py + YOLO_SEG*.yaml"
echo "[sync-export]   ($(cat "$DST/EXPORT_SYNCED_FROM"))"
echo "[sync-export] Run it via:  python export/export_onnx.py --weights <ckpt> --imgsz 640 [--batch 2] [--fp16-onnx] --output weights"
