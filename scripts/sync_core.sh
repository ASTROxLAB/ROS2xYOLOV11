#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
#  Refresh the vendored copy ros2_ws/src/astro_core from the canonical
#  NVIDIAxLAB/ASTROxCORE (only needed for standalone bundles; normal builds use
#  the canonical core directly). Prints the source commit for traceability.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORE="${1:-$ROOT/../NVIDIAxLAB/ASTROxCORE}"
DST="$ROOT/ros2_ws/src/astro_core"
[[ -f "$CORE/CMakeLists.txt" ]] || { echo "[sync] ASTROxCORE not found at $CORE"; exit 1; }
rsync -a --delete --exclude 'build/' "$CORE/" "$DST/"
REV="$(git -C "$CORE" rev-parse --short HEAD 2>/dev/null || echo unknown)"
DIRTY="$(git -C "$CORE" status --porcelain -- . 2>/dev/null | head -c1)"
echo "$REV${DIRTY:+ (+uncommitted changes)}  synced $(date -Iseconds)" > "$DST/SYNCED_FROM"
echo "[sync] $CORE -> $DST ($(cat "$DST/SYNCED_FROM"))"
