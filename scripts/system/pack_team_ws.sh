#!/usr/bin/env bash
# Copy a clean standalone ros2_ws (without build/install/log or node_modules) for team handoff.
# Usage:
#   ./scripts/system/pack_team_ws.sh [output_dir]        # default: ../ros2_ws_team
#   ARCHIVE=1 ./scripts/system/pack_team_ws.sh           # also creates ../ros2_ws_team.tar.gz
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WS="$ROOT/ros2_ws"
OUT="${1:-$ROOT/../ros2_ws_team}"

mkdir -p "$WS/weights"
touch "$WS/weights/COLCON_IGNORE"
# git keeps the .xml but not its .bin (the weights): a model is only complete with both
if [[ ! -f "$WS/weights/ASTROx_b2.fp16.xml" || ! -f "$WS/weights/ASTROx_b2.fp16.bin" ]]; then
    "$ROOT/export/build_ov_xml.sh" "$ROOT/weights/ASTROx_b2.onnx" "$WS/weights/ASTROx_b2.fp16.xml"
fi
if [[ -f "$ROOT/weights/ASTROx.onnx" && ( ! -f "$WS/weights/ASTROx.fp16.xml" || ! -f "$WS/weights/ASTROx.fp16.bin" ) ]]; then
    "$ROOT/export/build_ov_xml.sh" "$ROOT/weights/ASTROx.onnx" "$WS/weights/ASTROx.fp16.xml"
fi

rm -rf "$OUT"
mkdir -p "$OUT/src" "$OUT/weights" "$OUT/videos"

rsync -a \
    --exclude 'node_modules/' \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --exclude 'build/' \
    "$WS/src/" "$OUT/src/"

rsync -a --exclude '*.engine' --exclude '*.stamp' "$WS/weights/" "$OUT/weights/"
for f in ASTROx.onnx ASTROx.fp16.onnx ASTROx.json ASTROx_b2.onnx ASTROx_b2.fp16.onnx ASTROx_b2.json; do
    if [[ -f "$ROOT/weights/$f" ]]; then
        cp -f "$ROOT/weights/$f" "$OUT/weights/$f"
    fi
done
rsync -a "$WS/videos/" "$OUT/videos/"
cp -f "$WS/README.md" "$WS/deploy.sh" "$OUT/"

echo "Team workspace exported to: $OUT"
du -sh "$OUT/src" "$OUT/weights" "$OUT/videos" "$OUT/README.md" "$OUT/deploy.sh"
if [[ "${ARCHIVE:-0}" == "1" ]]; then
    TAR="${OUT%/}.tar.gz"
    tar -C "$(dirname "$OUT")" -czf "$TAR" "$(basename "$OUT")"
    echo "Archive created: $TAR ($(du -h "$TAR" | cut -f1))"
fi
