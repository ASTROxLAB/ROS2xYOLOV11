#!/usr/bin/env bash
# Pack the ROS-free benchmark (FPS, Watts, °C) into ONE file, with the models and the field videos inside.
#   ./scripts/system/pack_onefile.sh [out.pyz]      # default: ../bench_device.pyz next to the repo
# Then anywhere with Python 3:  python3 bench_device.pyz --device all --seconds 60
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$(realpath -m "${1:-$ROOT/../bench_device.pyz}")"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

cp "$ROOT"/scripts/vision/{bench_device,device_setup,model_runner,openvino_run,tensorrt_run,your_program}.py "$BUILD/"
cp "$ROOT"/ros2_ws/src/astro_console/astro_console/{bench_runner,host_sensors}.py "$BUILD/"
mkdir -p "$BUILD/data"
cp "$ROOT"/ros2_ws/weights/ASTROx{,_b2}.fp16.{xml,bin} "$ROOT"/weights/ASTROx{,_b2}.onnx \
   "$ROOT"/ros2_ws/videos/field_{left,right}.mp4 "$BUILD/data/"
for f in ASTROx.fp16.onnx ASTROx_b2.fp16.onnx; do
    [[ -f "$ROOT/weights/$f" ]] && cp "$ROOT/weights/$f" "$BUILD/data/"
done
printf 'import sys\n\nimport bench_device\n\nsys.exit(bench_device.main())\n' > "$BUILD/__main__.py"

mkdir -p "$(dirname "$OUT")"
python3 -m zipapp "$BUILD" --output "$OUT" --python "/usr/bin/env python3"
echo "One file: $OUT ($(du -h "$OUT" | cut -f1))"
echo "Run it with Python 3:  python3 $(basename "$OUT") --help"
