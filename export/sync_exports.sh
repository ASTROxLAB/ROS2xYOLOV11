#!/usr/bin/env bash
# Copy the ONNX exporter, model modules, and architecture YAMLs from NVIDIAxLAB into
# export/models/ and export/configs/ with uniform 12-char snake_case names.
# Usage: ./export/sync_exports.sh [path/to/NVIDIAxLAB]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${1:-$ROOT/../NVIDIAxLAB}"
DST="$ROOT/export"
MODEL="$SRC/ASTROxMODEL/YOLO_SEG"
PY="$SRC/ASTROxPYTHON"

[[ -f "$PY/ASTROxEXPORT_ONNX.py" ]] || { echo "[sync-exports] not found: $PY/ASTROxEXPORT_ONNX.py (pass NVIDIAxLAB path)"; exit 1; }

for f in \
    "$PY/ASTROxEXPORT_ONNX.py" \
    "$MODEL/ASTROxBUILDER.py" \
    "$MODEL/ASTROxCONFIG.py" \
    "$MODEL/ASTROxMODULES.py" \
    "$MODEL/YOLO_SEG.yaml" \
    "$MODEL/YOLO_SEG_BINARY.yaml" \
    "$MODEL/YOLO_SEG_BINARY_LEGACY.yaml" \
    "$MODEL/YOLO_SEG_BINARY_P2.yaml" \
    "$MODEL/YOLO_SEG_BINARY_P2_SPD.yaml"; do
    [[ -f "$f" ]] || { echo "[sync-exports] missing: $f"; exit 1; }
done

mkdir -p "$DST/configs" "$DST/models"

cp -f "$MODEL/YOLO_SEG.yaml"               "$DST/configs/arch_cls4_p3.yaml"
cp -f "$MODEL/YOLO_SEG_BINARY.yaml"        "$DST/configs/arch_bin2_p3.yaml"
cp -f "$MODEL/YOLO_SEG_BINARY_LEGACY.yaml" "$DST/configs/arch_old2_p3.yaml"
cp -f "$MODEL/YOLO_SEG_BINARY_P2.yaml"     "$DST/configs/arch_bin2_p2.yaml"
cp -f "$MODEL/YOLO_SEG_BINARY_P2_SPD.yaml" "$DST/configs/arch_spd2_p2.yaml"

cp -f "$MODEL/ASTROxMODULES.py"     "$DST/models/yolo_modules.py"
cp -f "$MODEL/ASTROxCONFIG.py"      "$DST/models/yolo_configs.py"
cp -f "$MODEL/ASTROxBUILDER.py"     "$DST/models/yolo_builder.py"
cp -f "$PY/ASTROxEXPORT_ONNX.py"    "$DST/models/onnx_builder.py"

python3 - "$DST" <<'EOF'
import sys
from pathlib import Path

dst = Path(sys.argv[1])
models = dst / "models"
configs = dst / "configs"

for yml_name in ("arch_bin2_p2.yaml", "arch_spd2_p2.yaml"):
    p = configs / yml_name
    txt = p.read_text()
    txt = txt.replace("YOLO_SEG_BINARY_P2.yaml", "arch_bin2_p2.yaml")
    txt = txt.replace("YOLO_SEG_BINARY.yaml", "arch_bin2_p3.yaml")
    p.write_text(txt)

cfg_file = models / "yolo_configs.py"
cfg_txt = cfg_file.read_text()
cfg_txt = cfg_txt.replace('_THIS / "YOLO_SEG.yaml"', '_THIS.parent / "configs" / "arch_cls4_p3.yaml"')
cfg_file.write_text(cfg_txt)

mod_file = models / "yolo_modules.py"
mod_txt = mod_file.read_text()
mod_txt = mod_txt.replace(
    "Checkpoints pickle these classes by name (ASTROxMODULES.<class>): do not rename them.",
    "Checkpoints pickle these classes by name; yolo_builder aliases ASTROxMODULES and modules in sys.modules.",
)
mod_file.write_text(mod_txt)

bld_file = models / "yolo_builder.py"
bld_txt = bld_file.read_text()
bld_txt = bld_txt.replace("from ASTROxCONFIG import", "from yolo_configs import")
bld_txt = bld_txt.replace("import ASTROxMODULES", "import yolo_modules")
bld_txt = bld_txt.replace("from ASTROxMODULES import", "from yolo_modules import")
bld_txt = bld_txt.replace(
    'sys.modules.setdefault("modules", ASTROxMODULES)',
    'sys.modules.setdefault("ASTROxMODULES", yolo_modules)\nsys.modules.setdefault("modules", yolo_modules)',
)
bld_txt = bld_txt.replace(
    'sys.modules["modules"] = ASTROxMODULES',
    'sys.modules["ASTROxMODULES"] = yolo_modules\n        sys.modules["modules"] = yolo_modules',
)
bld_txt = bld_txt.replace("getattr(ASTROxMODULES, name)", "getattr(yolo_modules, name)")
bld_txt = bld_txt.replace(
    'yaml_name = f"YOLO_SEG_BINARY_P2_{down.upper()}.yaml"',
    'yaml_name = f"arch_{down.lower()}2_p2.yaml"',
)
bld_txt = bld_txt.replace('str(_THIS / yaml_name)', 'str(_THIS.parent / "configs" / yaml_name)')
bld_txt = bld_txt.replace('"YOLO_SEG_BINARY_P2.yaml"', '"arch_bin2_p2.yaml"')
bld_txt = bld_txt.replace('(YOLO_SEG_BINARY_P2.yaml)', '(arch_bin2_p2.yaml)')
bld_txt = bld_txt.replace('str(_THIS / "arch_bin2_p2.yaml")', 'str(_THIS.parent / "configs" / "arch_bin2_p2.yaml")')
bld_txt = bld_txt.replace('str(_THIS / "YOLO_SEG_BINARY.yaml")', 'str(_THIS.parent / "configs" / "arch_bin2_p3.yaml")')
bld_txt = bld_txt.replace('str(_THIS / "YOLO_SEG_BINARY_LEGACY.yaml")', 'str(_THIS.parent / "configs" / "arch_old2_p3.yaml")')
bld_file.write_text(bld_txt)

exp_file = models / "onnx_builder.py"
exp_txt = exp_file.read_text()
exp_txt = exp_txt.replace("PROJECT_ROOT = Path(__file__).resolve().parents[1]", "PROJECT_ROOT = Path(__file__).resolve().parents[2]")
exp_txt = exp_txt.replace(
    'sys.path.insert(0, str(PROJECT_ROOT / "ASTROxMODEL" / "YOLO_SEG"))',
    "sys.path.insert(0, str(Path(__file__).resolve().parent))",
)
exp_txt = exp_txt.replace("from ASTROxBUILDER import ModelBuilder", "from yolo_builder import ModelBuilder")
exp_txt = exp_txt.replace("ASTROxDEPLOYMENT/scripts/build_engine.sh", "./export/build_engine.sh")
exp_txt = exp_txt.replace("ASTROxPYTHON/ASTROxEXPORT_ONNX.py", "export/convert_onnx.py")
exp_file.write_text(exp_txt)
EOF

REV="$(git -C "$SRC" rev-parse --short HEAD 2>/dev/null || echo unknown)"
DIRTY="$(git -C "$SRC" status --porcelain -- ASTROxPYTHON ASTROxMODEL 2>/dev/null | head -c1)"
echo "$REV${DIRTY:+ (+uncommitted changes)}  synced $(date -Iseconds)" > "$DST/models/sync_version.txt"
echo "[sync-exports] $SRC -> $DST/{models,configs}/"
echo "[sync-exports]   ($(cat "$DST/models/sync_version.txt"))"
echo "[sync-exports] Run via:  python export/convert_onnx.py --weights <ckpt> --imgsz 640 [--batch 2] [--fp16-onnx] --output weights"
