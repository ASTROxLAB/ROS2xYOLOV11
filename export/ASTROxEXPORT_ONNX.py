#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  ⚡ ASTROxEXPORT_ONNX.PY — 4-HEAD ONNX EXPORT FOR TENSORRT FP32 / FP16 ⚡
# ─────────────────────────────────────────────────────────────────────────────
#  Logic  : Exports a YOLO11-Seg-Root checkpoint at a chosen input size (square N, or
#           rectangular W,H to match the camera, e.g. 640,480 for a 4:3 view) to
#             <name>.onnx       FP32 graph, opset 17 — every TensorRT (8.5 Xavier,
#                               10.x Orin, 11 desktop); FP32 or --fp16 engines
#             <name>.fp16.onnx  FP16 weights / FP32 I/O — TensorRT 11+ only, where
#                               precision follows the ONNX (strongly typed)
#             <name>.json       sidecar: imgsz, classes, variants (read by C++)
#           Model inputs/outputs stay float32 in every variant, so ASTROxCORE runs
#           all of them unchanged. Engines are built per device by
#           ASTROxDEPLOYMENT/scripts/build_engine.sh.
#  Goal   : One checkpoint → engines for Orin Nano / Orin NX / AGX Xavier at
#           their own input size and precision.
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

_THIS = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS.parent
_MODEL_DIR = _PROJECT_ROOT / "ASTROxMODEL" / "YOLO_SEG"  # model code (ASTROxCONFIG, ASTROxUTILS) + training runs
for _p in [str(_MODEL_DIR), str(_PROJECT_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ASTROxUTILS import ModelBuilder


def parse_imgsz(text) -> tuple[int, int]:
    """'640' → (640, 640); '640,480' → (640, 480) as (width, height), the camera convention."""
    parts = [int(v) for v in str(text).replace("x", ",").split(",")]
    if len(parts) not in (1, 2):
        raise SystemExit(f"--imgsz must be N or W,H, got {text}")
    w, h = parts * 2 if len(parts) == 1 else parts
    if w % 32 or h % 32:
        raise SystemExit(f"--imgsz sides must be multiples of 32, got {w}x{h}")
    return w, h


def export(weights, imgsz=640, opset=17, dynamic=False, output_dir=None, name=None,
           fp16_onnx=False, batch=1):
    weights_path = Path(weights).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint weights not found: {weights_path}")
    w, h = parse_imgsz(imgsz)
    square = w == h
    size_tag = f"{w}" if square else f"{w}x{h}"

    out_dir = Path(output_dir) if output_dir else _PROJECT_ROOT / "WEIGHTSxLAB" / "MODELxLAB"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Static batch 2 = both cameras in ONE TensorRT pass (ROS 2 node / C++ apps use it automatically)
    base = out_dir / (name or f"{weights_path.stem}_{size_tag}" + (f"_b{batch}" if batch > 1 else ""))

    model = ModelBuilder.build(weights_path=str(weights_path), device="cpu")
    nc = int(model.model.model[-1].nc)
    names = [model.astro_names[i] for i in sorted(model.astro_names)]
    trained_imgsz = model.astro_imgsz

    print("\n" + "=" * 76)
    print("       📦 YOLO11-Seg-Root ONNX Export (TensorRT FP32 / FP16)")
    print("=" * 76)
    print(f"  Weights            : {weights_path}  (trained at {trained_imgsz}px)")
    strides = [int(s) for s in model.model.model[-1].stride]           # (8, 16, 32) or (4, 8, 16, 32) for P2
    print(f"  Input Resolution   : {w}x{h} (WxH)  → {sum((w // s) * (h // s) for s in strides)} anchors "
          f"(strides {strides}), proto {w // 4}x{h // 4}")
    print(f"  Classes ({nc})        : {names}")
    print(f"  Opset / Dynamic    : {opset} / {dynamic}")
    print(f"  Variants           : fp32{' + fp16-onnx (TRT 11+)' if fp16_onnx else ''}")
    print(f"  Output Base        : {base}")
    print("=" * 76 + "\n")

    # ── FP32 ONNX (Ultralytics exporter, float32 I/O) ──
    t0 = time.time()
    print("[export] FP32 ONNX ...")
    exported = model.export(format="onnx", imgsz=[h, w], batch=batch, opset=opset, simplify=True, dynamic=dynamic,
                            half=False, device="cpu")
    fp32_path = base.with_suffix(".onnx")
    if Path(exported).resolve() != fp32_path.resolve():
        shutil.move(str(exported), str(fp32_path))
    print(f"  ✓ {fp32_path} ({fp32_path.stat().st_size / 2**20:.1f} MB, {time.time() - t0:.1f}s)")
    variants = {"fp32": fp32_path.name}

    # ── FP16 ONNX for strongly-typed TensorRT 11+ (no --fp16 builder flag there) ──
    if fp16_onnx:
        import onnx
        from modelopt.onnx.autocast import convert_to_f16
        fp16_path = base.with_name(base.name + ".fp16.onnx")
        print("[export] FP16 ONNX (float32 I/O, TensorRT 11+) ...")
        onnx.save(convert_to_f16(onnx.load(str(fp32_path)), keep_io_types=True), str(fp16_path))
        print(f"  ✓ {fp16_path} ({fp16_path.stat().st_size / 2**20:.1f} MB)")
        variants["fp16"] = fp16_path.name

    sidecar = base.with_suffix(".json")
    sidecar.write_text(json.dumps({
        "imgsz": w if square else [w, h], "batch": batch, "trained_imgsz": trained_imgsz, "nc": nc, "names": names, "opset": opset,
        "dynamic": dynamic, "weights": str(weights_path), "variants": variants,
        "io": "float32 input 'images' [1,3,H,W]; output0 [1,4+nc+32+2,A]; output1 [1,32,H/4,W/4]",
    }, indent=2))
    print(f"  ✓ {sidecar}")

    print("\n" + "=" * 76)
    print("  🚀 Build the engine ON EACH DEVICE (engines are tied to GPU + TensorRT version):")
    print("=" * 76)
    print(f"  scp {base}.* <user>@<jetson>:~/NVIDIAxLAB/WEIGHTSxLAB/MODELxLAB/")
    for prec in ("fp32", "fp16"):
        print(f"  PRECISION={prec:<4} ASTROxDEPLOYMENT/scripts/build_engine.sh WEIGHTSxLAB/MODELxLAB/{fp32_path.name}")
    print("  (build_engine.sh picks the .fp16 sibling ONNX itself when the TensorRT version needs it)")
    print("=" * 76 + "\n")
    return fp32_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLO11-Seg-Root to ONNX for TensorRT FP32/FP16")
    parser.add_argument("--weights", type=str, required=True, help="Checkpoint .pt")
    parser.add_argument("--imgsz", type=str, default="640",
                        help="Input size: N (square, e.g. 640 / 960) or W,H to match the camera (e.g. 640,480 for 4:3); "
                             "multiples of 32")
    parser.add_argument("--batch", type=int, default=1, help="Static batch (2 = dual camera in one pass)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset (17 = max for TensorRT 8.5 / JetPack 5)")
    parser.add_argument("--dynamic", action="store_true", help="Dynamic batch/spatial axes (static is faster)")
    parser.add_argument("--output", type=str, default=None, help="Output directory (default WEIGHTSxLAB/MODELxLAB)")
    parser.add_argument("--name", type=str, default=None, help="Output base name (default <weights>_<N> or _<W>x<H>)")
    parser.add_argument("--fp16-onnx", action="store_true", help="Also write an FP16 ONNX for TensorRT 11+")
    args = parser.parse_args()

    export(weights=args.weights, imgsz=args.imgsz, opset=args.opset, dynamic=args.dynamic,
           output_dir=args.output, name=args.name, fp16_onnx=args.fp16_onnx, batch=args.batch)
