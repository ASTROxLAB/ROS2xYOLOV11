#!/usr/bin/env python3
"""Export a YOLO-Seg-Root checkpoint to ONNX for TensorRT, at a square or camera-shaped input size.

Output in WEIGHTSxLAB/MODELxLAB/ (or --output):
    <name>.onnx       FP32 graph, opset 17: works with every TensorRT (8.5 Xavier, 10.x Orin, 11 desktop)
    <name>.fp16.onnx  (--fp16-onnx) FP16 weights, FP32 input / output: TensorRT 11+
    <name>.json       sidecar for the C++ code: input size, classes, variants, FP32 decode nodes

Inputs and outputs stay float32 in every variant, so ASTROxCORE runs all of them unchanged.
Build the engines on each device with ASTROxDEPLOYMENT/scripts/build_engine.sh.

Usage:
    python ASTROxPYTHON/ASTROxEXPORT_ONNX.py --weights MODEL.pt --imgsz 640 --name MODEL_640
    python ASTROxPYTHON/ASTROxEXPORT_ONNX.py --weights MODEL.pt --imgsz 640,480 --fp16-onnx --name MODEL_640x480
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "ASTROxMODEL" / "YOLO_SEG"))

from ASTROxBUILDER import ModelBuilder


def parse_imgsz(text: str) -> tuple[int, int]:
    """'640' → (640, 640); '640,480' → (640, 480) as (width, height), like a camera resolution."""
    parts = [int(v) for v in str(text).replace("x", ",").split(",")]
    if len(parts) not in (1, 2):
        raise SystemExit(f"--imgsz must be N or W,H, got {text}")
    w, h = parts * 2 if len(parts) == 1 else parts
    if w % 32 or h % 32:
        raise SystemExit(f"--imgsz sides must be multiples of 32, got {w}x{h}")
    return w, h


def fp32_decode_nodes(model_onnx) -> list[str]:
    """Find the nodes between the head's last convolutions and output0 (they stay FP32).

    DFL softmax and expectation, box decode, score sigmoid, root decode, concat. They hold pixel coordinates,
    which FP16 can only store in 0.5 px steps between 512 and 1023. Every convolution still runs in FP16.
    """
    graph = model_onnx.graph
    producer = {o: n for n in graph.node for o in n.output}
    weights = {i.name for i in graph.initializer}
    keep, seen, stack = [], set(), [graph.output[0].name]
    while stack:
        node = producer.get(stack.pop())
        if node is None or node.name in seen:
            continue
        seen.add(node.name)
        if node.op_type == "Conv" and "dfl" not in node.name.lower():     # a head convolution: the FP16 boundary
            continue
        keep.append(node.name)
        stack.extend(i for i in node.input if i not in weights)
    return keep


def convert_fp16(model_onnx, fp32_nodes: list[str]):
    """Convert an ONNX model to FP16 (float32 input / output) with modelopt, keeping the given nodes in FP32.

    Args:
        model_onnx: the FP32 ONNX model.
        fp32_nodes: names of the nodes to keep in FP32 (the decode tail).

    Returns:
        The FP16 ONNX model.

    Note:
        modelopt 0.47 can only keep whole op types in FP32 (that would keep every Sigmoid / Mul of the backbone in
        FP32), so this call patches the node lists that convert_to_f16 passes to PrecisionConverter.convert.
    """
    from modelopt.onnx.autocast import convert_to_f16
    from modelopt.onnx.autocast.precisionconverter import PrecisionConverter
    keep, original = set(fp32_nodes), PrecisionConverter.convert

    def convert(self, high_precision_nodes, low_precision_nodes):
        return original(self, list(high_precision_nodes) + [n for n in low_precision_nodes if n in keep],
                        [n for n in low_precision_nodes if n not in keep])

    PrecisionConverter.convert = convert
    try:
        return convert_to_f16(model_onnx, keep_io_types=True)
    finally:
        PrecisionConverter.convert = original


def export(weights, imgsz="640", opset=17, dynamic=False, output_dir=None, name=None, fp16_onnx=False,
           batch=1) -> Path:
    """Export one checkpoint; returns the path of the FP32 ONNX."""
    import onnx
    weights_path = Path(weights).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")
    w, h = parse_imgsz(imgsz)
    square = w == h
    size_tag = f"{w}" if square else f"{w}x{h}"

    out_dir = Path(output_dir) if output_dir else PROJECT_ROOT / "WEIGHTSxLAB" / "MODELxLAB"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Static batch 2 = both cameras in ONE TensorRT pass (the ROS 2 node and the C++ apps use it automatically)
    base = out_dir / (name or f"{weights_path.stem}_{size_tag}" + (f"_b{batch}" if batch > 1 else ""))

    model = ModelBuilder.build(weights_path=str(weights_path), device="cpu")
    nc = int(model.model.model[-1].nc)
    names = [model.astro_names[i] for i in sorted(model.astro_names)]
    trained_imgsz = model.astro_imgsz
    strides = [int(s) for s in model.model.model[-1].stride]       # (8, 16, 32), or (4, 8, 16, 32) with P2
    anchors = sum((w // s) * (h // s) for s in strides)
    print(f"[export] {weights_path} (trained at {trained_imgsz} px), classes {names}")
    print(f"[export] input {w}x{h} (WxH): {anchors} anchors (strides {strides}), proto {w // 4}x{h // 4}; "
          f"opset {opset}, dynamic {dynamic}, batch {batch}")
    print(f"[export] variants: fp32{' + fp16-onnx (TensorRT 11+)' if fp16_onnx else ''} → {base}.*")

    # FP32 ONNX (Ultralytics exporter, float32 input / output)
    start = time.time()
    exported = model.export(format="onnx", imgsz=[h, w], batch=batch, opset=opset, simplify=True, dynamic=dynamic,
                            half=False, device="cpu")
    fp32_path = base.with_suffix(".onnx")
    if Path(exported).resolve() != fp32_path.resolve():
        shutil.move(str(exported), str(fp32_path))
    print(f"  ✓ {fp32_path} ({fp32_path.stat().st_size / 2**20:.1f} MB, {time.time() - start:.1f}s)")
    variants = {"fp32": fp32_path.name}
    fp32_nodes = fp32_decode_nodes(onnx.load(str(fp32_path)))   # also used by build_engine.sh (TensorRT < 11 + --fp16)

    # FP16 ONNX for strongly typed TensorRT 11+ (which has no --fp16 builder flag)
    if fp16_onnx:
        fp16_path = base.with_name(base.name + ".fp16.onnx")
        print(f"[export] FP16 ONNX ({len(fp32_nodes)} decode nodes stay FP32) ...")
        onnx.save(convert_fp16(onnx.load(str(fp32_path)), fp32_nodes), str(fp16_path))
        print(f"  ✓ {fp16_path} ({fp16_path.stat().st_size / 2**20:.1f} MB)")
        variants["fp16"] = fp16_path.name

    sidecar = base.with_suffix(".json")
    sidecar.write_text(json.dumps({
        "imgsz": w if square else [w, h], "batch": batch, "trained_imgsz": trained_imgsz, "nc": nc, "names": names,
        "opset": opset, "dynamic": dynamic, "weights": str(weights_path), "variants": variants,
        "io": "float32 input 'images' [1,3,H,W]; output0 [1,4+nc+32+2,A]; output1 [1,32,H/4,W/4]",
        "fp32_nodes": fp32_nodes,   # decode tail kept in FP32 in FP16 engines (build_engine.sh)
    }, indent=2))
    print(f"  ✓ {sidecar}")

    print("\nBuild the engine ON EACH DEVICE (an engine only runs on the GPU + TensorRT version that built it):")
    print(f"  scp {base}.* <user>@<jetson>:~/NVIDIAxLAB/WEIGHTSxLAB/MODELxLAB/")
    for precision in ("fp32", "fp16"):
        print(f"  PRECISION={precision:<4} ASTROxDEPLOYMENT/scripts/build_engine.sh WEIGHTSxLAB/MODELxLAB/{fp32_path.name}")
    print("  (build_engine.sh picks the .fp16 ONNX itself when the TensorRT version needs it)\n")
    return fp32_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Export YOLO-Seg-Root to ONNX for TensorRT FP32 / FP16")
    ap.add_argument("--weights", required=True, help="checkpoint .pt")
    ap.add_argument("--imgsz", default="640",
                    help="input size: N (square, e.g. 640) or W,H like the camera (e.g. 640,480 for 4:3); "
                         "multiples of 32")
    ap.add_argument("--batch", type=int, default=1, help="static batch (2 = both cameras in one pass)")
    ap.add_argument("--opset", type=int, default=17, help="ONNX opset (17 = highest for TensorRT 8.5 / JetPack 5)")
    ap.add_argument("--dynamic", action="store_true", help="dynamic batch / size axes (static is faster)")
    ap.add_argument("--output", default=None, help="output folder [WEIGHTSxLAB/MODELxLAB]")
    ap.add_argument("--name", default=None, help="output base name [<weights>_<N> or <weights>_<W>x<H>]")
    ap.add_argument("--fp16-onnx", action="store_true", help="also write an FP16 ONNX for TensorRT 11+")
    args = ap.parse_args()
    export(weights=args.weights, imgsz=args.imgsz, opset=args.opset, dynamic=args.dynamic,
           output_dir=args.output, name=args.name, fp16_onnx=args.fp16_onnx, batch=args.batch)


if __name__ == "__main__":
    main()
