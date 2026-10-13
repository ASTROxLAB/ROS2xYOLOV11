"""
export.py — Export YOLO11s-Seg-Root Model to ONNX and TensorRT Engine.
=====================================================================
Exports the 4-head multi-task model (Box, Mask, Cls, Root Point) to:
  - ONNX (Opset 13/17, constant folding, graph simplification)
  - TensorRT Engine (FP16 optimized for Jetson Xavier / Orin / RTX GPUs)

Usage:
    # 1. Export the final model to an FP32 ONNX (opset 17: readable by TensorRT 8.5 on
    #    JetPack 5 / Xavier and TensorRT 10 on JetPack 6 / Orin) -> WEIGHTSxLAB/onnx/best.onnx
    python ASTROxPYTHON/ASTROxEXPORT_ONNX.py --weights WEIGHTSxLAB/MODELxLAB/best.pt

    # 2. Export with FP16 precision:
    python ASTROxPYTHON/ASTROxEXPORT_ONNX.py --weights WEIGHTSxLAB/MODELxLAB/best.pt --half

    # 3. Direct TensorRT compilation (if trtexec is available):
    python ASTROxPYTHON/ASTROxEXPORT_ONNX.py --weights WEIGHTSxLAB/MODELxLAB/best.pt --trt
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import torch

_THIS = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS.parent

for _p in [str(_THIS), str(_THIS / "models"), str(_THIS / "utils"), str(_PROJECT_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from ASTROxCONFIG import cfg
except ImportError:
    try:
        from config import cfg
    except ImportError:
        cfg = None

try:
    from ASTROxUTILS import ModelBuilder
except ImportError:
    try:
        from utils.ASTROxUTILS import ModelBuilder
    except ImportError:
        from ASTROxUTILS import ModelBuilder


def export(
    weights: str,
    imgsz: int = 640,
    opset: int = 17,
    device: str = "cpu",
    half: bool = False,
    dynamic: bool = False,
    output_dir: str = None,
    compile_trt: bool = False,
) -> Path:
    weights_path = Path(weights).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint weights not found: {weights_path}")

    out_dir = Path(output_dir) if output_dir else _PROJECT_ROOT / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 76)
    print("       📦 YOLO11s-Seg-Root High-Performance Model Export")
    print("=" * 76)
    print(f"  Weights Checkpoint : {weights_path}")
    print(f"  Input Resolution   : {imgsz}x{imgsz}")
    print(f"  Target Device      : {device.upper()}")
    print(f"  Opset Version      : {opset}")
    print(f"  Half Precision     : {half}")
    print(f"  Dynamic Axes       : {dynamic} (False is optimal for TensorRT)")
    print(f"  Output Directory   : {out_dir}")
    print("=" * 76 + "\n")

    # 1. Build Model
    dev_str = "cpu" if device == "cpu" else (f"cuda:{device}" if str(device).isdigit() else device)
    model = ModelBuilder.build(weights_path=str(weights_path), device=dev_str, model_scale=cfg.MODEL_SCALE)

    if half and "cuda" in dev_str:
        model.model.half()

    # 2. Export to ONNX via Ultralytics engine
    t0 = time.time()
    print("[1/2] Exporting architecture and weights to ONNX format...")
    exported_file = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        simplify=True,
        dynamic=dynamic,
        half=half,
        device=dev_str,
    )

    # Ultralytics places exported onnx next to the yaml or weights. Move to output_dir.
    dest_onnx = out_dir / f"{weights_path.stem}.onnx"
    if Path(exported_file).resolve() != dest_onnx.resolve():
        shutil.move(str(exported_file), str(dest_onnx))

    export_time = time.time() - t0
    file_size_mb = dest_onnx.stat().st_size / (1024 * 1024)

    print(f"✓ ONNX export successful in {export_time:.2f}s!")
    print(f"  Saved ONNX model : {dest_onnx} ({file_size_mb:.2f} MB)")

    # 3. Optional TensorRT Compilation
    engine_file = out_dir / f"{weights_path.stem}_fp16.engine"
    if compile_trt:
        print("\n[2/2] Compiling ONNX to TensorRT Engine (FP16)...")
        trtexec_bin = shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"
        if os.path.exists(trtexec_bin) or shutil.which("trtexec"):
            cmd = [
                trtexec_bin,
                f"--onnx={dest_onnx}",
                f"--saveEngine={engine_file}",
                "--fp16",
                "--memPoolSize=workspace:4096M",
            ]
            print(f"  Executing: {' '.join(cmd)}")
            res = subprocess.run(cmd)
            if res.returncode == 0:
                print(f"✓ TensorRT Engine successfully compiled: {engine_file}")
            else:
                print(f"⚠️ trtexec failed with return code {res.returncode}.")
        else:
            print(f"⚠️ trtexec not found on this host system. Run conversion command on Jetson.")

    # 4. Deployment Instructions
    print("\n" + "=" * 76)
    print("  🚀 Edge Deployment Guide (NVIDIA Jetson AGX Xavier / Jetson Orin):")
    print("=" * 76)
    print(f"  1. Copy the ONNX model to your Jetson target:")
    print(f"     scp {dest_onnx} <user>@<jetson_ip>:~/deploy/\n")
    print(f"  2. Build TensorRT FP16 Engine with Hardware Acceleration:")
    print(f"     trtexec \\")
    print(f"       --onnx={dest_onnx.name} \\")
    print(f"       --saveEngine={dest_onnx.stem}_fp16.engine \\")
    print(f"       --fp16 \\")
    print(f"       --memPoolSize=workspace:4096M \\")
    print(f"       --builderOptimizationLevel=5\n")
    print(f"  3. Benchmark TensorRT Latency:")
    print(f"     trtexec --loadEngine={dest_onnx.stem}_fp16.engine --warmUp=200 --iterations=1000")
    print("=" * 76 + "\n")

    return dest_onnx


_WEIGHT_CANDIDATES = [
    _PROJECT_ROOT / "weights" / "best.pt",
    _PROJECT_ROOT / "weights" / "best_root_high_acc.pt",
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLO11s-Seg-Root Model")
    parser.add_argument(
        "--weights",
        type=str,
        default=str(next((p for p in _WEIGHT_CANDIDATES if p.exists()), _WEIGHT_CANDIDATES[-1])),
        help="Path to .pt weights file",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (17 = max for TensorRT 8.5 / JetPack 5)")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or 0)")
    parser.add_argument("--half", action="store_true", help="FP16 half-precision export")
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic batch/input axes")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--trt", action="store_true", help="Compile TensorRT engine via trtexec")
    args = parser.parse_args()

    export(
        weights=args.weights,
        imgsz=args.imgsz,
        opset=args.opset,
        device=args.device,
        half=args.half,
        dynamic=args.dynamic,
        output_dir=args.output,
        compile_trt=args.trt,
    )
