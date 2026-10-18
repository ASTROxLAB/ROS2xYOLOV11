#!/usr/bin/env python3
# ─────────────────────────────────────────────────────────────────────────────
#  ⚡ ASTROxEXPORT_ONNX.PY — 4-HEAD ONNX EXPORT FOR TENSORRT FP32 / FP16 / INT8 ⚡
# ─────────────────────────────────────────────────────────────────────────────
#  Logic  : Exports a YOLO11-Seg-Root checkpoint at a chosen input size to
#             <name>.onnx       FP32 graph, opset 17 — every TensorRT (8.5 Xavier,
#                               10.x Orin, 11 desktop); FP32 or --fp16 engines
#             <name>.int8.onnx  explicit INT8 (symmetric Q/DQ, ONNX Runtime) calibrated
#                               on the dataset's extra/int8_calib.txt, opset 17 — all TensorRT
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
import contextlib
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import torch
from onnxruntime.quantization import CalibrationDataReader

_THIS = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS.parent
_MODEL_DIR = _PROJECT_ROOT / "ASTROxMODEL" / "YOLO_SEG"  # model code (ASTROxCONFIG, ASTROxUTILS) + training runs
for _p in [str(_MODEL_DIR), str(_PROJECT_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ASTROxUTILS import ModelBuilder, letterbox_tensor

_DEFAULT_CALIB = _PROJECT_ROOT / "DATAxLAB" / "astro_binary_v4" / "extra" / "int8_calib.txt"


class CalibReader(CalibrationDataReader):
    """Streams calibration images one at a time, so a large calibration set at 960 px never has to fit
    in RAM."""

    def __init__(self, paths, imgsz, input_name="images", batch=1):
        super().__init__()
        self.paths, self.imgsz, self.input_name, self.batch = list(paths), imgsz, input_name, batch
        self._it = iter(self.paths)

    def get_next(self):
        tensors = []
        for p in self._it:
            img = cv2.imread(str(p))
            if img is not None:
                # Same letterbox as ASTROxVAL / ASTROxCORE (shared implementation)
                tensors.append(letterbox_tensor(img, self.imgsz, "cpu")[0])
                if len(tensors) == self.batch:     # static batch-N graph: N images per calibration step
                    return {self.input_name: torch.cat(tensors).numpy()}
        return None

    def rewind(self):
        self._it = iter(self.paths)


class _ListReader(CalibrationDataReader):
    def __init__(self, items):
        super().__init__()
        self._it = iter(items)

    def get_next(self):
        return next(self._it, None)


@contextlib.contextmanager
def ort_calibration_patches(chunk: int = 4):
    """Two ONNX Runtime (1.18) quantization workarounds, active only during export:
    1. Histogram calibrators (entropy / percentile) keep every intermediate activation of every
       calibration image in RAM before histogramming — tens of GB at 960 px. Their histograms merge
       incrementally, so feed them `chunk` images at a time: identical method, bounded memory.
    2. adjust_tensor_ranges() unconditionally pins every Softmax output to [0, 1], raising when that
       tensor was never calibrated (C2PSA attention Softmax → Transpose, outside Conv/MatMul). Such a
       tensor is not quantized, so the update is skipped."""
    from onnxruntime.quantization.calibrate import HistogramCalibrater, TensorsData
    original_collect, original_setitem = HistogramCalibrater.collect_data, TensorsData.__setitem__

    def collect_data(self, data_reader):
        while True:
            batch = [x for x in (data_reader.get_next() for _ in range(chunk)) if x]
            if not batch:
                break
            original_collect(self, _ListReader(batch))
            if len(batch) < chunk:
                break

    def setitem(self, key, value):
        if key in self.data:
            original_setitem(self, key, value)

    HistogramCalibrater.collect_data, TensorsData.__setitem__ = collect_data, setitem
    try:
        yield
    finally:
        HistogramCalibrater.collect_data, TensorsData.__setitem__ = original_collect, original_setitem


def read_calib_list(calib_txt: Path, limit: int):
    root = calib_txt.parent
    paths = [root / line.strip() for line in calib_txt.read_text().splitlines() if line.strip()]
    paths = [p for p in paths if p.exists()]
    if not paths:
        raise SystemExit(f"No calibration images found from {calib_txt}")
    step = max(1, len(paths) // limit)          # even subsample keeps the domain balance of calib.txt
    return paths[::step][:limit]


def head_node_names(onnx_path: Path, head_idx: int):
    """Nodes of the multi-task head (box / class / mask / root branches + proto): kept in float so the
    regression outputs (box, root point) and mask coefficients do not lose INT8 resolution."""
    import onnx
    m = onnx.load(str(onnx_path), load_external_data=False)
    tag = f"/model.{head_idx}/"
    return [n.name for n in m.graph.node if tag in n.name]


def export(weights, imgsz=640, opset=17, dynamic=False, output_dir=None, name=None,
           int8=False, fp16_onnx=False, calib_txt=_DEFAULT_CALIB, calib_images=256, int8_head=False, batch=1):
    weights_path = Path(weights).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint weights not found: {weights_path}")
    if imgsz % 32:
        raise SystemExit(f"--imgsz must be a multiple of 32, got {imgsz}")

    out_dir = Path(output_dir) if output_dir else _PROJECT_ROOT / "WEIGHTSxLAB" / "MODELxLAB"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Static batch 2 = both cameras in ONE TensorRT pass (ROS 2 node / C++ apps use it automatically)
    base = out_dir / (name or f"{weights_path.stem}_{imgsz}" + (f"_b{batch}" if batch > 1 else ""))

    model = ModelBuilder.build(weights_path=str(weights_path), device="cpu")
    nc = int(model.model.model[-1].nc)
    head_idx = len(model.model.model) - 1
    names = [model.astro_names[i] for i in sorted(model.astro_names)]
    trained_imgsz = model.astro_imgsz

    print("\n" + "=" * 76)
    print("       📦 YOLO11s-Seg-Root ONNX Export (TensorRT FP32 / FP16 / INT8)")
    print("=" * 76)
    print(f"  Weights            : {weights_path}  (trained at {trained_imgsz}px)")
    strides = [int(s) for s in model.model.model[-1].stride]           # (8, 16, 32) or (4, 8, 16, 32) for P2
    print(f"  Input Resolution   : {imgsz}x{imgsz}  → {sum((imgsz // s) ** 2 for s in strides)} anchors "
          f"(strides {strides}), proto {imgsz // 4}x{imgsz // 4}")
    print(f"  Classes ({nc})        : {names}")
    print(f"  Opset / Dynamic    : {opset} / {dynamic}")
    print(f"  Variants           : fp32{' + int8' if int8 else ''}{' + fp16-onnx (TRT 11+)' if fp16_onnx else ''}")
    print(f"  Output Base        : {base}")
    print("=" * 76 + "\n")

    # ── FP32 ONNX (Ultralytics exporter, float32 I/O) ──
    t0 = time.time()
    print("[export] FP32 ONNX ...")
    exported = model.export(format="onnx", imgsz=imgsz, batch=batch, opset=opset, simplify=True, dynamic=dynamic,
                            half=False, device="cpu")
    fp32_path = base.with_suffix(".onnx")
    if Path(exported).resolve() != fp32_path.resolve():
        shutil.move(str(exported), str(fp32_path))
    print(f"  ✓ {fp32_path} ({fp32_path.stat().st_size / 2**20:.1f} MB, {time.time() - t0:.1f}s)")
    variants = {"fp32": fp32_path.name}

    # ── INT8 Q/DQ ONNX (explicit quantization, opset 17: parses on TensorRT 8.5 / 10 / 11) ──
    if int8:
        from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
        calib = read_calib_list(Path(calib_txt), calib_images)
        exclude = [] if int8_head else head_node_names(fp32_path, head_idx)
        int8_path = base.with_name(base.name + ".int8.onnx")
        print(f"[export] INT8 Q/DQ ONNX: entropy calibration on {len(calib)} images from {calib_txt}"
              f"{'' if int8_head else f' | head (model.{head_idx}, {len(exclude)} nodes) kept in float'} ...")
        t0 = time.time()
        # TensorRT explicit quantization: symmetric INT8 (zero-point 0), per-channel weights, Q/DQ only around
        # Conv/MatMul (TensorRT fuses them into INT8 kernels), float biases.
        # Shape inference only (no ORT graph optimizations, so TensorRT sees the exported graph): ORT
        # calibrates only tensors with known shapes, e.g. the C2PSA attention Softmax output.
        from onnxruntime.quantization.shape_inference import quant_pre_process
        prep_path = base.with_name(base.name + ".prep.onnx")
        quant_pre_process(str(fp32_path), str(prep_path), skip_optimization=True)
        with ort_calibration_patches(chunk=4):
            quantize_static(str(prep_path), str(int8_path), CalibReader(calib, imgsz, batch=batch),
                            quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv", "MatMul"],
                            per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                            nodes_to_exclude=exclude, calibrate_method=CalibrationMethod.Entropy,
                            extra_options={"ActivationSymmetric": True, "WeightSymmetric": True,
                                           "QuantizeBias": False})
        prep_path.unlink(missing_ok=True)
        print(f"  ✓ {int8_path} ({int8_path.stat().st_size / 2**20:.1f} MB, {time.time() - t0:.0f}s)")
        variants["int8"] = int8_path.name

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
        "imgsz": imgsz, "batch": batch, "trained_imgsz": trained_imgsz, "nc": nc, "names": names, "opset": opset,
        "dynamic": dynamic, "weights": str(weights_path), "variants": variants,
        "int8_calibration": {"list": str(calib_txt), "images": calib_images,
                             "head_in_float": not int8_head} if int8 else None,
        "io": "float32 input 'images' [1,3,H,W]; output0 [1,4+nc+32+2,A]; output1 [1,32,H/4,W/4]",
    }, indent=2))
    print(f"  ✓ {sidecar}")

    print("\n" + "=" * 76)
    print("  🚀 Build the engine ON EACH DEVICE (engines are tied to GPU + TensorRT version):")
    print("=" * 76)
    print(f"  scp {base}.* <user>@<jetson>:~/NVIDIAxLAB/WEIGHTSxLAB/MODELxLAB/")
    for prec in ("fp32", "fp16") + (("int8",) if int8 else ()):
        print(f"  PRECISION={prec:<4} ASTROxDEPLOYMENT/scripts/build_engine.sh WEIGHTSxLAB/MODELxLAB/{fp32_path.name}")
    print("  (build_engine.sh picks the .int8/.fp16 sibling ONNX itself when the TensorRT version needs it)")
    print("=" * 76 + "\n")
    return fp32_path


_WEIGHT_CANDIDATES = [
    _PROJECT_ROOT / "WEIGHTSxLAB" / "MODELxLAB" / "best.pt",
    _MODEL_DIR / "runs" / "V3_960" / "V3_960.pt",
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLO11s-Seg-Root to ONNX for TensorRT FP32/FP16/INT8")
    parser.add_argument("--weights", type=str,
                        default=str(next((p for p in _WEIGHT_CANDIDATES if p.exists()), _WEIGHT_CANDIDATES[0])))
    parser.add_argument("--imgsz", type=int, default=640, help="Input size, multiple of 32 (e.g. 640 / 800 / 960)")
    parser.add_argument("--batch", type=int, default=1, help="Static batch (2 = dual camera in one pass)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset (17 = max for TensorRT 8.5 / JetPack 5)")
    parser.add_argument("--dynamic", action="store_true", help="Dynamic batch/spatial axes (static is faster)")
    parser.add_argument("--output", type=str, default=None, help="Output directory (default WEIGHTSxLAB/MODELxLAB)")
    parser.add_argument("--name", type=str, default=None, help="Output base name (default <weights>_<imgsz>)")
    parser.add_argument("--int8", action="store_true", help="Also write the calibrated INT8 Q/DQ ONNX")
    parser.add_argument("--fp16-onnx", action="store_true", help="Also write an FP16 ONNX for TensorRT 11+")
    parser.add_argument("--calib", type=str, default=str(_DEFAULT_CALIB), help="calib.txt (train images only)")
    parser.add_argument("--calib-images", type=int, default=256, help="Calibration images used (default 256)")
    parser.add_argument("--int8-head", action="store_true",
                        help="Quantize the multi-task head too (faster, but box/root/mask precision may drop)")
    args = parser.parse_args()

    export(weights=args.weights, imgsz=args.imgsz, opset=args.opset, dynamic=args.dynamic,
           output_dir=args.output, name=args.name, int8=args.int8, fp16_onnx=args.fp16_onnx,
           calib_txt=args.calib, calib_images=args.calib_images, int8_head=args.int8_head, batch=args.batch)
