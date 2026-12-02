"""The TensorRT engine for the ROS-free benchmark: NVIDIA GPUs (PC cards and Jetson).

An engine only runs on the GPU and TensorRT version that built it, so it is built here from the .onnx on the first
run (a few minutes) and kept in the cache folder for the next runs.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess

import numpy as np
import tensorrt as trt


class _CudartCtypes:
    """Minimal ctypes wrapper over libcudart.so when cuda-python is not installed (e.g. Jetson offline)."""

    class cudaError_t:
        cudaSuccess = 0

    class cudaMemcpyKind:
        cudaMemcpyHostToDevice = 1
        cudaMemcpyDeviceToHost = 2

    def __init__(self) -> None:
        import ctypes
        import ctypes.util
        lib = None
        for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0",
                     "/usr/local/cuda/lib64/libcudart.so", ctypes.util.find_library("cudart") or ""):
            if not name:
                continue
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            raise ImportError("libcudart.so not found")
        self._c, self._lib = ctypes, lib
        lib.cudaGetErrorName.restype = ctypes.c_char_p
        lib.cudaGetErrorName.argtypes = [ctypes.c_int]
        lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        lib.cudaFree.argtypes = [ctypes.c_void_p]
        lib.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]

    def cudaGetErrorName(self, err: int):
        return (0, self._lib.cudaGetErrorName(err) or b"cudaError")

    def cudaGetDeviceProperties(self, device: int):
        name = ""
        if os.path.isfile("/proc/device-tree/model"):
            try:
                with open("/proc/device-tree/model", "rb") as f:
                    name = f.read().replace(b"\x00", b"").decode("utf-8", errors="replace").strip()
            except OSError:
                pass
        if not name and shutil.which("nvidia-smi"):
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=3)
                if out.returncode == 0 and out.stdout.strip():
                    name = out.stdout.splitlines()[0].strip()
            except (OSError, subprocess.SubprocessError):
                pass
        return (0, type("Props", (), {"name": (name or f"CUDA GPU {device}").encode("utf-8")})())

    def cudaMalloc(self, size: int):
        ptr = self._c.c_void_p()
        return (self._lib.cudaMalloc(self._c.byref(ptr), size), ptr.value or 0)

    def cudaFree(self, ptr: int):
        return (self._lib.cudaFree(self._c.c_void_p(ptr)),)

    def cudaStreamCreate(self):
        stream = self._c.c_void_p()
        return (self._lib.cudaStreamCreate(self._c.byref(stream)), stream.value or 0)

    def cudaStreamSynchronize(self, stream: int):
        return (self._lib.cudaStreamSynchronize(self._c.c_void_p(stream)),)

    def cudaStreamDestroy(self, stream: int):
        return (self._lib.cudaStreamDestroy(self._c.c_void_p(stream)),)

    def cudaMemcpyAsync(self, dst: int, src: int, size: int, kind: int, stream: int):
        return (self._lib.cudaMemcpyAsync(self._c.c_void_p(dst), self._c.c_void_p(src),
                                          size, kind, self._c.c_void_p(stream)),)


try:
    from cuda.bindings import runtime as cudart  # cuda-python 12.6 and newer
except ImportError:
    try:
        from cuda import cudart  # older cuda-python
    except ImportError:
        cudart = _CudartCtypes()


def _workspace_bytes() -> int:
    if os.path.isfile("/etc/nv_tegra_release"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:") and int(line.split()[1]) < 7_000_000:
                        return 1 << 30
        except OSError:
            pass
    return 2 << 30


WORKSPACE_BYTES = _workspace_bytes()
# TensorRT 11 dropped the FP16 switch: precision then follows the ONNX file (ASTROx_b2.fp16.onnx for FP16)
STRONGLY_TYPED = not hasattr(trt.BuilderFlag, "FP16")


def _cuda(result):
    """cuda-python returns (error, value, ...): raise on an error, return the value."""
    error, *values = result
    if error != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA error {cudart.cudaGetErrorName(error)[1].decode()}")
    return values[0] if len(values) == 1 else values


class TensorRtEngine:
    backend = "TensorRT"

    def __init__(self, model_path: str, cache_dir: str) -> None:
        self._logger = trt.Logger(trt.Logger.WARNING)
        gpu_name = _cuda(cudart.cudaGetDeviceProperties(0)).name.decode().strip("\x00")
        plan, precision = _load_or_build(model_path, cache_dir, gpu_name, self._logger)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(plan)
        if self._engine is None:
            raise RuntimeError(f"TensorRT could not load {model_path}: an .engine only runs on the GPU and "
                               "TensorRT version that built it")
        self._context = self._engine.create_execution_context()
        self._stream = _cuda(cudart.cudaStreamCreate())
        self._buffers: dict[str, int] = {}  # tensor name -> GPU memory
        self._allocate()
        self.device = f"{gpu_name} {precision}"

    def _allocate(self) -> None:
        self._input = self._output = ""
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            shape = tuple(self._engine.get_tensor_shape(name))
            dtype = np.dtype(trt.nptype(self._engine.get_tensor_dtype(name)))
            self._buffers[name] = _cuda(cudart.cudaMalloc(int(np.prod(shape)) * dtype.itemsize))
            self._context.set_tensor_address(name, self._buffers[name])
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self._input, self._input_dtype = name, dtype
                self.batch, _, self.height, self.width = shape
            elif len(shape) == 3 and not self._output:  # the detections; the mask protos stay on the GPU
                self._output = name
                self._host_output = np.empty(shape, dtype=dtype)

    def infer(self, blob):
        blob = np.ascontiguousarray(blob, dtype=self._input_dtype)
        _cuda(cudart.cudaMemcpyAsync(self._buffers[self._input], blob.ctypes.data, blob.nbytes,
                                     cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self._stream))
        if not self._context.execute_async_v3(int(self._stream)):
            raise RuntimeError("TensorRT inference failed")
        _cuda(cudart.cudaMemcpyAsync(self._host_output.ctypes.data, self._buffers[self._output],
                                     self._host_output.nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                                     self._stream))
        _cuda(cudart.cudaStreamSynchronize(self._stream))
        return self._host_output

    def close(self) -> None:
        for memory in self._buffers.values():
            cudart.cudaFree(memory)
        cudart.cudaStreamDestroy(self._stream)


def _load_or_build(model_path: str, cache_dir: str, gpu_name: str, logger) -> tuple[bytes, str]:
    if model_path.endswith((".engine", ".plan")):
        with open(model_path, "rb") as f:
            return f.read(), "engine"
    onnx_path = _fp16_onnx_if_any(model_path)
    precision = "fp16" if not STRONGLY_TYPED or onnx_path.endswith(".fp16.onnx") else "fp32"
    gpu = re.sub(r"[^A-Za-z0-9]+", "_", gpu_name).strip("_")
    name = os.path.basename(onnx_path)[:-len(".onnx")]
    cached = os.path.join(cache_dir, f"{name}_{gpu}_trt{trt.__version__}.engine")
    if os.path.isfile(cached):
        with open(cached, "rb") as f:
            return f.read(), precision
    print(f"Building the TensorRT {precision} engine for this GPU (first run only, a few minutes)...")
    plan = _build(onnx_path, logger)
    os.makedirs(cache_dir, exist_ok=True)
    with open(cached, "wb") as f:
        f.write(plan)
    return plan, precision


def _fp16_onnx_if_any(onnx_path: str) -> str:
    fp16 = onnx_path[:-len(".onnx")] + ".fp16.onnx"
    if STRONGLY_TYPED and not onnx_path.endswith(".fp16.onnx") and os.path.isfile(fp16):
        return fp16
    return onnx_path


def _build(onnx_path: str, logger) -> bytes:
    builder = trt.Builder(logger)
    flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)  # TensorRT 8 needs it, 10 ignores it
    if STRONGLY_TYPED:
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TensorRT could not read {onnx_path}: {errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, WORKSPACE_BYTES)
    if not STRONGLY_TYPED:
        config.set_flag(trt.BuilderFlag.FP16)  # same precision as the tractor's .fp16.engine files
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not build the engine")
    return bytes(plan)
