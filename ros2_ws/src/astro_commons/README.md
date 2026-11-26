# astro_commons

Pure C++17 perception core compiled statically into `astro_vision` (zero ROS dependencies, portable across Intel Mini-PCs and NVIDIA Jetson).

| Module | Responsibility |
| --- | --- |
| `infer_engine` | Unified runtime for **OpenVINO** (`GPU`/`NPU`/`CPU`, `.xml`/`.onnx`), **TensorRT** (`CUDA`, `.engine`), and **OpenCV_ONNX** (`CPU` fallback), batch 1–2 |
| `cpu_prep_ops` / `gpu_prep_ops` | Letterbox resize, RGB normalization, and NVRTC-compiled CUDA preprocessing & GPU mask decode |
| `yolo_decoder` | YOLO11-Seg-Root tensor decoding (boxes, classes, stem root points, instance masks) and class-aware NMS |
| `byte_tracker` | Per-camera ByteTrack association with temporal class-score voting and pixel velocity estimation |
| `spray_filter.hpp` | Trigger-line band crossing (`y_ratio`) and spatial-temporal duplicate lockout |
| `vision_types.hpp` | Shared detection, track, and letterbox data structures |
