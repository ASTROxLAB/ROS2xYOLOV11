# astro_commons

Shared C++ library compiled into `astro_vision`. It has no ROS dependencies so the inference, decoding, tracking, and spatial lockout stages stay portable across Intel x86_64 (OpenVINO) and NVIDIA Jetson (TensorRT).

## Modules

| File | Purpose |
| :--- | :--- |
| `vision_types.hpp` | Shared structs (`Detection`, `TrackedObject`, `RootPoint`, `LetterboxInfo`) |
| `infer_engine.*` | OpenVINO Runtime (iGPU / NPU / CPU), TensorRT, and OpenCV DNN wrappers |
| `cpu_prep_ops.*` | Aspect-preserving letterbox resize and planar RGB float conversion on CPU |
| `gpu_prep_ops.*` | Optional CUDA NVRTC letterbox and device mask decoder for Jetson / RTX |
| `yolo_decoder.*` | YOLO11-Seg-Root tensor decoding, class-aware NMS, and mask reconstruction |
| `byte_tracker.*` | Two-stage ByteTrack with buffered IoU and per-track crop/weed class voting |
| `spray_filter.hpp` | Trigger-band check and ego-motion-compensated spatial lockout |
