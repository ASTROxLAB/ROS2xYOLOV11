# ASTROxCORE — Shared C++ Perception Library

The code used by both C++ apps. Not built on its own:

* [`../ASTROxOPTIMIZE`](../ASTROxOPTIMIZE): desktop GPU node (`astro_optimize_node`)
* [`../ASTROxDEPLOYMENT`](../ASTROxDEPLOYMENT): Jetson node (`astro_vision_node`)

Each app's `CMakeLists.txt` does `add_subdirectory(../ASTROxCORE core)` and links `astro_core`.
Its `main.cpp` only sets device defaults (model, source, output) and calls `astro::parseArgs()` + `astro::runApp()`.

```
ASTROxCORE/
├── CMakeLists.txt                  # Finds OpenCV, TensorRT, CUDA runtime, NVRTC, CUDA driver; builds astro_core
├── cmake/embed_kernels.cmake       # Embeds src/astro_cuda_kernels.cu into the binary as a string
├── include/
│   ├── astro_app.hpp               # AppConfig, parseArgs(), runApp()
│   ├── astro_engine.hpp            # TensorRT 8.5 / 10 / 11 runtime (+ OpenCV DNN fallback)
│   ├── astro_gpu_preprocessor.hpp  # CUDA CLAHE + letterbox into the TensorRT input buffer
│   ├── astro_preprocessor.hpp      # Same preprocessing with OpenCV on the CPU (reference / fallback)
│   ├── astro_postprocessor.hpp     # Box / class / mask / root decoding + NMS
│   ├── astro_bytetrack.hpp         # ByteTrack (Kalman filter + association)
│   └── astro_types.hpp             # Detection, RootPoint, TrackedObject, LetterboxInfo
└── src/
    ├── astro_app.cpp               # Sources (file/folder/USB/CSI/GStreamer), loop, HUD, recording, CSV/JSON
    ├── astro_cuda_kernels.cu       # CUDA kernels, compiled at startup by NVRTC
    ├── astro_gpu_preprocessor.cpp
    ├── astro_preprocessor.cpp
    ├── astro_engine.cpp
    ├── astro_postprocessor.cpp
    └── astro_bytetrack.cpp
```

## GPU preprocessing

Per frame: one upload of the camera frame, then 4 kernels on the inference stream:

1. `bgr_to_lab_lut`: BGR → Lab
2. `clahe_tile_lut`: per-tile L histogram, clip + redistribute, cumulative LUT (8×8 tiles)
3. `clahe_apply_lab_to_bgr`: bilinear blend of tile LUTs, Lab → BGR
4. `letterbox_normalize`: resize + 114 padding + BGR→RGB + /255, written directly into the TensorRT input

Design choices:

* **NVRTC instead of nvcc**: the kernels are compiled when the app starts, for the GPU actually present
  (Xavier sm_72, Orin sm_87, RTX sm_120). No CUDA compiler or architecture flags are needed at build time.
* **Same input as the CPU path**: colour conversion uses 256³ tables generated with this device's
  `cv::cvtColor`; CLAHE and resize follow OpenCV's integer/float arithmetic (FMA disabled). At startup the
  GPU output is verified against `ImagePreprocessor` on synthetic frames and the result is logged, e.g.
  `self-test vs OpenCV CPU: bit-exact`.
* Cost: about 100 MB of GPU memory for the colour tables (only with CLAHE on) and a short startup delay
  (0.8 s on the desktop).

Measured on the desktop (RTX 5060, TensorRT 11.3, 150 frames, identical detections GPU vs CPU):

| Video | Preprocess CPU → GPU | Pipeline FPS CPU → GPU |
| :--- | :---: | :---: |
| RUA_SLOW_1.avi (1280×720) | → 0.48 ms | 121 → 182 |
| IMG_1103.MOV (1080×1920) | 4.38 → 1.05 ms | 75 → 101 |
