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
│   ├── astro_engine.hpp            # TensorRT 8.5 / 10 / 11 runtime (+ OpenCV DNN fallback); output geometry and nc from the model
│   ├── astro_gpu_preprocessor.hpp  # CUDA (optional CLAHE) + letterbox into the TensorRT input buffer
│   ├── astro_preprocessor.hpp      # Same preprocessing with OpenCV on the CPU (reference / fallback)
│   ├── astro_postprocessor.hpp     # Box / class / mask / root decoding for any nc + class-aware NMS
│   ├── astro_bytetrack.hpp         # ByteTrack (two-stage greedy IoU, constant-velocity motion)
│   ├── astro_spray_controller.hpp  # Weeds-only trigger line + ego-motion-compensated spray lockout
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

## Pipeline per frame

| Stage | Behaviour |
| :--- | :--- |
| Preprocessing | Letterbox to the engine's input size (centered 114 padding) → RGB → /255; `LetterboxInfo` stores the **integer** padding actually applied, so un-letterboxing has no half-pixel bias. CLAHE only with `--clahe` (training uses CLAHE only as a random augmentation, never as preprocessing). |
| Engine | Reads the input `[B, 3, H, W]` (static or dynamic profile), `output0` = `[B, 4 + nc + 32 + 2, A]` and `output1` = `[B, 32, H/4, W/4]` from the engine and validates A against the input size; FP32 / FP16 / INT8 engines alike (I/O stays float32). `.onnx` (OpenCV DNN): size from the `<model>.json` export sidecar, else probed. `numClasses()` = 2 for the binary model, 4 for the legacy one. |
| Decoding | Best class per anchor, root = last two channels (absolute model-input coordinates), **class-aware NMS** (per-class box offset, Ultralytics method; works with OpenCV 4.5 on JetPack), max 300 detections, masks from the 32 prototypes. Class names: 2 → `crop, weed`; 4 → leaf-size classes; `is_weed` = name contains "weed". |
| Tracking | ByteTrack: stage 1 high-score boxes (≥ conf), stage 2 low-score boxes (≥ 0.10, the decoder keeps them), lost-track re-acquisition, weed/crop-consistent matching, removed tracks dropped. |
| Spray | `advanceFrame()` estimates the vehicle motion as the median velocity of confirmed tracks and moves past spray points with it; `evaluate()` sprays a weed once when its root enters the trigger band, and locks out tracks born after a nearby spray (re-IDs of the same plant). `--spray-all` also targets crops. |

## GPU preprocessing

Per frame: one upload of the camera frame, then up to 4 kernels on the inference stream (1–3 only with `--clahe`):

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

Measured on the desktop (RTX 5060, TensorRT 11.3, 150 frames, identical detections GPU vs CPU; legacy run with CLAHE on):

| Video | Preprocess CPU → GPU | Pipeline FPS CPU → GPU |
| :--- | :---: | :---: |
| RUA_SLOW_1.avi (1280×720) | → 0.48 ms | 121 → 182 |
| IMG_1103.MOV (1080×1920) | 4.38 → 1.05 ms | 75 → 101 |
