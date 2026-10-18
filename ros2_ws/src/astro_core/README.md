# ASTROxCORE

> Shared C++ library `astro_core` behind [`ASTROxOPTIMIZE`](../ASTROxOPTIMIZE/README.md) (desktop) and
> [`ASTROxDEPLOYMENT`](../ASTROxDEPLOYMENT/README.md) (Jetson) · [← NVIDIAxLAB](../README.md)

```
frame ─► GPU preprocess ─► TensorRT ─► decode + NMS ─► ByteTrack ─► spray controller ─► video / CSV / JSON
```

| Stage | File | Behaviour |
| :--- | :--- | :--- |
| Preprocess | `astro_gpu_preprocessor` | letterbox (gray 114), RGB, /255 straight into the TensorRT input; CUDA kernels compiled at startup by NVRTC for the GPU present and checked against OpenCV (`bit-exact`) |
| Engine | `astro_engine` | TensorRT 8.5 / 10 / 11 or OpenCV DNN; input size, batch, classes and anchors (P3-P5 or P2-P5) read from the model |
| Decode | `astro_postprocessor` | class-aware NMS (IoU 0.60, max 300), masks from 32 prototypes, root = last 2 channels |
| Track | `astro_bytetrack` | ByteTrack, class-consistent; global best-first matching on buffered IoU (C-BIoU) so tiny plants survive a few px of error; new tracks start with the ego-motion |
| Spray | `astro_spray_controller` | one spray per weed at the trigger line; lockout around past sprays moves with the vehicle |

Each app does `add_subdirectory(../ASTROxCORE core)`; its `main.cpp` only sets defaults and calls `astro::runApp()`.
`output0 [B, 4+nc+32+2, A]`: box · classes · 32 mask coefficients · root.

References: ByteTrack (Zhang et al., ECCV 2022) · C-BIoU (Yang et al., WACV 2023) · moving lockout ← camera-motion
compensation of BoT-SORT (Aharon et al., 2022).
