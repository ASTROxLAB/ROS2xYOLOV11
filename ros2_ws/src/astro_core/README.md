# astro_core (vendored copy)

[← README](../../../README.md)

> [!NOTE]
> This is a copy of `NVIDIAxLAB/ASTROxCORE`, the shared C++ perception library. **Do not edit it here.**
> Edit the original, then run `scripts/sync_core.sh`. `SYNCED_FROM` records the source commit.
> The build uses this copy only when `../NVIDIAxLAB/ASTROxCORE` is not next to this repository.

```text
frame ─► GPU preprocess ─► TensorRT ─► decode + NMS ─► ByteTrack ─► spray controller ─► video / CSV / JSON
```

| Stage | File | What it does |
| :--- | :--- | :--- |
| Preprocess | `astro_gpu_preprocessor` | letterbox (gray 114), RGB, ÷255 straight into the TensorRT input; NVRTC CUDA kernels, bit-exact with OpenCV |
| Engine | `astro_engine` | TensorRT 8.5 / 10 / 11 or OpenCV DNN; input size, batch, classes and anchors read from the model |
| Decode | `astro_postprocessor` | class-aware NMS (IoU 0.60, max 300), masks from 32 prototypes, root = last 2 channels |
| Track | `astro_bytetrack` | ByteTrack with buffered IoU (C-BIoU); ego-motion compensation; crops never match weeds |
| Spray | `astro_spray_controller` | one spray per weed at the trigger line; the lockout moves with the vehicle |

Model output: `output0 [B, 4 + nc + 32 + 2, A]` (box · classes · 32 mask coefficients · root) and `output1 [B, 32, N/4, N/4]` (prototypes).

References: ByteTrack (Zhang et al., ECCV 2022) · C-BIoU (Yang et al., WACV 2023) · BoT-SORT camera-motion compensation (Aharon et al., 2022).
