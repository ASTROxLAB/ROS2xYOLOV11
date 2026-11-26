# astro_commons

C++ code built into `astro_vision`. No ROS in here, so the same code runs on Intel (OpenVINO) and Jetson (TensorRT).

| File | |
| --- | --- |
| `infer_engine` | OpenVINO, TensorRT and OpenCV DNN |
| `cpu_prep_ops`, `gpu_prep_ops` | letterbox and normalise on the CPU or with CUDA |
| `yolo_decoder` | YOLO11-Seg-Root output, NMS and masks |
| `byte_tracker` | ByteTrack with crop / weed voting |
| `spray_filter.hpp` | trigger line and spray lockout |
| `vision_types.hpp` | shared structs |
