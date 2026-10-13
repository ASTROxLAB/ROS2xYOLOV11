# 🚜 ASTROx Dual-Camera Real-Time Perception (NVIDIA Jetson)

[![Platform](https://img.shields.io/badge/Platform-NVIDIA%20Jetson%20Xavier%20%7C%20Orin-76B900.svg?logo=nvidia)](https://developer.nvidia.com/embedded/jetson-modules)
[![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Iron%20%7C%20Jazzy%20%7C%20Lyrical-22314E.svg?logo=ros)](https://docs.ros.org/)
[![TensorRT](https://img.shields.io/badge/TensorRT-FP16%20Hardware%20Accelerated-76B900.svg?logo=nvidia)](https://developer.nvidia.com/tensorrt)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

A high-performance, edge-optimized ROS 2 perception stack for real-time agricultural weed detection, root-point tracking, and micro-dosing spray actuation. Designed specifically for **NVIDIA Jetson AGX Xavier, Xavier NX, Orin Nano, and AGX Orin**.

---

## 📐 System Architecture

```mermaid
flowchart TD
    subgraph Inputs["Camera Ingestion"]
        C1["CSI / USB Camera 1<br>(nvarguscamerasrc / v4l2)"]
        C2["CSI / USB Camera 2<br>(nvarguscamerasrc / v4l2)"]
    end

    subgraph GPUPre["CUDA GPU Preprocessor"]
        CUDA_PRE["CUDA Kernel: NVMM / BGR2RGB<br>Bilinear Resize + CLAHE Equalization<br>Batched Normalization (FP16/FP32)"]
    end

    subgraph Inference["TensorRT Engine"]
        TRT["YOLO11s-Seg-Root Engine<br>(FP16 Tensor Cores)<br>Batch Size 2 Parallel Pass"]
    end

    subgraph Core["ASTROxCORE Processing"]
        POST["Multi-Task Decoder<br>• Bounding Boxes (DFL)<br>• Stem Root-Points (cv5 Head)<br>• Mask Prototypes (32-ch)"]
        TRACK["Dual ByteTrack Trackers<br>(Camera 0 & Camera 1)"]
        SPRAY["Precision Spray Controller<br>(Spatial Lockout & Unique Spray)"]
    end

    subgraph ROS2["Public ROS 2 Topics"]
        T1["/astro/detections<br>(astro_perception/PlantDetectionArray)"]
        T2["/astro/annotated_image<br>(sensor_msgs/Image for RViz2)"]
        T3["/astro/telemetry<br>(std_msgs/String JSON Diagnostics)"]
    end

    C1 & C2 --> CUDA_PRE
    CUDA_PRE --> TRT
    TRT --> POST
    POST --> TRACK
    TRACK --> SPRAY
    SPRAY --> T1 & T2 & T3
```

---

## ⚡ Hardware Support Matrix

| Hardware Target | GPU Architecture | JetPack Version | CUDA / TensorRT | Supported Modes |
| :--- | :---: | :---: | :---: | :---: |
| **Jetson AGX Xavier / NX** | `sm_72` (Volta) | JetPack 5.1.x | CUDA 11.4 / TensorRT 8.5.x | Dual CSI, Dual USB, Stacked Video |
| **Jetson Orin Nano / NX** | `sm_87` (Ampere) | JetPack 5.1 / 6.x | CUDA 11.4 or 12.2 / TRT 8.6+ | Dual CSI, Dual USB, Stacked Video |
| **Jetson AGX Orin** | `sm_87` (Ampere) | JetPack 5.1 / 6.x | CUDA 11.4 or 12.2 / TRT 8.6+ | Dual CSI, Dual USB, Stacked Video |
| **Desktop Workstation** | `sm_86` / `sm_89` / `sm_120` | Ubuntu Linux | CUDA 12.x / TensorRT 10/11 | Dual USB, Stacked Video |

---

## 🚀 Quick Start Guide

### 1. Environment Setup (One-Time)
Run the setup script on the Jetson to configure camera permissions and dependencies:
```bash
./scripts/setup_jetson.sh
```

### 2. Build the ROS 2 Workspace
```bash
./scripts/build_ros2.sh
```

### 3. Compile the TensorRT Engine on Target Device
An `.engine` file must always be compiled directly on the target GPU silicon:
```bash
# Compiles weights/best.onnx into weights/best.engine with Batch Size 2 (FP16)
./export/export_engine.sh weights/best.onnx weights/best.engine 2
```

### 4. Run Perception

#### A. Real Jetson Dual CSI Cameras (50+ FPS)
```bash
./scripts/run_perception.sh --mode dual_csi --batch 2 --fps 60.0
```

#### B. Real Dual USB Webcams
```bash
./scripts/run_perception.sh --mode dual_usb --batch 2 --source /dev/video0 --source2 /dev/video1
```

#### C. Recorded Dual-Camera Video
```bash
./scripts/run_perception.sh --mode stacked --batch 2 --source path/to/field_video.mp4
```

---

## 📡 Public ROS 2 Topics & Interfaces

### 1. `/astro/detections` (`astro_perception/msg/PlantDetectionArray`)
Primary telemetry for downstream micro-dosing spray actuation:
```yaml
header:
  stamp: {sec: 1791871629, nanosec: 163784275}
  frame_id: camera_optical_frame
detections:
  - track_id: 1
    camera_id: 0
    class_id: 1
    score: 0.892
    bbox: {x_offset: 450, y_offset: 210, width: 120, height: 110}
    root: {x: 512.4, y: 318.2, confidence: 0.915, valid: true}
    spray_triggered: true
    lockout_blocked: false
inference_ms: 3.39
total_pipeline_ms: 6.80
active_tracks: 3
unique_sprayed: 1
duplicates_blocked: 0
```

### 2. `/astro/annotated_image` (`sensor_msgs/msg/Image`)
Live visual feedback showing bounding boxes, tracked stem root-points, spray lines, and lockout zones for RViz2 / rqt.

### 3. `/astro/telemetry` (`std_msgs/msg/String`)
Real-time JSON telemetry stream for edge monitoring:
```json
{"frame":141,"fps":60.0,"infer_ms":3.41,"pipeline_ms":7.04,"mode":"dual_csi","batch_size":2,"sprayed":12,"blocked":4}
```

---

## 🔬 Model Export: Custom 4-Head Architecture

Standard `yolo export` produces 40 channels ($4 \text{ box} + 4 \text{ class} + 32 \text{ mask protos}$). This repository features the custom **YOLO11s-Seg-Root** exporter producing **42 channels** with the dedicated Stem Root-Point regression head:

```bash
# Export PyTorch checkpoint to custom 42-channel ONNX
python3 export/export_onnx.py --weights weights/best.pt --dynamic
```

---

## 📊 Dual-Camera Batch Benchmark

Compare Option A (Sequential Batch 1) vs Option B (Batched Parallel Batch 2) on real field footage:
```bash
python3 export/compare_batch.py --video path/to/dual_video.mp4 --weights weights/best.pt --frames 100
```
