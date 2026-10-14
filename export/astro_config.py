# ─────────────────────────────────────────────────────────────────────────────
#  ⚡ ASTRO_CONFIG.PY — HIGH-PERFORMANCE MULTI-TASK PIPELINE CONFIGURATION ⚡
# ─────────────────────────────────────────────────────────────────────────────
#  Logic  : Centralized hyperparameters, model architecture paths, loss weights,
#           and hardware execution options for YOLO11s-Seg-Root.
#  Goal   : Single source of truth across PyTorch training, TensorRT compilation,
#           and real-time agricultural robotics deployment.
# ─────────────────────────────────────────────────────────────────────────────

import os
from pathlib import Path
import torch

_THIS = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS.parent.parent if (_THIS.parent.name in ["models", "02_our_model", "ASTROxMODEL"]) else _THIS.parent


class Config:
    """ ⚙️ CONFIG: Global hyperparameter registry and runtime environment options """

    # 🧠 1. Model Architecture & Weights
    MODEL_SCALE: str     = "s"          # "s" = YOLO11s (Small: 9.4M parameters)
    NC: int              = 4            # Number of semantic classes
    YAML_PATH: str       = str(_THIS / ("YOLO_SEG.yaml" if (_THIS / "YOLO_SEG.yaml").exists() else ("ASTROxYOLO11S_SEG_ROOT.yaml" if (_THIS / "ASTROxYOLO11S_SEG_ROOT.yaml").exists() else "yolov11s-seg-root.yaml")))
    BASE_PRETRAINED: str = str(
        (_PROJECT_ROOT / "WEIGHTSxLAB" / "yolo11s-seg.pt")
        if (_PROJECT_ROOT / "WEIGHTSxLAB" / "yolo11s-seg.pt").exists()
        else (_PROJECT_ROOT / "weights" / "yolo11s-seg.pt")
    )
    if not os.path.exists(BASE_PRETRAINED):
        # Fallback to local pretrained if exists in parent
        alt_base = _PROJECT_ROOT.parent / "AgriVisionxLAB" / "yolo11s-seg.pt"
        if alt_base.exists():
            BASE_PRETRAINED = str(alt_base)
        else:
            BASE_PRETRAINED = "yolo11s-seg.pt" # Auto-download by Ultralytics

    # ⚡ 2. Hardware & Performance Optimization
    DEVICE: str          = "0" if torch.cuda.is_available() else "cpu"
    AMP: bool            = True         # Automatic Mixed Precision FP16 (2x throughput, 50% VRAM)
    CUDNN_BENCHMARK: bool = True        # Auto-tune CUDA convolution kernels for fixed 640x640
    WORKERS: int         = 8            # Multi-threaded DataLoader (tuned for Linux/Ryzen 24 threads)
    PIN_MEMORY: bool     = True         # Fast DMA page-locked host-to-GPU memory transfer

    # 🎯 3. Training Hyperparameters
    EPOCHS: int          = 100
    BATCH_SIZE: int      = 16           # Batch size (can increase to 32 with AMP on 8GB GPU)
    IMG_SIZE: int        = 640          # Standard YOLO resolution
    LR0: float           = 1e-3         # Initial learning rate
    LRF: float           = 0.01         # Final LR factor (cosine decay)
    WEIGHT_DECAY: float  = 5e-4         # AdamW weight decay
    WARMUP_EPOCHS: int   = 3            # Linear warmup epochs
    CLOSE_MOSAIC_EP: int = 10           # Disable mosaic for last N epochs for fine boundary tuning
    PATIENCE: int        = 25           # Early stopping patience epochs

    # ⚖️ 4. Multi-Task Loss Weights & Balancing
    BOX_GAIN: float      = 7.5          # CIoU bounding box loss gain
    KPT_GAIN: float      = 8.0          # Smooth-L1 root point loss gain
    CLS_GAIN: float      = 0.5          # Classification loss gain
    DFL_GAIN: float      = 1.5          # Distribution focal loss gain
    POSE_GAIN: float     = 12.0         # Normalized keypoint scale
    CLASS_WEIGHTS: object = None        # "auto" or None (dataset is already balanced)
    WEED_CLASSES: list   = [2, 3]       # Class IDs for weeds (small and large)

    # 🎨 4.1 Data Augmentation Hyperparameters
    HYP: dict = {
        "mosaic":     1.0,              # Mosaic probability
        "mixup":      0.15,             # MixUp probability
        "copy_paste": 0.20,             # Weed instance copy-paste
        "fliplr":     0.5,              # Horizontal flip
        "flipud":     0.2,              # Vertical flip
        "hsv_h":      0.015,            # HSV hue
        "hsv_s":      0.7,              # HSV saturation
        "hsv_v":      0.4,              # HSV value
        "degrees":    10.0,             # Rotation
        "translate":  0.1,              # Translation
        "scale":      0.5,              # Scale jitter
    }

    # 📏 5. Evaluation, Inference Thresholds & Path Registry
    CONF_THRES: float    = 0.25         # Production confidence cutoff
    IOU_THRES: float     = 0.60         # NMS IoU overlap cutoff
    PCK_ALPHA: float     = 0.10         # Relative box-diagonal tolerance for PCK@10

    _BALANCED_YAML = _PROJECT_ROOT / "DATAxLAB" / "balanced" / "data.yaml"
    DATA_YAML: str       = str(_BALANCED_YAML if _BALANCED_YAML.exists() else _PROJECT_ROOT / "data" / "balanced" / "data.yaml")
    if not os.path.exists(DATA_YAML):
        DATA_YAML = str(_PROJECT_ROOT / "tito" / "dataset_balanced" / "data.yaml")
    OUTPUT_DIR: str      = str(_THIS / "runs" / "train")
    VAL_DIR: str         = str(_THIS / "runs" / "val")
    PREDICT_DIR: str     = str(_THIS / "runs" / "predict")

    # 🏷️ 6. Semantic Class Names & Visualization Palette (BGR for OpenCV)
    CLASS_NAMES = {
        0: "crop_small_leaf",
        1: "crop_large_leaf",
        2: "weed_small_leaf",
        3: "weed_large_leaf",
    }
    CLASS_COLORS = {
        0: (0, 220, 0),     # Bright Green
        1: (0, 140, 0),     # Forest Green
        2: (0, 0, 240),     # Crimson Red
        3: (0, 100, 200),   # Dark Amber/Orange
    }
    ROOT_COLOR = (255, 0, 255) # Magenta for root crosshairs


cfg = Config()
