# ─────────────────────────────────────────────────────────────────────────────
#  ⚡ ASTROxCONFIG.PY — HIGH-PERFORMANCE MULTI-TASK PIPELINE CONFIGURATION ⚡
# ─────────────────────────────────────────────────────────────────────────────
#  Logic  : Defaults shared by training, validation, export and the tools for
#           YOLO11s-Seg-Root. Only values that the code actually reads live here;
#           per-run values (epochs, lr, batch, imgsz, freezing) are CLI arguments of
#           ASTROxTRAIN.py and are recorded in each run's args.yaml.
#  Goal   : Single source of truth across PyTorch training, TensorRT compilation,
#           and real-time agricultural robotics deployment.
# ─────────────────────────────────────────────────────────────────────────────

from pathlib import Path

import torch

_THIS = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS.parent.parent


class Config:
    """ ⚙️ CONFIG: Global defaults """

    # 🧠 Architecture & weights
    MODEL_SCALE: str     = "s"          # YOLO11s; the scale of a trained checkpoint is read from its tensors
    NC: int              = 2            # fresh model: binary crop / weed (legacy 4-class: --data with nc 4)
    YAML_PATH: str       = str(_THIS / "YOLO_SEG.yaml")                       # legacy 4-class architecture
    BASE_PRETRAINED: str = str(_PROJECT_ROOT / "WEIGHTSxLAB" / "yolo11s-seg.pt")  # downloaded on first use

    # ⚡ Hardware
    DEVICE: str          = "0" if torch.cuda.is_available() else "cpu"

    # 🎯 Resolution & loss
    IMG_SIZE: int        = 640          # default input size (fresh models, checkpoints without 'imgsz')
    # Loss gains (ASTROxTRAIN.py --gains overrides): box / mask / cls / dfl are the Ultralytics
    # v8SegmentationLoss defaults, root = root-point (Wing) loss, gate = TG-HWD root-guided band gates
    # (--arch p2-tghwd only; 0 = unsupervised self-gate). With AdamW only their ratios matter.
    LOSS_GAINS: dict = {"box": 75.0, "mask": 75.0, "cls": 5.0, "dfl": 15.0, "root": 120.0, "gate": 1.0}

    # 🎨 Augmentation (scratch mode; fine-tune mode disables mosaic/mixup/rotation/copy-paste, scale ±5 %)
    HYP: dict = {
        "mosaic":     1.0,              # Mosaic probability
        "mixup":      0.15,             # MixUp probability
        "copy_paste": 0.20,             # Weed instance copy-paste (weed classes from data.yaml names)
        "fliplr":     0.5,              # Horizontal flip
        "flipud":     0.2,              # Vertical flip
        "hsv_h":      0.015,            # HSV hue
        "hsv_s":      0.7,              # HSV saturation
        "hsv_v":      0.4,              # HSV value
        "degrees":    10.0,             # Rotation
        "translate":  0.1,              # Translation
        "scale":      0.5,              # Scale jitter (--scale-aug overrides)
    }

    # 📏 Operating point (Python and C++ use the same values)
    CONF_THRES: float    = 0.25         # deployment confidence: root PCK/E2E, tracking, spraying
    IOU_THRES: float     = 0.60         # class-aware NMS IoU

    # 📂 Default dataset: Universal dataset (LOCAL_DATASET + CropAndWeed, 100% complete box+mask+root)
    DATA_YAML: str       = str(_PROJECT_ROOT / "DATAxLAB" / "UNIVERSAL_DATASET" / "data.yaml")

    # 🏷️ Legacy 4-class model (Tito baseline comparison) & drawing palette (BGR)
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
