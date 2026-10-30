"""Default settings shared by training, validation, export and the tools, plus the reader for a dataset's data.yaml.

Only values that the code reads live here. Per-run values (epochs, learning rate, batch, input size, freezing) are
options of ASTROxTRAIN.py and are saved in each run's args.yaml.
"""

from pathlib import Path

import torch
import yaml

_THIS = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS.parent.parent


class Config:
    """Global defaults, read as cfg.NAME."""

    # Architecture and weights
    MODEL_SCALE: str     = "s"          # YOLO11s; a trained checkpoint's scale is read from its tensors
    NC: int              = 2            # fresh model: crop / weed (the legacy 4-class data has nc 4 in its data.yaml)
    YAML_PATH: str       = str(_THIS / "YOLO_SEG.yaml")                       # the legacy 4-class architecture
    BASE_PRETRAINED: str = str(_PROJECT_ROOT / "WEIGHTSxLAB" / "yolo11s-seg.pt")  # downloaded on first use

    DEVICE: str          = "0" if torch.cuda.is_available() else "cpu"

    # Input size and loss
    IMG_SIZE: int        = 640          # fresh models, and checkpoints that do not store their 'imgsz'
    # Loss gains (ASTROxTRAIN.py --gains changes them). box / mask / cls / dfl / root are 10x the Ultralytics
    # defaults (box 7.5, cls 0.5, dfl 1.5, pose 12) with the same ratios. root = the stem-point (Wing) loss;
    # gate = the TG-HWD band gates (--arch p2-tghwd only; 0 = gates without supervision). With AdamW, and gradient
    # clipping active on every step at either scale, only the ratios matter.
    LOSS_GAINS: dict = {"box": 75.0, "mask": 75.0, "cls": 5.0, "dfl": 15.0, "root": 120.0, "gate": 1.0}

    # Augmentation in scratch mode (fine-tune mode turns off mosaic, mixup, rotation and copy-paste; scale ±5 %)
    HYP: dict = {
        "mosaic":     1.0,              # Mosaic probability
        "mixup":      0.15,             # MixUp probability
        "copy_paste": 0.20,             # weed copy-paste (the weed classes come from the data.yaml names)
        "fliplr":     0.5,              # horizontal flip
        "flipud":     0.2,              # vertical flip
        "hsv_h":      0.015,            # HSV hue
        "hsv_s":      0.7,              # HSV saturation
        "hsv_v":      0.4,              # HSV value
        "degrees":    10.0,             # rotation
        "translate":  0.1,              # translation
        "scale":      0.5,              # scale jitter (--scale-aug changes it)
    }

    # Operating point (Python and C++ use the same values)
    CONF_THRES: float    = 0.25         # deployment confidence: root PCK / E2E, tracking, spraying
    IOU_THRES: float     = 0.60         # class-aware NMS IoU

    # Default dataset: UNIVERSAL_DATASET (LOCAL_DATASET + CropAndWeed; every plant has a box, a mask and a root)
    DATA_YAML: str       = str(_PROJECT_ROOT / "DATAxLAB" / "UNIVERSAL_DATASET" / "data.yaml")

    # The legacy 4-class model (Tito baseline) and the drawing colours (BGR)
    CLASS_NAMES = {
        0: "crop_small_leaf",
        1: "crop_large_leaf",
        2: "weed_small_leaf",
        3: "weed_large_leaf",
    }
    CLASS_COLORS = {
        0: (0, 220, 0),     # bright green
        1: (0, 140, 0),     # forest green
        2: (0, 0, 240),     # red
        3: (0, 100, 200),   # dark orange
    }
    ROOT_COLOR = (255, 0, 255)          # magenta stem point


cfg = Config()


def load_data_cfg(data_yaml) -> dict:
    """Read a data.yaml (Ultralytics / Roboflow layout).

    `path` is relative to the yaml file; without one (a Roboflow export) it is the yaml's own folder. The labels
    of a split sit next to its images, in the same place with the last 'images' folder renamed to 'labels'.
    Returns {'nc', 'names': {id: name}, 'dirs': {split: (images_dir, labels_dir)}, 'weed_classes': [ids]}."""
    data_yaml = Path(data_yaml)
    with open(data_yaml) as f:
        d = yaml.safe_load(f)
    base = Path(d.get("path") or ".")
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()
    names = d.get("names", cfg.CLASS_NAMES)
    if isinstance(names, (list, tuple)):
        names = {i: n for i, n in enumerate(names)}
    dirs = {}
    for split in ("train", "val", "test"):
        if d.get(split):
            img_dir = base / d[split]
            parts = list(img_dir.parts)
            idx = max((i for i, p in enumerate(parts) if p == "images"), default=None)
            lbl_dir = Path(*parts[:idx], "labels", *parts[idx + 1:]) if idx is not None else img_dir.parent / "labels"
            dirs[split] = (str(img_dir), str(lbl_dir))
    return {
        "nc": int(d.get("nc", len(names))),
        "names": names,
        "dirs": dirs,
        "weed_classes": [i for i, n in names.items() if "weed" in str(n).lower()],
    }
