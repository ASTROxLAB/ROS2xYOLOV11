# ─────────────────────────────────────────────────────────────────────────────
#  ⚡ ASTRO_UTILS.PY — MODEL BUILDER, METRICS & VISUALIZATION PRIMITIVES ⚡
# ─────────────────────────────────────────────────────────────────────────────
#  Logic  : Registers CustomSegmentHead with Ultralytics model factory, calculates
#           normalized and absolute PCK metrics, and fast-renders overlays.
#  Goal   : Shared verification, batch preparation, and rendering engine.
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

_THIS = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS.parent.parent
for _p in [str(_THIS), str(_PROJECT_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from astro_config import cfg
except ImportError:
    try:
        from config import cfg
    except ImportError:
        from models.yolo11s_seg_root.config import cfg


def calculate_pck(pred_kpts: torch.Tensor, gt_kpts: torch.Tensor, gt_bboxes: torch.Tensor, alpha: float = 0.10) -> float:
    """Calculate Percentage of Correct Keypoints (PCK@alpha).

    Formula (Eq. 32):
        PCK@alpha = (1/N) * sum( 1{ dist(pred, gt) / diag < alpha } )
    """
    if len(pred_kpts) == 0:
        return 0.0

    dists = torch.norm(pred_kpts - gt_kpts, dim=1)
    diags = torch.norm(gt_bboxes[:, 2:4] - gt_bboxes[:, 0:2], dim=1).clamp(min=1e-6)
    ratios = dists / diags
    correct = (ratios <= alpha).sum().item()
    return (correct / len(pred_kpts)) * 100.0


def calculate_abspck(pred_kpts: torch.Tensor, gt_kpts: torch.Tensor, pixel_threshold: float = 10.0) -> float:
    """Calculate Absolute Distance PCK (AbsPCK@px)."""
    if len(pred_kpts) == 0:
        return 0.0
    dists = torch.norm(pred_kpts - gt_kpts, dim=1)
    correct = (dists <= pixel_threshold).sum().item()
    return (correct / len(pred_kpts)) * 100.0


def prepare_batch(targets, device):
    """Convert a flat list of per-object target dicts or batch dict into a tensor dict for CustomLoss."""
    dev = "cpu" if device == "cpu" else (f"cuda:{device}" if str(device).isdigit() else device)
    if isinstance(targets, dict):
        return {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in targets.items()}
    if not targets:
        return None

    batch_idx, cls_list, bboxes, masks, kpts = [], [], [], [], []
    for t in targets:
        batch_idx.append(t["image_id"])
        cls_list.append(t["cls"])
        bboxes.append(torch.as_tensor(t["box"], dtype=torch.float32))
        kpts.append(torch.as_tensor(t["keypoint"], dtype=torch.float32))
        masks.append(t["mask"])

    if not batch_idx:
        return None

    return {
        "batch_idx": torch.tensor(batch_idx, device=dev),
        "cls":       torch.tensor(cls_list, device=dev),
        "bboxes":    torch.stack(bboxes).to(dev),
        "masks":     torch.stack(masks).to(dev),
        "keypoints": torch.stack(kpts).to(dev),
    }


class ModelBuilder:
    """Builds and registers the YOLO11s-Seg-Root model with root-point regression."""

    _registered = False

    @classmethod
    def register(cls):
        """Register CustomSegmentHead into Ultralytics parser namespace."""
        if cls._registered:
            return

        import ultralytics.nn.tasks as tasks
        import sys
        try:
            from astro_modules import CustomSegmentHead
            import astro_modules
        except ImportError:
            from modules import CustomSegmentHead
            import modules as astro_modules

        sys.modules["astro_modules"] = astro_modules
        sys.modules["ASTROxMODULES"] = astro_modules
        sys.modules["modules"] = astro_modules

        tasks.CustomSegmentHead = CustomSegmentHead
        _original_parse = tasks.parse_model

        def _patched_parse(d, ch, verbose=True):
            all_layers = d["backbone"] + d["head"]
            custom_indices = [
                (i, f, n, m, list(a))
                for i, (f, n, m, a) in enumerate(all_layers)
                if m == "CustomSegmentHead"
            ]
            if not custom_indices:
                return _original_parse(d, ch, verbose)

            d_copy = copy.deepcopy(d)
            backbone_len = len(d_copy["backbone"])
            for idx, *_ in custom_indices:
                layer_idx = idx - backbone_len
                if 0 <= layer_idx < len(d_copy["head"]):
                    d_copy["head"][layer_idx][2] = "Segment"

            model, save = _original_parse(d_copy, ch, verbose)

            for idx, f, n, m_name, orig_args in custom_indices:
                seg = model[idx]
                ch_list = [seg.cv2[i][0].conv.in_channels for i in range(len(seg.cv2))]
                head = CustomSegmentHead(
                    nc=seg.nc, nm=seg.nm, npr=seg.npr, ch=tuple(ch_list)
                )
                for attr in ("cv2", "cv3", "cv4", "proto", "dfl"):
                    if hasattr(seg, attr):
                        setattr(head, attr, getattr(seg, attr))
                head.i = seg.i
                head.f = seg.f
                head.type = "modules.CustomSegmentHead"
                head.np = sum(x.numel() for x in head.parameters())
                head.stride = seg.stride
                model[idx] = head

            return model, save

        tasks.parse_model = _patched_parse
        cls._registered = True

    @classmethod
    def build(cls, weights_path=None, device="cpu", model_scale="s"):
        """Construct the YOLO11s model with CustomSegmentHead."""
        cls.register()
        map_dev = "cpu" if device == "cpu" else (f"cuda:{device}" if str(device).isdigit() else device)
        scale_to_use = model_scale

        if weights_path and os.path.exists(weights_path):
            ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
            state_dict = ckpt["model"].state_dict() if "model" in ckpt else ckpt
            
            # Auto-detect scale from state_dict tensor shapes
            # If cv4 has shape 64, it is scale 'm'; if 32, it is scale 's'
            for k, v in state_dict.items():
                if "cv4.0.0.conv.weight" in k:
                    if v.shape[0] == 64:
                        scale_to_use = "m"
                    elif v.shape[0] == 32:
                        scale_to_use = "s"
                    break

            print(f"[ModelBuilder] Detected scale '{scale_to_use}' from weights. Instantiating YOLO11{scale_to_use}-Seg-Root...")
            yaml_dict = copy.deepcopy(yaml.safe_load(open(cfg.YAML_PATH)))
            yaml_dict["scale"] = scale_to_use
            model = YOLO(cfg.YAML_PATH, task="segment")

            print(f"[ModelBuilder] Loading trained weights from {weights_path}...")
            model.model.load_state_dict(state_dict, strict=False)
        else:
            print(f"[ModelBuilder] Instantiating native YOLO11{scale_to_use}-Seg-Root from {Path(cfg.YAML_PATH).name}...")
            model = YOLO(cfg.YAML_PATH, task="segment")
            pretrained = cfg.BASE_PRETRAINED
            if os.path.exists(pretrained):
                print(f"[ModelBuilder] Transferring pretrained backbone/neck weights from {pretrained}...")
                base_ckpt = torch.load(pretrained, map_location=map_dev, weights_only=False)
                base_state = base_ckpt["model"].state_dict() if "model" in base_ckpt else base_ckpt
                # Match parameters
                model_state = model.model.state_dict()
                transferred = 0
                for k, v in base_state.items():
                    if k in model_state and model_state[k].shape == v.shape:
                        model_state[k] = v
                        transferred += 1
                model.model.load_state_dict(model_state)
                print(f"[ModelBuilder] Transferred {transferred} parameters successfully.")

        model.to(map_dev)
        return model


# ─────────────────────────────────────────────────────────────────────────────
#  🎨 FAST DRAWING HELPERS & VISUALIZATION PRIMITIVES 🎨
# ─────────────────────────────────────────────────────────────────────────────

def draw_prediction(image: np.ndarray, box: tuple, mask: np.ndarray, root_pt: tuple,
                    cls_id: int, conf: float, track_id: int | None = None) -> np.ndarray:
    """ 🎨 DRAW PREDICTION: Render bounding box, leaf mask, and stem-root point
    image: Input BGR image canvas
    box: Bounding box tuple (x1, y1, x2, y2)
    mask: Binary segmentation mask (H, W) or None
    root_pt: Sub-pixel root coordinates (rx, ry)
    cls_id: Semantic class index (0..3)
    conf: Confidence score [0..1]
    track_id: Optional ByteTrack unique tracking ID
    Returns: Annotated BGR image canvas
    """
    color = cfg.CLASS_COLORS.get(cls_id, (0, 255, 0))
    ih, iw = image.shape[:2]
    x1 = max(0, min(iw - 1, int(box[0])))
    y1 = max(0, min(ih - 1, int(box[1])))
    x2 = max(0, min(iw, int(box[2])))
    y2 = max(0, min(ih, int(box[3])))

    # 🎭 Overlay Mask (Fast ROI blending)
    if mask is not None and y2 > y1 and x2 > x1:
        roi_mask = mask[y1:y2, x1:x2]
        if roi_mask.any():
            roi_img = image[y1:y2, x1:x2]
            roi_overlay = roi_img.copy()
            roi_overlay[roi_mask > 0] = np.array(color, dtype=np.uint8)
            image[y1:y2, x1:x2] = cv2.addWeighted(roi_overlay, 0.40, roi_img, 0.60, 0)

    # 📦 Draw Bounding Box & Label Tag (with optional ByteTrack ID)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cname = cfg.CLASS_NAMES.get(cls_id, 'obj')
    label = f"#{int(track_id)} {cname} {conf:.2f}" if track_id is not None else f"{cname} {conf:.2f}"
    font_s = max(0.45, min(iw, ih) / 1600.0)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_s, 1)
    y_tag = max(th + 6, y1)
    cv2.rectangle(image, (x1, y_tag - th - 6), (x1 + tw + 4, y_tag), color, -1)
    cv2.putText(image, label, (x1 + 2, y_tag - 4), cv2.FONT_HERSHEY_SIMPLEX, font_s, (255, 255, 255), 1, cv2.LINE_AA)

    # 🎯 Draw High-Contrast Stem-Root Point (clamped inside bounding box)
    if root_pt is not None:
        root_scale = max(2.4, min(iw, ih) / 360.0)
        root_core_radius = max(10, int(round(4.0 * root_scale)))
        root_mid_radius = max(root_core_radius + 3, int(round(6.0 * root_scale)))
        root_outer_radius = max(root_mid_radius + 2, int(round(8.0 * root_scale)))
        root_outer_thickness = max(3, int(round(2.8 * root_scale)))
        root_mid_thickness = max(2, int(round(1.9 * root_scale)))

        box_min_x = min(x1, x2)
        box_min_y = min(y1, y2)
        box_max_x = max(box_min_x, max(x1, x2) - 1)
        box_max_y = max(box_min_y, max(y1, y2) - 1)

        safe_min_x = min(box_min_x + root_outer_radius, box_max_x)
        safe_min_y = min(box_min_y + root_outer_radius, box_max_y)
        safe_max_x = max(safe_min_x, box_max_x - root_outer_radius)
        safe_max_y = max(safe_min_y, box_max_y - root_outer_radius)

        rx = max(safe_min_x, min(safe_max_x, int(root_pt[0])))
        ry = max(safe_min_y, min(safe_max_y, int(root_pt[1])))

        rc = cfg.ROOT_COLOR
        cv2.circle(image, (rx, ry), root_outer_radius, (0, 0, 0), root_outer_thickness)
        cv2.circle(image, (rx, ry), root_mid_radius, (255, 255, 255), root_mid_thickness)
        cv2.circle(image, (rx, ry), root_core_radius, rc, -1)

    return image
