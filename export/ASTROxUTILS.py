# ─────────────────────────────────────────────────────────────────────────────
#  ⚡ ASTROxUTILS.PY — MODEL BUILDER, METRICS & VISUALIZATION PRIMITIVES ⚡
# ─────────────────────────────────────────────────────────────────────────────
#  Logic  : Registers CustomSegmentHead with Ultralytics model factory, decodes
#           predictions + NMS (one implementation for training validation and
#           ASTROxVAL), the root-point evaluation protocol, and overlay drawing.
#  Goal   : One shared protocol for every Python evaluation in the thesis.
# ─────────────────────────────────────────────────────────────────────────────

from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from ultralytics import YOLO

_THIS = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS.parent.parent
for _p in [str(_THIS), str(_PROJECT_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ASTROxCONFIG import cfg
import ASTROxMODULES
sys.modules.setdefault("modules", ASTROxMODULES)   # legacy Tito checkpoints pickled head as 'modules.CustomSegmentHead'


def calculate_pck(pred_kpts: torch.Tensor, gt_kpts: torch.Tensor, gt_bboxes: torch.Tensor, alpha: float = 0.10) -> float:
    """ 📊 PCK METRIC: Calculate Percentage of Correct Keypoints (PCK@alpha)
    pred_kpts: Predicted root coordinates [N, 2]
    gt_kpts: Ground-truth root coordinates [N, 2]
    gt_bboxes: Ground-truth bounding boxes [N, 4] (xyxy)
    alpha: Normalized box-diagonal tolerance (default: 0.10 for PCK@10%)
    Returns: PCK score percentage [0..100]
    """
    if len(pred_kpts) == 0:
        return 0.0

    dists = torch.norm(pred_kpts - gt_kpts, dim=1)
    diags = torch.norm(gt_bboxes[:, 2:4] - gt_bboxes[:, 0:2], dim=1).clamp(min=1e-6)
    ratios = dists / diags
    correct = (ratios <= alpha).sum().item()
    return (correct / len(pred_kpts)) * 100.0


def calculate_abspck(pred_kpts: torch.Tensor, gt_kpts: torch.Tensor, pixel_threshold: float = 10.0) -> float:
    """ 📊 ABS-PCK METRIC: Calculate Absolute Pixel Distance Accuracy
    pred_kpts: Predicted root coordinates [N, 2]
    gt_kpts: Ground-truth root coordinates [N, 2]
    pixel_threshold: Euclidean distance cutoff in native pixels (default: 10.0px)
    Returns: AbsPCK score percentage [0..100]
    """
    if len(pred_kpts) == 0:
        return 0.0
    dists = torch.norm(pred_kpts - gt_kpts, dim=1)
    correct = (dists <= pixel_threshold).sum().item()
    return (correct / len(pred_kpts)) * 100.0


def load_data_cfg(data_yaml) -> dict:
    """Parse data.yaml; resolve `path` relative to the yaml file (Ultralytics convention) and
    return {'nc', 'names', 'dirs': {split: (images_dir, labels_dir)}, 'weed_classes'}."""
    data_yaml = Path(data_yaml)
    with open(data_yaml) as f:
        d = yaml.safe_load(f)
    base = Path(d.get("path") or ".")         # no `path` (Roboflow export): the yaml's own folder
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
            # Swap only the last 'images' path component (not every substring match)
            idx = max((i for i, p in enumerate(parts) if p == "images"), default=None)
            lbl_dir = Path(*parts[:idx], "labels", *parts[idx + 1:]) if idx is not None else img_dir.parent / "labels"
            dirs[split] = (str(img_dir), str(lbl_dir))
    return {
        "nc": int(d.get("nc", len(names))),
        "names": names,
        "dirs": dirs,
        "weed_classes": [i for i, n in names.items() if "weed" in str(n).lower()],
    }


def auto_rect_size(iw: int, ih: int, long_side: int, stride: int = 32) -> tuple[int, int]:
    """Tightest stride-multiple (width, height) canvas for an (iw, ih) view at target long_side."""
    scale = long_side / max(iw, ih, 1)
    tw = max(stride, int(math.ceil(iw * scale / stride) * stride))
    th = max(stride, int(math.ceil(ih * scale / stride) * stride))
    return tw, th


def letterbox_tensor(raw_img: np.ndarray, img_size: int | tuple[int, int], device):
    """Inference preprocessing identical to the validation pipeline (Albumentations LongestMaxSize +
    centered PadIfNeeded(114)) and to ASTROxCORE: BGR→RGB, /255, NCHW float.
    img_size may be an int N (square NxN) or (width, height) tuple for rectangular camera views.
    Returns (tensor, scale, pad_left, pad_top, nh, nw)."""
    ih, iw = raw_img.shape[:2]
    tw, th = (img_size, img_size) if isinstance(img_size, int) else (int(img_size[0]), int(img_size[1]))
    scale = min(th / ih, tw / iw)
    nh, nw = int(round(ih * scale)), int(round(iw * scale))
    pad_top, pad_left = (th - nh) // 2, (tw - nw) // 2
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    canvas[pad_top:pad_top + nh, pad_left:pad_left + nw] = cv2.resize(raw_img, (nw, nh))
    rgb = np.ascontiguousarray(canvas[:, :, ::-1])
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
    return tensor, scale, pad_left, pad_top, nh, nw


class RootPointEvaluator:
    """ 📐 ROOT-POINT PROTOCOL: one evaluation protocol shared by ASTROxTRAIN and ASTROxVAL

    Matching : one-to-one, class-aware, greedy by descending confidence at box IoU >= 0.5
               (same rule as COCO TP assignment and ASTROxOPTIMIZE/val_node.cpp).
    Metrics  : PCK@a  = correct / matched GT          (localization quality given a detection)
               E2E@a  = correct / all visible GT      (missed plants count as failures)
               Abs@px = matched with error <= px pixels (model-input pixel space, i.e. --imgsz)
               mm     = real-world stem error when mm_per_px is given (median / P90 / % within tool
                        radius). mm_per_px is millimetres per pixel in the --imgsz model-input space,
                        under a nadir, flat-ground assumption (one scalar). On a calibrated single-
                        resolution split this is exact; for a tilted camera it is a first-order number.
    """

    ALPHAS = (0.05, 0.10, 0.20)
    ABS_PX = (5.0, 10.0, 20.0)
    TOOL_MM = {"laser": 5.0, "stamp": 10.0, "spray": 25.0}   # weeding-tool working radii (mm)

    def __init__(self, class_names: dict, iou_thr: float = 0.5, mm_per_px: float = None):
        self.class_names = class_names
        self.iou_thr = iou_thr
        self.mm_per_px = mm_per_px
        self.pred, self.gt, self.box, self.cls = [], [], [], []
        self.total_gt = {c: 0 for c in class_names}

    def add(self, det_boxes, det_scores, det_cls, det_kpts, gt_boxes, gt_cls, gt_kpts, gt_vis=None):
        """All coordinates in the same pixel space; boxes xyxy. Tensors on any device."""
        from ultralytics.utils.metrics import box_iou

        gt_cls = gt_cls.long().cpu()
        vis = torch.ones(len(gt_cls), dtype=torch.bool) if gt_vis is None else gt_vis.bool().cpu()
        for c in gt_cls[vis].tolist():
            if c in self.total_gt:
                self.total_gt[c] += 1
        if len(det_boxes) == 0 or len(gt_boxes) == 0:
            return

        iou = box_iou(gt_boxes.float().cpu(), det_boxes.float().cpu())            # (G, D)
        iou = iou * (gt_cls[:, None] == det_cls.long().cpu()[None, :])
        used_g = set()
        for d in det_scores.float().cpu().argsort(descending=True).tolist():
            col = iou[:, d].clone()
            if used_g:
                col[list(used_g)] = 0.0
            g = int(col.argmax())
            if col[g] < self.iou_thr:
                continue
            used_g.add(g)
            if not vis[g]:
                continue
            self.pred.append(det_kpts[d].float().cpu())
            self.gt.append(gt_kpts[g].float().cpu())
            self.box.append(gt_boxes[g].float().cpu())
            self.cls.append(int(gt_cls[g]))

    def _scores(self, mask):
        n = int(mask.sum())
        if n == 0:
            return {"matched": 0}
        p, g, b = (torch.stack(x)[mask] for x in (self.pred, self.gt, self.box))
        out = {"matched": n}
        for a in self.ALPHAS:
            out[f"pck{int(a * 100)}"] = calculate_pck(p, g, b, alpha=a)
        for px in self.ABS_PX:
            out[f"abs{int(px)}px"] = calculate_abspck(p, g, pixel_threshold=px)
        if self.mm_per_px:                                   # real-world stem error
            dist_mm = torch.norm(p - g, dim=1) * self.mm_per_px
            out["median_mm"] = float(dist_mm.quantile(0.50))
            out["p90_mm"]    = float(dist_mm.quantile(0.90))
            out["mean_mm"]   = float(dist_mm.mean())
            for tool, radius in self.TOOL_MM.items():
                out[f"within_{tool}_mm"] = float((dist_mm <= radius).float().mean() * 100.0)
        return out

    @staticmethod
    def _bootstrap_ci(values, reducer, n_boot: int = 1000, seed: int = 0):
        """95% percentile bootstrap CI of reducer(values). reducer takes (array, axis=1). Returns [lo, hi]."""
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            return [0.0, 0.0]
        rng = np.random.default_rng(seed)
        boots = reducer(values[rng.integers(0, values.size, size=(n_boot, values.size))], axis=1)
        return [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)]

    def errors(self) -> dict:
        """Raw matched errors for plots: dist (px), GT box diagonal (px), class, visible GT per class."""
        if not self.cls:
            return {"dist": np.zeros(0), "diag": np.zeros(0), "cls": np.zeros(0, dtype=int), "total_gt": self.total_gt}
        p, g, b = (torch.stack(x).numpy() for x in (self.pred, self.gt, self.box))
        return {"dist": np.linalg.norm(p - g, axis=1), "diag": np.linalg.norm(b[:, 2:] - b[:, :2], axis=1),
                "cls": np.asarray(self.cls), "total_gt": dict(self.total_gt)}

    def compute(self) -> dict:
        cls = torch.tensor(self.cls, dtype=torch.long)
        total = sum(self.total_gt.values())
        overall = self._scores(torch.ones(len(cls), dtype=torch.bool)) if self.cls else {"matched": 0}
        overall["total_gt"] = total
        for a in self.ALPHAS:
            k = f"pck{int(a * 100)}"
            overall[f"e2e{int(a * 100)}"] = overall.get(k, 0.0) * overall["matched"] / max(total, 1)
        per_class = {}
        for c in self.class_names:
            r = self._scores(cls == c) if self.cls else {"matched": 0}
            r["total_gt"] = self.total_gt[c]
            r["e2e10"] = r.get("pck10", 0.0) * r["matched"] / max(r["total_gt"], 1)
            per_class[c] = r
        overall["per_class"] = per_class
        # Worst-class E2E@10: a checkpoint cannot win by trading one class (e.g. weeds) for another
        overall["min_class_e2e10"] = min((r["e2e10"] for r in per_class.values() if r["total_gt"] > 0), default=0.0)

        # Bootstrap 95% CI over matched instances (so a reported gain can be told from seed/sample noise)
        if self.cls:
            p, g, b = (torch.stack(x).numpy() for x in (self.pred, self.gt, self.box))
            dist = np.linalg.norm(p - g, axis=1)
            diag = np.linalg.norm(b[:, 2:] - b[:, :2], axis=1).clip(min=1e-6)
            correct10 = (dist / diag <= 0.10).astype(float)
            overall["pck10_ci"] = self._bootstrap_ci(correct10, lambda a, axis: a.mean(axis=axis) * 100.0)
            if self.mm_per_px:
                overall["median_mm_ci"] = self._bootstrap_ci(dist * self.mm_per_px, np.median)
        return overall


def predict_batch(model, criterion, imgs, conf_thres: float, iou_thres: float, nc: int, max_det: int = 300,
                  class_map=None):
    """Forward pass + decoding + class-aware NMS, shared by training validation and ASTROxVAL.
    Decoding is identical to the exported graph (CustomSegmentHead._inference): boxes via DFL, root
    point = (raw * 2 + anchor - 0.5) * stride. Returns (detections, proto); each detection row is
    [x1, y1, x2, y2, score, cls, 32 mask coefficients, root_x, root_y] in model-input pixels.
    class_map (model class → output class, e.g. [0, 0, 1, 1] for the legacy 4-class model on crop / weed)
    merges class scores by max BEFORE NMS, so the model behaves like an `nc`-class model (no duplicates)."""
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import xyxy2xywh
    from ultralytics.utils.tal import make_anchors

    head = model.model.model[-1]
    head.training = True                  # raw training outputs (feats, distributions, kpts)
    preds = model.model(imgs)
    head.training = False
    anchor_points, stride_tensor = make_anchors(preds["feats"], head.stride, 0.5)

    kpts = preds["kpts"].permute(0, 2, 1).contiguous().clone()
    kpts[..., 0] = (kpts[..., 0] * 2.0 + (anchor_points[:, 0] - 0.5)) * stride_tensor[:, 0]
    kpts[..., 1] = (kpts[..., 1] * 2.0 + (anchor_points[:, 1] - 0.5)) * stride_tensor[:, 0]
    boxes = criterion.bbox_decode(anchor_points, preds["boxes"].permute(0, 2, 1).contiguous()) * stride_tensor

    scores = preds["scores"].sigmoid()                                    # (B, nc_model, A)
    if class_map is not None:
        scores = torch.stack([scores[:, [i for i, t in enumerate(class_map) if t == c]].amax(1) for c in range(nc)], 1)
    nms_input = torch.cat([xyxy2xywh(boxes).permute(0, 2, 1), scores,
                           preds["mask_coefficient"], kpts.permute(0, 2, 1)], dim=1)
    dets = non_max_suppression(nms_input, conf_thres=conf_thres, iou_thres=iou_thres, nc=nc, max_det=max_det)
    return dets, preds["proto"]


def masks_from_dets(proto, det, img_size: int | tuple[int, int], chunk: int = 64) -> torch.Tensor:
    """Binary instance masks (N, H, W) as bool, built in chunks so 300 detections at
    960-1280 px stay within a few hundred MB (float masks would need ~2 GB at 1280)."""
    from ultralytics.utils.ops import process_mask
    tw, th = (img_size, img_size) if isinstance(img_size, int) else (int(img_size[0]), int(img_size[1]))
    if det is None or not len(det):
        return torch.zeros(0, th, tw, dtype=torch.bool, device=proto.device)
    proto_f, det_f = proto.float(), det.float()
    return torch.cat([process_mask(proto_f, det_f[i:i + chunk, 6:38], det_f[i:i + chunk, :4], (th, tw),
                                   upsample=True) > 0.5 for i in range(0, len(det), chunk)])


def infer_images_batch(
    model,
    criterion,
    raw_bgrs: list[np.ndarray],
    imgsz: int | tuple[int, int],
    conf_thres: float,
    iou_thres: float,
    max_det: int = 300,
    with_masks: bool = True,
    rect: bool = False,
    half: bool = False,
    roi_y: tuple[int, int] | None = None,
) -> list[dict]:
    """Batched multi-view inference (e.g. batch=2 for stacked dual-camera tractor frames) with optional
    soil ROI vertical crop (roi_y=(y0, y1)), stride-32 rectangular canvas (rect=True, 0 wasted grey bars),
    FP16 Tensor Core autocast (half=True), and GPU nearest-neighbor mask upsampling.
    All returned boxes, roots, and masks are in the ORIGINAL (ih, iw) pixel space of each input view."""
    import time
    if not raw_bgrs:
        return []
    dev = next(model.model.parameters()).device
    ih, iw = raw_bgrs[0].shape[:2]
    y0, y1 = (max(0, int(roi_y[0])), min(ih, int(roi_y[1]))) if roi_y is not None else (0, ih)
    if y1 <= y0:
        y0, y1 = 0, ih
    ch = y1 - y0

    if isinstance(imgsz, int):
        tw, th = auto_rect_size(iw, ch, imgsz) if rect else (imgsz, imgsz)
    else:
        tw, th = int(imgsz[0]), int(imgsz[1])

    scale = min(th / ch, tw / iw)
    nh, nw = int(round(ch * scale)), int(round(iw * scale))
    pad_top, pad_left = (th - nh) // 2, (tw - nw) // 2

    bs = len(raw_bgrs)
    canvases = np.full((bs, th, tw, 3), 114, dtype=np.uint8)
    for b, img in enumerate(raw_bgrs):
        crop = img[y0:y1, :] if (y0 > 0 or y1 < ih) else img
        canvases[b, pad_top:pad_top + nh, pad_left:pad_left + nw] = cv2.resize(crop, (nw, nh))
    rgb = np.ascontiguousarray(canvases[:, :, :, ::-1])
    tensor = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(dev, non_blocking=True).float() / 255.0

    if tensor.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    use_amp = bool(half and tensor.is_cuda)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        dets, protos = predict_batch(model, criterion, tensor, conf_thres, iou_thres, int(model.model.model[-1].nc),
                                     max_det=max_det)
    if tensor.is_cuda:
        torch.cuda.synchronize()
    batch_ms = (time.perf_counter() - t0) * 1000.0
    per_view_ms = batch_ms / bs

    results = []
    for b in range(bs):
        det = dets[b].float()
        offset = torch.tensor([pad_left, pad_top], device=det.device, dtype=det.dtype)
        boxes = (det[:, :4] - offset.repeat(2)) / scale
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, iw)
        boxes[:, 1::2] = (boxes[:, 1::2].clamp(0, ch) + y0).clamp(0, ih)
        roots = (det[:, 38:40] - offset) / scale
        roots[:, 0] = roots[:, 0].clamp(0, iw - 1)
        roots[:, 1] = (roots[:, 1].clamp(0, ch - 1) + y0).clamp(0, ih - 1)
        masks = None
        if with_masks:
            if len(det):
                m = masks_from_dets(protos[b], det, (tw, th))[:, pad_top:pad_top + nh, pad_left:pad_left + nw]
                m_up = F.interpolate(m[:, None].float(), size=(ch, iw), mode="nearest").squeeze(1).byte().cpu().numpy()
                if y0 == 0 and y1 == ih:
                    masks = [m_up[k] for k in range(len(det))]
                else:
                    masks = []
                    for k in range(len(det)):
                        full_m = np.zeros((ih, iw), dtype=np.uint8)
                        full_m[y0:y1, :] = m_up[k]
                        masks.append(full_m)
            else:
                masks = []
        results.append({
            "boxes": boxes.cpu().numpy(),
            "scores": det[:, 4].cpu().numpy(),
            "cls": det[:, 5].long().cpu().numpy(),
            "roots": roots.cpu().numpy(),
            "masks": masks,
            "infer_ms": per_view_ms,
            "batch_ms": batch_ms,
            "tensor_size": (tw, th),
            "roi_y": (y0, y1),
        })
    return results


def infer_image(model, criterion, raw_bgr: np.ndarray, imgsz: int | tuple[int, int], conf_thres: float, iou_thres: float,
                max_det: int = 300, with_masks: bool = True, rect: bool = False, half: bool = False,
                roi_y: tuple[int, int] | None = None) -> dict:
    """One image, end to end, for the tools (predict / benchmark / auto-annotation): letterbox →
    shared decode + class-aware NMS (predict_batch) → detections in ORIGINAL image pixels.
    Returns dict(boxes (N,4) xyxy, scores (N,), cls (N,) int, roots (N,2), masks [HxW uint8] | None,
    infer_ms = forward + decode + NMS)."""
    if rect or half or roi_y is not None or not isinstance(imgsz, int):
        return infer_images_batch(model, criterion, [raw_bgr], imgsz, conf_thres, iou_thres,
                                  max_det=max_det, with_masks=with_masks, rect=rect, half=half, roi_y=roi_y)[0]
    import time
    dev = next(model.model.parameters()).device
    ih, iw = raw_bgr.shape[:2]
    tensor, scale, pad_left, pad_top, nh, nw = letterbox_tensor(raw_bgr, imgsz, dev)
    if tensor.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        dets, proto = predict_batch(model, criterion, tensor, conf_thres, iou_thres, int(model.model.model[-1].nc),
                                    max_det=max_det)
    if tensor.is_cuda:
        torch.cuda.synchronize()          # CUDA launches are async: time the kernels, not the launch
    infer_ms = (time.perf_counter() - t0) * 1000.0
    det = dets[0]

    offset = torch.tensor([pad_left, pad_top], device=det.device, dtype=det.dtype)
    boxes = (det[:, :4] - offset.repeat(2)) / scale
    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, iw)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, ih)
    roots = (det[:, 38:40] - offset) / scale
    roots[:, 0] = roots[:, 0].clamp(0, iw - 1)
    roots[:, 1] = roots[:, 1].clamp(0, ih - 1)
    masks = None
    if with_masks:
        m = masks_from_dets(proto[0], det, imgsz)[:, pad_top:pad_top + nh, pad_left:pad_left + nw]
        masks = [cv2.resize(x, (iw, ih), interpolation=cv2.INTER_NEAREST) for x in m.cpu().numpy().astype(np.uint8)]
    return {"boxes": boxes.cpu().numpy(), "scores": det[:, 4].cpu().numpy(), "cls": det[:, 5].long().cpu().numpy(),
            "roots": roots.cpu().numpy(), "masks": masks, "infer_ms": infer_ms}


def prepare_batch(targets, device):
    """ 📦 PREPARE BATCH: Collate per-object target dicts into pinned CUDA tensors
    targets: Flat list of per-object target dicts or batch dictionary
    device: Target compute device ('cuda', 'cpu', or device index)
    Returns: Dictionary of batched tensors formatted for CustomWingLoss
    """
    dev = "cpu" if device == "cpu" else (f"cuda:{device}" if str(device).isdigit() else device)
    if isinstance(targets, dict):
        return {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in targets.items()}
    if not targets:
        return None

    batch_idx, cls_list, bboxes, masks, kpts, kvis = [], [], [], [], [], []
    for t in targets:
        batch_idx.append(t["image_id"])
        cls_list.append(t["cls"])
        bboxes.append(torch.as_tensor(t["box"], dtype=torch.float32))
        kpts.append(torch.as_tensor(t["keypoint"], dtype=torch.float32))
        kvis.append(float(t.get("kpt_visible", 1.0)))
        m = t["mask"]
        masks.append(m if isinstance(m, torch.Tensor) else torch.from_numpy(m))  # uint8: 4x less memory

    if not batch_idx:
        return None

    return {
        "batch_idx": torch.tensor(batch_idx, device=dev),
        "cls":       torch.tensor(cls_list, device=dev),
        "bboxes":    torch.stack(bboxes).to(dev),
        "masks":     torch.stack(masks).to(dev),
        "keypoints": torch.stack(kpts).to(dev),
        "kpt_visible": torch.tensor(kvis, device=dev),
    }


class ModelBuilder:
    """ 🛠️ MODEL BUILDER: Factory to build, register and transfer weights for YOLO11s-Seg-Root """

    _registered = False

    @classmethod
    def register(cls):
        """Register CustomSegmentHead into Ultralytics parser namespace."""
        if cls._registered:
            return

        import ultralytics.nn.tasks as tasks
        import ASTROxMODULES
        from ASTROxMODULES import CustomSegmentHead, SPDConv, TGHWD
        sys.modules["modules"] = ASTROxMODULES   # checkpoints pickled with the head as 'modules.CustomSegmentHead'

        tasks.CustomSegmentHead = CustomSegmentHead
        # Backbone downsamplers that replace a stride-2 Conv (YAML args: [c2] or [c2, k])
        down_modules = {"SPDConv": lambda c1, c2, a: SPDConv(c1, c2, a[1] if len(a) > 1 else 3),
                        "TGHWD": lambda c1, c2, a: TGHWD(c1, c2)}
        for name in down_modules:
            setattr(tasks, name, getattr(ASTROxMODULES, name))
        _original_parse = tasks.parse_model

        def _patched_parse(d, ch, verbose=True):
            all_layers = d["backbone"] + d["head"]
            custom_indices = [
                (i, f, n, m, list(a))
                for i, (f, n, m, a) in enumerate(all_layers)
                if m == "CustomSegmentHead"
            ]
            down_indices = [
                (i, f, n, m, list(a))
                for i, (f, n, m, a) in enumerate(all_layers)
                if m in down_modules
            ]
            if not custom_indices and not down_indices:
                return _original_parse(d, ch, verbose)

            d_copy = copy.deepcopy(d)
            if getattr(cls, "_current_nc", None) is not None:
                d_copy["nc"] = int(cls._current_nc)
            if hasattr(cls, "_current_scale") and cls._current_scale:
                if getattr(cls, "_legacy_no_c3k", False) and cls._current_scale in d_copy.get("scales", {}):
                    d_copy["scales"]["n"] = d_copy["scales"][cls._current_scale]
                    d_copy["scale"] = "n"   # legacy Tito 'm' YAML kept c3k=False on layers 2,4,12,15,18
                else:
                    d_copy["scale"] = cls._current_scale
            backbone_len = len(d_copy["backbone"])

            def _row(idx):
                return (d_copy["backbone"][idx] if idx < backbone_len
                        else d_copy["head"][idx - backbone_len])

            for idx, *_ in custom_indices:
                layer_idx = idx - backbone_len
                if 0 <= layer_idx < len(d_copy["head"]):
                    d_copy["head"][layer_idx][2] = "Segment"
                    if getattr(cls, "_current_nc", None) is not None and d_copy["head"][layer_idx][3]:
                        d_copy["head"][layer_idx][3][0] = int(cls._current_nc)

            # SPDConv / TGHWD → stride-2 Conv placeholder so the stock parser computes IDENTICAL
            # output channels (width-scaled) and S/2 spatial, keeping all downstream channel bookkeeping
            # and the pretrained-transfer layer names unchanged. The real downsampler is spliced back
            # in below, using the channels read off the placeholder.
            for idx, f, n, m_name, a in down_indices:
                k = a[1] if len(a) > 1 else 3
                _row(idx)[2] = "Conv"
                _row(idx)[3] = [a[0], k, 2]

            model, save = _original_parse(d_copy, ch, verbose)

            for idx, f, n, m_name, a in down_indices:
                placeholder = model[idx]                       # built stride-2 Conv
                c1 = placeholder.conv.in_channels              # true (width-scaled) input channels
                c2 = placeholder.conv.out_channels             # width-scaled output channels
                down = down_modules[m_name](c1, c2, a)
                down.i, down.f, down.type = placeholder.i, placeholder.f, f"modules.{m_name}"
                down.np = sum(x.numel() for x in down.parameters())
                model[idx] = down

            for idx, f, n, m_name, orig_args in custom_indices:
                seg = model[idx]
                ch_list = [seg.cv2[i][0].conv.in_channels for i in range(len(seg.cv2))]
                head = CustomSegmentHead(
                    nc=seg.nc, nm=seg.nm, npr=seg.npr, ch=tuple(ch_list)
                )
                # P2 variant: the head builds its own prototype on P3; Ultralytics' Segment puts it on ch[0]
                attrs = ("cv2", "cv3", "cv4", "dfl") + (("proto",) if head.proto_idx == 0 else ())
                for attr in attrs:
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

    @staticmethod
    def select_yaml(nc: int, c2psa: bool = True, p2: bool = False, down: str = "conv") -> str:
        """Architecture file for any class count (nc=4 or nc=2).
        c2psa=True selects the official YOLO11 C2PSA backbone (with optional P2 head and SPD/TGHWD downsampler);
        c2psa=False selects the legacy non-C2PSA YAML matching older checkpoints (e.g. Tito's 4-class best.pt)."""
        if down != "conv":
            yaml_name = f"YOLO_SEG_BINARY_P2_{down.upper()}.yaml"
            if not c2psa:
                raise ValueError(f"The P2-{down.upper()} variant requires the C2PSA backbone ({yaml_name})")
            return str(_THIS / yaml_name)
        if p2:
            if not c2psa:
                raise ValueError("The P2 variant requires the C2PSA backbone (YOLO_SEG_BINARY_P2.yaml)")
            return str(_THIS / "YOLO_SEG_BINARY_P2.yaml")
        if c2psa:
            return str(_THIS / "YOLO_SEG_BINARY.yaml")
        if nc == 2:
            return str(_THIS / "YOLO_SEG_BINARY_LEGACY.yaml")
        return cfg.YAML_PATH

    @staticmethod
    def infer_arch(state_dict: dict) -> dict:
        """Read scale / class count / C2PSA / P2 presence from checkpoint tensor shapes."""
        stem_ch = state_dict["model.0.conv.weight"].shape[0]          # n=16, s=32, m=64, l=64, x=96
        deep = any(k.startswith("model.2.m.1.") for k in state_dict)   # depth 1.0 (l, x) repeats C3k2 twice
        scale = {16: "n", 32: "s", 96: "x"}.get(stem_ch, "l" if deep else "m")
        nc = next(v.shape[0] for k, v in state_dict.items() if k.endswith("cv3.0.2.bias"))
        c2psa = any(".attn." in k for k in state_dict)
        p2 = any(".cv2.3." in k for k in state_dict)                    # 4 detection levels
        # Backbone downsampler, read off the P3 downsample (layer 3): TG-HWD has a band gate (model.3.gate.*);
        # an SPDConv nests its conv one level deeper (model.3.conv.conv.*) than a plain strided Conv (model.3.conv.*).
        # Removed experiments (2026-10-23, recoverable from git commit 23031e7): RFD / TG-WRFD (CutD branch,
        # model.3.cut.*) and SPD-Conv at all four downsamples (SPDConv also at layer 7).
        if any(k.startswith("model.3.cut.") for k in state_dict):
            raise ValueError("RFD / TG-WRFD checkpoints are no longer supported (removed 2026-10-23; code in git "
                             "commit 23031e7)")
        if any(k.startswith("model.7.conv.conv.") for k in state_dict):
            raise ValueError("SPD-Conv-at-P2..P5 checkpoints are no longer supported: P2-SPD is now SPD-Conv at "
                             "P2/P3 only (old layout in git commit 23031e7)")
        if any(k.startswith("model.3.gate.") for k in state_dict):
            down = "tghwd"
        elif any(k.startswith("model.3.conv.conv.") for k in state_dict):
            down = "spd"
        else:
            down = "conv"
        c3k = any(k.startswith("model.2.m.0.m.") for k in state_dict)
        return {"scale": scale, "nc": int(nc), "c2psa": c2psa, "p2": p2, "down": down, "c3k": c3k}

    @staticmethod
    def remap_to_p2(state_dict: dict) -> dict:
        """Rename a P3-P5 (YOLO_SEG_BINARY / official yolo11-seg) state dict to the P2 layout, so the
        backbone, the top-down neck, the PAN layers and the shape-compatible head branches transfer.
        Layers 0-16 keep their index; PAN 17-22 → 23-28; head 23 → 29 with level i → i + 1 for
        cv2 / cv3 / cv4 / cv5 (cv3 is narrower in the P2 head: only its input depthwise conv matches, the
        shape check in _transfer skips the rest). The prototype (on P3) keeps its name."""
        pan = {17: 23, 18: 24, 19: 25, 20: 26, 21: 27, 22: 28, 23: 29}
        out = {}
        for k, v in state_dict.items():
            parts = k.split(".")
            if len(parts) < 2 or not parts[1].isdigit() or int(parts[1]) not in pan:
                out[k] = v
                continue
            parts[1] = str(pan[int(parts[1])])
            if parts[1] == "29" and len(parts) > 3 and parts[2] in ("cv2", "cv3", "cv4", "cv5") and parts[3].isdigit():
                parts[3] = str(int(parts[3]) + 1)
            out[".".join(parts)] = v
        return out

    @staticmethod
    def class_names(data_yaml, nc: int) -> dict:
        """Class names of a model: its training data.yaml when available, else crop/weed (binary) or the
        legacy 4 leaf-size classes. Never mixes a 4-class name list into a binary model."""
        if data_yaml:
            p = Path(data_yaml)
            p = p if p.is_absolute() else _PROJECT_ROOT / p
            if p.exists():
                names = load_data_cfg(p)["names"]
                if len(names) == nc:
                    return {int(k): str(v) for k, v in names.items()}
        if nc == 2:
            return {0: "crop", 1: "weed"}
        if nc == len(cfg.CLASS_NAMES):
            return dict(cfg.CLASS_NAMES)
        return {i: f"class_{i}" for i in range(nc)}

    @staticmethod
    def resolve_base_pretrained(scale: str) -> str:
        """Official yolo11{scale}-seg.pt in WEIGHTSxLAB, downloaded on first use."""
        if scale == cfg.MODEL_SCALE and os.path.exists(cfg.BASE_PRETRAINED):
            return cfg.BASE_PRETRAINED
        target = _PROJECT_ROOT / "WEIGHTSxLAB" / f"yolo11{scale}-seg.pt"
        if not target.exists():
            from ultralytics.utils.downloads import attempt_download_asset
            print(f"[ModelBuilder] Downloading official {target.name} to {target.parent}...")
            attempt_download_asset(str(target))
        if not target.exists():
            raise FileNotFoundError(
                f"Pretrained weights {target} unavailable. Training from random init is not supported silently; "
                f"download {target.name} from https://github.com/ultralytics/assets/releases into WEIGHTSxLAB/."
            )
        return str(target)

    @staticmethod
    def _transfer(model, state_dict: dict, source: str, expect_complete: bool) -> None:
        """Copy shape-matching tensors and report what did not transfer."""
        model_state = model.model.state_dict()
        skipped = [k for k in model_state if k not in state_dict or state_dict[k].shape != model_state[k].shape]
        for k in model_state:
            if k not in skipped:
                model_state[k] = state_dict[k]
        model.model.load_state_dict(model_state)
        n_ok = len(model_state) - len(skipped)
        print(f"[ModelBuilder] Transferred {n_ok}/{len(model_state)} tensors from {source}.")
        if skipped:
            layers = sorted({int(k.split(".")[1]) for k in skipped if k.split(".")[1].isdigit()})
            msg = f"[ModelBuilder] {len(skipped)} tensors NOT transferred (layers {layers}), e.g. {skipped[:3]}"
            if expect_complete:
                print(f"⚠️  {msg} — checkpoint and architecture do not match!")
            else:
                print(msg)

    @classmethod
    def build(cls, weights_path=None, device="cpu", model_scale="s", yaml_path=None, nc=None):
        """Construct the YOLO11 model with CustomSegmentHead for any scale (n, s, m, l, x).

        weights_path : trained checkpoint; architecture (scale, nc, C2PSA) is read from it unless
                       yaml_path is given (e.g. fine-tuning a 4-class checkpoint into a 2-class head).
        nc           : class count for a fresh model (selects the YAML when yaml_path is None).
        """
        cls.register()
        map_dev = "cpu" if device == "cpu" else (f"cuda:{device}" if str(device).isdigit() else device)

        if weights_path and os.path.exists(weights_path):
            try:
                ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
            except AttributeError as e:   # pickled module class that no longer exists (e.g. RFD / WRFD)
                raise ValueError(f"{weights_path}: {e}. RFD / TG-WRFD checkpoints are no longer supported "
                                 f"(removed 2026-10-23; code in git commit 23031e7)") from None
            if "model" in ckpt:
                state_dict = ckpt["model"].state_dict() if hasattr(ckpt["model"], "state_dict") else ckpt["model"]
            else:
                state_dict = ckpt
            state_dict = {k: v.float() for k, v in state_dict.items()}

            arch = cls.infer_arch(state_dict)
            yaml_to_use = str(yaml_path) if yaml_path else cls.select_yaml(arch["nc"], arch["c2psa"], arch["p2"], arch["down"])
            cls._current_scale = arch["scale"]
            cls._current_nc = int(nc) if (yaml_path and nc is not None) else arch["nc"]
            cls._legacy_no_c3k = not arch["c2psa"] and not arch["c3k"]
            print(f"[ModelBuilder] Checkpoint arch: scale '{arch['scale']}', nc={arch['nc']}, "
                  f"C2PSA={'yes' if arch['c2psa'] else 'no'}, P2={'yes' if arch['p2'] else 'no'}, "
                  f"downsample={arch['down']} → {Path(yaml_to_use).name} (target nc={cls._current_nc})")
            model = YOLO(yaml_to_use, task="segment")
            cls._legacy_no_c3k = False
            cls._current_nc = None
            if model.model.model[-1].nl == 4 and not arch["p2"] and arch["c2psa"]:
                state_dict = cls.remap_to_p2(state_dict)   # P3-P5 checkpoint → P2 model
            cls._transfer(model, state_dict, Path(weights_path).name, expect_complete=yaml_path is None)
        else:
            if weights_path:
                raise FileNotFoundError(f"Weights not found: {weights_path}")
            scale_to_use = model_scale
            target_nc = int(nc or cfg.NC)
            yaml_to_use = str(yaml_path) if yaml_path else cls.select_yaml(target_nc)
            cls._current_scale = scale_to_use
            cls._current_nc = target_nc
            print(f"[ModelBuilder] Instantiating native YOLO11{scale_to_use}-Seg-Root (nc={target_nc}) from {Path(yaml_to_use).name}...")
            model = YOLO(yaml_to_use, task="segment")
            cls._current_nc = None
            pretrained = cls.resolve_base_pretrained(scale_to_use)
            base_ckpt = torch.load(pretrained, map_location="cpu", weights_only=False)
            base_state = base_ckpt["model"].float().state_dict() if "model" in base_ckpt else base_ckpt
            if model.model.model[-1].nl == 4:
                base_state = cls.remap_to_p2(base_state)
            cls._transfer(model, base_state, Path(pretrained).name, expect_complete=False)

        model.astro_arch = {"yaml": Path(yaml_to_use).name, "scale": cls._current_scale,
                            "nc": int(model.model.model[-1].nc), "p2": model.model.model[-1].nl == 4,
                            "down": next(({"SPDConv": "spd", "TGHWD": "tghwd"}[type(m).__name__]
                                          for m in model.model.model
                                          if type(m).__name__ in ("SPDConv", "TGHWD")), "conv")}
        # Training resolution and class names stored by ASTROxTRAIN (older checkpoints: 640 / defaults)
        meta = ckpt if weights_path and isinstance(ckpt, dict) else {}
        model.astro_imgsz = int(meta.get("imgsz", cfg.IMG_SIZE))
        model.astro_names = cls.class_names(meta.get("data"), model.astro_arch["nc"])
        model.to(map_dev)
        return model


# ─────────────────────────────────────────────────────────────────────────────
#  🎨 FAST DRAWING HELPERS & VISUALIZATION PRIMITIVES 🎨
# ─────────────────────────────────────────────────────────────────────────────

def draw_prediction(image: np.ndarray, box: tuple, mask: np.ndarray, root_pt: tuple,
                    cls_id: int, conf: float, track_id: int | None = None,
                    class_names: dict | None = None, class_colors: dict | None = None) -> np.ndarray:
    """ 🎨 DRAW PREDICTION: Render bounding box, leaf mask, and stem-root point
    image: Input BGR image canvas
    box: Bounding box tuple (x1, y1, x2, y2)
    mask: Binary segmentation mask (H, W) or None
    root_pt: Sub-pixel root coordinates (rx, ry)
    cls_id: Semantic class index
    conf: Confidence score [0..1]
    track_id: Optional ByteTrack unique tracking ID
    class_names: Optional dict mapping class id to string name
    class_colors: Optional dict mapping class id to BGR color tuple
    Returns: Annotated BGR image canvas
    """
    c_names = class_names if class_names is not None else cfg.CLASS_NAMES
    if class_colors is not None:
        c_colors = class_colors
    elif len(c_names) == 2:
        c_colors = {0: (0, 220, 0), 1: (0, 0, 240)} # 0: Crop (Green), 1: Weed (Red)
    else:
        c_colors = cfg.CLASS_COLORS

    color = c_colors.get(cls_id, (0, 255, 0))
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
    cname = c_names.get(cls_id, f'class_{cls_id}')
    label = f"#{int(track_id)} {cname} {conf:.2f}" if track_id is not None else f"{cname} {conf:.2f}"
    font_s = max(0.45, min(iw, ih) / 1600.0)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_s, 1)
    y_tag = max(th + 6, y1)
    cv2.rectangle(image, (x1, y_tag - th - 6), (x1 + tw + 4, y_tag), color, -1)
    cv2.putText(image, label, (x1 + 2, y_tag - 4), cv2.FONT_HERSHEY_SIMPLEX, font_s, (255, 255, 255), 1, cv2.LINE_AA)

    # 🎯 Draw Stem-Root Point at its predicted position (Ultralytics keypoint size, thin black rim)
    if root_pt is not None:
        root_radius = max(round((ih + iw) / 2 * 0.003), 2)
        rx, ry = int(round(root_pt[0])), int(round(root_pt[1]))
        cv2.circle(image, (rx, ry), root_radius + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, (rx, ry), root_radius, cfg.ROOT_COLOR, -1, cv2.LINE_AA)

    return image
