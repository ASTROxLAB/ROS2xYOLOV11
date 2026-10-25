# ─────────────────────────────────────────────────────────────────────────────
#  ⚡ ASTROxMODULES.PY — DECOUPLED 4-HEAD NEURAL ARCHITECTURE ⚡
# ─────────────────────────────────────────────────────────────────────────────
#  Logic  : Custom multi-task segmentation head featuring an independent stem-root
#           point regression branch (cv5) running parallel to Box, Mask, and Cls.
#  Goal   : Eliminates morphological root drift caused by wind-bent foliage.
# ─────────────────────────────────────────────────────────────────────────────

import math

import torch
import torch.nn as nn
from ultralytics.nn.modules.head import Segment, Detect
from ultralytics.nn.modules.block import Proto
from ultralytics.nn.modules.conv import Conv


class SPDConv(nn.Module):
    """ 🪶 SPD-Conv: Space-to-Depth Convolution (Sunkara & Luo, ECML-PKDD 2022,
    "No More Strided Convolutions or Pooling: A New CNN Building Block for Low-Resolution
    Images and Small Objects", arXiv:2208.03641).

    An information-preserving replacement for a stride-2 downsampling Conv. It is a
    *space-to-depth (SPD) layer followed by a non-strided (stride-1) convolution* (paper §3):

        SPD  : (B, C1, S, S) → (B, scale²·C1, S/scale, S/scale)
               For scale=2 the feature map is split into its 2×2 spatial sub-samples
               f(0,0)=x[::2,::2], f(1,0)=x[1::2,::2], f(0,1)=x[::2,1::2], f(1,1)=x[1::2,1::2],
               concatenated along channels. Spatial shrinks by `scale`, channels grow by
               `scale²` — NOTHING is discarded (unlike a strided conv / pooling).
        Conv : non-strided (stride=1) conv, scale²·C1 → c2, learns to compress the stacked
               detail while retaining all discriminative information (paper: a stride > 1 here
               would re-introduce the very loss SPD avoids).

    Args:
        c1    : input channels.
        c2    : output channels (same as the stride-2 Conv it replaces).
        k     : kernel size of the non-strided conv (default 3).
        scale : spatial downsampling factor (default 2 = stride-2 equivalent).
    """

    def __init__(self, c1, c2, k=3, scale=2):
        super().__init__()
        self.scale = scale
        # Non-strided conv (stride=1); standard YOLO Conv = Conv2d + BN + SiLU, as in the paper's
        # YOLOv5-SPD integration. Input width is scale²·c1 after the space-to-depth stacking.
        self.conv = Conv(c1 * scale * scale, c2, k, 1)

    def forward(self, x):
        s = self.scale
        # Space-to-depth: concat the s×s spatial sub-samples along the channel dim. The (j,i) order
        # reproduces the paper's f(0,0), f(1,0), f(0,1), f(1,1) for s=2; the following conv is
        # learnable so the exact sub-map order does not change representational capacity.
        x = torch.cat([x[..., i::s, j::s] for j in range(s) for i in range(s)], 1)
        return self.conv(x)


def haar_dwt(x):
    """ 🌊 One-level orthonormal 2-D Haar DWT: (B, C, H, W) → LL, Dh, Dv, Dd, each (B, C, H/2, W/2).

    With a, b / c, d the 2×2 block x[2i, 2j], x[2i, 2j+1] / x[2i+1, 2j], x[2i+1, 2j+1]:
        LL = (a + b + c + d) / 2     low-pass (local mean)
        Dh = (a − b + c − d) / 2     column difference → vertical edges
        Dv = (a + b − c − d) / 2     row difference    → horizontal edges
        Dd = (a − b − c + d) / 2     diagonal detail
    The same transform as pytorch_wavelets DWTForward(wave='haar') used by HWD (Xu et al., Pattern
    Recognition 2023), written as slicing + add/sub so it exports to ONNX / TensorRT without that library.
    """
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return (a + b + c + d) * 0.5, (a - b + c - d) * 0.5, (a + b - c - d) * 0.5, (a - b - c + d) * 0.5


class TGHWD(nn.Module):
    """ 🌊 TG-HWD: Task-Guided Haar Wavelet Downsampling (proposed). HWD (Xu et al., Pattern Recognition 2023) whose
    3 detail bands are scaled by a per-band spatial gate supervised by the stem-root points (ASTROxLOSS, loss gain
    'gate'; --gains gate=0 = unsupervised self-gate ablation arm).

        (LL, Dh, Dv, Dd) = Haar(x)                                             haar_dwt
        Z  = Conv1×1+b( DW3×3-BN-SiLU( Conv1×1-BN-SiLU([LL; |Dh|; |Dv|; |Dd|]) ))   one gate logit per detail band
        D̃k = Dk ⊙ (1 + σ(Zk)),  k ∈ {h, v, d}                                  amplify-only (never erases detail)
        y  = Conv1×1-BN-SiLU([LL; D̃h; D̃v; D̃d])                                 HWD's 1×1 conv-BN-act
    The gate sees unsigned band magnitudes: the two sides of a stem, and flipped images, give opposite-sign Haar
    differences, so a gate that is linear in the signed bands cannot fire on both (an earlier signed-gate version
    stayed closed at P2: root-vs-background AUC 0.71–0.77). The final logit conv has a bias and no BN, initialised to
    the focal-loss prior π = 0.01 (RetinaNet / CenterNet), so the gate starts closed (plain HWD) and opens where it
    helps. The gate logits of the last training forward are kept in `gate_logits` for the loss (None in eval mode,
    so export / inference are unaffected). Used at P2/P3 only (backbone layers 1, 3), where the tiny weeds are.
    """

    def __init__(self, c1, c2):
        super().__init__()
        mid = max(c1 // 2, 8)
        self.gate = nn.Sequential(Conv(4 * c1, mid, 1, 1), Conv(mid, mid, 3, 1, g=mid), nn.Conv2d(mid, 3, 1))
        nn.init.constant_(self.gate[-1].bias, -math.log((1 - 0.01) / 0.01))
        self.conv = Conv(4 * c1, c2, 1, 1)
        self.gate_logits = None

    def forward(self, x):
        ll, dh, dv, dd = haar_dwt(x)
        z = self.gate(torch.cat([ll, dh.abs(), dv.abs(), dd.abs()], 1))
        self.gate_logits = z if self.training else None
        g = 1 + z.sigmoid()
        return self.conv(torch.cat([ll, dh * g[:, 0:1], dv * g[:, 1:2], dd * g[:, 2:3]], 1))


class CustomSegmentHead(Segment):
    """ 🧠 CUSTOM SEGMENT HEAD: 4-Head decoupled multi-task perception head
    Per FPN level:
        cv2 → box distribution (DFL)
        cv3 → class scores
        cv4 → mask coefficients
        cv5 → root-point [x, y] (decoupled stem-root regression)

    Args:
        nc        : number of object classes.
        nm        : mask prototype channels (default 32).
        npr       : proto network channels (default 256).
        ch        : input channel tuple from neck (P3, P4, P5), or (P2, P3, P4, P5) for the P2 variant.
        kpt_shape : (n_keypoints, dims) — (1, 2) for one root-point.

    The mask prototype and the root-branch width always come from P3, so masks stay at N/4 (the C++
    contract) and the root branch keeps its width when a P2 level is added.
    """

    def __init__(self, nc=80, nm=32, npr=256, ch=(), kpt_shape=(1, 2)):
        super().__init__(nc=nc, nm=nm, npr=npr, ch=ch)
        self._end2end = False
        self.kpt_shape = kpt_shape
        self.nk = kpt_shape[0] * kpt_shape[1]  # = 2
        self.proto_idx = len(ch) - 3            # index of P3: 0 (P3-P5) or 1 (P2-P5)
        if self.proto_idx:
            self.proto = Proto(ch[self.proto_idx], npr, nm)

        c5 = max(ch[self.proto_idx] // 4, self.nk)
        self.cv5 = nn.ModuleList(
            nn.Sequential(Conv(x, c5, 3), Conv(c5, c5, 3), nn.Conv2d(c5, self.nk, 1))
            for x in ch
        )

    @property
    def one2many(self):
        return dict(box_head=self.cv2, cls_head=self.cv3,
                    mask_head=self.cv4, kpt_head=self.cv5)

    def forward_head(self, x, box_head, cls_head, mask_head, kpt_head=None):
        preds = Segment.forward_head(self, x, box_head, cls_head, mask_head)
        if kpt_head is not None:
            bs = x[0].shape[0]
            preds["kpts"] = torch.cat(
                [kpt_head[i](x[i]).view(bs, self.nk, -1) for i in range(self.nl)], 2
            )
        return preds

    def forward(self, x):
        """Training → dict(boxes, scores, feats, mask_coefficient, proto, kpts).
        Inference → ((combined_tensor, proto), preds_dict).
        """
        outputs = Detect.forward(self, x)
        preds   = outputs[1] if isinstance(outputs, tuple) else outputs
        proto   = self.proto(x[getattr(self, "proto_idx", 0)])   # older pickled heads have no proto_idx

        if isinstance(preds, dict):
            preds["proto"] = proto

        if self.training:
            return preds
        if self.export:
            return (outputs, proto)
        return ((outputs[0], proto), preds)

    def _inference(self, x):
        preds = Segment._inference(self, x)
        if "kpts" in x:
            return torch.cat([preds, self.kpts_decode(x["kpts"])], dim=1)
        return preds

    def kpts_decode(self, kpts):
        """Decode raw keypoint offsets to absolute pixel coordinates.

        Formula: decoded = (raw * 2 + anchor - 0.5) * stride
        """
        ndim = self.kpt_shape[1]
        y = kpts.clone()
        y[:, 0::ndim] = (y[:, 0::ndim] * 2.0 + (self.anchors[0] - 0.5)) * self.strides
        y[:, 1::ndim] = (y[:, 1::ndim] * 2.0 + (self.anchors[1] - 0.5)) * self.strides
        return y
