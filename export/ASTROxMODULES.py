"""The network blocks that YOLO11-seg does not have.

- SPDConv: space-to-depth downsampling (the 'p2-spd' arm).
- haar_dwt / TGHWD: Haar wavelet downsampling with a stem-guided gate (the 'p2-tghwd' arm).
- CustomSegmentHead: the YOLO11 segmentation head plus a fourth branch, cv5, for the stem-root point.

Checkpoints pickle these classes by name (ASTROxMODULES.<class>), so the class names must stay as they are.
"""

import math

import torch
import torch.nn as nn
from ultralytics.nn.modules.head import Segment, Detect
from ultralytics.nn.modules.block import Proto
from ultralytics.nn.modules.conv import Conv


class SPDConv(nn.Module):
    """SPD-Conv: a stride-2 Conv replacement that throws no pixel away (Sunkara & Luo, ECML-PKDD 2022,
    "No More Strided Convolutions or Pooling", arXiv:2208.03641).

        space-to-depth : (B, C1, S, S) → (B, scale²·C1, S/scale, S/scale). For scale 2 the 2×2 sub-images
                         x[::2, ::2], x[1::2, ::2], x[::2, 1::2], x[1::2, 1::2] are stacked as channels: the map
                         gets smaller, nothing is lost (a strided conv or pooling drops 3 of every 4 pixels).
        conv           : a stride-1 conv, scale²·C1 → c2 channels (the paper: a stride here would lose the
                         detail again).

    Args:
        c1    : input channels.
        c2    : output channels (the same as the stride-2 Conv it replaces).
        k     : kernel size of the stride-1 conv (default 3).
        scale : downsampling factor (default 2, like a stride-2 conv).
    """

    def __init__(self, c1, c2, k=3, scale=2):
        super().__init__()
        self.scale = scale
        # A standard YOLO Conv (Conv2d + BN + SiLU), as in the paper's YOLOv5 version
        self.conv = Conv(c1 * scale * scale, c2, k, 1)

    def forward(self, x):
        s = self.scale
        # The (j, i) order gives the paper's f(0,0), f(1,0), f(0,1), f(1,1) for s = 2. The conv that follows is
        # learned, so the order of the sub-images does not change what the block can learn.
        x = torch.cat([x[..., i::s, j::s] for j in range(s) for i in range(s)], 1)
        return self.conv(x)


def haar_dwt(x):
    """One level of the 2-D Haar wavelet transform: (B, C, H, W) → LL, Dh, Dv, Dd, each (B, C, H/2, W/2).

    For each 2×2 block with a, b in the top row and c, d in the bottom row:
        LL = (a + b + c + d) / 2     the local mean (low-pass)
        Dh = (a − b + c − d) / 2     difference between columns → vertical edges
        Dv = (a + b − c − d) / 2     difference between rows    → horizontal edges
        Dd = (a − b − c + d) / 2     diagonal detail
    The same result as pytorch_wavelets DWTForward(wave='haar'), which HWD uses (Xu et al., Pattern Recognition
    2023), written with slicing and add / subtract so that it exports to ONNX and TensorRT without that library.
    """
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return (a + b + c + d) * 0.5, (a - b + c - d) * 0.5, (a + b - c - d) * 0.5, (a - b - c + d) * 0.5


class TGHWD(nn.Module):
    """TG-HWD, Task-Guided Haar Wavelet Downsampling (proposed). HWD (Xu et al., Pattern Recognition 2023) whose
    3 detail bands are scaled by a gate per band and pixel. The stem-root points supervise the gate (ASTROxLOSS,
    loss gain 'gate'); --gains gate=0 trains the same gate without supervision (the TGHWD0 arm).

        (LL, Dh, Dv, Dd) = Haar(x)                                                   haar_dwt
        Z  = Conv1×1+bias( DW3×3-BN-SiLU( Conv1×1-BN-SiLU([LL; |Dh|; |Dv|; |Dd|]) ))   one gate logit per band
        D̃k = Dk ⊙ (1 + σ(Zk)),  k ∈ {h, v, d}                                        only amplifies, never erases
        y  = Conv1×1-BN-SiLU([LL; D̃h; D̃v; D̃d])                                       HWD's 1×1 conv-BN-act

    The gate sees the band magnitudes. The two sides of a stem, and a flipped image, give Haar differences of
    opposite sign, so a gate that is linear in the signed bands cannot fire on both (an earlier version with
    signed bands stayed closed at P2: root-vs-background AUC 0.71–0.77). The last gate conv has a bias and no BN;
    the bias starts at the focal-loss prior π = 0.01 (RetinaNet / CenterNet), so the gate starts closed (plain
    HWD) and opens where it helps. The gate logits of the last training forward pass are kept in `gate_logits`
    for the loss (None in eval mode, so export and inference do not see them). Used at P2 / P3 only (backbone
    layers 1 and 3), where the tiny weeds are.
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
    """The YOLO11 segmentation head with a fourth branch for the stem-root point. Per detection level:
        cv2 → box distribution (DFL)
        cv3 → class scores
        cv4 → mask coefficients
        cv5 → stem-root point (x, y)

    Args:
        nc        : number of classes.
        nm        : mask prototype channels (default 32).
        npr       : prototype network channels (default 256).
        ch        : input channels per level from the neck: (P3, P4, P5), or (P2, P3, P4, P5) for the P2 models.
        kpt_shape : (n_keypoints, dims); (1, 2) for one root point.

    The mask prototypes and the root-branch width always come from P3, so masks stay at N/4 (what the C++ code
    expects) and the root branch keeps its width when a P2 level is added.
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
        Export → (outputs, proto). Inference → ((combined_tensor, proto), preds_dict).
        """
        outputs = Detect.forward(self, x)
        preds   = outputs[1] if isinstance(outputs, tuple) else outputs
        proto   = self.proto(x[getattr(self, "proto_idx", 0)])   # heads pickled before the P2 models have no proto_idx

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
        """Raw root offsets → input pixels: (raw · 2 + anchor − 0.5) · stride."""
        ndim = self.kpt_shape[1]
        y = kpts.clone()
        y[:, 0::ndim] = (y[:, 0::ndim] * 2.0 + (self.anchors[0] - 0.5)) * self.strides
        y[:, 1::ndim] = (y[:, 1::ndim] * 2.0 + (self.anchors[1] - 0.5)) * self.strides
        return y
