"""The network blocks that YOLO11-seg does not have.

- SPDConv:           space-to-depth downsampling (the 'p2-spd' arm).
- CustomSegmentHead: the YOLO11 segmentation head plus a fourth branch, cv5, for the root point.

Checkpoints pickle these classes by name; yolo_builder aliases ASTROxMODULES and modules in sys.modules.
"""

import torch
import torch.nn as nn
from ultralytics.nn.modules.head import Segment, Detect
from ultralytics.nn.modules.block import Proto
from ultralytics.nn.modules.conv import Conv


class SPDConv(nn.Module):
    """SPD-Conv: a stride-2 Conv replacement that loses no pixel (Sunkara & Luo, ECML-PKDD 2022, arXiv:2208.03641).

    Args:
        c1:    input channels.
        c2:    output channels (the same as the stride-2 Conv it replaces).
        k:     kernel size of the stride-1 conv (default 3).
        scale: downsampling factor (default 2, like a stride-2 conv).

    How it works:
        1. Space-to-depth: (B, C1, S, S) → (B, scale²·C1, S/scale, S/scale). The 2×2 sub-images are stacked as
           channels, so nothing is lost (a strided conv drops 3 of every 4 pixels).
        2. A stride-1 conv, scale²·C1 → c2 channels.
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


class CustomSegmentHead(Segment):
    """The YOLO11 segmentation head with a fourth branch for the root point.

    Branches per detection level:
        cv2 → box distribution (DFL)
        cv3 → class scores
        cv4 → mask coefficients
        cv5 → root point (x, y)

    Args:
        nc:        number of classes.
        nm:        mask prototype channels (default 32).
        npr:       prototype network channels (default 256).
        ch:        input channels per level: (P3, P4, P5), or (P2, P3, P4, P5) for the P2 models.
        kpt_shape: (n_keypoints, dims); (1, 2) for one root point.

    Note:
        The prototypes and the root-branch width always come from P3, so masks stay at N/4 (what the C++ code
        expects) when a P2 level is added.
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
        """Run the head. What comes back depends on the mode.

        Returns:
            Training:  dict(boxes, scores, feats, mask_coefficient, proto, kpts).
            Export:    (outputs, proto).
            Inference: ((combined_tensor, proto), preds_dict).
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
