# ─────────────────────────────────────────────────────────────────────────────
#  ⚡ ASTROxMODULES.PY — DECOUPLED 4-HEAD NEURAL ARCHITECTURE ⚡
# ─────────────────────────────────────────────────────────────────────────────
#  Logic  : Custom multi-task segmentation head featuring an independent stem-root
#           point regression branch (cv5) running parallel to Box, Mask, and Cls.
#  Goal   : Eliminates morphological root drift caused by wind-bent foliage.
# ─────────────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
from ultralytics.nn.modules.head import Segment, Detect
from ultralytics.nn.modules.block import Proto
from ultralytics.nn.modules.conv import Conv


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
