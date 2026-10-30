"""Build the YOLO11-Seg-Root network and load its weights (ModelBuilder).

Ultralytics builds a network from a YAML file, but it does not know our layers. ModelBuilder.register() teaches
its YAML parser three of them: CustomSegmentHead (the head with the root branch), SPDConv and TGHWD (the
backbone downsamplers). ModelBuilder.build() then makes a model from either
    - a checkpoint: the scale, class count, P2 level and downsampler are read from its tensors, so any of our
      checkpoints loads without extra options; or
    - the COCO-pretrained yolo11{scale}-seg.pt: a fresh model whose matching layers start from COCO.
"""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

from ASTROxCONFIG import cfg, load_data_cfg
import ASTROxMODULES
from ASTROxMODULES import CustomSegmentHead, SPDConv, TGHWD

_THIS = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS.parent.parent

# Tito's checkpoints pickled the head as 'modules.CustomSegmentHead'
sys.modules.setdefault("modules", ASTROxMODULES)

# Backbone blocks that replace a stride-2 Conv. YAML args: [c2] or [c2, k].
_DOWNSAMPLERS = {
    "SPDConv": lambda c1, c2, args: SPDConv(c1, c2, args[1] if len(args) > 1 else 3),
    "TGHWD": lambda c1, c2, args: TGHWD(c1, c2),
}


class ModelBuilder:
    """Builds YOLO11-Seg-Root models of any scale (n, s, m, l, x) and loads checkpoints into them."""

    _registered = False
    # What the next YAML parse should build. Ultralytics' parse_model only receives the YAML dict, so build()
    # leaves these here for it to read.
    _current_scale = None
    _current_nc = None
    _legacy_no_c3k = False      # Tito's 'm' model: the 'n' depth layout (c3k=False) with 'm' widths

    @classmethod
    def register(cls):
        """Make Ultralytics' YAML parser build our layers (once per process)."""
        if cls._registered:
            return
        import ultralytics.nn.tasks as tasks
        sys.modules["modules"] = ASTROxMODULES

        tasks.CustomSegmentHead = CustomSegmentHead
        for name in _DOWNSAMPLERS:
            setattr(tasks, name, getattr(ASTROxMODULES, name))
        stock_parse = tasks.parse_model

        def parse_model(d, ch, verbose=True):
            return cls._parse(stock_parse, d, ch, verbose)

        tasks.parse_model = parse_model
        cls._registered = True

    @classmethod
    def _parse(cls, stock_parse, d, ch, verbose):
        """Ultralytics' parse_model, with our layers spliced in.

        The stock parser builds stand-ins: a stride-2 Conv for each SPDConv / TGHWD and a Segment head for
        CustomSegmentHead. So it computes the same channels and strides as usual, and the layer names that the
        COCO weights load into stay the same. The real blocks then replace the stand-ins, with the channel counts
        read off them."""
        layers = d["backbone"] + d["head"]
        heads = [i for i, (f, n, m, a) in enumerate(layers) if m == "CustomSegmentHead"]
        downs = [(i, m, list(a)) for i, (f, n, m, a) in enumerate(layers) if m in _DOWNSAMPLERS]
        if not heads and not downs:
            return stock_parse(d, ch, verbose)

        model, save = stock_parse(cls._stand_in_yaml(d, heads, downs), ch, verbose)
        for i, name, args in downs:
            model[i] = cls._downsampler_for(model[i], name, args)
        for i in heads:
            model[i] = cls._head_for(model[i])
        return model, save

    @classmethod
    def _stand_in_yaml(cls, d: dict, heads: list, downs: list) -> dict:
        """A copy of the YAML dict that the stock parser can build: our scale and class count, a Segment head
        instead of CustomSegmentHead, a stride-2 Conv instead of each downsampler."""
        d = copy.deepcopy(d)
        if cls._current_nc is not None:
            d["nc"] = int(cls._current_nc)
        if cls._current_scale:
            if cls._legacy_no_c3k and cls._current_scale in d.get("scales", {}):
                d["scales"]["n"] = d["scales"][cls._current_scale]
                d["scale"] = "n"
            else:
                d["scale"] = cls._current_scale
        n_backbone = len(d["backbone"])

        def row(i):
            return d["backbone"][i] if i < n_backbone else d["head"][i - n_backbone]

        for i in heads:
            if 0 <= i - n_backbone < len(d["head"]):
                row(i)[2] = "Segment"
                if cls._current_nc is not None and row(i)[3]:
                    row(i)[3][0] = int(cls._current_nc)
        for i, _, args in downs:
            row(i)[2] = "Conv"
            row(i)[3] = [args[0], args[1] if len(args) > 1 else 3, 2]
        return d

    @staticmethod
    def _downsampler_for(stand_in, name: str, args: list):
        """The real SPDConv / TGHWD for a stand-in stride-2 Conv, with its (width-scaled) channels."""
        down = _DOWNSAMPLERS[name](stand_in.conv.in_channels, stand_in.conv.out_channels, args)
        down.i, down.f, down.type = stand_in.i, stand_in.f, f"modules.{name}"
        down.np = sum(x.numel() for x in down.parameters())
        return down

    @staticmethod
    def _head_for(seg):
        """CustomSegmentHead built around a stand-in Segment head: it takes over the box, class and mask branches
        (and the prototype, unless a P2 head builds its own on P3) and adds the root branch."""
        ch = tuple(seg.cv2[i][0].conv.in_channels for i in range(len(seg.cv2)))
        head = CustomSegmentHead(nc=seg.nc, nm=seg.nm, npr=seg.npr, ch=ch)
        for attr in ("cv2", "cv3", "cv4", "dfl") + (("proto",) if head.proto_idx == 0 else ()):
            if hasattr(seg, attr):
                setattr(head, attr, getattr(seg, attr))
        head.i, head.f, head.type = seg.i, seg.f, "modules.CustomSegmentHead"
        head.np = sum(x.numel() for x in head.parameters())
        head.stride = seg.stride
        return head

    @staticmethod
    def select_yaml(nc: int, c2psa: bool = True, p2: bool = False, down: str = "conv") -> str:
        """The architecture file for a class count (2 or 4), backbone, P2 level and downsampler.
        c2psa=True is the official YOLO11 backbone (with C2PSA); c2psa=False is the older layout without it, which
        older checkpoints such as Tito's 4-class best.pt need. The P2 and downsampler variants need C2PSA."""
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
        """Scale, class count, C2PSA, P2 level and downsampler of a checkpoint, read from its tensor names and
        shapes."""
        stem_ch = state_dict["model.0.conv.weight"].shape[0]          # n=16, s=32, m=64, l=64, x=96
        deep = any(k.startswith("model.2.m.1.") for k in state_dict)   # depth 1.0 (l, x) repeats C3k2 twice
        scale = {16: "n", 32: "s", 96: "x"}.get(stem_ch, "l" if deep else "m")
        nc = next(v.shape[0] for k, v in state_dict.items() if k.endswith("cv3.0.2.bias"))
        c2psa = any(".attn." in k for k in state_dict)
        p2 = any(".cv2.3." in k for k in state_dict)                    # 4 detection levels
        # The downsampler is read off the P3 downsample (layer 3): TG-HWD has a gate (model.3.gate.*), and an
        # SPDConv nests its conv one level deeper (model.3.conv.conv.*) than a plain stride-2 Conv (model.3.conv.*).
        # Removed experiments (2026-10-23, code in git commit 23031e7): RFD / TG-WRFD (model.3.cut.*) and SPD-Conv
        # at all four downsamples (an SPDConv also at layer 7).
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
        """Rename a P3-P5 state dict (YOLO_SEG_BINARY or the official yolo11-seg) to the P2 layout, so that the
        backbone, the top-down neck, the PAN layers and the head branches with matching shapes load.
        Layers 0-16 keep their index; PAN 17-22 → 23-28; the head 23 → 29, with level i → i + 1 in cv2 / cv3 /
        cv4 / cv5 (cv3 is narrower in the P2 head: only its first depthwise conv matches, and the shape check in
        _transfer skips the rest). The prototype (on P3) keeps its name."""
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
        """A model's class names: from its training data.yaml when that still exists and has nc classes, else
        crop / weed (2 classes) or the legacy 4 leaf-size classes. Never puts 4-class names on a binary model."""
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
        """The official yolo11{scale}-seg.pt in WEIGHTSxLAB, downloaded on first use."""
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
    def _transfer(model, state_dict: dict, source: str, expect_complete: bool, skip_layers=()) -> None:
        """Copy every tensor whose name and shape match, and report what did not load. Layers in skip_layers keep
        their random start (ASTROxTRAIN --fair-init)."""
        model_state = model.model.state_dict()
        fresh = tuple(f"model.{i}." for i in skip_layers)
        skipped = [k for k in model_state if k not in state_dict or state_dict[k].shape != model_state[k].shape
                   or k.startswith(fresh)]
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
                print(f"WARNING {msg} — checkpoint and architecture do not match!")
            else:
                print(msg)

    @classmethod
    def build(cls, weights_path=None, device="cpu", model_scale="s", yaml_path=None, nc=None, fresh_layers=()):
        """A YOLO11-Seg-Root model on `device`, as an Ultralytics YOLO object (the network is model.model).

        weights_path : a trained checkpoint. Its architecture (scale, nc, C2PSA, P2, downsampler) is read from it,
                       unless yaml_path is given (e.g. fine-tuning a 4-class checkpoint into a 2-class head).
        model_scale  : fresh model only: n, s, m, l or x.
        nc           : class count of a fresh model, or of yaml_path's head.
        fresh_layers : fresh model only: layer indices that keep their random start instead of the COCO weights
                       (ASTROxTRAIN --fair-init).

        The model also carries astro_arch (what was built), astro_imgsz and astro_names (the training input size
        and class names stored by ASTROxTRAIN) and astro_target_version (label geometry the checkpoint was trained
        with: 2 = the 2026-10-26 fix, 1 = older runs and Tito's, whose masks sit 1.5 px down-right; see
        ASTROxVAL --mask-shift).
        """
        cls.register()
        map_dev = "cpu" if device == "cpu" else (f"cuda:{device}" if str(device).isdigit() else device)

        if weights_path and os.path.exists(weights_path):
            model, yaml_used, ckpt = cls._from_checkpoint(weights_path, yaml_path, nc)
        elif weights_path:
            raise FileNotFoundError(f"Weights not found: {weights_path}")
        else:
            model, yaml_used = cls._from_coco(model_scale, yaml_path, nc, fresh_layers)
            ckpt = None

        model.astro_arch = {"yaml": Path(yaml_used).name, "scale": cls._current_scale,
                            "nc": int(model.model.model[-1].nc), "p2": model.model.model[-1].nl == 4,
                            "down": next(({"SPDConv": "spd", "TGHWD": "tghwd"}[type(m).__name__]
                                          for m in model.model.model
                                          if type(m).__name__ in ("SPDConv", "TGHWD")), "conv")}
        meta = ckpt if isinstance(ckpt, dict) else {}
        model.astro_imgsz = int(meta.get("imgsz", cfg.IMG_SIZE))
        model.astro_names = cls.class_names(meta.get("data"), model.astro_arch["nc"])
        model.astro_target_version = int(meta.get("target_version", 1)) if weights_path else 2
        model.to(map_dev)
        return model

    @classmethod
    def _from_checkpoint(cls, weights_path, yaml_path, nc):
        """Build the checkpoint's architecture (or yaml_path's) and load its weights. Returns (model, yaml, ckpt)."""
        try:
            ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        except AttributeError as e:   # the pickle names a module class that no longer exists (e.g. RFD / WRFD)
            raise ValueError(f"{weights_path}: {e}. RFD / TG-WRFD checkpoints are no longer supported "
                             f"(removed 2026-10-23; code in git commit 23031e7)") from None
        if "model" in ckpt:
            state_dict = ckpt["model"].state_dict() if hasattr(ckpt["model"], "state_dict") else ckpt["model"]
        else:
            state_dict = ckpt
        state_dict = {k: v.float() for k, v in state_dict.items()}

        arch = cls.infer_arch(state_dict)
        yaml_used = str(yaml_path) if yaml_path else cls.select_yaml(arch["nc"], arch["c2psa"], arch["p2"], arch["down"])
        cls._current_scale = arch["scale"]
        cls._current_nc = int(nc) if (yaml_path and nc is not None) else arch["nc"]
        cls._legacy_no_c3k = not arch["c2psa"] and not arch["c3k"]
        print(f"[ModelBuilder] Checkpoint arch: scale '{arch['scale']}', nc={arch['nc']}, "
              f"C2PSA={'yes' if arch['c2psa'] else 'no'}, P2={'yes' if arch['p2'] else 'no'}, "
              f"downsample={arch['down']} → {Path(yaml_used).name} (target nc={cls._current_nc})")
        model = YOLO(yaml_used, task="segment")
        cls._legacy_no_c3k = False
        cls._current_nc = None
        if model.model.model[-1].nl == 4 and not arch["p2"] and arch["c2psa"]:
            state_dict = cls.remap_to_p2(state_dict)   # P3-P5 checkpoint into a P2 model
        cls._transfer(model, state_dict, Path(weights_path).name, expect_complete=yaml_path is None)
        return model, yaml_used, ckpt

    @classmethod
    def _from_coco(cls, scale, yaml_path, nc, fresh_layers):
        """A fresh model whose matching layers start from the official COCO yolo11{scale}-seg.pt.
        Returns (model, yaml)."""
        target_nc = int(nc or cfg.NC)
        yaml_used = str(yaml_path) if yaml_path else cls.select_yaml(target_nc)
        cls._current_scale = scale
        cls._current_nc = target_nc
        print(f"[ModelBuilder] Instantiating native YOLO11{scale}-Seg-Root (nc={target_nc}) from {Path(yaml_used).name}...")
        model = YOLO(yaml_used, task="segment")
        cls._current_nc = None
        pretrained = cls.resolve_base_pretrained(scale)
        base_ckpt = torch.load(pretrained, map_location="cpu", weights_only=False)
        base_state = base_ckpt["model"].float().state_dict() if "model" in base_ckpt else base_ckpt
        if model.model.model[-1].nl == 4:
            base_state = cls.remap_to_p2(base_state)
        cls._transfer(model, base_state, Path(pretrained).name, expect_complete=False, skip_layers=fresh_layers)
        return model, yaml_used
