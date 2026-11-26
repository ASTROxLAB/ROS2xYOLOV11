"""Build the YOLO11-Seg-Root network and load its weights (ModelBuilder).

ModelBuilder.register() teaches Ultralytics' YAML parser our two layers: CustomSegmentHead (head with the root
branch) and SPDConv (backbone downsampler). ModelBuilder.build() then makes a model from:
- a checkpoint: scale, class count, P2 level and downsampler are read from its tensors (no extra options); or
- the COCO-pretrained yolo11{scale}-seg.pt: a fresh model whose matching layers start from COCO.
"""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

from yolo_configs import cfg, load_data_cfg
import yolo_modules
from yolo_modules import CustomSegmentHead, SPDConv

_THIS = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS.parent.parent

# Checkpoints pickled classes as 'ASTROxMODULES.<cls>' or 'modules.<cls>'
sys.modules.setdefault("ASTROxMODULES", yolo_modules)
sys.modules.setdefault("modules", yolo_modules)

# Backbone blocks that replace a stride-2 Conv. YAML args: [c2] or [c2, k].
_DOWNSAMPLERS = {
    "SPDConv": lambda c1, c2, args: SPDConv(c1, c2, args[1] if len(args) > 1 else 3),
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
        sys.modules["ASTROxMODULES"] = yolo_modules
        sys.modules["modules"] = yolo_modules

        tasks.CustomSegmentHead = CustomSegmentHead
        for name in _DOWNSAMPLERS:
            setattr(tasks, name, getattr(yolo_modules, name))
        stock_parse = tasks.parse_model

        def parse_model(d, ch, verbose=True):
            return cls._parse(stock_parse, d, ch, verbose)

        tasks.parse_model = parse_model
        cls._registered = True

    @classmethod
    def _parse(cls, stock_parse, d, ch, verbose):
        """Ultralytics' parse_model, with our layers spliced in.

        Args:
            stock_parse: the original Ultralytics parse_model.
            d:           the model YAML as a dict.
            ch:          input channels.
            verbose:     print the layer table.

        Returns:
            (model, save), as parse_model.

        Note:
            The stock parser first builds stand-ins (a stride-2 Conv for each SPDConv, a Segment head for
            CustomSegmentHead), so channels, strides and the COCO layer names stay the same. The real blocks then
            replace the stand-ins.
        """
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
        """Make a copy of the YAML dict that the stock parser can build.

        Our scale and class count, a Segment head instead of CustomSegmentHead, a stride-2 Conv instead of each
        downsampler.
        """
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
        """The real SPDConv for a stand-in stride-2 Conv, with its (width-scaled) channels."""
        down = _DOWNSAMPLERS[name](stand_in.conv.in_channels, stand_in.conv.out_channels, args)
        down.i, down.f, down.type = stand_in.i, stand_in.f, f"modules.{name}"
        down.np = sum(x.numel() for x in down.parameters())
        return down

    @staticmethod
    def _head_for(seg):
        """Build a CustomSegmentHead around a stand-in Segment head.

        It takes over the box, class and mask branches (and the prototype, unless a P2 head builds its own on P3) and
        adds the root branch.
        """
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
        """Pick the architecture file.

        Args:
            nc:    class count (2 or 4).
            c2psa: True = official YOLO11 backbone; False = older layout (Tito's 4-class best.pt).
            p2:    add the P2 level (needs C2PSA).
            down:  downsampler: "conv" or "spd" (needs C2PSA).

        Returns:
            Path of the YAML file.
        """
        if down != "conv":
            yaml_name = f"arch_{down.lower()}2_p2.yaml"
            if not c2psa:
                raise ValueError(f"The P2-{down.upper()} variant requires the C2PSA backbone ({yaml_name})")
            return str(_THIS.parent / "configs" / yaml_name)
        if p2:
            if not c2psa:
                raise ValueError("The P2 variant requires the C2PSA backbone (arch_bin2_p2.yaml)")
            return str(_THIS.parent / "configs" / "arch_bin2_p2.yaml")
        if c2psa:
            return str(_THIS.parent / "configs" / "arch_bin2_p3.yaml")
        if nc == 2:
            return str(_THIS.parent / "configs" / "arch_old2_p3.yaml")
        return cfg.YAML_PATH

    @staticmethod
    def infer_arch(state_dict: dict) -> dict:
        """Read a checkpoint's architecture from its tensor names and shapes.

        Returns:
            {"scale", "nc", "c2psa", "p2", "down", "c3k"}.
        """
        stem_ch = state_dict["model.0.conv.weight"].shape[0]          # n=16, s=32, m=64, l=64, x=96
        deep = any(k.startswith("model.2.m.1.") for k in state_dict)   # depth 1.0 (l, x) repeats C3k2 twice
        scale = {16: "n", 32: "s", 96: "x"}.get(stem_ch, "l" if deep else "m")
        nc = next(v.shape[0] for k, v in state_dict.items() if k.endswith("cv3.0.2.bias"))
        c2psa = any(".attn." in k for k in state_dict)
        p2 = any(".cv2.3." in k for k in state_dict)                    # 4 detection levels
        # Removed arms: stop with a clear message (it says where their code is kept)
        if any(k.startswith("model.3.cut.") for k in state_dict):          # RFD / TG-WRFD
            raise ValueError("RFD / TG-WRFD checkpoints are no longer supported (removed 2026-10-23; code in git "
                             "commit 23031e7)")
        if any(k.startswith("model.7.conv.conv.") for k in state_dict):    # SPD-Conv at all 4 downsamples
            raise ValueError("SPD-Conv-at-P2..P5 checkpoints are no longer supported: P2-SPD is now SPD-Conv at "
                             "P2/P3 only (old layout in git commit 23031e7)")
        if any(k.startswith("model.3.gate.") for k in state_dict):         # TG-HWD
            raise ValueError("TG-HWD checkpoints are no longer supported (removed 2026-10-30; code in git tag "
                             "paper1-train)")
        # Downsampler type, read from layer 3: SPDConv has one extra level (model.3.conv.conv.*)
        if any(k.startswith("model.3.conv.conv.") for k in state_dict):
            down = "spd"
        else:
            down = "conv"
        c3k = any(k.startswith("model.2.m.0.m.") for k in state_dict)
        return {"scale": scale, "nc": int(nc), "c2psa": c2psa, "p2": p2, "down": down, "c3k": c3k}

    @staticmethod
    def remap_to_p2(state_dict: dict) -> dict:
        """Rename a P3-P5 state dict (YOLO_SEG_BINARY or the official yolo11-seg) to the P2 layout.

        Args:
            state_dict: weights of a P3-P5 model.

        Returns:
            The renamed state dict. Layers 0-16 keep their index; PAN 17-22 → 23-28; head 23 → 29 with level i → i + 1
            in cv2 / cv3 / cv4 / cv5. The prototype keeps its name. Tensors whose shapes do not match (most of cv3) are
            skipped later by _transfer.
        """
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
        """Get a model's class names.

        From its training data.yaml when that still exists and has nc classes, else crop / weed (2 classes) or the
        legacy 4 leaf-size classes. Never puts 4-class names on a binary model.
        """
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
        """Copy every tensor whose name and shape match, and report what did not load.

        Layers in skip_layers keep their random start (ASTROxTRAIN --fair-init).
        """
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
        """Build a YOLO11-Seg-Root model as an Ultralytics YOLO object (the network is model.model).

        Args:
            weights_path: trained checkpoint; its architecture is read from it (unless yaml_path is given).
            device:       "cpu", "0", "cuda:0", ...
            model_scale:  fresh model only: n, s, m, l or x.
            yaml_path:    architecture file to use instead (e.g. fine-tune a 4-class checkpoint into a 2-class head).
            nc:           class count of a fresh model, or of yaml_path's head.
            fresh_layers: fresh model only: layers that keep random weights instead of COCO (ASTROxTRAIN --fair-init).

        Returns:
            The model, with extra attributes:
            astro_arch            what was built (yaml, scale, nc, p2, down).
            astro_imgsz           training input size stored in the checkpoint.
            astro_names           class names.
            astro_target_version  label geometry: 2 = fixed targets, 1 = old runs and Tito's (ASTROxVAL --mask-shift).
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
                            "down": "spd" if any(type(m).__name__ == "SPDConv" for m in model.model.model)
                                    else "conv"}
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
        except AttributeError as e:   # the pickle names a module class that no longer exists (e.g. RFD, TGHWD)
            raise ValueError(f"{weights_path}: {e}. RFD / TG-WRFD (removed 2026-10-23; code in git commit 23031e7) "
                             f"and TG-HWD (removed 2026-10-30; code in git tag paper1-train) checkpoints are no "
                             f"longer supported") from None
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
        """Build a fresh model whose matching layers start from the official COCO yolo11{scale}-seg.pt.

        Returns:
            (model, yaml).
        """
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
