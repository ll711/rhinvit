"""Cross-view recognition built on the project's model.py (RhinoSpatialModel / create_model /
masked_heatmap_mse). model.py is used unchanged; this file only ADDS output modules on top of its
outputs ('patch_tokens', 'cls_token'):
  * SpeciesHead  : CLS token + attention-pooled spatial patch tokens -> English species classes
  * behaviour head: defined but never trained (no human-reviewed behaviour labels exist)
Depth ablations use model.py's own RelativeDepthEncoding (S1 aligned; S2 constant / S3 shuffled controls).
Pretrained weights are loaded explicitly from the RhinoViT V1 Standard-ViT baseline (DINO ViT-S/16
fine-tuned on AP-10K rhino pose) with a full transfer report; model.py's PatchHeatmapHead differs
from the V1 head and is therefore newly initialised (reported)."""
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import model as user_model                      # the project's model.py

from .labels import FINE, FINE_TO_COARSE

IMAGENET = {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}   # DINO / V1 baseline normalisation


class SpeciesHead(nn.Module):
    def __init__(self, dim=384, n_classes=len(FINE), dropout=0.1):
        super().__init__()
        self.attn = nn.Linear(dim, 1)
        self.fc = nn.Sequential(nn.LayerNorm(2 * dim), nn.Dropout(dropout), nn.Linear(2 * dim, n_classes))

    def forward(self, patch_tokens, cls_token):
        w = torch.softmax(self.attn(patch_tokens).float(), 1).to(patch_tokens.dtype)       # [B,N,1]
        feat = torch.cat([cls_token, (w * patch_tokens).sum(1)], -1)
        return self.fc(feat), feat, w.squeeze(-1)


class RhinoViTRecognizer(nn.Module):
    def __init__(self, experiment="S0", seed=17, n_behaviour=0):
        super().__init__()
        self.experiment = experiment
        self.spatial = user_model.create_model(experiment, seed=seed)
        D = self.spatial.config.embed_dim
        self.species_head = SpeciesHead(D)
        self.behaviour_head = nn.Linear(2 * D, n_behaviour) if n_behaviour else None
        self.uses_depth = self.spatial.depth_encoder is not None
        self.data_config = IMAGENET
        self.register_buffer("f2c", torch.tensor(FINE_TO_COARSE))

    def forward(self, image, depth=None, depth_valid=None, with_pose=False, shuffle_seed=None):
        if self.uses_depth:
            o = self.spatial(image, depth=depth, depth_valid=depth_valid, shuffle_seed=shuffle_seed)
        else:
            o = self.spatial(image)
        logits, feat, w = self.species_head(o["patch_tokens"], o["cls_token"])
        out = {"species": logits, "feat": feat, "patch_weights": w, "depth_valid_fraction": o["depth_valid_fraction"]}
        if with_pose:
            out["heatmap"] = o["heatmaps"]
        return out

    def alpha(self):
        return float(self.spatial.depth_encoder.alpha.item()) if self.uses_depth else None

    def set_trainable(self, k_blocks, train_pose_head, train_depth):
        bb = self.spatial.backbone
        self.spatial.requires_grad_(False)
        n = len(bb.blocks)
        if k_blocks >= n:
            bb.requires_grad_(True)
        elif k_blocks > 0:
            for b in bb.blocks[n - k_blocks:]:
                b.requires_grad_(True)
            bb.norm.requires_grad_(True)
        if train_pose_head:
            self.spatial.pose_head.requires_grad_(True)
        if train_depth and self.uses_depth:
            self.spatial.depth_encoder.requires_grad_(True)
        self.species_head.requires_grad_(True)


def load_v1_backbone(net, v1_ckpt):
    """Explicitly load the V1 Standard-ViT baseline backbone (timm naming 'backbone.vit.*') into
    model.py's SpatialBackbone ('spatial.backbone.*'). Raises if any backbone tensor is not covered."""
    ck = torch.load(v1_ckpt, map_location="cpu", weights_only=False)
    assert ck["config"]["model"]["pe_mode"] == "2d", "use the V1 Standard ViT (2D PE) baseline"
    own = net.state_dict()
    src = {"spatial.backbone." + k[len("backbone.vit."):]: v for k, v in ck["model"].items() if k.startswith("backbone.vit.")}
    loadable = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
    mism = [k for k, v in src.items() if k in own and own[k].shape != v.shape]
    unused = [k for k in src if k not in own]
    not_covered = [k for k in own if k.startswith("spatial.backbone.") and k not in loadable]
    if not_covered or mism:
        raise RuntimeError(f"backbone transfer incomplete: missing={not_covered[:5]} mismatched={mism[:5]}")
    net.load_state_dict(loadable, strict=False)
    tot = sum(v.numel() for v in own.values()); ld = sum(v.numel() for v in loadable.values())
    new = [k for k in own if k not in loadable]
    return {"source_checkpoint": str(v1_ckpt), "source": "RhinoViT V1 Standard-ViT baseline (DINO ViT-S/16, 2D PE)", "v1_seed": ck.get("seed"),
            "v1_epoch": ck.get("epoch"), "v1_val_AP": ck.get("val", {}).get("AP"),
            "loaded_tensors": len(loadable), "loaded_params": ld, "total_params": tot, "transfer_ratio": ld / tot,
            "mismatched": mism, "unused_source_tensors": unused,
            "newly_initialised_modules": sorted({".".join(k.split(".")[:2]) for k in new}),
            "newly_initialised_params": tot - ld,
            "not_transferred_from_v1": "V1 heatmap head (256-ch deconv + BatchNorm) is architecturally different from model.py PatchHeatmapHead (128-ch + GroupNorm)",
            "v1_training_data": "AP-10K split-1 rhino TRAIN (pose), selected on AP-10K rhino VAL; AP-10K test used once for the V1 final evaluation"}


def build_species_model(v1_ckpt, use_depth=False, experiment=None, seed=17):
    exp = experiment or ("S1" if use_depth else "S0")
    net = RhinoViTRecognizer(exp, seed=seed)
    rep = load_v1_backbone(net, v1_ckpt)
    rep["model_py_experiment"] = exp
    return net, rep
