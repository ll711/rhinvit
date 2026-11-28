"""RhinoViT V2 Spatial Encoder = RhinoViT V1 Standard-ViT baseline (DINO ViT-S/16,
2D pos-embed, 224x224, 14x14 patches) + V1 heatmap head, loaded from a V1 checkpoint
with an explicit weight-transfer report. Produces per-view tokens:
  cls [384], grid [g*g, 384] (adaptive-avg-pooled patch tokens), kpt [17, 3]
  (soft-argmax x, y in [0,1] crop coords + max heatmap confidence)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.rhinovit import build_model


def load_v1(ckpt_path, device="cuda"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["model"], pretrained=False)
    sd = ck["model"]
    own = model.state_dict()
    missing = [k for k in own if k not in sd]
    unexpected = [k for k in sd if k not in own]
    mismatched = [k for k in own if k in sd and tuple(own[k].shape) != tuple(sd[k].shape)]
    res = model.load_state_dict({k: v for k, v in sd.items() if k in own and k not in mismatched}, strict=False)
    n_total = sum(v.numel() for v in own.values())
    n_loaded = sum(own[k].numel() for k in own if k in sd and k not in mismatched)
    report = {"checkpoint": str(ckpt_path), "v1_model_cfg": cfg["model"], "v1_seed": ck.get("seed"), "v1_best_epoch": ck.get("epoch"),
              "v1_val_AP": ck.get("val", {}).get("AP"), "loaded_tensors": len(own) - len(missing) - len(mismatched),
              "missing": missing, "unexpected": unexpected, "mismatched": mismatched,
              "loaded_params": n_loaded, "total_params": n_total, "transfer_ratio": n_loaded / n_total,
              "load_state_dict_missing": list(res.missing_keys), "load_state_dict_unexpected": list(res.unexpected_keys)}
    if missing or mismatched:
        raise RuntimeError(f"V1 weight transfer incomplete: missing={missing[:5]} mismatched={mismatched[:5]}")
    return model.to(device).eval(), cfg, report


class SpatialEncoderV2(nn.Module):
    def __init__(self, v1_model, grid=4):
        super().__init__()
        self.v1 = v1_model
        self.grid = grid
        dc = v1_model.backbone.data_config
        self.register_buffer("mean", torch.tensor(dc["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(dc["std"]).view(1, 3, 1, 1))
        assert v1_model.backbone.pe.mode == "2d", "V2 default spatial encoder must be the RGB / 2D-PE baseline"

    def normalize(self, x_uint8_nhwc):
        x = x_uint8_nhwc.permute(0, 3, 1, 2).float() / 255.0
        return (x - self.mean) / self.std

    def forward(self, x, grid=None):
        """x: normalised [B,3,224,224]."""
        g = grid or self.grid
        f = self.v1.forward_features(x)
        hm = self.v1.head(f["fmap"]).float()                         # [B,17,56,56]
        B, K, H, W = hm.shape
        p = F.softmax(hm.view(B, K, -1) * 50.0, dim=-1).view(B, K, H, W)   # sharpened soft-argmax
        xs = torch.linspace(0, 1, W, device=x.device); ys = torch.linspace(0, 1, H, device=x.device)
        kx = (p.sum(2) * xs).sum(-1); ky = (p.sum(3) * ys).sum(-1)
        conf = hm.view(B, K, -1).amax(-1)
        grid_tok = F.adaptive_avg_pool2d(f["fmap"].float(), g).flatten(2).transpose(1, 2)   # [B,g*g,384]
        return {"cls": f["cls"].float(), "grid": grid_tok, "kpt": torch.stack([kx, ky, conf], -1)}
