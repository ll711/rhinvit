"""Hybrid Depth-Aware Positional Encoding (HDPE).

  P_i = E_2D(x_i, y_i) + alpha * E_depth(d_i)

Modes:
  '2d'     : P = E_2D                          (Model A, standard ViT)
  'depth'  : P = E_depth                       (Model B, 2D position embedding removed)
  'hybrid' : P = E_2D + alpha * E_depth        (Model C fixed alpha / Model D learnable alpha)
The CLS token keeps its original pretrained position embedding in every mode.
"""
import torch
import torch.nn as nn

from .depth_encoding import DepthPatchEncoder


class HybridDepthAwarePE(nn.Module):
    def __init__(self, mode="hybrid", embed_dim=384, patch_size=16, depth_hidden=128,
                 alpha_init=0.0, alpha_learnable=True, depth_control=None):
        super().__init__()
        assert mode in ("2d", "depth", "hybrid"), mode
        assert depth_control in (None, "constant", "shuffle"), depth_control
        self.mode = mode
        self.use_2d = mode in ("2d", "hybrid")
        self.use_depth = mode in ("depth", "hybrid")
        self.depth_control = depth_control
        if self.use_depth:
            self.depth_encoder = DepthPatchEncoder(embed_dim, depth_hidden, patch_size)
        if mode == "hybrid":
            if alpha_learnable:
                self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
            else:
                self.register_buffer("alpha", torch.tensor(float(alpha_init)))
        else:
            self.register_buffer("alpha", torch.tensor(1.0 if mode == "depth" else 0.0))
        self.last_stats = {}
        self.record_stats = False

    def patch_depth(self, depth):
        """Per-patch depth values after optional control manipulation. [B, N]"""
        d = self.depth_encoder.patchify(depth)
        if self.depth_control == "constant":
            d = torch.full_like(d, 0.5)
        elif self.depth_control == "shuffle":
            B, N = d.shape
            if self.training:
                perm = torch.argsort(torch.rand(B, N, device=d.device), dim=1)
            else:
                g = torch.Generator(device="cpu").manual_seed(0)
                perm = torch.argsort(torch.rand(B, N, generator=g), dim=1).to(d.device)
            d = torch.gather(d, 1, perm)
        return d

    def forward(self, tokens, pos2d, depth=None):
        """tokens [B,N,D] (patch embeddings), pos2d [1,N,D]. Returns tokens + P."""
        z = tokens
        if self.use_2d:
            z = z + pos2d
        e_d = None
        if self.use_depth:
            if depth is None:
                raise ValueError("depth map required for mode " + self.mode)
            e_d = self.depth_encoder.encode_patches(self.patch_depth(depth))
            z = z + self.alpha.to(z.dtype) * e_d
        if self.record_stats:
            with torch.no_grad():
                s = {"tok_std": tokens.float().std().item(), "pos2d_std": pos2d.float().std().item()}
                if e_d is not None:
                    s["edepth_std"] = e_d.float().std().item()
                    s["alpha_edepth_std"] = (self.alpha.float() * e_d.float()).std().item()
                self.last_stats = s
        return z
