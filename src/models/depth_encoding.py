"""Depth patch encoding: depth map -> per-patch mean depth -> MLP -> D-dim token."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthPatchEncoder(nn.Module):
    """Depth Scalar -> Linear -> GELU -> Linear -> embed_dim.

    Uses PyTorch's default (non-zero, Kaiming-uniform) initialisation so that the
    output is non-zero when alpha starts at 0 (otherwise alpha and E_depth would
    both receive zero gradient)."""

    def __init__(self, embed_dim=384, hidden_dim=128, patch_size=16):
        super().__init__()
        self.patch_size = patch_size
        self.mlp = nn.Sequential(nn.Linear(1, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, embed_dim))

    def patchify(self, depth):
        """depth [B,1,H,W] in [0,1] -> per-patch mean [B, N] (row-major, same order as ViT tokens)."""
        return F.avg_pool2d(depth, self.patch_size).flatten(1)

    def encode_patches(self, d):
        """d [B, N] in [0,1] -> [B, N, D]. Input is centred to [-1, 1]."""
        return self.mlp((2.0 * d - 1.0).unsqueeze(-1))

    def forward(self, depth):
        return self.encode_patches(self.patchify(depth))
