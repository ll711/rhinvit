"""ViT-S/16 backbone (timm, pretrained) with an injectable positional encoding.

The standard timm Transformer encoder (MHSA with learnable QKV, LayerNorm, MLP,
residuals) is used unchanged; only the token + position embedding step is
replaced by HybridDepthAwarePE. With mode='hybrid' and alpha=0 the output is
identical to timm's forward_features (verified in tests)."""
import timm
import torch
import torch.nn as nn

from .positional_encoding import HybridDepthAwarePE


class ViTBackbone(nn.Module):
    def __init__(self, model_name="vit_small_patch16_224.augreg_in21k_ft_in1k", pretrained=True,
                 img_size=224, pe_mode="2d", depth_hidden=128, alpha_init=0.0, alpha_learnable=True,
                 depth_control=None, drop_path_rate=0.0):
        super().__init__()
        # img_size != 224 -> timm interpolates the pretrained 2D pos-embed at load time
        self.vit = timm.create_model(model_name, pretrained=pretrained, num_classes=0, img_size=img_size,
                                     drop_path_rate=drop_path_rate)
        v = self.vit
        assert v.cls_token is not None and not getattr(v, "no_embed_class", False)
        assert getattr(v, "num_reg_tokens", 0) == 0
        self.embed_dim = v.embed_dim
        self.grid_size = v.patch_embed.grid_size
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.patch_size = v.patch_embed.patch_size[0]
        self.pe = HybridDepthAwarePE(pe_mode, self.embed_dim, self.patch_size, depth_hidden,
                                     alpha_init, alpha_learnable, depth_control)
        self.data_config = timm.data.resolve_data_config({}, model=v)

    def embed(self, x, depth=None):
        v = self.vit
        tok = v.patch_embed(x)                       # [B, N, D]  (row-major patch order)
        pos = v.pos_embed                            # [1, 1+N, D]
        z = self.pe(tok, pos[:, 1:], depth)          # patch tokens + HDPE
        cls = v.cls_token.expand(z.shape[0], -1, -1) + pos[:, :1]   # CLS: original pos-embed
        z = torch.cat([cls, z], dim=1)
        z = v.pos_drop(z)
        z = v.patch_drop(z)
        return v.norm_pre(z)

    def forward(self, x, depth=None):
        z = self.embed(x, depth)
        z = self.vit.blocks(z)
        return self.vit.norm(z)                      # [B, 1+N, D]

    def backbone_parameters(self):
        return list(self.vit.parameters())

    def new_parameters(self):
        return [p for n, p in self.pe.named_parameters() if n != "alpha"]

    def alpha_parameters(self):
        return [self.pe.alpha] if isinstance(self.pe.alpha, nn.Parameter) else []
