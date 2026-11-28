"""Attention-weight extraction and attention rollout (analysis only).

Weights are recomputed from each block's learned QKV projection on the block's
input, i.e. exactly softmax(QK^T / sqrt(d_k)) of the standard MHSA (timm uses a
fused kernel at runtime, which does not expose the weights)."""
import torch


@torch.no_grad()
def get_attention_maps(model, img, depth=None):
    """Returns list over layers of [B, heads, N+1, N+1] attention probabilities."""
    attns, hooks = [], []

    def hook(mod, inp, out):
        x = inp[0]
        B, N, C = x.shape
        qkv = mod.qkv(x).reshape(B, N, 3, mod.num_heads, mod.head_dim).permute(2, 0, 3, 1, 4)
        q, k = mod.q_norm(qkv[0]), mod.k_norm(qkv[1])
        attns.append(((q * mod.scale) @ k.transpose(-2, -1)).float().softmax(-1).cpu())

    for blk in model.backbone.vit.blocks:
        hooks.append(blk.attn.register_forward_hook(hook))
    try:
        model(img, depth if model.uses_depth else None)
    finally:
        for h in hooks:
            h.remove()
    return attns


def attention_rollout(attns, residual=0.5):
    """Abnar & Zuidema (2020) rollout, head-averaged. Returns [B, N+1, N+1]."""
    result = None
    for a in attns:
        a = a.mean(1)
        eye = torch.eye(a.shape[-1])[None]
        a = residual * a + (1 - residual) * eye
        a = a / a.sum(-1, keepdim=True)
        result = a if result is None else a @ result
    return result
