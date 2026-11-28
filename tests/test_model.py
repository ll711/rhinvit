import copy

import numpy as np
import pytest
import timm
import torch

from src.losses.heatmap_loss import KeypointMSELoss
from src.models.rhinovit import RhinoViTPose

DEV = "cuda"
BB = "vit_small_patch16_224.augreg_in21k_ft_in1k"


def make(mode, pretrained=False, **kw):
    return RhinoViTPose(BB, pretrained=pretrained, pe_mode=mode, **kw).to(DEV)


def inputs(B=2):
    g = torch.Generator().manual_seed(0)
    return torch.randn(B, 3, 224, 224, generator=g).to(DEV), torch.rand(B, 1, 224, 224, generator=g).to(DEV)


def test_patch_and_positional_shapes():
    m = make("hybrid")
    x, d = inputs()
    tok = m.backbone.vit.patch_embed(x)
    assert tok.shape == (2, 196, 384)
    assert m.backbone.vit.pos_embed.shape == (1, 197, 384)   # CLS + 14x14
    assert m.backbone.grid_size == (14, 14)
    z = m.backbone.embed(x, d)
    assert z.shape == (2, 197, 384)


def test_depth_encoding_shape():
    m = make("hybrid")
    _, d = inputs()
    enc = m.backbone.pe.depth_encoder
    assert enc.patchify(d).shape == (2, 196)
    e = enc(d)
    assert e.shape == (2, 196, 384)
    assert e.abs().sum() > 0, "depth encoder must have non-zero init"
    n_depth = sum(p.numel() for p in enc.parameters())
    n_vit = sum(p.numel() for p in m.backbone.vit.parameters())
    assert n_depth < 0.01 * n_vit


def test_patch_depth_order_matches_tokens():
    """Patch-mean depth index i must correspond to ViT token i (row-major)."""
    m = make("hybrid")
    d = torch.zeros(1, 1, 224, 224, device=DEV)
    d[..., 16 * 3:16 * 4, 16 * 5:16 * 6] = 1.0     # row 3, col 5
    p = m.backbone.pe.depth_encoder.patchify(d)[0]
    assert p.argmax().item() == 3 * 14 + 5


def test_multi_head_attention_shape():
    m = make("2d")
    blk = m.backbone.vit.blocks[0].attn
    assert blk.num_heads == 6 and blk.head_dim == 64
    assert len(m.backbone.vit.blocks) == 12
    captured = {}
    h = blk.qkv.register_forward_hook(lambda mod, i, o: captured.setdefault("qkv", o))
    x, _ = inputs()
    m(x)
    h.remove()
    qkv = captured["qkv"].reshape(2, 197, 3, 6, 64)
    attn = (qkv[:, :, 0].transpose(1, 2) @ qkv[:, :, 1].transpose(1, 2).transpose(-1, -2)) * 64 ** -0.5
    assert attn.softmax(-1).shape == (2, 6, 197, 197)


def test_keypoint_decoder_shape():
    m = make("2d")
    x, _ = inputs()
    assert m(x).shape == (2, 17, 56, 56)
    f = m.forward_features(x)
    assert f["fmap"].shape == (2, 384, 14, 14) and f["cls"].shape == (2, 384)


@pytest.mark.parametrize("mode", ["2d", "depth", "hybrid"])
def test_forward_backward(mode):
    m = make(mode, alpha_init=0.0 if mode == "hybrid" else 0.0)
    m.train()
    x, d = inputs()
    out = m(x, d)
    loss = KeypointMSELoss()(out, torch.rand_like(out), torch.ones(2, 17, device=DEV))
    loss.backward()
    assert torch.isfinite(loss)
    for n, p in m.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), n
    assert m.backbone.vit.blocks[0].attn.qkv.weight.grad.abs().sum() > 0


def test_depth_fusion_gradient():
    m = make("hybrid", alpha_init=0.0, alpha_learnable=True)
    m.train()
    x, d = inputs()
    opt = torch.optim.SGD(m.parameters(), lr=1.0)
    out = m(x, d)
    loss = (out * torch.randn_like(out)).sum()
    loss.backward()
    a = m.backbone.pe.alpha
    assert a.grad is not None and a.grad.abs().item() > 0, "alpha must receive gradient at alpha=0"
    # E_depth gets zero gradient while alpha==0 (expected), but non-zero once alpha moves
    opt.step(); opt.zero_grad()
    assert a.item() != 0.0
    out = m(x, d)
    (out * torch.randn_like(out)).sum().backward()
    g = sum(p.grad.abs().sum().item() for p in m.backbone.pe.depth_encoder.parameters())
    assert g > 0


@pytest.mark.parametrize("bb", [BB, "vit_small_patch16_224.dino"])
def test_alpha_zero_equivalence_pretrained(bb):
    """With alpha=0 RhinoViT's backbone reproduces the original pretrained ViT
    (standard 2D position embedding) exactly."""
    torch.manual_seed(0)
    a = RhinoViTPose(bb, pretrained=True, pe_mode="2d").to(DEV).eval()
    d_ = RhinoViTPose(bb, pretrained=True, pe_mode="hybrid", alpha_init=0.0).to(DEV).eval()
    ref = timm.create_model(bb, pretrained=True, num_classes=0).to(DEV).eval()
    x, dep = inputs()
    with torch.no_grad():
        za = a.backbone(x)
        zd = d_.backbone(x, dep)
        zr = ref.forward_features(x)
    assert torch.allclose(za, zr, atol=1e-5, rtol=0)
    assert torch.allclose(zd, zr, atol=1e-5, rtol=0)
    print("max abs diff hybrid(alpha=0) vs timm:", (zd - zr).abs().max().item())


def test_fixed_alpha_not_trainable():
    m = make("hybrid", alpha_init=1.0, alpha_learnable=False)
    assert "pe.alpha" not in dict(m.backbone.named_parameters())
    assert m.backbone.alpha_parameters() == []


def test_depth_controls():
    for ctrl in ["constant", "shuffle"]:
        m = make("hybrid", depth_control=ctrl).eval()
        _, d = inputs()
        p = m.backbone.pe.patch_depth(d)
        raw = m.backbone.pe.depth_encoder.patchify(d)
        if ctrl == "constant":
            assert torch.allclose(p, torch.full_like(p, 0.5))
        else:
            assert torch.allclose(p.sort(1).values, raw.sort(1).values) and not torch.allclose(p, raw)


def test_mixed_precision():
    m = make("hybrid", alpha_init=0.1)
    x, d = inputs()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(x, d)
    loss = KeypointMSELoss()(out, torch.rand_like(out.float()), torch.ones(2, 17, device=DEV))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_checkpoint_save_load(tmp_path):
    m = make("hybrid", alpha_init=0.3).eval()
    x, d = inputs()
    with torch.no_grad():
        y = m(x, d)
    torch.save({"model": m.state_dict()}, tmp_path / "ck.pth")
    m2 = make("hybrid", alpha_init=0.0).eval()
    m2.load_state_dict(torch.load(tmp_path / "ck.pth", weights_only=False)["model"])
    with torch.no_grad():
        assert torch.equal(m2(x, d), y)
    assert m2.backbone.pe.alpha.item() == pytest.approx(0.3)
