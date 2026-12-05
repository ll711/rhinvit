#!/usr/bin/env python
"""RhinoViT V3-CvT-D - controlled architecture comparison: original RhinoViT V3 vs V3 + CvT (+ relative depth).

Run inside the project's Docker Compose service `vit` (PyCharm "Current File" on this file, working dir = project root):
    python "RhinoViT V3-CvT-D.py"                    # DEFAULT_MODE below
    python "RhinoViT V3-CvT-D.py" --mode all         # phases 1-6, resumable (finished stages are skipped)
Modes: verify | smoke | prepare (= verify + smoke + estimate) | depth_cache | train | eval | ablate | bench | analyse | all

Groups (same data, input size 960x544, augmentation, batch 8, 12 x 750 steps, AdamW + warm-up/cosine, loss, seed 123,
FP16 AMP, model selection on DA-val AP50:95, thresholds chosen on validation):
  Baseline          original RhinoViT V3: ViT-S/16 + 2D position encoding (DINO init) -> feature pyramid -> dense head ->
                    region-aware decoder -> species head (rhinovit_v3/rhinovit_v3.py, used unchanged)
  A_CvT             V3 with the encoder replaced by CvT-13 (overlapping convolutional token embedding, depth-wise conv Q/K/V
                    projection, 3-stage hierarchy; ImageNet-1k weights microsoft/cvt-13); no explicit position encoding; RGB only
  B_CvT_DepthInput  A + the original relative-depth input of RhinoViT (model.py RelativeDepthEncoding, added to the tokens of each stage)
  C_CvT_DepthAttn   A + depth-aware attention in every CvT layer: softmax(Q K^T * s + lambda * B_D) V, B_D(i,j) = f_theta(D_i - D_j);
                    f_theta is a learnable Fourier series per head (sum_k a_hk cos(w_k d) + b_hk sin(w_k d)); because
                    cos/sin of a difference factorise, B_D is added inside SDPA by appending 2K+1 channels to Q and K
                    (no N x N tensor, flash attention stays usable). Depth is never concatenated or added to the tokens.
Neck, dense head, region decoder, species head, loss, matching, post-processing, training loop and evaluation are the V3
functions themselves. Data: only the V3 manifests (WildBox DA split + AP-10K split 1), copied and SHA-256 verified.
All outputs: experiments/v3_cvt_depth_comparison/. rhinovit_v3/ (code, weights, results) is only read.
"""
from __future__ import annotations

import argparse, contextlib, copy, csv, gc, hashlib, json, math, os, random, shutil, sys, time, types
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_MODE = "all"              # phases 1-4 passed on 2026-11-27 (prepare); full study approved by the user

PROJ = Path(__file__).resolve().parents[2]
ORIG = PROJ / "rhinovit_v3"                                   # original V3 (read only)
OUT = PROJ / "CVT" / "models" / "upstream_cvt_workspace"
LOG = OUT / "runs" / "v3_cvt_d.log"
LOG.parent.mkdir(parents=True, exist_ok=True)
sys.dont_write_bytecode = True                                # never write __pycache__ into rhinovit_v3/
with open(LOG, "a") as _f:
    _f.write(f"[{time.strftime('%H:%M:%S')}] process start pid={os.getpid()} argv={sys.argv[1:]} cwd={os.getcwd()}\n")


def _load_v3():
    """Execute rhinovit_v3/rhinovit_v3.py as module `rhinovit_v3` with its output root re-pointed to OUT (its checkpoints,
    runs, results, manifests and depth cache then live under OUT); project data paths are restored afterwards."""
    src = ORIG / "rhinovit_v3.py"; code = src.read_bytes()
    if str(ORIG) not in sys.path:
        sys.path.insert(0, str(ORIG))                         # rhinovit_v1_model.py (unchanged copy of model.py)
    mod = types.ModuleType("rhinovit_v3"); mod.__file__ = str(OUT / "rhinovit_v3.py"); sys.modules["rhinovit_v3"] = mod
    exec(compile(code, str(src), "exec"), mod.__dict__)
    mod.PROJ = PROJ; mod.DATA = PROJ / "datasets"; mod.WB = mod.DATA / "wildbox"; mod.AP = mod.DATA / "ap10k" / "ap-10k"
    mod.RHINOVIT_DEPLOY = PROJ / "deployments" / "rhinovit_amp" / "rhinovit_fp32.pth"
    mod.V0_CLASSIFIERS = {"V0a_zero_shot": PROJ / "deployments" / "rhinovit_amp" / "rhinovit_fp32.pth",
                          "V0b_domain_adapted": PROJ / "checkpoints" / "crossview" / "da_r2_E_s42" / "best.pth"}
    return mod, hashlib.sha256(code).hexdigest()


v3, V3_SHA = _load_v3()


def _excepthook(t, v, tb):
    import traceback
    with open(LOG, "a") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] UNCAUGHT EXCEPTION\n" + "".join(traceback.format_exception(t, v, tb)))
    sys.__excepthook__(t, v, tb)


sys.excepthook = _excepthook

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

rv = v3.rv
log, jdump, jload, sha256, rel, now, _f = v3.log, v3.jdump, v3.jload, v3.sha256, v3.rel, v3.now, v3._f
RES, CK, RUNS, FIG, REP, CFG = v3.RES, v3.CK, v3.RUNS, v3.FIG, v3.REP, v3.CFG
SETS = ("wb_train", "wb_val", "wb_test", "ap_train", "ap_val", "ap_test")

# ------------------------------------------------------------------------------------------------------- experiment groups
EXP = {"Baseline": dict(backbone="vit", decoder=True, multiscale=True, depth=False, init="dino", depth_mode="none"),
       "A_CvT": dict(backbone="cvt", decoder=True, multiscale=True, depth=False, init="cvt13", depth_mode="none"),
       "B_CvT_DepthInput": dict(backbone="cvt", decoder=True, multiscale=True, depth=True, init="cvt13", depth_mode="input"),
       "C_CvT_DepthAttn": dict(backbone="cvt", decoder=True, multiscale=True, depth=True, init="cvt13", depth_mode="attn")}
ROLE = {"Baseline": "original RhinoViT V3 (ViT-S/16 + 2D PE, DINO init), retrained under identical conditions",
        "A_CvT": "V3 + CvT-13 encoder, no explicit position encoding, RGB only",
        "B_CvT_DepthInput": "A + original relative-depth input (RelativeDepthEncoding added to each stage's tokens)",
        "C_CvT_DepthAttn": "A + depth-aware attention softmax(QK^T s + lambda B_D)V, B_D = f_theta(D_i - D_j) per head"}
ORDER = list(EXP)
for k, c in EXP.items():
    v3.EXPS[k] = c; v3.EXP_ROLE[k] = ROLE[k]
v3.TRAIN_ORDER = ORDER
CVT = dict(dims=(64, 192, 384), heads=(1, 3, 6), depth=(1, 2, 10), patch=(7, 3, 3), stride=(4, 2, 2), pad=(2, 1, 1), cls=(False, False, True), mlp=4)
CVT_ID = "microsoft/cvt-13"
FOURIER_K = 8


# ------------------------------------------------------------------------------------------------------- CvT-13 (HF-compatible names)
class ConvEmbeddings(nn.Module):                                  # transformers CvtConvEmbeddings
    def __init__(self, cin, dim, k, s, p):
        super().__init__(); self.projection = nn.Conv2d(cin, dim, k, s, p); self.normalization = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.projection(x); h, w = x.shape[-2:]
        return self.normalization(x.flatten(2).transpose(1, 2)), (h, w)


class Embeddings(nn.Module):                                      # CvtEmbeddings
    def __init__(self, cin, dim, k, s, p):
        super().__init__(); self.convolution_embeddings = ConvEmbeddings(cin, dim, k, s, p)


class ConvProjection(nn.Module):                                  # CvtSelfAttentionConvProjection (dw conv + BN)
    def __init__(self, dim, stride):
        super().__init__(); self.convolution = nn.Conv2d(dim, dim, 3, stride, 1, bias=False, groups=dim); self.normalization = nn.BatchNorm2d(dim)


class Projection(nn.Module):                                      # CvtSelfAttentionProjection (+ linear_projection = flatten)
    def __init__(self, dim, stride):
        super().__init__(); self.convolution_projection = ConvProjection(dim, stride)

    def forward(self, x4):
        p = self.convolution_projection; return p.normalization(p.convolution(x4)).flatten(2).transpose(1, 2)


class DepthBias(nn.Module):
    """B_D(i,j) = f(D_i - D_j), f(d) = sum_k a_hk cos(w_k d) + b_hk sin(w_k d) (one coefficient set per head).
    cos(w(Di-Dj)) = ci cj + si sj and sin(w(Di-Dj)) = si cj - ci sj, so lambda*B_D = <q_aug_i, k_aug_j> with
    q_aug = lambda [a c + b s, a s - b c, f(0) v_i], k_aug = [c, s, 1 - v_j]. Tokens without valid depth (letterbox padding,
    CLS) have zero features: an invalid query gets no bias, an invalid key gets f(0) (= 'same depth'), so constant depth and
    missing depth leave the softmax unchanged. lambda starts at 0 (the layer is then exactly the plain CvT attention)."""

    def __init__(self, heads, seed, K=FOURIER_K):
        super().__init__(); g = torch.Generator().manual_seed(seed); self.heads, self.K = heads, K
        self.lam = nn.Parameter(torch.zeros(()))
        self.a = nn.Parameter(torch.randn(heads, K, generator=g) * 0.1); self.b = nn.Parameter(torch.randn(heads, K, generator=g) * 0.1)
        self.log_omega = nn.Parameter(torch.log(math.pi * 2.0 ** (torch.arange(K, dtype=torch.float32) / 2.0)))   # pi ... pi*2^3.5
        self.E = 2 * K + 1; self.Ep = (self.E + 7) // 8 * 8

    def f(self, delta):
        ang = delta.float()[..., None] * self.log_omega.exp()
        return torch.einsum("hk,...k->h...", self.a, ang.cos()) + torch.einsum("hk,...k->h...", self.b, ang.sin())

    def forward(self, Dq, vq, Dk, vk, cls, lam_mult=1.0):
        B = Dq.shape[0]
        if cls:
            Dq = torch.cat([Dq.new_zeros(B, 1), Dq], 1); vq = torch.cat([vq.new_zeros(B, 1), vq], 1)
            Dk = torch.cat([Dk.new_zeros(B, 1), Dk], 1); vk = torch.cat([vk.new_zeros(B, 1), vk], 1)
        w = self.log_omega.exp().float(); a, b = self.a.float(), self.b.float(); H = self.heads
        aq = Dq.float()[..., None] * w; cq, sq = aq.cos()[:, None], aq.sin()[:, None]                # [B,1,Nq,K]
        A_, B_ = a[None, :, None], b[None, :, None]                                                  # [1,H,1,K]
        vqf = vq.float()[:, None, :, None]
        qf = torch.cat([A_ * cq + B_ * sq, A_ * sq - B_ * cq], -1) * vqf                             # [B,H,Nq,2K]
        qx = a.sum(-1)[None, :, None, None] * vqf                                                    # f(0) v_i
        ak = Dk.float()[..., None] * w; vkf = vk.float()[..., None]
        kf = torch.cat([ak.cos() * vkf, ak.sin() * vkf, 1.0 - vkf], -1)[:, None].expand(B, H, -1, -1)  # [B,H,Nk,2K+1]
        qa = torch.cat([qf, qx], -1) * (self.lam.float() * lam_mult)
        pad = self.Ep - self.E
        return F.pad(qa, (0, pad)), F.pad(kf, (0, pad))


class SelfAttention(nn.Module):                                   # CvtSelfAttention
    def __init__(self, dim, heads, cls):
        super().__init__(); self.scale = dim ** -0.5; self.num_heads = heads; self.with_cls_token = cls
        self.convolution_projection_query = Projection(dim, 1); self.convolution_projection_key = Projection(dim, 2)
        self.convolution_projection_value = Projection(dim, 2)
        self.projection_query = nn.Linear(dim, dim); self.projection_key = nn.Linear(dim, dim); self.projection_value = nn.Linear(dim, dim)

    def forward(self, x, hw, bias=None):
        h, w = hw; B = x.shape[0]
        if self.with_cls_token:
            c, x = x[:, :1], x[:, 1:]
        C = x.shape[-1]; x4 = x.transpose(1, 2).reshape(B, C, h, w)
        q = self.convolution_projection_query(x4); k = self.convolution_projection_key(x4); v = self.convolution_projection_value(x4)
        nk = k.shape[1]
        if self.with_cls_token:
            q, k, v = torch.cat([c, q], 1), torch.cat([c, k], 1), torch.cat([c, v], 1)
        Hh = self.num_heads; d = C // Hh
        q = self.projection_query(q).view(B, -1, Hh, d).transpose(1, 2); k = self.projection_key(k).view(B, -1, Hh, d).transpose(1, 2)
        v = self.projection_value(v).view(B, -1, Hh, d).transpose(1, 2)
        if bias is None:
            o = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        else:
            mod, (Dq, vq, Dk, vk, lm) = bias
            if Dk.shape[1] != nk or Dq.shape[1] != h * w:
                raise RuntimeError(f"depth / token misalignment: query {Dq.shape[1]} vs {h * w}, key {Dk.shape[1]} vs {nk}")
            qa, ka = mod(Dq, vq, Dk, vk, self.with_cls_token, lm)
            o = F.scaled_dot_product_attention(torch.cat([q * self.scale, qa.to(q.dtype)], -1), torch.cat([k, ka.to(k.dtype)], -1),
                                               F.pad(v, (0, qa.shape[-1])), scale=1.0)[..., :d]
        return o.transpose(1, 2).reshape(B, -1, C)


class SelfOutput(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dense = nn.Linear(dim, dim)


class Attention(nn.Module):
    def __init__(self, dim, heads, cls):
        super().__init__(); self.attention = SelfAttention(dim, heads, cls); self.output = SelfOutput(dim)


class Intermediate(nn.Module):
    def __init__(self, dim, r):
        super().__init__(); self.dense = nn.Linear(dim, dim * r); self.activation = nn.GELU()


class Output(nn.Module):
    def __init__(self, dim, r):
        super().__init__(); self.dense = nn.Linear(dim * r, dim)


class Layer(nn.Module):                                           # CvtLayer (stochastic depth disabled, as in V3)
    def __init__(self, dim, heads, cls, r):
        super().__init__(); self.attention = Attention(dim, heads, cls); self.intermediate = Intermediate(dim, r); self.output = Output(dim, r)
        self.layernorm_before = nn.LayerNorm(dim); self.layernorm_after = nn.LayerNorm(dim)

    def forward(self, x, hw, bias=None):
        x = x + self.attention.output.dense(self.attention.attention(self.layernorm_before(x), hw, bias))
        return x + self.output.dense(self.intermediate.activation(self.intermediate.dense(self.layernorm_after(x))))


class Stage(nn.Module):
    def __init__(self, i, cin):
        super().__init__(); d = CVT["dims"][i]
        if CVT["cls"][i]:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        else:
            self.register_parameter("cls_token", None)
        self.embedding = Embeddings(cin, d, CVT["patch"][i], CVT["stride"][i], CVT["pad"][i])
        self.layers = nn.ModuleList(Layer(d, CVT["heads"][i], CVT["cls"][i], CVT["mlp"]) for _ in range(CVT["depth"][i]))


def masked_pool(D, v, k, s, p):
    """Validity-weighted average pooling with the receptive field of the corresponding convolution (k, s, p)."""
    num = F.avg_pool2d(D * v, k, s, p); den = F.avg_pool2d(v, k, s, p)
    return num / den.clamp_min(1e-6), den > 0


def depth_ablation(depth, valid, ablate):
    if ablate == "const":
        return torch.where(valid, torch.full_like(depth, 0.5), depth), valid
    if ablate == "shuffle" and depth.shape[0] > 1:
        return depth.roll(1, 0), valid.roll(1, 0)
    return depth, valid


class CvT13(nn.Module):
    def __init__(self):
        super().__init__(); self.stages = nn.ModuleList([Stage(0, 3), Stage(1, CVT["dims"][0]), Stage(2, CVT["dims"][1])])

    def forward(self, img, depth=None, valid=None, depth_input=None, depth_attn=None, ablate=None):
        """-> stage-3 patch tokens [B, H/16*W/16, 384], stage-3 CLS token [B, 1, 384]."""
        x = img; B = img.shape[0]; cls_out = None
        use = depth is not None and (depth_input is not None or depth_attn is not None)
        if use:
            depth, valid = depth_ablation(depth, valid, ablate); Dg, vg = depth.float(), valid.float()
        lm = 0.0 if ablate == "zero" else 1.0
        for s, st in enumerate(self.stages):
            t, (h, w) = st.embedding.convolution_embeddings(x)
            if use and depth_input is not None and ablate != "zero":
                enc, _ = depth_input[s](depth, valid, (h, w)); t = t + enc.to(t.dtype)
            ctx = None
            if use and depth_attn is not None:
                k, ss, p = (7, 4, 2) if s == 0 else (3, 2, 1)
                Dg, vb = masked_pool(Dg, vg, k, ss, p); vg = vb.float()
                if Dg.shape[-2:] != (h, w):
                    raise RuntimeError(f"depth grid {tuple(Dg.shape[-2:])} != token grid {(h, w)} at stage {s}")
                Dk, vkb = masked_pool(Dg, vg, 3, 2, 1)
                ctx = (Dg.flatten(1), vb.flatten(1), Dk.flatten(1), vkb.flatten(1), lm)
            if st.cls_token is not None:
                t = torch.cat([st.cls_token.expand(B, -1, -1).to(t.dtype), t], 1)
            for j, layer in enumerate(st.layers):
                t = layer(t, (h, w), None if ctx is None else (depth_attn[s][j], ctx))
            if st.cls_token is not None:
                cls_out, t = t[:, :1], t[:, 1:]
            x = t.transpose(1, 2).reshape(B, -1, h, w)
        return t, cls_out


_CVT_SD = None


def cvt13_state_dict():
    global _CVT_SD
    if _CVT_SD is None:
        from transformers import CvtModel
        m = CvtModel.from_pretrained(CVT_ID)
        _CVT_SD = {k[len("encoder."):]: v.clone() for k, v in m.state_dict().items() if k.startswith("encoder.")}
        del m
    return _CVT_SD


class CvTDetector(v3.V3Detector):
    """V3Detector with the encoder replaced by CvT-13. The parent constructor is called first (same RNG sequence as the
    baseline, so neck / heads / decoder / species head start from identical weights); everything after the encoder is V3."""

    def __init__(self, cfg):
        super().__init__(dict(cfg, depth=False)); self.cfg = cfg; self.backbone = CvT13(); self.depth_encoder = None; self.ablate = None
        mode = cfg["depth_mode"]
        self.depth_input = nn.ModuleList(rv.RelativeDepthEncoding(d, "aligned", 0.1, 3.0) for d in CVT["dims"]) if mode == "input" else None
        self.depth_attn = nn.ModuleList(nn.ModuleList(DepthBias(CVT["heads"][s], 1000 * s + j) for j in range(CVT["depth"][s])) for s in range(3)) if mode == "attn" else None

    def forward(self, img, depth=None, depth_valid=None):
        B, _, H, W = img.shape; grid = (H // 16, W // 16)
        tok, _ = self.backbone(img, depth, depth_valid, self.depth_input, self.depth_attn, self.ablate)
        if tok.shape[1] != grid[0] * grid[1]:
            raise RuntimeError(f"CvT stage-3 grid {tok.shape[1]} != {grid}")
        feats = self.neck(tok.transpose(1, 2).reshape(B, 384, *grid))
        out = {"tokens": tok, "grid": grid, "feats": feats, "canvas": (H, W), "dense": self.dense(feats, self.strides)}
        out["points"], out["pstride"] = self._points(feats)
        if self.decoder is not None:
            pb, pf = self._proposals(out); out["prop_boxes"] = pb; out["dec"] = self.decoder(feats, self.strides, (H, W), pb, pf)
        return out


_ORIG_BUILD = v3.build_model


def build_model(cfg):
    if cfg.get("backbone", "vit") == "vit":
        m, info = _ORIG_BUILD(cfg); m.ablate = None; info["encoder"] = "ViT-S/16 (model.py SpatialBackbone), 2D position encoding"; return m, info
    torch.manual_seed(cfg["seed"]); m = CvTDetector(cfg); m.backbone.load_state_dict(cvt13_state_dict(), strict=True)
    info = {"init": cfg["init"], "encoder": "CvT-13 (no explicit position encoding)", "depth_mode": cfg["depth_mode"],
            "reused_modules": [f"backbone <- {CVT_ID} (ImageNet-1k, transformers CvtModel encoder, {len(cvt13_state_dict())} tensors)"],
            "new_modules": ["feature pyramid", "dense head", "region decoder", "region projection", "species head"]
            + (["3 x RelativeDepthEncoding (per stage)"] if cfg["depth_mode"] == "input" else []) + (["13 x DepthBias (per CvT layer)"] if cfg["depth_mode"] == "attn" else [])}
    info["params"] = {n: sum(p.numel() for p in mod.parameters()) for n, mod in m.named_children() if mod is not None}
    info["params"]["total"] = sum(p.numel() for p in m.parameters()); return m, info


v3.build_model = build_model                                   # V3's train / predict / eval / bench now build these groups


# ------------------------------------------------------------------------------------------------------- phase 1: data + isolation audit
def verify(force=False):
    out = RES / "isolation" / "isolation_audit.json"
    if out.exists() and not force and jload(out).get("datasets_inventory", {}).get("manifests_crossview") != "NOT USED":
        log("[verify] done earlier -> skipped"); return jload(out)
    A = {"created": now(), "original_v3_code": {"rhinovit_v3.py": {"path": rel(ORIG / "rhinovit_v3.py"), "sha256": V3_SHA},
                                                "rhinovit_v1_model.py": {"path": rel(ORIG / "rhinovit_v1_model.py"), "sha256": sha256(ORIG / "rhinovit_v1_model.py")}}}
    src, dst = ORIG / "data" / "manifests", v3.MAN; dst.mkdir(parents=True, exist_ok=True); man = {}
    for f in sorted(src.glob("*.json")):
        if not (dst / f.name).exists():
            shutil.copy2(f, dst / f.name)
        man[f.name] = {"sha256_original": sha256(f), "sha256_copy": sha256(dst / f.name)}; man[f.name]["identical"] = man[f.name]["sha256_original"] == man[f.name]["sha256_copy"]
    A["manifests"] = man
    if not all(m["identical"] for m in man.values()):
        raise SystemExit("manifest copy differs from the V3 manifests")
    da = jload(PROJ / "datasets" / "manifests_crossview" / "da_split.json"); da_vids = {v for s in ("train", "val", "test") for v in da["splits"][s]["videos"]}
    sets = {k: v3.manifest(k) for k in SETS}; files = {k: [r["file"] for r in v] for k, v in sets.items()}
    bad_prefix = [f for k in files for f in files[k] if not (f.startswith("wildbox/") or f.startswith("ap10k/ap-10k/data/"))]
    bad_video = [r["file"] for k in ("wb_train", "wb_val", "wb_test") for r in sets[k] if r["video"] not in da_vids]
    fs = {k: set(v) for k, v in files.items()}
    A["checks"] = {"n_images": {k: len(v) for k, v in files.items()}, "n_boxes": {k: sum(len(r["boxes"]) for r in v) for k, v in sets.items()},
                   "files_outside_wildbox_or_ap10k": len(bad_prefix), "wildbox_videos_outside_DA_split": len(bad_video),
                   "file_overlap_between_splits": {f"{a}&{b}": len(fs[a] & fs[b]) for a in fs for b in fs if a < b and a[:2] == b[:2]},
                   "video_overlap": {f"{a}&{b}": sorted({r["video"] for r in sets[a]} & {r["video"] for r in sets[b]}) for a, b in (("wb_train", "wb_val"), ("wb_train", "wb_test"), ("wb_val", "wb_test"))},
                   "ap10k_image_id_overlap": {f"{a}&{b}": len({r["image_id"] for r in sets[a]} & {r["image_id"] for r in sets[b]}) for a, b in (("ap_train", "ap_val"), ("ap_train", "ap_test"), ("ap_val", "ap_test"))}}
    shaf = OUT / "data" / "file_sha256.csv"
    if not shaf.exists():
        allf = sorted({f for v in files.values() for f in v}); t0 = time.time(); log(f"[verify] SHA-256 of {len(allf)} image files ...")

        def h(f):
            p = v3.DATA / f
            return (f, sha256(p) if p.exists() else "MISSING", p.stat().st_size if p.exists() else -1)
        with ThreadPoolExecutor(16) as ex:
            rows = list(ex.map(h, allf))
        with open(shaf, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["file", "sha256", "bytes"]); w.writerows(rows)
        log(f"[verify] hashed in {time.time() - t0:.0f}s")
    rows = list(csv.DictReader(open(shaf)))
    A["files"] = {"sha256_list": rel(shaf), "sha256_list_sha256": sha256(shaf), "n_files": len(rows), "missing": sum(r["sha256"] == "MISSING" for r in rows),
                  "bytes": sum(int(r["bytes"]) for r in rows if int(r["bytes"]) > 0)}
    used = {"wildbox": "DA split videos only", "ap10k": "split 1 only", "manifests_crossview": "da_split.json only (DA split definition; no images)"}
    A["datasets_inventory"] = {d.name: used.get(d.name, "NOT USED") for d in sorted((PROJ / "datasets").iterdir())}
    hits = []
    for root, dirs, fnames in os.walk(PROJ):
        r = Path(root); depth_ = len(r.relative_to(PROJ).parts)
        dirs[:] = [d for d in dirs if not (depth_ == 1 and r.name == "datasets" and d in ("wildbox", "ap10k")) and d not in (".git", "__pycache__", "experiments") and depth_ < 4]
        for n in dirs + fnames:
            if any(s in n.lower() for s in ("4060", "unfamiliar", "陌生", "blind")):
                hits.append(rel(r / n))
    A["rtx4060_blind_test_isolation"] = {"paths_with_4060_or_unfamiliar_in_name": hits,
                                         "rule": "never opened by this script: every image read comes from the six copied V3 manifests; no path above is referenced in the code",
                                         "note": "the 23 unfamiliar videos / 69 frames / 90 targets live on the RTX 4060 machine and are not on this machine"}
    A["v3_protocol"] = {"BASE": {k: v for k, v in v3.BASE.items()}, "V3_group": v3.EXPS["V3"],
                        "preprocessing": "letterbox to 960x544 (pad RGB 124,116,104), ImageNet mean/std; train: scale jitter 0.75-1.25, random placement, h-flip, brightness/contrast/saturation jitter; boxes keeping <30% area dropped",
                        "depth": "Depth Anything V2 Small (FP16 weights, 518 px), 2-98 % normalisation per frame, cached as 8-bit PNG (max side 480), re-normalised per canvas",
                        "evaluation": "DA-val / DA-test every 5th annotated frame per segment; AP-10K val/test all images; thresholds on validation"}
    ok = (not bad_prefix and not bad_video and A["files"]["missing"] == 0 and all(v == 0 for v in A["checks"]["file_overlap_between_splits"].values())
          and not any(A["checks"]["video_overlap"].values()) and all(v == 0 for v in A["checks"]["ap10k_image_id_overlap"].values()))
    A["pass"] = bool(ok); jdump(A, out)
    L = ["# RhinoViT V3-CvT-D - data source and isolation audit", "", f"Generated {now()}. Result: **{'PASS' if ok else 'FAIL'}**", "",
         f"- Original V3 code used (read only): `rhinovit_v3.py` sha256 `{V3_SHA}`", "- Manifests (copied from `rhinovit_v3/data/manifests`, byte-identical):", ""]
    L += [f"  - `{k}` sha256 `{m['sha256_copy']}` identical={m['identical']}" for k, m in man.items()]
    L += ["", "| set | images | boxes |", "|---|---|---|"] + [f"| {k} | {A['checks']['n_images'][k]} | {A['checks']['n_boxes'][k]} |" for k in SETS]
    L += ["", f"- Image files: {A['files']['n_files']} ({A['files']['bytes'] / 2 ** 30:.2f} GiB), missing {A['files']['missing']}; per-file SHA-256 in `{A['files']['sha256_list']}` (sha256 of the list `{A['files']['sha256_list_sha256']}`)",
          f"- Files outside wildbox/ or ap10k/ap-10k/data/: {len(bad_prefix)}; WildBox videos outside the DA split: {len(bad_video)}",
          f"- File overlap between splits: `{json.dumps(A['checks']['file_overlap_between_splits'])}`", f"- Video overlap: `{json.dumps(A['checks']['video_overlap'])}`",
          f"- AP-10K image-id overlap: `{json.dumps(A['checks']['ap10k_image_id_overlap'])}`", "", "Datasets folder inventory:", ""]
    L += [f"- `{k}`: {v}" for k, v in A["datasets_inventory"].items()]
    L += ["", "RTX 4060 blind test set:", "", f"- {A['rtx4060_blind_test_isolation']['note']}", f"- {A['rtx4060_blind_test_isolation']['rule']}",
          "- Paths on this machine whose name mentions 4060 / unfamiliar (listed for transparency, never read):", ""] + [f"  - `{p}`" for p in hits] + [""]
    (REP / "DATA_ISOLATION_AUDIT.md").parent.mkdir(parents=True, exist_ok=True); (REP / "DATA_ISOLATION_AUDIT.md").write_text("\n".join(L), encoding="utf-8")
    log(f"[verify] {'PASS' if ok else 'FAIL'} -> {rel(REP / 'DATA_ISOLATION_AUDIT.md')}")
    if not ok:
        raise SystemExit("data isolation audit failed")
    return A


# ------------------------------------------------------------------------------------------------------- phase 3: checks
def _rel_err(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def _smooth_depth(B, H, W, seed):
    g = torch.Generator().manual_seed(seed); d = F.interpolate(torch.rand(B, 1, H // 32, W // 32, generator=g), (H, W), mode="bilinear", align_corners=False)
    return ((d - d.amin()) / (d.amax() - d.amin())).cuda()


def depth_attention_tests():
    """Checks 7.1-7.7 of the plan on the pretrained CvT-13 encoder with depth-aware attention."""
    R = {}; torch.manual_seed(0)
    bb = CvT13().cuda().eval(); bb.load_state_dict(cvt13_state_dict(), strict=True)
    da = nn.ModuleList(nn.ModuleList(DepthBias(CVT["heads"][s], 1000 * s + j) for j in range(CVT["depth"][s])) for s in range(3)).cuda()
    # 0) equivalence of this CvT implementation with transformers CvtModel (FP32, 224 x 224, with CLS)
    from transformers import CvtModel
    hf = CvtModel.from_pretrained(CVT_ID).cuda().eval(); x = torch.randn(2, 3, 224, 224, device="cuda")
    with torch.no_grad():
        o = hf(pixel_values=x); t, c = bb(x)
    ref = o.last_hidden_state.flatten(2).transpose(1, 2)
    R["hf_equivalence"] = {"rel_err_tokens": _rel_err(t, ref), "rel_err_cls": _rel_err(c, o.cls_token_value), "max_abs": float((t - ref).abs().max())}
    R["hf_equivalence"]["pass"] = R["hf_equivalence"]["rel_err_tokens"] < 1e-4 and R["hf_equivalence"]["rel_err_cls"] < 1e-4
    del hf; torch.cuda.empty_cache()
    H, W = 320, 576; img = torch.randn(2, 3, H, W, device="cuda"); dep = _smooth_depth(2, H, W, 1); val = torch.ones_like(dep, dtype=torch.bool)
    val[1, :, :, W - 96:] = False                                                       # partly invalid (letterbox-like)
    with torch.no_grad():
        plain, _ = bb(img)
        a0, _ = bb(img, dep, val, None, da)                                             # lambda = 0 (initial state)
        R["lambda0_equivalence"] = {"rel_err": _rel_err(a0, plain), "max_abs": float((a0 - plain).abs().max())}
        for m in da.modules():
            if isinstance(m, DepthBias):
                m.lam.data.fill_(1.0); m.a.data.normal_(0, 0.5); m.b.data.normal_(0, 0.5)
        on, _ = bb(img, dep, val, None, da)
        cst, _ = bb(img, torch.full_like(dep, 0.37), val, None, da)
        inv, _ = bb(img, dep, torch.zeros_like(val), None, da)
    R["bias_active"] = {"rel_change_vs_plain": _rel_err(on, plain)}
    R["constant_depth_equivalence"] = {"rel_err": _rel_err(cst, plain)}; R["invalid_depth_equivalence"] = {"rel_err": _rel_err(inv, plain)}
    for k in ("lambda0_equivalence", "constant_depth_equivalence", "invalid_depth_equivalence"):
        R[k]["pass"] = R[k]["rel_err"] < 1e-4
    R["bias_active"]["pass"] = R["bias_active"]["rel_change_vs_plain"] > 1e-3
    # gradients: lambda = 0 (initial) and lambda = 0.5
    g = {}
    for lam in (0.0, 0.5):
        for m in da.modules():
            if isinstance(m, DepthBias):
                m.lam.data.fill_(lam)
        da.zero_grad(set_to_none=True); bb.zero_grad(set_to_none=True)
        out, _ = bb(img, dep, val, None, da); (out.float() ** 2).mean().backward()
        ps = {n: p.grad for n, p in da.named_parameters()}
        g[str(lam)] = {kind: {"norm": float(sum(float(v.norm()) for n, v in ps.items() if n.endswith(kind) and v is not None)),
                              "finite": all(bool(torch.isfinite(v).all()) for n, v in ps.items() if n.endswith(kind) and v is not None),
                              "n_nonzero_layers": sum(int(v is not None and float(v.abs().sum()) > 0) for n, v in ps.items() if n.endswith(kind))}
                       for kind in ("lam", ".a", ".b", "log_omega")}
    R["gradients"] = g
    R["gradients"]["pass"] = (g["0.0"]["lam"]["n_nonzero_layers"] == 13 and g["0.5"][".a"]["n_nonzero_layers"] == 13 and g["0.5"]["log_omega"]["n_nonzero_layers"] == 13
                              and all(v["finite"] for gg in g.values() for v in gg.values()))
    # alignment: ramp depth, independent loop computation of each token's receptive-field mean
    Hs, Ws = 64, 96; ramp = (torch.arange(Ws, dtype=torch.float64) / Ws).repeat(Hs, 1); vmask = torch.ones(Hs, Ws, dtype=torch.float64); vmask[:, 80:] = 0

    def loop_pool(D, V, k, s, p):
        h, w = D.shape; oh, ow = (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1; o = torch.zeros(oh, ow, dtype=torch.float64); ov = torch.zeros(oh, ow, dtype=torch.float64)
        for y in range(oh):
            for x_ in range(ow):
                ys, xs = slice(max(0, y * s - p), min(h, y * s - p + k)), slice(max(0, x_ * s - p), min(w, x_ * s - p + k))
                wv = V[ys, xs]; ov[y, x_] = float(wv.sum() > 0); o[y, x_] = float((D[ys, xs] * wv).sum() / wv.sum()) if wv.sum() > 0 else 0.0
        return o, ov
    errs, shapes = [], []
    Dg, vg = ramp[None, None].float(), vmask[None, None].float(); Dl, Vl = ramp, vmask; xin = torch.zeros(1, 3, Hs, Ws)
    with torch.no_grad():
        for s in range(3):
            k, ss, p = (7, 4, 2) if s == 0 else (3, 2, 1)
            Dg, vb = masked_pool(Dg, vg, k, ss, p); vg = vb.float(); Dl, Vl = loop_pool(Dl, Vl, k, ss, p)
            conv = bb.stages[s].embedding.convolution_embeddings.projection.cpu(); xin = conv(xin) if s == 0 else conv(xin[:, :conv.in_channels])
            bb.stages[s].embedding.convolution_embeddings.projection.cuda()
            m = Vl > 0; errs.append(float((Dg[0, 0].double()[m] - Dl[m]).abs().max())); shapes.append({"depth_grid": list(Dg.shape[-2:]), "token_grid": list(xin.shape[-2:])})
            Dk, _ = masked_pool(Dg, vg, 3, 2, 1); kconv = bb.stages[s].layers[0].attention.attention.convolution_projection_key.convolution_projection.convolution
            kk = F.conv2d(torch.zeros(1, CVT["dims"][s], *Dg.shape[-2:]), torch.zeros_like(kconv.weight.cpu()), None, 2, 1, groups=CVT["dims"][s])
            shapes[-1].update({"key_depth_grid": list(Dk.shape[-2:]), "key_token_grid": list(kk.shape[-2:])})
            xin = torch.zeros(1, CVT["dims"][s], *xin.shape[-2:])
    R["alignment"] = {"max_abs_err_vs_loop": errs, "grids": shapes,
                      "pass": max(errs) < 1e-5 and all(g_["depth_grid"] == g_["token_grid"] and g_["key_depth_grid"] == g_["key_token_grid"] for g_ in shapes)}
    # precision: FP32 vs FP16 / BF16 autocast at 960 x 544 with lambda = 1 and random coefficients
    for m in da.modules():
        if isinstance(m, DepthBias):
            m.lam.data.fill_(1.0)
    H, W = 544, 960; img = torch.randn(2, 3, H, W, device="cuda"); dep = _smooth_depth(2, H, W, 2); val = torch.ones_like(dep, dtype=torch.bool); val[:, :, 520:] = False
    pr = {}
    with torch.no_grad():
        o32, _ = bb(img, dep, val, None, da)
        for name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
            with torch.autocast("cuda", dtype=dt):
                o, _ = bb(img, dep, val, None, da)
            pr[name] = {"rel_err_vs_fp32": _rel_err(o, o32), "finite": bool(torch.isfinite(o).all())}
    pr["fp32_finite"] = bool(torch.isfinite(o32).all()); pr["pass"] = pr["fp32_finite"] and pr["fp16"]["finite"] and pr["bf16"]["finite"] and pr["fp16"]["rel_err_vs_fp32"] < 2e-2 and pr["bf16"]["rel_err_vs_fp32"] < 1e-1
    R["precision"] = pr
    # attention backends + memory at the stage-1 size of a 960 x 544 frame (32,640 queries x 8,160 keys, 1 head)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    Nq, Nk, d = 136 * 240, 68 * 120, 64; q = torch.randn(1, 1, Nq, d, device="cuda", dtype=torch.float16); k_ = torch.randn(1, 1, Nk, d, device="cuda", dtype=torch.float16)
    v_ = torch.randn_like(k_); db = da[0][0]; Dq = torch.rand(1, Nq, device="cuda"); Dk = torch.rand(1, Nk, device="cuda"); vq = torch.ones(1, Nq, dtype=torch.bool, device="cuda"); vk = torch.ones(1, Nk, dtype=torch.bool, device="cuda")

    def aug_call():
        qa, ka = db(Dq, vq, Dk, vk, False)
        return F.scaled_dot_product_attention(torch.cat([q * 0.125, qa.half()], -1), torch.cat([k_, ka.half()], -1), F.pad(v_, (0, qa.shape[-1])), scale=1.0)[..., :d]

    def plain_call():
        return F.scaled_dot_product_attention(q, k_, v_, scale=0.125)
    be = {}
    for bname, b in (("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION)):
        for cname, fn in (("plain", plain_call), ("depth_aug", aug_call)):
            try:
                with torch.no_grad(), sdpa_kernel([b]):
                    fn(); torch.cuda.synchronize()
                be[f"{bname}_{cname}"] = True
            except Exception as e:
                be[f"{bname}_{cname}"] = f"not available: {str(e).splitlines()[0][:160]}"
    mem = {}
    for cname, fn in (("plain", plain_call), ("depth_aug", aug_call)):
        torch.cuda.synchronize(); torch.cuda.empty_cache(); base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            fn()
        torch.cuda.synchronize(); mem[cname] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
    mem["materialised_bias_would_need_MB"] = Nq * Nk * 2 / 2 ** 20
    R["backends"] = dict(be, pass_=(be.get("flash_depth_aug") is True) or (be.get("flash_plain") is not True and be.get("efficient_depth_aug") is True))
    R["memory_stage1_MB"] = dict(mem, extra_MB=mem["depth_aug"] - mem["plain"], pass_=(mem["depth_aug"] - mem["plain"]) < 64)
    R["pass"] = all(R[k].get("pass", R[k].get("pass_", True)) for k in R)
    del bb, da, q, k_, v_; gc.collect(); torch.cuda.empty_cache(); return R


def smoke(force=False):
    out = RES / "smoke" / "smoke_report.json"
    if out.exists() and not force and jload(out).get("pass"):
        log("[smoke] passed earlier -> skipped"); return jload(out)
    (RES / "smoke").mkdir(parents=True, exist_ok=True); rep = {"started": now(), "checks": {}}
    log("[smoke] depth-aware attention / CvT checks ..."); rep["checks"]["depth_attention"] = depth_attention_tests()
    log(f"[smoke] depth-attention checks: {json.dumps({k: v.get('pass', v.get('pass_')) for k, v in rep['checks']['depth_attention'].items() if isinstance(v, dict)})}")
    wb, ap = v3.manifest("wb_train"), v3.manifest("ap_train")
    tiny = wb[::997][:1] + [x for x in ap if len(x["boxes"]) > 1][:1]
    of = [x for x in wb[::1500][:8]] + [x for x in ap if len(x["boxes"]) > 1][4:12]
    v3.depth_cache(items=tiny + of)
    rep["checks"]["forward_backward"] = {}
    for name in ORDER:
        cfg = v3.exp_cfg(name); m, info = build_model(cfg); m.cuda().train()
        b = v3.collate([v3.DetDataset(tiny, cfg["canvas"], train=True, depth=cfg["depth"])[i] for i in range(2)])
        tg = [{"boxes": x.cuda(), "labels": y.cuda()} for x, y in zip(b["boxes"], b["labels"])]; dep = (b["depth"].cuda(), b["depth_valid"].cuda()) if cfg["depth"] else (None, None)
        img = b["img"].cuda(); torch.cuda.reset_peak_memory_stats()
        with v3.autocast("amp_fp16"):
            o = m(img, *dep)
        loss, parts = v3.compute_losses(m, o, tg, cfg); gcheck = v3.grad_check(m, cfg, img, dep, tg)
        m.eval()
        with torch.inference_mode(), v3.autocast("amp_fp16"):
            pp = v3.postprocess(m, m(img, *dep), cfg)
        rep["checks"]["forward_backward"][name] = {"loss": parts, "loss_finite": all(math.isfinite(x) for x in parts.values()), "grad_check": gcheck,
                                                   "grads_finite": gcheck["fp32_grads_finite"] and gcheck["amp_grads_finite_after_backoff"], "params": info["params"],
                                                   "reused_modules": info.get("reused_modules"), "peak_MB_bs2": torch.cuda.max_memory_allocated() / 2 ** 20, "postprocess_boxes": [len(x[0]) for x in pp]}
        del m, o, loss; gc.collect(); torch.cuda.empty_cache()
    rep["checks"]["overfit"] = {}
    for name in ORDER:
        d = v3.train_exp(name, force=True, overrides={"epochs": 16, "batch_size": 8, "imgs_per_epoch": {"wb": 100, "ap": 100}, "warmup_iters": 20, "lr": 4e-4, "lr_backbone": 1e-4},
                         out_root=RES / "smoke" / "overfit", items_override=(of[:8] * 25, of[8:] * 25, of[:8], of[8:]))
        cfg = v3.exp_cfg(name); m, _ = build_model(cfg)
        m.load_state_dict(torch.load(RES / "smoke" / "overfit" / name / "best.pth", map_location="cpu", weights_only=False)["model"]); m.cuda()
        pr = v3.predict(m, cfg, of, workers=2); cm = v3.coco_metrics(of, pr, False)
        rows = list(csv.DictReader(open(RES / "smoke" / "overfit" / name / "epochs.csv")))
        rep["checks"]["overfit"][name] = {"train_AP50": cm["AP50"], "train_AP50:95": cm["AP50:95"], "pass": cm["AP50"] >= 0.9,
                                          "img_per_s_epochs_2plus": float(np.mean([float(r["img_per_s"]) for r in rows[2:]])),
                                          "gpu_peak_alloc_MB_bs8": max(float(r["gpu_peak_alloc_MB"]) for r in rows),
                                          "checkpoint_MB": {f: (RES / "smoke" / "overfit" / name / f).stat().st_size / 2 ** 20 for f in ("best.pth", "last.pth")}}
        del m; gc.collect(); torch.cuda.empty_cache()
    fb = rep["checks"]["forward_backward"].values()
    rep["pass"] = bool(rep["checks"]["depth_attention"]["pass"] and all(x["loss_finite"] and x["grads_finite"] for x in fb) and all(x["pass"] for x in rep["checks"]["overfit"].values()))
    rep["finished"] = now(); jdump(rep, out); log(f"[smoke] {'PASS' if rep['pass'] else 'FAIL'} -> {rel(out)}"); return rep


def estimate(rep):
    """Phase 4: full-run estimate. Anchor = measured wall time of the V3-architecture run V5 (same encoder size, canvas,
    batch and schedule) scaled by the measured throughput ratio of each group to Baseline in the over-fit test."""
    of = rep["checks"]["overfit"]; anchor = None; f = ORIG / "checkpoints" / "V5" / "DONE.json"
    if f.exists():
        anchor = jload(f).get("train_wall_time_s")
    base_ips = of["Baseline"]["img_per_s_epochs_2plus"]; E = {"anchor": {"source": rel(f), "train_wall_time_h": anchor / 3600 if anchor else None}, "groups": {}}
    for n in ORDER:
        r = of[n]; h = (anchor or 6000) / 3600 * base_ips / r["img_per_s_epochs_2plus"]
        E["groups"][n] = {"train_h": h, "eval_h": 0.08, "gpu_peak_alloc_MB_bs8": r["gpu_peak_alloc_MB_bs8"], "storage_GB": sum(r["checkpoint_MB"].values()) / 1024 + 0.06}
    n_img = sum(len(v3.manifest(k)) for k in SETS); have = sum(1 for k in SETS for it in v3.manifest(k) if v3.depth_path(it["file"]).exists())
    E["depth_cache"] = {"images": n_img, "already_cached": have, "est_h": (n_img - have) / 12 / 3600, "est_storage_GB": n_img * 45e3 / 1e9}
    E["ablation_bench_report_h"] = 0.5
    E["total_h"] = sum(g["train_h"] + g["eval_h"] for g in E["groups"].values()) + E["depth_cache"]["est_h"] + E["ablation_bench_report_h"]
    E["total_storage_GB"] = sum(g["storage_GB"] for g in E["groups"].values()) + E["depth_cache"]["est_storage_GB"]
    E["gpu_memory_ok"] = all(g["gpu_peak_alloc_MB_bs8"] < 15000 for g in E["groups"].values())
    jdump(E, RES / "estimate.json"); log(f"[estimate] {json.dumps({n: round(g['train_h'], 2) for n, g in E['groups'].items()})} h train; total ~{E['total_h']:.1f} h, ~{E['total_storage_GB']:.1f} GB")
    return E


# ------------------------------------------------------------------------------------------------------- phase 5: depth ablation
def ablate(force=False):
    out = RES / "depth_ablation.json"
    A = jload(out) if out.exists() and not force else {}
    for name in [n for n in ORDER if EXP[n]["depth"] and (CK / n / "DONE.json").exists()]:
        d = jload(CK / name / "DONE.json"); cfg = v3.exp_cfg(name); m, _ = build_model(cfg)
        m.load_state_dict(torch.load(CK / name / "best.pth", map_location="cpu", weights_only=False)["model"]); m.cuda()
        for ab in ("none", "zero", "const", "shuffle"):
            key = f"{name}|{ab}"
            if key in A:
                continue
            m.ablate = None if ab == "none" else ab; A[key] = {}
            for s, thr in (("wb_val", d["thresholds"]["wb"]), ("wb_test", d["thresholds"]["wb"])):
                it = v3.manifest(s); pr = v3.predict(m, cfg, it); ca = v3.coco_metrics(it, pr, False); op = v3.op_metrics(it, pr, thr, d["unknown_threshold"]); op.pop("_conf_correct", None)
                sp = species_eval(it, pr, thr, d["unknown_threshold"])
                A[key][s] = {"AP50:95": ca["AP50:95"], "AP50": ca["AP50"], "recall": op["recall"], "precision": op["precision"], "f1": op["f1"],
                             "rhino": sp["per_class"].get("Rhinoceros")}
            log(f"[ablate] {key}: DA-val AP50:95 {A[key]['wb_val']['AP50:95']:.4f} | DA-test AP50:95 {A[key]['wb_test']['AP50:95']:.4f} R {A[key]['wb_test']['recall']:.4f}")
            jdump(A, out)
        del m; gc.collect(); torch.cuda.empty_cache()
    return A


# ------------------------------------------------------------------------------------------------------- phase 6: analysis
def species_eval(items, preds, thr, tau):
    """Species-aware operating point: class-agnostic greedy IoU>=0.5 matching (V3 rule), then the predicted species
    (argmax; 'Unknown' if Background or max prob < tau). Per class: TP = true c & predicted c; FN = true c otherwise
    (other species, Unknown, missed); FP = predicted c on another species or on background."""
    conf = defaultdict(int); n_img = len(items)
    for it, p in zip(items, preds):
        k = p["scores"] >= thr; pb, ps, pp = p["boxes"][k], p["scores"][k], p["probs"][k]; tp, mg, _, used = v3._match(pb, ps, v3.gt_xyxy(it))
        labs = [b["label"] for b in it["boxes"]]
        for j in range(len(pb)):
            c = int(pp[j].argmax()); pl = "Unknown" if (c == v3.BG or float(pp[j].max()) < tau) else v3.FINE[c]
            conf[(labs[mg[j]] if tp[j] else "Background", pl)] += 1
        for g in np.where(~used)[0]:
            conf[(labs[g], "Missed")] += 1
    present = sorted({b["label"] for it in items for b in it["boxes"]}, key=v3.FINE.index); per = {}
    for c in present:
        TP = conf[(c, c)]; FN = sum(v for (t, q), v in conf.items() if t == c and q != c); FP = sum(v for (t, q), v in conf.items() if q == c and t != c)
        P = TP / (TP + FP) if TP + FP else 0.0; R = TP / (TP + FN) if TP + FN else 0.0
        per[c] = {"tp": TP, "fp": FP, "fn": FN, "precision": P, "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0.0, "fnr": 1 - R}
    matched = sum(v for (t, q), v in conf.items() if t != "Background" and q != "Missed")
    return {"per_class": per, "accuracy_on_located": sum(conf[(c, c)] for c in present) / max(1, matched), "macro_f1": float(np.mean([v["f1"] for v in per.values()])) if per else 0.0,
            "fp_per_image": sum(v for (t, q), v in conf.items() if t == "Background") / max(1, n_img), "confusion": {f"{t}|{q}": v for (t, q), v in conf.items()}, "classes": present}


def rhino_eval(items, preds, thr, tau):
    """Rhinoceros, the primary target. A ground-truth rhino counts as found when a detection above the operating threshold
    matches it (V3 greedy IoU >= 0.5 rule) AND that detection is labelled Rhinoceros (argmax, not Unknown). Precision = share
    of all 'Rhinoceros' outputs that sit on a ground-truth rhino."""
    n = loc = fin = out_rh = out_ok = 0; fate = defaultdict(int); false_src = defaultdict(int); bs = defaultdict(lambda: [0, 0]); bv = defaultdict(lambda: [0, 0])
    for it, p in zip(items, preds):
        k = p["scores"] >= thr; pb, ps, pp = p["boxes"][k], p["scores"][k], p["probs"][k]
        tp, mg, _, used = v3._match(pb, ps, v3.gt_xyxy(it)); labs = [b["label"] for b in it["boxes"]]
        pl = ["Unknown" if (int(pp[j].argmax()) == v3.BG or float(pp[j].max()) < tau) else v3.FINE[int(pp[j].argmax())] for j in range(len(pb))]
        for j in range(len(pb)):
            if pl[j] == "Rhinoceros":
                t = labs[mg[j]] if tp[j] else "Background"; out_rh += 1; out_ok += int(t == "Rhinoceros")
                if t != "Rhinoceros":
                    false_src[t] += 1
        for g, l in enumerate(labs):
            if l != "Rhinoceros":
                continue
            j = np.where(mg == g)[0]; f = pl[j[0]] if len(j) else "Missed"; ok = f == "Rhinoceros"
            n += 1; loc += int(len(j) > 0); fin += int(ok); fate["Rhinoceros" if ok else ("Unknown" if f == "Unknown" else ("Missed" if f == "Missed" else "other species"))] += 1
            sz = math.sqrt(it["boxes"][g]["bbox"][2] * it["boxes"][g]["bbox"][3]); key = "a <64" if sz < 64 else "b 64-128" if sz < 128 else "c 128-256" if sz < 256 else "d >=256"
            bs[key][0] += int(ok); bs[key][1] += 1
            if "video" in it:
                bv[it["video"]][0] += int(ok); bv[it["video"]][1] += 1
    R = fin / max(1, n); P = out_ok / max(1, out_rh)
    return {"n": n, "located": loc / max(1, n), "recall": R, "precision": P, "f1": 2 * P * R / max(1e-9, P + R), "fnr": 1 - R, "false_rhino_outputs": out_rh - out_ok,
            "fate": dict(fate), "false_rhino_from": dict(false_src), "by_size": {k[2:]: {"recall": v[0] / v[1], "n": v[1]} for k, v in sorted(bs.items())},
            "by_video": {k: {"recall": v[0] / v[1], "n": v[1]} for k, v in sorted(bv.items())}}


def rhino_table():
    """Rhino results of every trained group + the original RhinoViT system (reference, read from rhinovit_v3/results/V0)."""
    out = {}; split = (("wb_test", "wb"), ("wb_val", "wb"), ("ap_test", "ap"))
    for n in ORDER:
        if not (RES / n / "test_metrics.json").exists():
            continue
        d = jload(CK / n / "DONE.json"); t = jload(RES / n / "test_metrics.json"); out[n] = {}
        for s, key in split:
            it = v3.manifest(s); pr = v3.load_preds(RES / n / f"pred_{s}.npz"); r = rhino_eval(it, pr, d["thresholds"][key], d["unknown_threshold"])
            sa = t["sets"][s]["species_aware"] if s in t["sets"] else v3.coco_metrics(it, pr, True)
            r["AP50"] = (sa.get("per_class_AP50") or {}).get("Rhinoceros"); r["AP50:95"] = (sa.get("per_class_AP50:95") or {}).get("Rhinoceros"); out[n][s] = r
    f0 = ORIG / "results" / "V0" / "metrics.json"
    if f0.exists():
        m0 = jload(f0)
        for k, v in m0["variants"].items():
            name = f"ref: original RhinoViT system ({'deployed E' if 'zero' in k else 'DA-adapted E'})"; out[name] = {}
            for s, key in split:
                pf = ORIG / "results" / "V0" / f"pred_{k}_{s}.npz"
                if not pf.exists():
                    continue
                it = v3.manifest(s); pr = v3.load_preds(pf); r = rhino_eval(it, pr, v["thresholds"]["val_best_f1"][key], m0["unknown_thresholds"][k])
                sa = v["sets"][s]["species_aware"] if s in v["sets"] else v3.coco_metrics(it, pr, True)
                r["AP50"] = (sa.get("per_class_AP50") or {}).get("Rhinoceros"); r["AP50:95"] = (sa.get("per_class_AP50:95") or {}).get("Rhinoceros"); out[name][s] = r
    return out


def collect():
    rows = {}
    for n in ORDER:
        if not (RES / n / "test_metrics.json").exists():
            continue
        d = jload(CK / n / "DONE.json"); t = jload(RES / n / "test_metrics.json"); r = {"done": d, "test": t, "species": {}}
        for s, key in (("wb_test", "wb"), ("ap_test", "ap")):
            r["species"][s] = species_eval(v3.manifest(s), v3.load_preds(RES / n / f"pred_{s}.npz"), d["thresholds"][key], d["unknown_threshold"])
        ep = list(csv.DictReader(open(RUNS / n / "epochs.csv"))); r["epochs"] = ep
        r["train"] = {"s_per_step": float(np.mean([8 / float(e["img_per_s"]) for e in ep])), "img_per_s": float(np.mean([float(e["img_per_s"]) for e in ep])),
                      "peak_alloc_MB": max(float(e["gpu_peak_alloc_MB"]) for e in ep), "peak_reserved_MB": max(float(e["gpu_peak_reserved_MB"]) for e in ep),
                      "total_h": d["train_wall_time_s"] / 3600, "skipped": d["skipped_steps_total"], "best_epoch": d["best_epoch"], "best_val": d["best_val_wb_AP50:95"],
                      "weights_MB": (CK / n / "best.pth").stat().st_size / 2 ** 20}
        rows[n] = r
    return rows


def depth_attn_state(name="C_CvT_DepthAttn"):
    f = CK / name / "best.pth"
    if not f.exists():
        return None
    sd = torch.load(f, map_location="cpu", weights_only=False)["model"]; out = []
    delta = torch.linspace(-1, 1, 201)
    for s in range(3):
        for j in range(CVT["depth"][s]):
            p = f"depth_attn.{s}.{j}."; db = DepthBias(CVT["heads"][s], 0)
            db.load_state_dict({k[len(p):]: v for k, v in sd.items() if k.startswith(p)})
            with torch.no_grad():
                fv = db.f(delta) - db.f(torch.zeros(1))[:, :1]; eff = float(db.lam) * fv
                inner = (delta.abs() <= 0.5)
            out.append({"stage": s, "layer": j, "lambda": float(db.lam), "omega": db.log_omega.exp().tolist(),
                        "bias_range_|d|<=0.5_per_head": (eff[:, inner].amax(1) - eff[:, inner].amin(1)).tolist(), "curve": eff.tolist()})
    return {"delta": delta.tolist(), "layers": out}


def dlt(v, b):
    if v is None or b is None:
        return "-"
    return f"{v - b:+.4f} ({(v - b) / b * 100:+.1f}%)" if b else f"{v - b:+.4f}"


def analyse():
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows = collect(); FIG.mkdir(parents=True, exist_ok=True); REP.mkdir(parents=True, exist_ok=True)
    col = dict(zip(ORDER, ["#555555", "#0072B2", "#E69F00", "#009E73"]))
    bench = jload(RES / "bench.json") if (RES / "bench.json").exists() else {"variants": {}}
    abl = jload(RES / "depth_ablation.json") if (RES / "depth_ablation.json").exists() else {}
    iso = jload(RES / "isolation" / "isolation_audit.json") if (RES / "isolation" / "isolation_audit.json").exists() else None
    smk = jload(RES / "smoke" / "smoke_report.json") if (RES / "smoke" / "smoke_report.json").exists() else None
    est = jload(RES / "estimate.json") if (RES / "estimate.json").exists() else None
    DA = depth_attn_state(); jdump(DA, RES / "depth_attention_learned.json") if DA else None
    if rows:                                                        # curves
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.4))
        for n, r in rows.items():
            st = list(csv.DictReader(open(RUNS / n / "steps.csv"))); y = np.array([float(x["loss"]) for x in st if x["loss"] not in ("", "nan")])
            if len(y) > 50:
                ax[0].plot(np.arange(len(y) - 49) + 50, np.convolve(y, np.ones(50) / 50, "valid"), color=col[n], lw=1.1, label=n)
            e = r["epochs"]; ax[1].plot([int(x["epoch"]) + 1 for x in e], [float(x["val_wb_AP50:95"]) for x in e], "o-", color=col[n], label=n)
            ax[2].plot([int(x["epoch"]) + 1 for x in e], [float(x["val_ap_AP50:95"]) for x in e], "o-", color=col[n], label=n)
        for a, t in zip(ax, ("training loss (50-step moving average)", "DA-val AP50:95 (selection metric)", "AP-10K val AP50:95")):
            a.set_title(t, fontsize=10); a.grid(alpha=0.25); a.legend(frameon=False, fontsize=8)
        ax[0].set_xlabel("step"); ax[1].set_xlabel("epoch"); ax[2].set_xlabel("epoch"); fig.tight_layout(); fig.savefig(FIG / "fig1_training_curves.png", dpi=130); plt.close(fig)
        for n, r in rows.items():                                   # confusion matrices (DA-test)
            sp = r["species"]["wb_test"]; tc = sp["classes"]; conf = {tuple(k.split("|")): v for k, v in sp["confusion"].items()}
            pc = tc + sorted({q for (_, q) in conf if q not in tc and q not in ("Unknown", "Missed")}, key=lambda c: v3.FINE.index(c)) + ["Unknown", "Missed"]
            rr = tc + ["Background"]; M = np.array([[conf.get((t, q), 0) for q in pc] for t in rr], float)
            Mn = M / np.maximum(M.sum(1, keepdims=True), 1)
            fig, ax = plt.subplots(figsize=(1.0 * len(pc) + 2, 0.7 * len(rr) + 1.8)); ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(rr)):
                for j in range(len(pc)):
                    if M[i, j]:
                        ax.text(j, i, f"{int(M[i, j])}\n{Mn[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if Mn[i, j] > 0.6 else "black")
            ax.set_xticks(range(len(pc)), pc, rotation=35, ha="right", fontsize=8); ax.set_yticks(range(len(rr)), rr, fontsize=8)
            ax.set_xlabel("prediction (operating threshold; Unknown = Background or below tau)"); ax.set_ylabel("ground truth (Background = false positive)")
            ax.set_title(f"{n} - DA-test confusion (counts, row-normalised colour)", fontsize=10); fig.tight_layout(); fig.savefig(FIG / f"fig2_confusion_{n}.png", dpi=130); plt.close(fig)
        cls = [c for c in v3.FINE if any(c in r["species"]["wb_test"]["per_class"] for r in rows.values())]
        fig, ax = plt.subplots(1, 2, figsize=(15, 4.2)); wd = 0.8 / max(1, len(rows))
        for i, (n, r) in enumerate(rows.items()):
            for a, s in zip(ax, ("wb_test", "ap_test")):
                pcs = r["species"][s]["per_class"]; xs = [c for c in v3.FINE if c in pcs]
                a.bar(np.arange(len(xs)) + i * wd, [pcs[c]["f1"] for c in xs], wd, color=col[n], label=n); a.set_xticks(np.arange(len(xs)) + 0.4 - wd / 2, xs, rotation=30, ha="right", fontsize=8)
        for a, t in zip(ax, ("DA-test per-class F1 (operating point)", "AP-10K test per-class F1 (operating point)")):
            a.set_title(t, fontsize=10); a.grid(alpha=0.25, axis="y"); a.legend(frameon=False, fontsize=8); a.set_ylim(0, 1)
        fig.tight_layout(); fig.savefig(FIG / "fig3_per_class_f1.png", dpi=130); plt.close(fig)
    if DA:
        fig, ax = plt.subplots(1, 3, figsize=(16, 4)); dl = np.array(DA["delta"])
        for L in DA["layers"]:
            for h, cv in enumerate(L["curve"]):
                ax[L["stage"]].plot(dl, cv, lw=0.9, alpha=0.75, color=plt.cm.viridis(L["layer"] / max(1, CVT["depth"][L["stage"]] - 1)))
        for s in range(3):
            ax[s].set_title(f"stage {s + 1}: lambda * (f(dD) - f(0)) per head (colour = layer)", fontsize=9); ax[s].set_xlabel("D_i - D_j (normalised relative depth)"); ax[s].grid(alpha=0.25)
        ax[0].set_ylabel("added attention logit"); fig.tight_layout(); fig.savefig(FIG / "fig4_learned_depth_bias.png", dpi=130); plt.close(fig)
    base = rows.get("Baseline")
    L = ["# RhinoViT V3-CvT-D - controlled comparison report", "", f"Generated {now()} by `RhinoViT V3-CvT-D.py --mode analyse` from the files in `experiments/v3_cvt_depth_comparison/` (all numbers measured).", ""]
    RH = rhino_table() if rows else {}
    if RH:
        jdump(RH, RES / "rhino_results.json")
        L += ["## 0. Rhinoceros - primary target", "", "Found = detection above the validation-chosen threshold matches the rhino (IoU >= 0.5) and is labelled Rhinoceros (not Unknown). "
              "Precision = share of 'Rhinoceros' outputs that are real rhinos. Rows marked ref are the original RhinoViT system (OWLv2 + Depth Anything V2 + RhinoViT E crop classifier) "
              "evaluated last night on the same manifests (rhinovit_v3/results/V0, read only).", ""]
        for s, title in (("wb_test", "DA-test (drone; flight days never used for training or selection)"), ("wb_val", "DA-val (drone; selection set)"), ("ap_test", "AP-10K test (close range)")):
            L += [f"**{title}**", "", "| system | rhino GT | box found | recall | precision | F1 | miss rate | false 'rhino' outputs | AP50 | AP50:95 |", "|---|" + "---|" * 9]
            for n, r in RH.items():
                x = r.get(s)
                if x:
                    L.append(f"| {n} | {x['n']} | {x['located']:.3f} | **{x['recall']:.3f}** | **{x['precision']:.3f}** | **{x['f1']:.3f}** | {x['fnr']:.3f} | {x['false_rhino_outputs']} | {_f(x['AP50'], 3)} | {_f(x['AP50:95'], 3)} |")
            L += [""]
        if "Baseline" in RH:
            L += ["Change versus Baseline (original V3) on DA-test", "", "| group | recall | precision | F1 | AP50 |", "|---|---|---|---|---|"]
            b = RH["Baseline"]["wb_test"]
            for n in [n for n in ORDER if n in RH and n != "Baseline"]:
                x = RH[n]["wb_test"]; L.append(f"| {n} | {dlt(x['recall'], b['recall'])} | {dlt(x['precision'], b['precision'])} | {dlt(x['f1'], b['f1'])} | {dlt(x['AP50'], b['AP50'])} |")
            L += [""]
        L += ["Where the DA-test rhinos went, and what the false 'rhino' outputs were", "", "| system | labelled rhino | Unknown | other species | missed | false 'rhino' from |", "|---|---|---|---|---|---|"]
        for n, r in RH.items():
            x = r["wb_test"]; fa = x["fate"]; N = max(1, x["n"])
            L.append(f"| {n} | {fa.get('Rhinoceros', 0) / N:.3f} | {fa.get('Unknown', 0) / N:.3f} | {fa.get('other species', 0) / N:.3f} | {fa.get('Missed', 0) / N:.3f} | `{json.dumps(x['false_rhino_from'])}` |")
        sizes = next(iter(RH.values()))["wb_test"]["by_size"]; vids = next(iter(RH.values()))["wb_test"]["by_video"]
        L += ["", "DA-test rhino recall by size (sqrt(area), original 1080p frame)", "", "| system | " + " | ".join(f"{k} (n={v['n']})" for k, v in sizes.items()) + " |", "|---|" + "---|" * len(sizes)]
        L += [f"| {n} | " + " | ".join(f"{r['wb_test']['by_size'].get(k, {}).get('recall', 0):.3f}" for k in sizes) + " |" for n, r in RH.items()]
        L += ["", "DA-test rhino recall by flight", "", "| system | " + " | ".join(f"{k[-14:]} (n={v['n']})" for k, v in vids.items()) + " |", "|---|" + "---|" * len(vids)]
        L += [f"| {n} | " + " | ".join(f"{r['wb_test']['by_video'].get(k, {}).get('recall', 0):.3f}" for k in vids) + " |" for n, r in RH.items()]
        L += ["", "Training loss (mean over each epoch, augmented training images; total = dense_obj + 2 dense_giou + 2 obj + 5 bbox_l1 + 2 giou + cls, decoder terms summed over 3 layers; "
              "cls uses label smoothing 0.1, whose minimum for 11 classes is about 0.51) and validation", "",
              "| group | loss ep1 | ep3 | ep6 | ep9 | ep12 | final dense_obj / dense_giou / obj / bbox_l1 / giou / cls | best DA-val AP50:95 (epoch) |", "|---|---|---|---|---|---|---|---|"]
        for n, r in rows.items():
            e = r["epochs"]; tot = [float(x["train_total"]) for x in e]; lf = e[-1]
            pick = lambda i: f"{tot[i]:.3f}" if i < len(tot) else "-"
            L.append(f"| {n} | {pick(0)} | {pick(2)} | {pick(5)} | {pick(8)} | {pick(11)} | " + " / ".join(f"{float(lf['train_' + c]):.3f}" for c in ("dense_obj", "dense_giou", "obj", "bbox_l1", "giou", "cls"))
                     + f" | {r['train']['best_val']:.4f} ({r['train']['best_epoch'] + 1}) |")
        L += ["", "Model selection and thresholds follow the original V3 rule (all species, validation only); the rhino numbers above are read off those choices.", ""]
    L += ["## 1. Groups and architecture", "", "| group | role | encoder | position encoding | depth path | params (total) | encoder params | GFLOPs / frame (960x544) |", "|---|---|---|---|---|---|---|---|"]
    for n in ORDER:
        b = bench["variants"].get(n, {}); fbp = (smk or {}).get("checks", {}).get("forward_backward", {})
        p = b.get("params") or (rows[n]["done"]["model_info"]["params"] if n in rows else fbp.get(n, {}).get("params", {}))
        L.append(f"| {n} | {ROLE[n]} | {'ViT-S/16' if EXP[n]['backbone'] == 'vit' else 'CvT-13'} | {'2D learned (interpolated)' if EXP[n]['backbone'] == 'vit' else 'none (conv token embedding / conv projection)'} | "
                 f"{EXP[n]['depth_mode']} | {_f((p.get('total') or 0) / 1e6, 2)} M | {_f((p.get('backbone') or 0) / 1e6, 2)} M | {_f(b.get('gflops_per_frame'), 0)} |")
    L += ["", "Identical in all groups: V3 feature pyramid (strides 8/16/32 from the stride-16 encoder map), dense head, 3-layer region-aware decoder with Hungarian matching, "
          "RhinoViT-compatible species head, losses and weights, data, 960x544 letterbox, augmentation, batch 8, 12 x 750 steps, AdamW (encoder 5e-5, rest 2e-4, wd 0.05), "
          "500-step warm-up + cosine, clip 1.0, seed 123, FP16 AMP (GradScaler), selection on DA-val AP50:95, thresholds on validation.",
          "Differences that cannot be held equal: encoder initialisation (Baseline DINO ViT-S/16 self-supervised ImageNet-1k, as in V3; CvT groups supervised ImageNet-1k CvT-13); "
          "CvT attention scale dim^-0.5 (original CvT); CvT-13 stochastic depth disabled (V3 uses none); depth parameters (B, C) are new modules and use the head learning rate as V3's depth encoder did.", ""]
    if iso:
        L += ["## 2. Data source and isolation", "", f"Audit {'PASS' if iso['pass'] else 'FAIL'} - see `reports/DATA_ISOLATION_AUDIT.md`: manifests byte-identical to V3, {iso['files']['n_files']} image files hashed, "
              f"no split overlap, no data outside WildBox DA split / AP-10K split 1, RTX 4060 blind test set never accessed.", ""]
    if smk:
        dat = smk["checks"]["depth_attention"]
        L += ["## 3. Checks before training", "", "| check | result | pass |", "|---|---|---|",
              f"| CvT implementation vs transformers CvtModel (FP32) | rel. error tokens {dat['hf_equivalence']['rel_err_tokens']:.2e}, CLS {dat['hf_equivalence']['rel_err_cls']:.2e} | {dat['hf_equivalence']['pass']} |",
              f"| lambda = 0 vs plain attention (FP32) | rel. error {dat['lambda0_equivalence']['rel_err']:.2e} | {dat['lambda0_equivalence']['pass']} |",
              f"| constant depth vs plain (lambda = 1) | rel. error {dat['constant_depth_equivalence']['rel_err']:.2e} | {dat['constant_depth_equivalence']['pass']} |",
              f"| all depth invalid vs plain (lambda = 1) | rel. error {dat['invalid_depth_equivalence']['rel_err']:.2e} | {dat['invalid_depth_equivalence']['pass']} |",
              f"| bias changes the output when depth varies | rel. change {dat['bias_active']['rel_change_vs_plain']:.3f} | {dat['bias_active']['pass']} |",
              f"| gradients of lambda / a / b / omega | `{json.dumps({k: {kk: (round(vv['norm'], 6), vv['n_nonzero_layers']) for kk, vv in v.items()} for k, v in dat['gradients'].items() if k != 'pass'})}` | {dat['gradients']['pass']} |",
              f"| query / key depth alignment (ramp test vs loop) | max error {max(dat['alignment']['max_abs_err_vs_loop']):.1e}; grids `{json.dumps(dat['alignment']['grids'])}` | {dat['alignment']['pass']} |",
              f"| FP16 / BF16 vs FP32 (lambda = 1) | rel. error {dat['precision']['fp16']['rel_err_vs_fp32']:.2e} / {dat['precision']['bf16']['rel_err_vs_fp32']:.2e}, finite | {dat['precision']['pass']} |",
              f"| SDPA backends at stage-1 size (32,640 x 8,160) | `{json.dumps({k: v for k, v in dat['backends'].items() if k != 'pass_'})}` | {dat['backends']['pass_']} |",
              f"| extra memory of the depth bias at stage 1 | {dat['memory_stage1_MB']['extra_MB']:.1f} MB (a materialised bias would need {dat['memory_stage1_MB']['materialised_bias_would_need_MB']:.0f} MB) | {dat['memory_stage1_MB']['pass_']} |"]
        L += [f"| forward/backward + over-fit {n} | train AP50 {o['train_AP50']:.3f}, grads finite {smk['checks']['forward_backward'][n]['grads_finite']} | {o['pass']} |" for n, o in smk["checks"]["overfit"].items()]
        L += [""]
    if est:
        L += [f"Pre-training estimate (phase 4): total {est['total_h']:.1f} h, storage {est['total_storage_GB']:.1f} GB; per group train h `{json.dumps({k: round(v['train_h'], 2) for k, v in est['groups'].items()})}`.", ""]
    if rows:
        L += ["## 4. Training", "", "| group | best epoch | DA-val AP50:95 | total train h | s / step | img / s | peak alloc MB | peak reserved MB | skipped FP16 steps | weights MB |", "|---|---|---|---|---|---|---|---|---|---|"]
        for n, r in rows.items():
            t = r["train"]; L.append(f"| {n} | {t['best_epoch'] + 1} | {t['best_val']:.4f} | {t['total_h']:.2f} | {t['s_per_step']:.3f} | {t['img_per_s']:.1f} | {t['peak_alloc_MB']:.0f} | {t['peak_reserved_MB']:.0f} | {t['skipped']} | {t['weights_MB']:.0f} |")
        for s, title in (("wb_test", "DA-test (drone, flight days never used for training or selection)"), ("ap_test", "AP-10K split-1 test")):
            L += ["", f"## 5. Recognition - {title}", "", "Detection (class-agnostic COCO) and operating point (threshold chosen on validation)", "",
                  "| group | AP50:95 | AP50 | AP75 | AR@100 | Precision | Recall | F1 | FNR | FP / image | species mAP50 | species mAP50:95 | species accuracy (located) | macro F1 |", "|---|" + "---|" * 14]
            for n, r in rows.items():
                c = r["test"]["sets"][s]["class_agnostic"]; o = r["test"]["sets"][s]["operating_point"]; sa = r["test"]["sets"][s]["species_aware"]; sp = r["species"][s]
                L.append(f"| {n} | {c['AP50:95']:.4f} | {c['AP50']:.4f} | {c['AP75']:.4f} | {c['AR@100']:.4f} | {o['precision']:.4f} | {o['recall']:.4f} | {o['f1']:.4f} | {1 - o['recall']:.4f} | "
                         f"{sp['fp_per_image']:.3f} | {sa.get('mAP50_species', 0):.4f} | {sa.get('mAP50:95_species', 0):.4f} | {sp['accuracy_on_located']:.4f} | {sp['macro_f1']:.4f} |")
            L += ["", "Rhinoceros (species-aware: located with IoU >= 0.5 and labelled Rhinoceros, not Unknown)", "", "| group | Precision | Recall | F1 | FNR | TP | FP | FN | AP50 | AP50:95 |", "|---|" + "---|" * 9]
            for n, r in rows.items():
                rh = r["species"][s]["per_class"].get("Rhinoceros", {}); sa = r["test"]["sets"][s]["species_aware"]
                L.append(f"| {n} | {_f(rh.get('precision'))} | {_f(rh.get('recall'))} | {_f(rh.get('f1'))} | {_f(rh.get('fnr'))} | {rh.get('tp', '-')} | {rh.get('fp', '-')} | {rh.get('fn', '-')} | "
                         f"{_f((sa.get('per_class_AP50') or {}).get('Rhinoceros'))} | {_f((sa.get('per_class_AP50:95') or {}).get('Rhinoceros'))} |")
            if base:
                L += ["", "Change versus Baseline (absolute, relative)", "", "| group | AP50:95 | AP50 | Recall | Precision | F1 | Rhino recall | Rhino precision | Rhino F1 |", "|---|" + "---|" * 8]
                bo = base["test"]["sets"][s]; brh = base["species"][s]["per_class"].get("Rhinoceros", {})
                for n, r in rows.items():
                    if n == "Baseline":
                        continue
                    o = r["test"]["sets"][s]; rh = r["species"][s]["per_class"].get("Rhinoceros", {})
                    L.append(f"| {n} | {dlt(o['class_agnostic']['AP50:95'], bo['class_agnostic']['AP50:95'])} | {dlt(o['class_agnostic']['AP50'], bo['class_agnostic']['AP50'])} | "
                             f"{dlt(o['operating_point']['recall'], bo['operating_point']['recall'])} | {dlt(o['operating_point']['precision'], bo['operating_point']['precision'])} | "
                             f"{dlt(o['operating_point']['f1'], bo['operating_point']['f1'])} | {dlt(rh.get('recall'), brh.get('recall'))} | {dlt(rh.get('precision'), brh.get('precision'))} | {dlt(rh.get('f1'), brh.get('f1'))} |")
            L += ["", "Per-class Precision / Recall / F1", "", "| class | " + " | ".join(rows) + " |", "|---|" + "---|" * len(rows)]
            for c in v3.FINE:
                if any(c in r["species"][s]["per_class"] for r in rows.values()):
                    L.append(f"| {c} | " + " | ".join(("{precision:.3f} / {recall:.3f} / {f1:.3f}".format(**r["species"][s]["per_class"][c]) if c in r["species"][s]["per_class"] else "-") for r in rows.values()) + " |")
            L += ["", "Recall by object size (sqrt(area) px, original frame)", "", "| group | " + " | ".join(next(iter(rows.values()))["test"]["sets"][s]["operating_point"]["recall_by_sqrt_area_px"]) + " |",
                  "|---|" + "---|" * len(next(iter(rows.values()))["test"]["sets"][s]["operating_point"]["recall_by_sqrt_area_px"])]
            for n, r in rows.items():
                L.append(f"| {n} | " + " | ".join(f"{v['recall']:.3f} (n={v['n']})" for v in r["test"]["sets"][s]["operating_point"]["recall_by_sqrt_area_px"].values()) + " |")
    if bench["variants"]:
        L += ["", "## 6. Inference efficiency (RTX 5080 Laptop)", "", bench.get("protocol", ""), "",
              "| group | model median / p95 / p99 ms | end-to-end median / p95 / p99 ms | FPS (e2e) | stages median ms | peak alloc MB | peak reserved MB | GFLOPs |", "|---|---|---|---|---|---|---|---|"]
        for n in ORDER + ["V0"]:
            b = bench["variants"].get(n)
            if not b:
                continue
            ml = b.get("model_latency_ms") or {}; e = b["end_to_end_ms"]
            L.append(f"| {n} | {_f(ml.get('median'), 2)} / {_f(ml.get('p95'), 2)} / {_f(ml.get('p99'), 2)} | {e['median']:.1f} / {e['p95']:.1f} / {e['p99']:.1f} | {b['end_to_end_fps_median']:.2f} | "
                     f"{json.dumps({k: round(x, 1) for k, x in b['stage_median_ms'].items()})} | {b['gpu_peak_alloc_MB']:.0f} | {b['gpu_peak_reserved_MB']:.0f} | {_f(b.get('gflops_per_frame'), 0)} |")
        L += ["", "End-to-end for B and C includes Depth Anything V2 (stage 'depth') and, for C, the depth-bias features inside every attention call."]
    if abl:
        L += ["", "## 7. Depth ablation at inference (trained B and C; thresholds unchanged)", "",
              "zero = depth path switched off (C: lambda x 0; B: no depth encoding); const = depth replaced by a constant; shuffle = depth map of another frame in the batch", "",
              "| model / ablation | DA-val AP50:95 | DA-test AP50:95 | DA-test AP50 | DA-test recall | DA-test precision | DA-test rhino recall | DA-test rhino F1 |", "|---|---|---|---|---|---|---|---|"]
        for k, v in abl.items():
            rh = v["wb_test"].get("rhino") or {}
            L.append(f"| {k} | {v['wb_val']['AP50:95']:.4f} | {v['wb_test']['AP50:95']:.4f} | {v['wb_test']['AP50']:.4f} | {v['wb_test']['recall']:.4f} | {v['wb_test']['precision']:.4f} | {_f(rh.get('recall'))} | {_f(rh.get('f1'))} |")
    if DA:
        L += ["", "Learned depth-aware attention (C): lambda per layer and per-head range of the added logit for |D_i - D_j| <= 0.5", "", "| stage | layer | lambda | max / mean range over heads |", "|---|---|---|---|"]
        for x in DA["layers"]:
            r_ = x["bias_range_|d|<=0.5_per_head"]; L.append(f"| {x['stage'] + 1} | {x['layer'] + 1} | {x['lambda']:+.4f} | {max(r_):.3f} / {np.mean(r_):.3f} |")
    L += ["", "## 8. Figures", ""] + [f"![{p.name}](../figures/{p.name})" for p in sorted(FIG.glob("fig*.png"))]
    L += ["", "## 9. Reproduce", "", "```bash", "# inside the project's Docker Compose service `vit`, working directory = project root",
          'python "RhinoViT V3-CvT-D.py" --mode all          # verify -> smoke -> estimate -> depth cache -> train -> eval -> ablate -> bench -> analyse',
          'python "RhinoViT V3-CvT-D.py" --mode train --exp C_CvT_DepthAttn', 'python "RhinoViT V3-CvT-D.py" --mode eval --exp C_CvT_DepthAttn', 'python "RhinoViT V3-CvT-D.py" --mode analyse', "```", ""]
    out = REP / "V3_CVT_D_COMPARISON_REPORT.md"; keep = ""
    if out.exists():
        old = out.read_text(encoding="utf-8"); a0, a1 = old.find("<!-- ANALYSIS START -->"), old.find("<!-- ANALYSIS END -->")
        if a0 >= 0 and a1 > a0:
            keep = old[a0:a1 + len("<!-- ANALYSIS END -->")]
    if keep:
        L = L[:3] + [keep, ""] + L[3:]
    out.write_text("\n".join(L), encoding="utf-8"); log(f"[analyse] {rel(out)}")


# ------------------------------------------------------------------------------------------------------- orchestration
def run_all(through_training=True):
    v3.ensure_pycocotools(); jdump(v3.env_info(), RES / "env.json"); verify()
    rep = smoke()
    if not rep["pass"]:
        raise SystemExit(f"smoke test failed - see {rel(RES / 'smoke' / 'smoke_report.json')}")
    E = estimate(rep)
    if not through_training:
        analyse(); log("[prepare] phases 1-4 done; set DEFAULT_MODE = 'all' (or --mode all) to train"); return
    if not E["gpu_memory_ok"]:
        raise SystemExit("estimated peak GPU memory exceeds 15 GB")
    if any(EXP[n]["depth"] for n in ORDER):
        v3.depth_cache()
    for n in ORDER:
        v3.train_exp(n); v3.eval_exp(n)
    ablate(); v3.bench(force=not (RES / "bench.json").exists()); analyse(); log("[all] finished")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", default=DEFAULT_MODE, choices=["verify", "smoke", "prepare", "depth_cache", "train", "eval", "ablate", "bench", "analyse", "all"])
    ap.add_argument("--exp", choices=ORDER, default=None); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    sys.stdout = v3.Tee(LOG, sys.stdout)
    log(f"=== RhinoViT V3-CvT-D --mode {a.mode} | {v3.gpu_name()} | torch {torch.__version__} | original V3 code sha256 {V3_SHA[:12]}")
    if a.mode == "verify":
        return verify(force=True)
    if a.mode == "smoke":
        v3.ensure_pycocotools(); verify(); return smoke(force=True)
    if a.mode == "prepare":
        return run_all(through_training=False)
    if a.mode == "all":
        return run_all(True)
    if a.mode == "depth_cache":
        return v3.depth_cache()
    if a.mode == "train":
        return v3.train_exp(a.exp or "C_CvT_DepthAttn", force=a.force)
    if a.mode == "eval":
        return v3.eval_exp(a.exp or "C_CvT_DepthAttn", force=True)
    if a.mode == "ablate":
        return ablate(force=a.force)
    if a.mode == "bench":
        return v3.bench(force=True)
    if a.mode == "analyse":
        return analyse()


if __name__ == "__main__":
    main()
