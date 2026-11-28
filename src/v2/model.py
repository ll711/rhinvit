"""RhinoViT V2: factorised spatio-temporal model on cached (frozen) V2 Spatial-Encoder tokens.

Per frame t the Spatial Encoder (RhinoViT V1 baseline, 2D pos-embed already inside the ViT)
provides S_vis = 22 visual slots: instance CLS, 4x4 instance region grid, context CLS,
2x2 context grid; plus a pose slot (V1 heatmap keypoints). Optional slots/terms:
  depth  : z(t,i) += alpha * E_depth(d(t,i)) on the 20 grid slots (HDPE-style, alpha init 0)
  kin    : one kinematic slot from box motion [+ camera ego-motion features]
Temporal encoder: standard Transformer encoder (2 layers, d=384, 6 heads) applied along TIME
for every slot independently (factorised: no joint space-time attention), with continuous
real-time sinusoidal PE E_time(t) and key-padding masks. Frames are then summarised by
attention pooling over slots (local/regional information is kept up to this point).
Z(t,i) = E_vis(t,i) [contains E_patch + E_2D] + alpha*E_depth(t,i) + E_slot(i) + E_time(t)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_INST, N_CTX = 16, 4
S_VIS = 1 + N_INST + 1 + N_CTX            # 22


class ContinuousTimePE(nn.Module):
    """Sinusoidal encoding of REAL time in seconds (handles irregular sampling / any fps)."""

    def __init__(self, dim=384, min_period=0.2, max_period=60.0):
        super().__init__()
        n = dim // 2
        periods = torch.exp(torch.linspace(math.log(min_period), math.log(max_period), n))
        self.register_buffer("omega", 2 * math.pi / periods)

    def forward(self, t):                    # [B, T] seconds
        a = t.unsqueeze(-1) * self.omega
        return torch.cat([a.sin(), a.cos()], -1)


class RhinoViTV2(nn.Module):
    def __init__(self, dim=384, layers=2, heads=6, ff=1536, dropout=0.1, use_temporal=True, use_depth=False,
                 kin="box", n_behaviour=0):
        """kin: None | 'box' | 'box+cam' (camera source chosen by the dataset: oracle/deploy)."""
        super().__init__()
        self.use_temporal, self.use_depth, self.kin = use_temporal, use_depth, kin
        self.vis_norm = nn.LayerNorm(384)
        self.vis_proj = nn.Linear(384, dim)
        self.pose = nn.Sequential(nn.Linear(17 * 3, dim), nn.GELU(), nn.Linear(dim, dim))
        n_slots = S_VIS + 1 + (1 if kin else 0)
        self.slot_emb = nn.Parameter(torch.randn(n_slots, dim) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(S_VIS + 1, dim))
        if use_depth:
            self.depth_mlp = nn.Sequential(nn.Linear(1, 64), nn.GELU(), nn.Linear(64, dim))
            self.alpha = nn.Parameter(torch.zeros(()))
        if kin:
            kdim = 3 + (5 if "cam" in kin else 0)
            self.kin_mlp = nn.Sequential(nn.Linear(kdim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.tpe = ContinuousTimePE(dim)
        if use_temporal:
            el = nn.TransformerEncoderLayer(dim, heads, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
            self.temporal = nn.TransformerEncoder(el, layers, enable_nested_tensor=False)
        self.pool_q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pool = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ssl_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 384))
        self.clip_mlp = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU())
        self.head_orient = nn.Linear(dim, 2)          # (cos 2phi, sin 2phi): axial view angle
        self.head_geo = nn.Linear(dim, 2)             # standardised log range_BL, elevation
        self.head_motion = nn.Linear(dim, 2)          # [moving logit, standardised log speed]
        self.head_behaviour = nn.Linear(dim, n_behaviour) if n_behaviour else None   # inactive: no reviewed labels

    def tokens(self, b, ssl_mask=None):
        """b['vis'] [B,T,22,384], b['kpt'] [B,T,17,3], optional b['depth'] [B,T,20], b['depth_valid'],
        b['kin'] [B,T,k]; ssl_mask [B,T] bool (True = hide this frame's visual+pose slots)."""
        B, T = b["vis"].shape[:2]
        v = self.vis_proj(self.vis_norm(b["vis"].float()))                     # [B,T,22,D]
        if self.use_depth:
            d = b["depth"].float().unsqueeze(-1)
            e = self.depth_mlp(2 * d - 1) * b["depth_valid"].float().unsqueeze(-1)
            v = torch.cat([v[:, :, :1], v[:, :, 1:1 + N_INST] + self.alpha * e[:, :, :N_INST],
                           v[:, :, 1 + N_INST:2 + N_INST], v[:, :, 2 + N_INST:] + self.alpha * e[:, :, N_INST:]], 2)
        p = self.pose(b["kpt"].float().flatten(2)).unsqueeze(2)
        z = torch.cat([v, p], 2)                                               # [B,T,23,D]
        if ssl_mask is not None:
            m = ssl_mask[:, :, None, None]
            z = torch.where(m, self.mask_token[None, None].expand(B, T, -1, -1), z)
        if self.kin:
            z = torch.cat([z, self.kin_mlp(b["kin"].float()).unsqueeze(2)], 2)
        return z + self.slot_emb

    def encode(self, b, ssl_mask=None):
        z = self.tokens(b, ssl_mask)                                           # [B,T,S,D]
        B, T, S, D = z.shape
        pad = ~b["frame_mask"]                                                 # True = padding
        if self.use_temporal:
            z = z + self.tpe(b["t"].float()).unsqueeze(2)
            zz = z.permute(0, 2, 1, 3).reshape(B * S, T, D)
            pm = pad.unsqueeze(1).expand(B, S, T).reshape(B * S, T)
            zz = self.temporal(zz, src_key_padding_mask=pm)
            z = zz.reshape(B, S, T, D).permute(0, 2, 1, 3)
        q = self.pool_q.expand(B * T, -1, -1)
        f, _ = self.pool(q, z.reshape(B * T, S, D), z.reshape(B * T, S, D))
        return z, self.norm(f.reshape(B, T, D))

    def forward(self, b, ssl_mask=None):
        z, f = self.encode(b, ssl_mask)
        fm = b["frame_mask"].float().unsqueeze(-1)
        ref = f[:, -1]                                                         # reference frame = LAST (causal-compatible)
        mean = (f * fm).sum(1) / fm.sum(1).clamp_min(1)
        c = self.clip_mlp(torch.cat([ref, mean], -1))
        o = self.head_orient(ref)
        out = {"orient": F.normalize(o, dim=-1), "geo": self.head_geo(ref), "motion": self.head_motion(c),
               "frame_feat": f, "clip_feat": c}
        if ssl_mask is not None:
            out["ssl_pred"] = self.ssl_head(z[:, :, :S_VIS])                   # predict visual slots
        if self.head_behaviour is not None:
            out["behaviour"] = self.head_behaviour(c)
        return out
