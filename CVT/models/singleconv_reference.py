"""Single-convolution, RGB-conditioned global Image–Feature Transformer."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from src.models.keypoint_head import HeatmapHead
from .v3_reference import rhinovit_v3 as v3


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
# The upstream source is an unchanged copy. Point its read paths at the real datasets.
v3.DATA = PROJECT / "datasets"
v3.AP = v3.DATA / "ap10k" / "ap-10k"
v3.MAN = PROJECT / "rhinovit_v3" / "data" / "manifests"
FEATURES = ("Head structure", "Feeding", "Body posture", "Environment", "Appearance")


def position_2d(height, width, dim, device):
    frequency = 10000.0 ** (-torch.arange(dim // 4, device=device, dtype=torch.float32) / (dim // 4))
    y = torch.arange(height, device=device, dtype=torch.float32)[:, None] * frequency
    x = torch.arange(width, device=device, dtype=torch.float32)[:, None] * frequency
    y = torch.cat((y.sin(), y.cos()), dim=-1)[:, None, :].expand(-1, width, -1)
    x = torch.cat((x.sin(), x.cos()), dim=-1)[None, :, :].expand(height, -1, -1)
    return torch.cat((y, x), dim=-1).reshape(1, height * width, dim)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, source, context, show_weights=False):
        q = self.split(self.q(source))
        k = self.split(self.k(context))
        v = self.split(self.v(context))
        if q.is_cuda:
            # A fused backend is required at full spatial length. Do not fall back to N² storage.
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                result = F.scaled_dot_product_attention(q, k, v)
        else:
            result = F.scaled_dot_product_attention(q, k, v)
        result = self.out(result.transpose(1, 2).flatten(2))
        if show_weights:
            if source.shape[:2] != (1, len(FEATURES)):
                raise ValueError("Only the five cross-attention queries of one image are visualised")
            weights = (q.detach().float() @ k.detach().float().transpose(-1, -2)) / q.shape[-1] ** 0.5
            return result, weights.softmax(-1).mean(1)
        return result


class JointBlock(nn.Module):
    def __init__(self, dim, heads, mlp_width):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, mlp_width), nn.GELU(), nn.Linear(mlp_width, dim))

    def forward(self, joint):
        normed = self.norm1(joint)
        joint = joint + self.attention(normed, normed)
        return joint + self.ffn(self.norm2(joint))


class ImageFeatureEncoder(nn.Module):
    def __init__(self, heads, layers, mlp_width, checkpointing):
        super().__init__()
        dim = 64
        self.checkpointing = checkpointing
        self.conv = nn.Conv2d(3, dim, 3, stride=2, padding=1)
        self.rgb = nn.Linear(3, dim)
        self.gate = nn.Linear(2 * dim, dim)
        self.queries = nn.Parameter(torch.empty(len(FEATURES), dim))
        nn.init.normal_(self.queries, std=0.02)
        self.cross = Attention(dim, heads)
        self.cross_norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList(JointBlock(dim, heads, mlp_width) for _ in range(layers))
        self.out_norm = nn.LayerNorm(dim)
        self.readout = nn.Linear(dim, 384)

    def forward(self, image, patch_residual=None, diagnostics=False):
        if patch_residual is not None:
            raise ValueError("The single-convolution encoder has RGB input only")
        height, width = image.shape[-2:]
        if height % 16 or width % 16:
            raise ValueError("The original stride-16 task grid requires dimensions divisible by 16")
        spatial = self.conv(image)
        h, w = spatial.shape[-2:]
        conv = spatial.flatten(2).transpose(1, 2)
        # With padding=1 and stride=2 the kernel centres are pixels (2i, 2j).
        samples = image[:, :, ::2, ::2].flatten(2).transpose(1, 2)
        rgb = self.rgb(samples)
        gate = self.gate(torch.cat((conv, rgb), dim=-1)).sigmoid()
        fused = gate * conv + (1.0 - gate) * rgb
        image_tokens = fused + position_2d(h, w, 64, image.device).to(fused.dtype)
        seeds = self.queries.to(image_tokens.dtype)[None].expand(image.shape[0], -1, -1)
        cross = self.cross(seeds, image_tokens, show_weights=diagnostics)
        if diagnostics:
            cross, weights = cross
        conditioned = self.cross_norm(seeds + cross)
        joint = torch.cat((image_tokens, conditioned), dim=1)
        for layer in self.blocks:
            if self.training and self.checkpointing and torch.is_grad_enabled():
                joint = checkpoint(layer, joint, use_reentrant=False, preserve_rng_state=False)
            else:
                joint = layer(joint)
        joint = self.out_norm(joint)
        image_out, feature_out = joint.split((h * w, len(FEATURES)), dim=1)
        fmap = image_out.transpose(1, 2).reshape(image.shape[0], 64, h, w)
        # Adapt the *output* grid to the existing stride-16 heads. No pre-attention pooling.
        task_grid = F.avg_pool2d(fmap, kernel_size=8, stride=8).flatten(2).transpose(1, 2)
        task_tokens = self.readout(task_grid)
        if not diagnostics:
            return task_tokens, None
        return task_tokens, {
            "conv": spatial,
            "gate": gate.unflatten(1, (h, w)),
            "cross_attention": weights.unflatten(-1, (h, w)),
            "conditioned": conditioned,
            "feature_out": feature_out,
            "shape_image": tuple(image_tokens.shape),
            "shape_joint": tuple(joint.shape),
            "shape_fmap": tuple(fmap.shape),
            "shape_task": tuple(task_tokens.shape),
            "dtypes": {"input": str(image.dtype), "conv": str(conv.dtype), "rgb": str(rgb.dtype),
                       "gate": str(gate.dtype), "joint": str(joint.dtype), "task_tokens": str(task_tokens.dtype)},
        }


class RhinoImageFeature(v3.V3Detector):
    def __init__(self, cfg):
        nn.Module.__init__(self)
        self.cfg = cfg["detection"]
        self.backbone = ImageFeatureEncoder(**cfg["encoder"])
        self.depth_encoder = None
        dim = self.cfg["dim"]
        self.neck = v3.FeaturePyramid(384, dim, self.cfg["multiscale"])
        self.strides = self.neck.strides
        self.i16 = self.strides.index(16)
        self.dense = v3.DenseHead(dim, len(self.strides))
        self.decoder = v3.RegionDecoder(dim, self.cfg["dec_layers"], self.cfg["heads"], len(self.strides))
        self.region_proj = nn.Linear(dim, 384)
        self.species = v3.RegionSpeciesHead()
        self.pose_head = HeatmapHead()

    def pose(self, image):
        tokens, _ = self.backbone(image)
        height, width = image.shape[-2:]
        fmap = tokens.transpose(1, 2).reshape(image.shape[0], 384, height // 16, width // 16)
        return self.pose_head(fmap)
