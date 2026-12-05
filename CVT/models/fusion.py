"""Structured semantic predictions and dynamic spatial fusion for the single-conv model."""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .singleconv_reference import ImageFeatureEncoder, RhinoImageFeature, position_2d


FEATURE_DIMS = {"head_xy": 6, "head_drop": 1, "body_xy": 28, "context_rgb": 3, "appearance_rgb": 3}


def scope(timer, name):
    return timer(name) if timer else nullcontext()


class ExplicitFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.ModuleDict({key: nn.Linear(width, 64) for key, width in FEATURE_DIMS.items()})
        self.image_gate = nn.Linear(64, 64)
        self.feature_norm = nn.LayerNorm(64)
        self.strength = nn.Parameter(torch.tensor(0.05))

    def forward(self, image, features):
        sem = torch.stack([self.embeddings[key](features[key]) for key in FEATURE_DIMS], dim=1)
        dynamic = (self.image_gate(image) @ self.feature_norm(sem).transpose(1, 2)) * (64 ** -0.5)
        weights = dynamic.softmax(dim=-1)
        return image + self.strength.to(image.dtype) * (weights @ sem), sem


class SemanticEncoder(ImageFeatureEncoder):
    def __init__(self, encoder, variant):
        super().__init__(**encoder)
        self.variant = variant
        self.extractors = nn.ModuleDict({key: nn.Sequential(nn.LayerNorm(64), nn.Linear(64, width))
                                         for key, width in FEATURE_DIMS.items()}) if variant["features"] else None
        if self.extractors is None:
            del self.queries, self.cross, self.cross_norm
        self.explicit_fusion = ExplicitFusion() if variant["fusion"] else None

    def forward(self, image, timer=None):
        height, width = image.shape[-2:]
        if min(height, width) < 32 or height % 2 or width % 2:
            raise ValueError("Expected an even canvas of at least 32 pixels in both dimensions")
        with scope(timer, "CNN"):
            spatial = self.conv(image)
            h, w = spatial.shape[-2:]
            cnn = spatial.flatten(2).transpose(1, 2)
        with scope(timer, "RGB Projection"):
            rgb = self.rgb(image[:, :, ::2, ::2].flatten(2).transpose(1, 2))
        with scope(timer, "RGB–CNN Gate"):
            gate = self.gate(torch.cat((cnn, rgb), dim=-1)).sigmoid()
            x = gate * cnn + (1 - gate) * rgb
            x = x + position_2d(h, w, 64, image.device).to(x.dtype)
        logits = {}
        if self.extractors is not None:
            with scope(timer, "Five Semantic Feature Extractors"):
                context = F.avg_pool2d(x.transpose(1, 2).reshape(image.shape[0], 64, h, w), 4, 4)
                context = context.flatten(2).transpose(1, 2)
                seeds = self.queries.to(x.dtype)[None].expand(image.shape[0], -1, -1)
                features = self.cross_norm(seeds + self.cross(seeds, context))
                logits = {name: head(features[:, i]) for i, (name, head) in enumerate(self.extractors.items())}
            if self.explicit_fusion is not None:
                with scope(timer, "Dynamic Semantic Fusion"):
                    x, content = self.explicit_fusion(x, {name: score.sigmoid() for name, score in logits.items()})
            if self.variant["joint"]:
                x = torch.cat((x, features + content), dim=1)
        with scope(timer, "Transformer Encoder"):
            for layer in self.blocks:
                if self.training and self.checkpointing and torch.is_grad_enabled():
                    x = checkpoint(layer, x, use_reentrant=False, preserve_rng_state=False)
                else:
                    x = layer(x)
            x = self.out_norm(x[:, :h*w])
            spatial = x.transpose(1, 2).reshape(image.shape[0], 64, h, w)
            output = self.readout(F.avg_pool2d(spatial, 8, 8).flatten(2).transpose(1, 2))
        return output, logits


class SemanticRhinoViT(RhinoImageFeature):
    def __init__(self, base, variant):
        super().__init__(base)
        self.backbone = SemanticEncoder(base["encoder"], variant)

    def forward(self, img, timer=None):
        batch, _, height, width = img.shape
        grid = (height // 16, width // 16)
        tok, logits = self.backbone(img, timer)
        with scope(timer, "Detection Head"):
            feats = self.neck(tok.transpose(1, 2).reshape(batch, 384, *grid))
            out = {"tokens": tok, "grid": grid, "feats": feats, "canvas": (height, width),
                   "dense": self.dense(feats, self.strides), "semantic_logits": logits}
            out["points"], out["pstride"] = self._points(feats)
            boxes, region = self._proposals(out)
            out["prop_boxes"] = boxes
            out["dec"] = self.decoder(feats, self.strides, (height, width), boxes, region)
        return out

    def pose_with_features(self, img, timer=None):
        tok, logits = self.backbone(img, timer)
        h, w = img.shape[-2:]
        with scope(timer, "Pose Head"):
            heatmaps = self.pose_head(tok.transpose(1, 2).reshape(img.shape[0], 384, h // 16, w // 16))
        return heatmaps, logits

    def pose(self, img):
        return self.pose_with_features(img)[0]
