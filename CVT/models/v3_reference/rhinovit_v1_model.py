
"""
RhinoViT — Spatial Representation and Depth Encoding Ablation

Backbone: DINO-compatible ViT-S/16
Embedding dimension: 384
Transformer layers: 12
Attention heads: 6
Patch size: 16 x 16

Ablation:
    S0: RGB + 2D Position Encoding
    S1: RGB + 2D PE + Aligned Relative Depth
    S2: RGB + 2D PE + Constant Relative Depth
    S3: RGB + 2D PE + Shuffled Relative Depth

Pretrained weights must be loaded explicitly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


# ============================================================
# 1. Model Configuration
# ============================================================

@dataclass(frozen=True)
class ModelConfig:

    image_size: tuple[int, int] = (224, 224)
    patch_size: int = 16

    embed_dim: int = 384
    depth: int = 12
    num_heads: int = 6
    mlp_ratio: float = 4.0

    num_keypoints: int = 17
    head_channels: int = 128
    heatmap_size: tuple[int, int] = (56, 56)

    depth_mode: str = "none"
    depth_alpha_init: float = 0.1
    depth_clip: float = 3.0

    dropout: float = 0.0
    attention_dropout: float = 0.0
    drop_path: float = 0.0

    def __post_init__(self):

        for key in ("image_size", "heatmap_size"):
            value = tuple(getattr(self, key))

            if len(value) != 2 or any(
                not isinstance(v, int) or v <= 0
                for v in value
            ):
                raise ValueError(f"Invalid {key}")

            object.__setattr__(self, key, value)

        for key in (
            "patch_size",
            "embed_dim",
            "depth",
            "num_heads",
            "num_keypoints",
            "head_channels",
        ):
            if getattr(self, key) <= 0:
                raise ValueError(f"Invalid {key}")

        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by heads"
            )

        if any(
            v % self.patch_size != 0
            for v in self.image_size
        ):
            raise ValueError(
                "Image size must be divisible by patch size"
            )

        if self.depth_mode not in {
            "none",
            "aligned",
            "constant",
            "shuffled",
        }:
            raise ValueError("Invalid depth mode")

        if (
            not math.isfinite(self.depth_clip)
            or self.depth_clip <= 0
        ):
            raise ValueError("Invalid depth clipping range")

        if not math.isfinite(self.depth_alpha_init):
            raise ValueError("Invalid depth weight")

        if (
            not math.isfinite(self.mlp_ratio)
            or int(self.embed_dim * self.mlp_ratio) < 1
        ):
            raise ValueError("Invalid MLP ratio")

        for key in (
            "dropout",
            "attention_dropout",
            "drop_path",
        ):
            if not 0 <= getattr(self, key) < 1:
                raise ValueError(f"Invalid {key}")

    def to_dict(self):
        return asdict(self)


# ============================================================
# 2. Stochastic Depth
# ============================================================

class DropPath(nn.Module):

    def __init__(self, probability: float = 0.0):
        super().__init__()
        self.probability = probability

    def forward(self, x: Tensor) -> Tensor:

        if not self.training or self.probability == 0:
            return x

        keep = 1.0 - self.probability

        shape = (x.shape[0],) + (1,) * (x.ndim - 1)

        gate = x.new_empty(shape).bernoulli_(keep)

        return x * gate / keep


# ============================================================
# 3. Patch Embedding
# ============================================================

class PatchEmbed(nn.Module):

    def __init__(
        self,
        image_size: tuple[int, int],
        patch_size: int,
        dim: int,
    ):
        super().__init__()

        self.patch_size = patch_size

        self.grid_size = (
            image_size[0] // patch_size,
            image_size[1] // patch_size,
        )

        self.num_patches = (
            self.grid_size[0] * self.grid_size[1]
        )

        self.proj = nn.Conv2d(
            in_channels=3,
            out_channels=dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: Tensor) -> Tensor:

        # [B, 3, H, W]
        # -> [B, D, H/P, W/P]
        # -> [B, N, D]

        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)

        return x


# ============================================================
# 4. Relative Depth Encoding
# ============================================================

class RelativeDepthEncoding(nn.Module):

    def __init__(
        self,
        embed_dim: int,
        mode: str,
        alpha_init: float = 0.1,
        clip: float = 3.0,
    ):
        super().__init__()

        if mode not in {
            "aligned",
            "constant",
            "shuffled",
        }:
            raise ValueError("Invalid depth mode")

        self.mode = mode
        self.clip = float(clip)

        self.alpha = nn.Parameter(
            torch.tensor(float(alpha_init))
        )

        self.register_buffer(
            "frequencies",
            torch.tensor([1.0, 2.0, 4.0, 8.0]),
            persistent=False,
        )

        self.proj = nn.Sequential(
            nn.Linear(9, embed_dim, bias=False),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim, bias=False),
        )

        for layer in self.proj:
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(
                    layer.weight,
                    std=0.02,
                )

    def pool_depth(
        self,
        depth: Tensor,
        valid: Tensor | None,
        grid_size: tuple[int, int],
    ) -> tuple[Tensor, Tensor]:

        if depth.ndim == 3:
            depth = depth.unsqueeze(1)

        if (
            depth.ndim != 4
            or depth.shape[1] != 1
            or not depth.is_floating_point()
        ):
            raise ValueError(
                "Depth must be floating [B,1,H,W]"
            )

        if valid is not None:

            if valid.ndim == 3:
                valid = valid.unsqueeze(1)

            if (
                valid.shape != depth.shape
                or valid.dtype != torch.bool
                or valid.device != depth.device
            ):
                raise ValueError("Invalid depth mask")

        finite = torch.isfinite(depth)

        valid = (
            finite if valid is None
            else valid & finite
        )

        clean = torch.where(
            valid,
            depth.float(),
            torch.zeros_like(
                depth,
                dtype=torch.float32,
            ),
        )

        clean = clean.clamp(
            -self.clip,
            self.clip,
        )

        fraction = F.adaptive_avg_pool2d(
            valid.float(),
            grid_size,
        )

        summed = F.adaptive_avg_pool2d(
            clean,
            grid_size,
        )

        mean = summed / fraction.clamp_min(1e-12)

        values = mean.flatten(2).transpose(1, 2)

        valid_patches = (
            fraction > 0
        ).flatten(2).transpose(1, 2)

        return values, valid_patches

    @staticmethod
    def shuffle_patches(
        values: Tensor,
        valid: Tensor,
        shuffle_seed: int | Sequence[int] | Tensor | None,
    ) -> Tensor:

        if shuffle_seed is None:
            raise ValueError(
                "Shuffled depth requires stable seeds"
            )

        if isinstance(shuffle_seed, Tensor):

            seeds = (
                shuffle_seed.detach()
                .cpu()
                .reshape(-1)
                .tolist()
            )

        elif isinstance(shuffle_seed, int):

            seeds = [shuffle_seed] * values.shape[0]

        else:

            seeds = list(shuffle_seed)

        if len(seeds) != values.shape[0]:
            raise ValueError("Invalid seed count")

        shuffled = values.clone()

        for b, seed in enumerate(seeds):

            positions = valid[b, :, 0].nonzero(
                as_tuple=False
            ).flatten()

            n = positions.numel()

            if n < 2:
                continue

            generator = torch.Generator(
                device="cpu"
            ).manual_seed(int(seed))

            order = torch.randperm(
                n,
                generator=generator,
            )

            # Avoid an identity permutation.
            if torch.equal(order, torch.arange(n)):
                order = order.roll(1)

            shuffled[b, positions] = values[
                b,
                positions[order.to(values.device)],
            ]

        return shuffled

    def forward(
        self,
        depth: Tensor,
        valid: Tensor | None,
        grid_size: tuple[int, int],
        shuffle_seed=None,
    ) -> tuple[Tensor, Tensor]:

        values, valid_patches = self.pool_depth(
            depth,
            valid,
            grid_size,
        )

        # S2: remove local spatial depth structure.
        if self.mode == "constant":

            count = valid_patches.sum(
                dim=1,
                keepdim=True,
            ).clamp_min(1)

            mean = (
                values * valid_patches
            ).sum(
                dim=1,
                keepdim=True,
            ) / count

            values = mean.expand_as(values)

        # S3: destroy RGB-depth spatial correspondence.
        elif self.mode == "shuffled":

            values = self.shuffle_patches(
                values,
                valid_patches,
                shuffle_seed,
            )

        # S1: retain original aligned depth.

        scaled = values / self.clip

        angles = (
            scaled
            * self.frequencies.to(scaled)
            * math.pi
        )

        features = torch.cat(
            [
                scaled,
                angles.sin(),
                angles.cos() - 1.0,
            ],
            dim=-1,
        )

        encoded = self.proj(
            features.to(
                dtype=self.proj[0].weight.dtype
            )
        )

        encoded = (
            encoded
            * valid_patches.to(encoded.dtype)
            * self.alpha
        )

        valid_fraction = valid_patches.float().mean(
            dim=(1, 2)
        )

        return encoded, valid_fraction


# ============================================================
# 5. Multi-Head Self-Attention
# ============================================================

class Attention(nn.Module):

    def __init__(
        self,
        dim: int,
        heads: int,
        attention_dropout: float = 0.0,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.num_heads = heads

        self.qkv = nn.Linear(
            dim,
            3 * dim,
            bias=True,
        )

        self.attn_drop = nn.Dropout(
            attention_dropout
        )

        self.proj = nn.Linear(dim, dim)

        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:

        batch, tokens, dim = x.shape

        qkv = self.qkv(x).reshape(
            batch,
            tokens,
            3,
            self.num_heads,
            dim // self.num_heads,
        )

        q, k, v = qkv.permute(
            2, 0, 3, 1, 4
        ).unbind(0)

        # PyTorch SDPA can select an optimized
        # attention kernel when supported.
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=(
                self.attn_drop.p
                if self.training
                else 0.0
            ),
        )

        out = out.transpose(
            1, 2
        ).reshape(batch, tokens, dim)

        return self.proj_drop(self.proj(out))


# ============================================================
# 6. Feed-Forward Network
# ============================================================

class Mlp(nn.Module):

    def __init__(
        self,
        dim: int,
        ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()

        hidden = int(dim * ratio)

        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:

        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)

        return x


# ============================================================
# 7. Transformer Encoder Block
# ============================================================

class Block(nn.Module):

    def __init__(
        self,
        config: ModelConfig,
        drop_path: float = 0.0,
    ):
        super().__init__()

        dim = config.embed_dim

        self.norm1 = nn.LayerNorm(
            dim,
            eps=1e-6,
        )

        self.attn = Attention(
            dim=dim,
            heads=config.num_heads,
            attention_dropout=config.attention_dropout,
            dropout=config.dropout,
        )

        self.drop_path = DropPath(drop_path)

        self.norm2 = nn.LayerNorm(
            dim,
            eps=1e-6,
        )

        self.mlp = Mlp(
            dim=dim,
            ratio=config.mlp_ratio,
            dropout=config.dropout,
        )

    def forward(self, x: Tensor) -> Tensor:

        x = x + self.drop_path(
            self.attn(self.norm1(x))
        )

        x = x + self.drop_path(
            self.mlp(self.norm2(x))
        )

        return x


# ============================================================
# 8. Spatial Transformer Backbone
# ============================================================

class SpatialBackbone(nn.Module):

    def __init__(self, config: ModelConfig):

        super().__init__()

        self.embed_dim = config.embed_dim

        self.patch_embed = PatchEmbed(
            image_size=config.image_size,
            patch_size=config.patch_size,
            dim=config.embed_dim,
        )

        self.cls_token = nn.Parameter(
            torch.zeros(
                1,
                1,
                config.embed_dim,
            )
        )

        self.pos_embed = nn.Parameter(
            torch.zeros(
                1,
                self.patch_embed.num_patches + 1,
                config.embed_dim,
            )
        )

        self.pos_drop = nn.Dropout(
            config.dropout
        )

        probabilities = torch.linspace(
            0,
            config.drop_path,
            config.depth,
        ).tolist()

        self.blocks = nn.ModuleList(
            [
                Block(config, probability)
                for probability in probabilities
            ]
        )

        self.norm = nn.LayerNorm(
            config.embed_dim,
            eps=1e-6,
        )

        self.apply(self._initialize)

        nn.init.trunc_normal_(
            self.pos_embed,
            std=0.02,
        )

        nn.init.trunc_normal_(
            self.cls_token,
            std=0.02,
        )

    @staticmethod
    def _initialize(module):

        if isinstance(module, nn.Linear):

            nn.init.trunc_normal_(
                module.weight,
                std=0.02,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.LayerNorm):

            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def interpolate_position(
        self,
        grid_size: tuple[int, int],
    ) -> Tensor:

        if grid_size == self.patch_embed.grid_size:
            return self.pos_embed

        gh, gw = self.patch_embed.grid_size

        patch = self.pos_embed[:, 1:]

        patch = patch.transpose(
            1, 2
        ).reshape(
            1,
            self.embed_dim,
            gh,
            gw,
        )

        dtype = patch.dtype

        patch = F.interpolate(
            patch.float(),
            size=grid_size,
            mode="bicubic",
            align_corners=False,
        )

        patch = patch.to(dtype)

        patch = patch.flatten(
            2
        ).transpose(1, 2)

        return torch.cat(
            [
                self.pos_embed[:, :1],
                patch,
            ],
            dim=1,
        )

    def forward(
        self,
        image: Tensor,
        patch_residual: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:

        # Visual patch representation.
        patches = self.patch_embed(image)

        # Optional relative depth residual.
        if patch_residual is not None:

            if patch_residual.shape != patches.shape:
                raise ValueError(
                    "Depth residual shape mismatch"
                )

            patches = (
                patches + patch_residual.to(patches)
            )

        batch = image.shape[0]

        cls = self.cls_token.to(
            patches
        ).expand(batch, -1, -1)

        tokens = torch.cat(
            [cls, patches],
            dim=1,
        )

        patch_size = self.patch_embed.patch_size

        grid_size = (
            image.shape[-2] // patch_size,
            image.shape[-1] // patch_size,
        )

        # Standard 2D positional encoding is
        # retained in every ablation.
        tokens = tokens + self.interpolate_position(
            grid_size
        ).to(tokens)

        tokens = self.pos_drop(tokens)

        for block in self.blocks:
            tokens = block(tokens)

        tokens = self.norm(tokens)

        patch_tokens = tokens[:, 1:]
        cls_token = tokens[:, 0]

        return patch_tokens, cls_token


# ============================================================
# 9. Pose Estimation Head
# ============================================================

class PatchHeatmapHead(nn.Module):

    def __init__(
        self,
        dim: int,
        channels: int,
        keypoints: int,
        heatmap_size: tuple[int, int],
    ):
        super().__init__()

        self.heatmap_size = heatmap_size

        groups = next(
            g for g in (8, 4, 2, 1)
            if channels % g == 0
        )

        self.layers = nn.Sequential(

            nn.ConvTranspose2d(
                dim,
                channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),

            nn.GroupNorm(groups, channels),
            nn.GELU(),

            nn.ConvTranspose2d(
                channels,
                channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),

            nn.GroupNorm(groups, channels),
            nn.GELU(),

            nn.Conv2d(
                channels,
                keypoints,
                kernel_size=1,
            ),
        )

    def forward(self, feature_map: Tensor) -> Tensor:

        heatmaps = self.layers(feature_map)

        if heatmaps.shape[-2:] != self.heatmap_size:

            heatmaps = F.interpolate(
                heatmaps,
                size=self.heatmap_size,
                mode="bilinear",
                align_corners=False,
            )

        return heatmaps


# ============================================================
# 10. Complete RhinoViT Spatial Model
# ============================================================

class RhinoSpatialModel(nn.Module):

    def __init__(
        self,
        config: ModelConfig | None = None,
        *,
        pose_head: nn.Module | None = None,
    ):
        super().__init__()

        self.config = config or ModelConfig()

        c = self.config

        # Shared modules are initialized first.
        # This preserves common initialization when
        # using identical seeds across ablations.

        self.backbone = SpatialBackbone(c)

        self.pose_head = (
            pose_head
            if pose_head is not None
            else PatchHeatmapHead(
                dim=c.embed_dim,
                channels=c.head_channels,
                keypoints=c.num_keypoints,
                heatmap_size=c.heatmap_size,
            )
        )

        self.depth_encoder = (
            None
            if c.depth_mode == "none"
            else RelativeDepthEncoding(
                embed_dim=c.embed_dim,
                mode=c.depth_mode,
                alpha_init=c.depth_alpha_init,
                clip=c.depth_clip,
            )
        )

    def forward(
        self,
        image: Tensor,
        depth: Tensor | None = None,
        depth_valid: Tensor | None = None,
        shuffle_seed=None,
    ) -> dict[str, Tensor]:

        if (
            image.ndim != 4
            or image.shape[1] != 3
            or image.shape[0] < 1
        ):
            raise ValueError(
                "Expected RGB input [B,3,H,W]"
            )

        if not image.is_floating_point():
            raise ValueError(
                "Image must be floating point"
            )

        batch, _, height, width = image.shape

        patch_size = self.config.patch_size

        if (
            height < patch_size
            or width < patch_size
            or height % patch_size != 0
            or width % patch_size != 0
        ):
            raise ValueError(
                "Image dimensions must match patch size"
            )

        grid_size = (
            height // patch_size,
            width // patch_size,
        )

        residual = None

        valid_fraction = image.new_zeros(batch)

        # RGB-only baseline.
        if self.depth_encoder is None:

            if depth is not None or depth_valid is not None:
                raise ValueError(
                    "RGB-only mode rejects depth inputs"
                )

        # Relative depth experiments.
        else:

            if depth is None:
                raise ValueError(
                    "This model requires depth input"
                )

            if depth.ndim not in (3, 4):
                raise ValueError("Invalid depth shape")

            if (
                depth.shape[0] != batch
                or depth.shape[-2:] != (height, width)
            ):
                raise ValueError(
                    "RGB and depth are not aligned"
                )

            if depth.device != image.device:
                raise ValueError(
                    "RGB and depth must share a device"
                )

            residual, valid_fraction = (
                self.depth_encoder(
                    depth=depth,
                    valid=depth_valid,
                    grid_size=grid_size,
                    shuffle_seed=shuffle_seed,
                )
            )

        # Spatial Transformer.
        patch_tokens, cls_token = self.backbone(
            image,
            patch_residual=residual,
        )

        # Preserve all spatial patches.
        feature_map = patch_tokens.transpose(
            1, 2
        ).reshape(
            batch,
            self.config.embed_dim,
            *grid_size,
        )

        # Pose heatmap prediction.
        heatmaps = self.pose_head(feature_map)

        if (
            heatmaps.ndim != 4
            or heatmaps.shape[:2]
            != (batch, self.config.num_keypoints)
        ):
            raise ValueError(
                "Invalid pose head output"
            )

        global_feature = patch_tokens.mean(dim=1)

        return {
            "heatmaps": heatmaps,
            "patch_tokens": patch_tokens,
            "feature_map": feature_map,
            "cls_token": cls_token,
            "global_patch_feature": global_feature,
            "depth_valid_fraction": valid_fraction,
        }

    def set_backbone_trainable(
        self,
        trainable: bool,
    ):

        self.backbone.requires_grad_(trainable)

    def parameter_counts(self):

        return {

            "total": sum(
                p.numel()
                for p in self.parameters()
            ),

            "trainable": sum(
                p.numel()
                for p in self.parameters()
                if p.requires_grad
            ),

            "backbone": sum(
                p.numel()
                for p in self.backbone.parameters()
            ),

            "pose_head": sum(
                p.numel()
                for p in self.pose_head.parameters()
            ),

            "depth_branch": (
                0
                if self.depth_encoder is None
                else sum(
                    p.numel()
                    for p in self.depth_encoder.parameters()
                )
            ),
        }


# ============================================================
# 11. Masked Pose Estimation Loss
# ============================================================

def masked_heatmap_mse(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
) -> Tensor:

    if (
        prediction.shape != target.shape
        or prediction.ndim != 4
    ):
        raise ValueError(
            "Expected matching [B,K,H,W] heatmaps"
        )

    if valid.shape != prediction.shape[:2]:
        raise ValueError(
            "Joint mask must be [B,K]"
        )

    mask = valid.bool()

    if not bool(mask.any()):
        raise ValueError(
            "Batch contains no annotated keypoints"
        )

    # Missing labels are removed before subtraction.
    # They must not become zero-valued ground truth.
    selected_prediction = prediction[mask]
    selected_target = target[mask]

    if not bool(
        torch.isfinite(selected_target).all()
    ):
        raise ValueError(
            "Non-finite supervised target"
        )

    loss = (
        selected_prediction.float()
        - selected_target.float()
    ).square().mean()

    return loss


# ============================================================
# 12. Ablation Model Factory
# ============================================================

ABLATION_MODES = {
    "S0": "none",
    "S1": "aligned",
    "S2": "constant",
    "S3": "shuffled",
}


def create_model(
    experiment: str = "S0",
    seed: int = 17,
    **kwargs,
) -> RhinoSpatialModel:

    if experiment not in ABLATION_MODES:
        raise ValueError(
            f"Unknown experiment: {experiment}"
        )

    torch.manual_seed(seed)

    config = ModelConfig(
        depth_mode=ABLATION_MODES[experiment],
        **kwargs,
    )

    return RhinoSpatialModel(config)


# ============================================================
# 13. Synthetic Smoke Test
# ============================================================

def smoke_test():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device: {device}")

    if device.type == "cuda":
        print(torch.cuda.get_device_name(0))

    # Synthetic data for interface and gradient
    # testing only. Not actual research data.

    torch.manual_seed(17)

    image = torch.randn(
        2, 3, 224, 224,
        device=device,
    )

    depth = torch.randn(
        2, 1, 224, 224,
        device=device,
    )

    depth_valid = torch.ones_like(
        depth,
        dtype=torch.bool,
    )

    target = torch.rand(
        2, 17, 56, 56,
        device=device,
    )

    joint_valid = torch.ones(
        2, 17,
        device=device,
        dtype=torch.bool,
    )

    for experiment in ABLATION_MODES:

        print(f"\nTesting {experiment}")

        model = create_model(
            experiment
        ).to(device)

        model.train()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=1e-4,
            weight_decay=0.05,
        )

        optimizer.zero_grad(set_to_none=True)

        if experiment == "S0":

            output = model(image)

        else:

            output = model(
                image,
                depth=depth,
                depth_valid=depth_valid,
                shuffle_seed=[17, 18],
            )

        assert output["heatmaps"].shape == (
            2, 17, 56, 56
        )

        assert output["patch_tokens"].shape == (
            2, 196, 384
        )

        assert output["feature_map"].shape == (
            2, 384, 14, 14
        )

        loss = masked_heatmap_mse(
            output["heatmaps"],
            target,
            joint_valid,
        )

        assert torch.isfinite(loss)

        loss.backward()

        gradients = [
            p.grad
            for p in model.parameters()
            if p.requires_grad and p.grad is not None
        ]

        assert gradients

        assert all(
            torch.isfinite(g).all().item()
            for g in gradients
        )

        assert any(
            torch.count_nonzero(g).item() > 0
            for g in gradients
        )

        if model.depth_encoder is not None:

            assert model.depth_encoder.alpha.grad is not None

            assert torch.isfinite(
                model.depth_encoder.alpha.grad
            ).all()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        print(f"Loss: {loss.item():.6f}")
        print(model.parameter_counts())

        for name, tensor in output.items():

            print(
                f"{name}: {tuple(tensor.shape)}"
            )

        del output, loss, gradients
        del optimizer, model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\nAll synthetic smoke tests passed.")


if __name__ == "__main__":

    smoke_test()