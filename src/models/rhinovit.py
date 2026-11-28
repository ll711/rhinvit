"""RhinoViT V1: ViT-S/16 + HDPE + heatmap keypoint head (top-down pose)."""
import torch.nn as nn

from .keypoint_head import HeatmapHead
from .vit_backbone import ViTBackbone


class RhinoViTPose(nn.Module):
    def __init__(self, backbone="vit_small_patch16_224.augreg_in21k_ft_in1k", pretrained=True, img_size=224,
                 pe_mode="hybrid", depth_hidden=128, alpha_init=0.0, alpha_learnable=True, depth_control=None,
                 num_keypoints=17, deconv_channels=256, num_deconv=2, drop_path_rate=0.0):
        super().__init__()
        self.backbone = ViTBackbone(backbone, pretrained, img_size, pe_mode, depth_hidden, alpha_init,
                                    alpha_learnable, depth_control, drop_path_rate)
        self.head = HeatmapHead(self.backbone.embed_dim, num_keypoints, deconv_channels, num_deconv)
        self.uses_depth = self.backbone.pe.use_depth

    def forward_features(self, img, depth=None):
        """Returns dict with CLS token and spatial feature map. The CLS token is an
        interface for future behaviour / context heads (not trained in V1)."""
        z = self.backbone(img, depth if self.uses_depth else None)
        B, N1, D = z.shape
        h, w = self.backbone.grid_size
        fmap = z[:, 1:].transpose(1, 2).reshape(B, D, h, w)
        return {"cls": z[:, 0], "fmap": fmap}

    def forward(self, img, depth=None):
        return self.head(self.forward_features(img, depth)["fmap"])

    def param_groups(self, lr_backbone, lr_new, lr_alpha, weight_decay):
        bb = self.backbone.backbone_parameters()
        new = self.backbone.new_parameters() + list(self.head.parameters())
        groups = [{"params": [p for p in bb if p.requires_grad], "lr": lr_backbone, "weight_decay": weight_decay, "name": "backbone"},
                  {"params": new, "lr": lr_new, "weight_decay": weight_decay, "name": "new"}]
        a = self.backbone.alpha_parameters()
        if a:
            groups.append({"params": a, "lr": lr_alpha, "weight_decay": 0.0, "name": "alpha"})
        return groups


def build_model(cfg_model, pretrained=True):
    m = dict(cfg_model)
    return RhinoViTPose(backbone=m["backbone"], pretrained=pretrained, img_size=m.get("img_size", 224),
                        pe_mode=m["pe_mode"], depth_hidden=m.get("depth_hidden", 128),
                        alpha_init=m.get("alpha_init", 0.0), alpha_learnable=m.get("alpha_learnable", True),
                        depth_control=m.get("depth_control"), num_keypoints=m.get("num_keypoints", 17),
                        deconv_channels=m.get("deconv_channels", 256), num_deconv=m.get("num_deconv", 2),
                        drop_path_rate=m.get("drop_path_rate", 0.0))
