import torch
import torch.nn as nn


class KeypointMSELoss(nn.Module):
    """0.5 * MSE between predicted and target heatmaps, weighted per keypoint by
    target_weight (0 for unlabeled / out-of-crop keypoints)."""

    def forward(self, pred, target, weight):
        w = weight[:, :, None, None].to(pred.dtype)
        return 0.5 * (((pred.float() - target.float()) ** 2) * w).mean()
